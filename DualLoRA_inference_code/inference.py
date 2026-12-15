import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from transformers import EsmTokenizer, EsmModel
from peft import LoraConfig, get_peft_model, TaskType
from scipy.stats import rankdata, norm 
from scipy.interpolate import interp1d 
from torch.cuda.amp import autocast
from tqdm import tqdm
import pickle
import warnings

warnings.filterwarnings('ignore')

# ====================================================================
# [变量] 定义本地模型路径
# ====================================================================
MODEL_NAME = './DualLoRA_inference_code//ESM2_models/esm2_t33_650M_UR50D'

# ====================================================================
# 1. 依赖类 (包含针对报错的架构修复)
# ====================================================================

class GaussianRankScaler:
    def __init__(self):
        self.interp_func = None
    def fit_transform(self, series: pd.Series) -> np.ndarray:
        pass
    def inverse_transform(self, pred_values: np.ndarray) -> np.ndarray:
        if self.interp_func is None: return pred_values
        return self.interp_func(pred_values)

class TaskHead(nn.Module):
    def __init__(self, hidden_size, num_batches, target_dim=3, noise_dim=1):
        super().__init__()
        batch_emb_dim = 32
        self.batch_embedding = nn.Embedding(num_batches + 1, batch_emb_dim)
        
        self.cnn = nn.Sequential(
            nn.Conv1d(hidden_size, 256, 3, padding=1),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Conv1d(256, 128, 3, padding=1),
            nn.GELU(),
            nn.BatchNorm1d(128)
        )
        self.global_pool = nn.AdaptiveMaxPool1d(1)
        
        self.target_dim = target_dim
        self.noise_dim = noise_dim
        
        self.target_regressor = nn.Sequential(
            nn.Linear(128 + batch_emb_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, target_dim)
        )
        
        if noise_dim > 0:
            # 【修复点 1】：修改为三层网络，与 Checkpoint 中的[256,160] 维度完美对齐
            self.noise_regressor = nn.Sequential(
                nn.Linear(128 + batch_emb_dim, 256),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, noise_dim)
            )
    
    def forward(self, sequence_output, batch_ids, batch_dropout_rate=0.0):
        x = sequence_output.permute(0, 2, 1)
        x = self.cnn(x)
        x = self.global_pool(x).squeeze(-1)
        
        batch_ids = batch_ids.to(self.batch_embedding.weight.device)
        
        # 【修复点 2】：同步训练脚本中最新的 dropout 逻辑
        if self.training and batch_dropout_rate > 0.0:
            dropout_mask = torch.rand(batch_ids.size(0), device=batch_ids.device) < batch_dropout_rate
            batch_ids_input = batch_ids.clone()
            batch_ids_input[dropout_mask] = 0
        else:
            batch_ids_input = batch_ids
            
        batch_emb = self.batch_embedding(batch_ids_input)
        
        features = torch.cat([x, batch_emb], dim=1)
        target_preds = self.target_regressor(features)
        
        if self.noise_dim > 0:
            noise_preds = self.noise_regressor(features)
            return torch.cat([target_preds, noise_preds], dim=-1)
        else:
            return target_preds

class AAVDualQLoRAModel(nn.Module): 
    def __init__(self, base_model_name, num_batches):
        super().__init__()
        self.base = EsmModel.from_pretrained(base_model_name, device_map="auto")
        
        self.config_pulldown = LoraConfig(
            r=64, lora_alpha=128,
            target_modules=["query", "key", "value", "dense", "intermediate.dense", "output.dense"],
            lora_dropout=0.1, bias="none", task_type=TaskType.FEATURE_EXTRACTION
        )
        self.config_invivo = LoraConfig(
            r=64, lora_alpha=128,
            target_modules=["query", "key", "value", "dense", "intermediate.dense", "output.dense"],
            lora_dropout=0.1, bias="none", task_type=TaskType.FEATURE_EXTRACTION
        )
        
        self.peft_model = get_peft_model(self.base, self.config_pulldown, adapter_name="pulldown")
        self.peft_model.add_adapter("invivo", self.config_invivo)
        
        hidden_size = self.base.config.hidden_size
        self.head_pulldown = TaskHead(hidden_size, num_batches, target_dim=3, noise_dim=1)
        self.head_invivo = TaskHead(hidden_size, num_batches, target_dim=2, noise_dim=0)
    
    def load_trainable_checkpoint(self, path, device):
        checkpoint = torch.load(path, map_location=device)
        if 'peft_state_dict' in checkpoint:
            self.peft_model.load_state_dict(checkpoint['peft_state_dict'], strict=False)
            self.head_pulldown.load_state_dict(checkpoint['head_pulldown'])
            self.head_invivo.load_state_dict(checkpoint['head_invivo'])
        
    def forward(self, input_ids, attention_mask, batch_ids, adapter_name="pulldown", batch_dropout_rate=0.0):
        if self.peft_model.active_adapter != adapter_name:
            self.peft_model.set_adapter(adapter_name)
        outputs = self.peft_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        target_device = self.head_pulldown.cnn[0].weight.device
        last_hidden = outputs.hidden_states[-1].to(target_device)
        attention_mask = attention_mask.to(target_device)
        batch_ids = batch_ids.to(target_device)
        sequence_output = last_hidden * attention_mask.unsqueeze(-1)
        
        # 【修复点 3】：修正关键词传参错误 (batch_dropout -> batch_dropout_rate)
        if adapter_name == "pulldown":
            preds = self.head_pulldown(sequence_output, batch_ids, batch_dropout_rate=batch_dropout_rate)
        else:
            preds = self.head_invivo(sequence_output, batch_ids, batch_dropout_rate=batch_dropout_rate)
        return preds.to(target_device)

# ====================================================================
# 2. 推理专用的 Dataset
# ====================================================================

class InferenceDataset(Dataset):
    def __init__(self, sequences, sources, tokenizer, max_len, batch_map):
        self.sequences = sequences
        self.source_list = sources
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.batch_map = batch_map
        
        self.WT_570_578 = "NPVATESYG"  
        self.WT_579_588 = "QVATNHQSAQ"
        self.WT_589_601 = "AQAQTGWVQNQGI" 
        self.WT_602_610 = "LPGMVWQDR"
        self.skeleton_insertion = self.WT_570_578 + self.WT_579_588 + "{fragment}" + self.WT_589_601 + self.WT_602_610
        self.skeleton_replacement = self.WT_570_578 + "{fragment}" + self.WT_602_610
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        source_name = self.source_list[idx]
        batch_id = self.batch_map.get(source_name, 0)
        
        if source_name is None or batch_id == 0:
            full_seq = seq
        else:
            src_str = str(source_name).lower()
            if 'oligo2' in src_str or 'oligo3' in src_str:
                full_seq = self.skeleton_insertion.format(fragment=seq)
            elif 'oligo4' in src_str or 'oligo7' in src_str:
                full_seq = self.skeleton_replacement.format(fragment=seq)
            else:
                full_seq = seq
        
        encoding = self.tokenizer(
            full_seq, truncation=True, padding='max_length', 
            max_length=self.max_len, return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'batch_id': torch.tensor(batch_id, dtype=torch.long),
        }

# ====================================================================
# 3. 预测器
# ====================================================================

class AAVPredictor:
    def __init__(self, checkpoint_dir, base_model_name=MODEL_NAME, max_len=50, device=None):
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.max_len = max_len
        
        print(f"Loading Tokenizer from {base_model_name}...")
        self.tokenizer = EsmTokenizer.from_pretrained(base_model_name)
        
        self.batch_map = {
            'oligo2': 1, 'oligo2_invivo': 2, 'oligo3': 3, 
            'oligo3_invivo': 4, 'oligo4': 5, 'oligo4_invivo': 6, 'oligo7': 7
        }
        
        print(f"Loading Scalers...")
        scaler_path = os.path.join(checkpoint_dir, 'target_scalers.pkl')
        with open(scaler_path, 'rb') as f:
            self.scalers = pickle.load(f)
            
        print(f"Loading Model Architecture & Weights from {base_model_name}...")
        self.model = AAVDualQLoRAModel(base_model_name, num_batches=len(self.batch_map))
        ckpt_path = os.path.join(checkpoint_dir, 'final_dual_lora.pth')
        self.model.load_trainable_checkpoint(ckpt_path, self.device)
        
        self.model.to(self.device)
        self.model.eval()
        print(f"Predictor successfully initialized on {self.device}!")

    def predict(self, sequences, sources=None, batch_size=128, num_workers=0):
        if sources is None:
            sources = [None] * len(sequences)
            
        if len(sequences) != len(sources):
            raise ValueError("The number of sequences and sources must match!")
            
        dataset = InferenceDataset(sequences, sources, self.tokenizer, self.max_len, self.batch_map)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        
        raw_preds = {
            'htfr1':[], 'mtfr1':[], 'fitness':[], 'hufc':[], 
            'liver_enr':[], 'tfr1_brain_enr':[]
        }
        
        with torch.no_grad():
            for batch in tqdm(loader, desc="Inference Processing", leave=False):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                batch_ids = batch['batch_id'].to(self.device)
                
                with autocast():
                    preds_p = self.model(input_ids, attention_mask, batch_ids, adapter_name="pulldown")
                    preds_i = self.model(input_ids, attention_mask, batch_ids, adapter_name="invivo")
                
                p_np = preds_p.float().cpu().numpy()
                i_np = preds_i.float().cpu().numpy()
                
                raw_preds['htfr1'].extend(p_np[:, 0])
                raw_preds['mtfr1'].extend(p_np[:, 1])
                raw_preds['fitness'].extend(p_np[:, 2])
                raw_preds['hufc'].extend(p_np[:, 3])
                raw_preds['liver_enr'].extend(i_np[:, 0])
                raw_preds['tfr1_brain_enr'].extend(i_np[:, 1])
        
        df_results = pd.DataFrame({
            'sequence': sequences,
            'source': sources if sources[0] is not None else 'Unknown_0'
        })
        
        target_cols =['htfr1', 'mtfr1', 'fitness', 'hufc', 'liver_enr', 'tfr1_brain_enr']
        
        for col in target_cols:
            arr_raw = np.array(raw_preds[col])
            df_results[f'{col}_raw_score'] = arr_raw
            if col in self.scalers:
                df_results[f'{col}_absolute'] = self.scalers[col].inverse_transform(arr_raw)
            else:
                df_results[f'{col}_absolute'] = arr_raw 
                
        return df_results

# ====================================================================
# 4. 外部调用示例 
# ====================================================================
if __name__ == '__main__':
    checkpoint_dir = "model_checkpoints/Dual_LoRA_650M_hufc-batchemb32-decoupling2"
    
    predictor = AAVPredictor(checkpoint_dir=checkpoint_dir, max_len=50)
    
    # print("\n--- Call 1: 带有 source 的片段 (会拼接骨架, batch_emb 生效) ---")
    # test_seqs_1 =["AQAQTGWV", "LPGMVWQD"]
    # test_srcs_1 =["oligo2", "oligo7"]
    # result_df_1 = predictor.predict(test_seqs_1, test_srcs_1, batch_size=2)
    # print(result_df_1[['sequence', 'source', 'htfr1_absolute', 'hufc_absolute']])
    
    #示例：source一般输入空，表示未知库，排除实验条件影响；
    #_raw_score表示模型输出的按照训练时各数据集排名换算的正态分布分数，_absolute表示模型预测的分数绝对值
    #模型可推理的指标包括htfr1,mtfr1,fitness,hufc,liver_enr,tfr1_brain_enr共六个指标
    #考虑到难以训练的问题，最优先关注htfr1,mtfr1,fitness（高）和hufc(低)
    #训练时batchsize选取的是128

    print("\n--- Call 2: 无 source 的完整序列 (直接预测, 无骨架拼接, batch_emb=0) ---")
    test_seqs_2 =[
        "NPVATESYGQVATNHQSAQAQAQTGWVAQAQTGWVQNQGILPGMVWQDR", 
        "NPVATESYGLPGMVWQDRAQAQTGWVQNQGI"
    ]
    result_df_2 = predictor.predict(test_seqs_2, sources=None, batch_size=2)
    print(result_df_2[['sequence', 'source','htfr1_raw_score','htfr1_absolute','mtfr1_raw_score','mtfr1_absolute','fitness_raw_score','fitness_absolute','hufc_raw_score','hufc_absolute','liver_enr_raw_score','liver_enr_absolute','tfr1_brain_enr_raw_score','tfr1_brain_enr_absolute',]])