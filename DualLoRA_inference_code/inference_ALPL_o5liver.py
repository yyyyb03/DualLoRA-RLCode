import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from transformers import EsmTokenizer, EsmModel
from peft import LoraConfig, get_peft_model, TaskType
from scipy.interpolate import interp1d 
from torch.cuda.amp import autocast
from tqdm import tqdm
import pickle
import warnings
import pathlib

warnings.filterwarnings('ignore')

# ====================================================================
# [配置] 路径自动解析 (已根据实际目录结构二次修正)
# ====================================================================
SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()

# ESM2 base model 位于推理代码同级目录下
MODEL_NAME = (SCRIPT_DIR / "ESM2_models" / "esm2_t33_650M_UR50D").resolve()

# 【修正】Checkpoint 和 pkl 也位于推理代码同级目录下
CHECKPOINT_DIR = (SCRIPT_DIR / "model_checkpoints" / "Dual_LoRA_650M_ALPL_with_o5full").resolve()

SCALER_PATH = CHECKPOINT_DIR / "target_scalers.pkl"
MAX_LEN = 50
BATCH_SIZE_INFERENCE = 128

# ====================================================================
# [配置] Batch Map (与训练代码严格一致)
# ====================================================================
BATCH_MAP = {
    'ALPL_P8L8': 1,
    'OLIGO1_v1-invivo': 2, 
    'Oligo1_ALPL': 3,
    'oligo5_invivo_liver': 4, 
    'oligo5_pulldown': 5
}

# ====================================================================
# 1. 依赖类
# ====================================================================

class GaussianRankScaler:
    def __init__(self):
        self.interp_func = None
    def fit_transform(self, series: pd.Series) -> np.ndarray:
        pass
    def inverse_transform(self, pred_values: np.ndarray) -> np.ndarray:
        if self.interp_func is None: 
            return pred_values
        return self.interp_func(pred_values)


class TaskHead(nn.Module):
    def __init__(self, hidden_size, num_batches, target_dim=2, noise_dim=0):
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
            self.noise_regressor = nn.Sequential(
                nn.Linear(128 + batch_emb_dim, 256),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, noise_dim)
            )
    
    def forward(self, sequence_output, batch_ids, batch_dropout=0.0):
        x = sequence_output.permute(0, 2, 1)
        x = self.cnn(x)
        x = self.global_pool(x).squeeze(-1)
        
        batch_ids = batch_ids.to(self.batch_embedding.weight.device)
        
        if self.training and batch_dropout > 0.0:
            dropout_mask = torch.rand(batch_ids.size(0), device=batch_ids.device) < batch_dropout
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
        return target_preds


class AAVDualQLoRAModel(nn.Module): 
    def __init__(self, base_model_name, num_batches, local_files_only=True):
        super().__init__()
        self.base = EsmModel.from_pretrained(
            base_model_name, 
            device_map="auto",
            local_files_only=local_files_only
        )
        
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
        self.head_pulldown = TaskHead(hidden_size, num_batches, target_dim=2, noise_dim=1)
        self.head_invivo = TaskHead(hidden_size, num_batches, target_dim=2, noise_dim=0)
    
    def load_trainable_checkpoint(self, path, device):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if 'peft_state_dict' in checkpoint:
            self.peft_model.load_state_dict(checkpoint['peft_state_dict'], strict=False)
        if 'head_pulldown' in checkpoint:
            self.head_pulldown.load_state_dict(checkpoint['head_pulldown'])
        if 'head_invivo' in checkpoint:
            self.head_invivo.load_state_dict(checkpoint['head_invivo'])
        
    def forward(self, input_ids, attention_mask, batch_ids, adapter_name="pulldown", batch_dropout=0.0):
        if self.peft_model.active_adapter != adapter_name:
            self.peft_model.set_adapter(adapter_name)
        outputs = self.peft_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        
        target_device = self.head_pulldown.cnn[0].weight.device
        last_hidden = outputs.hidden_states[-1].to(target_device)
        attention_mask = attention_mask.to(target_device)
        batch_ids = batch_ids.to(target_device)
        
        sequence_output = last_hidden * attention_mask.unsqueeze(-1)
        
        if adapter_name == "pulldown":
            preds = self.head_pulldown(sequence_output, batch_ids, batch_dropout=batch_dropout)
        else:
            preds = self.head_invivo(sequence_output, batch_ids, batch_dropout=batch_dropout)
        return preds.to(target_device)


# ====================================================================
# 2. 推理Dataset
# ====================================================================

class InferenceDataset(Dataset):
    def __init__(self, sequences, sources, tokenizer, max_len, batch_map):
        self.sequences = sequences
        self.source_list = sources
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.batch_map = batch_map

    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        source_name = self.source_list[idx]
        full_seq = seq
        batch_id = self.batch_map.get(source_name, 0) if source_name else 0
        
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
    def __init__(self, checkpoint_dir=None, base_model_name=None, 
                 max_len=MAX_LEN, device=None):
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.max_len = max_len
        
        if base_model_name is None:
            base_model_name = str(MODEL_NAME)
        if checkpoint_dir is None:
            checkpoint_dir = str(CHECKPOINT_DIR)
            
        print(f"📍 Resolved MODEL_PATH: {MODEL_NAME}")
        if not os.path.exists(base_model_name):
            raise FileNotFoundError(f"Base model path not found: {base_model_name}")
            
        print(f"📍 Resolved CHECKPOINT_DIR: {CHECKPOINT_DIR}")
            
        print(f"Loading Tokenizer from {base_model_name}...")
        self.tokenizer = EsmTokenizer.from_pretrained(
            base_model_name, 
            local_files_only=True
        )
        
        self.batch_map = BATCH_MAP.copy()
        
        scaler_path = os.path.join(checkpoint_dir, 'target_scalers.pkl')
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
        print(f"Loading Scalers from {scaler_path}...")
        with open(scaler_path, 'rb') as f:
            self.scalers = pickle.load(f)
            
        print(f"Loading Model Architecture & Weights...")
        # self.model = AAVDualQLoRAModel(
        #     base_model_name, 
        #     num_batches=len(self.batch_map),
        #     local_files_only=True
        # )
        ckpt_path = os.path.join(checkpoint_dir, 'final_dual_lora.pth')
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        # self.model.load_trainable_checkpoint(ckpt_path, self.device)
        
        # self.model.to(self.device)
        # self.model.eval()
        #修改：
        # 在 AAVPredictor.__init__ 中，替换原来的模型加载代码：

        # 原代码（约第 240-250 行）：
        # self.model = AAVDualQLoRAModel(...)
        # self.model.load_trainable_checkpoint(...)
        # self.model.to(self.device)  # ← 报错位置

        # ✅ 替换为：
        print(f"Loading Model Architecture & Weights...")

        # 1. 临时修改 EsmModel.from_pretrained 的行为（猴子补丁）
        original_from_pretrained = EsmModel.from_pretrained

        def safe_from_pretrained(*args, **kwargs):
            # 强制移除 device_map 参数
            kwargs.pop('device_map', None)
            return original_from_pretrained(*args, **kwargs)

        EsmModel.from_pretrained = safe_from_pretrained

        # 2. 正常创建模型
        self.model = AAVDualQLoRAModel(
            base_model_name, 
            num_batches=len(self.batch_map),
            local_files_only=True
        )

        # 3. 恢复原函数（可选）
        EsmModel.from_pretrained = original_from_pretrained

        # 4. 加载权重前先移动到设备
        self.model.to(self.device)  # 此时参数已在 CPU，可安全移动
        self.model.load_trainable_checkpoint(ckpt_path, self.device)
        self.model.eval()
        print(f"Predictor successfully initialized on {self.device}!")

    def predict(self, sequences, sources=None, batch_size=BATCH_SIZE_INFERENCE, 
                num_workers=0, return_raw=True, return_absolute=True):
        if sources is None:
            sources = [None] * len(sequences)
        if len(sequences) != len(sources):
            raise ValueError("The number of sequences and sources must match!")
            
        dataset = InferenceDataset(sequences, sources, self.tokenizer, self.max_len, self.batch_map)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        
        raw_preds = {
            'fitness': [], 
            'log2enr_huALPL': [], 
            'log2enr_hufc': [], 
            'log2enr_wt_brain': [], 
            'log2enr_liver': []
        }
        
        with torch.no_grad():
            for batch in tqdm(loader, desc="Inference", leave=False):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                batch_ids = batch['batch_id'].to(self.device)
                
                with autocast():
                    preds_p = self.model(input_ids, attention_mask, batch_ids, 
                                       adapter_name="pulldown", batch_dropout=0.0)
                    preds_i = self.model(input_ids, attention_mask, batch_ids, 
                                       adapter_name="invivo", batch_dropout=0.0)
                
                p_np = preds_p.float().cpu().numpy()
                i_np = preds_i.float().cpu().numpy()
                
                raw_preds['fitness'].extend(p_np[:, 0])
                raw_preds['log2enr_huALPL'].extend(p_np[:, 1])
                raw_preds['log2enr_hufc'].extend(p_np[:, 2])
                raw_preds['log2enr_wt_brain'].extend(i_np[:, 0])
                raw_preds['log2enr_liver'].extend(i_np[:, 1])
        
        df_results = pd.DataFrame({
            'sequence': sequences,
            'source': [s if s is not None else 'Unknown' for s in sources]
        })
        
        target_cols = ['fitness', 'log2enr_huALPL', 'log2enr_hufc', 'log2enr_wt_brain', 'log2enr_liver']
        
        for col in target_cols:
            arr_raw = np.array(raw_preds[col])
            if return_raw:
                df_results[f'{col}_raw_score'] = arr_raw
            if return_absolute and col in self.scalers:
                df_results[f'{col}_absolute'] = self.scalers[col].inverse_transform(arr_raw)
            elif return_absolute:
                df_results[f'{col}_absolute'] = arr_raw 
                
        return df_results


# ====================================================================
# 4. 使用示例
# ====================================================================
if __name__ == '__main__':
    predictor = AAVPredictor()
    
    test_seqs = ["MKWVTFISLLFLFSSAYSR", "ANOTHERSEQHERE"]
    test_sources = ["ALPL_P8L8", "oligo5_pulldown"]
    
    results = predictor.predict(sequences=test_seqs, sources=test_sources, batch_size=2)
    print(results[['sequence', 'source', 'fitness_absolute', 'log2enr_liver_absolute']])