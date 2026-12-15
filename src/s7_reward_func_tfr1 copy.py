import pandas as pd
import os
import sys
import torch
import math
import numpy as np
from typing import List, Dict
from pathlib import Path
import itertools
import pickle
import random

# ================= 动态路径解析 + 修复 pickle 反序列化 =================
_SCRIPT_DIR = Path(__file__).parent.resolve()
_RLCODE_ROOT = _SCRIPT_DIR.parent.parent
if str(_RLCODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_RLCODE_ROOT))

# ✅ 关键修复：导入 GaussianRankScaler 并注入 main 命名空间
# 兼容 tfr1_inference.py 在 DualLoRA_inference_code 目录下或同级目录的情况
try:
    from DualLoRA_inference_code.tfr1_inference import GaussianRankScaler, AAVPredictor
except ImportError:
    from tfr1_inference import GaussianRankScaler, AAVPredictor

if '__main__' in sys.modules:
    sys.modules['__main__'].GaussianRankScaler = GaussianRankScaler
# =======================================================================

try:
    from rapidfuzz.distance import Levenshtein as LevDist
    USE_FAST_ED = True
except ImportError:
    import Levenshtein as LevDist
    USE_FAST_ED = False

class AAVRewardEvaluator:
    def __init__(self, checkpoint_dir: str, device: str = "cuda:0",
                 train_csv_path: str = "/home/yyb/python_code/RLCode/src/588_aa_sequences_for_sft.csv", 
                 target_len: int = 48):
        self.predictor = AAVPredictor(checkpoint_dir=checkpoint_dir, device=device)
        self.standard_aas = set("ACDEFGHIKLMNPQRSTVWY")
        self.device = device
        self.target_len = target_len
        
        # ✅ 按长度存储的字典，用于同长度 novelty 计算
        self.train_seqs_by_len = {}
        self._load_training_data(train_csv_path)
        self.call_count = 0

    def _load_training_data(self, csv_path: str):
        possible_paths = [
            csv_path, os.path.abspath(csv_path),
            os.path.join(os.path.dirname(__file__), "..", "..", csv_path),
            "./588_aa_sequences_for_sft.csv", "588_aa_sequences_for_sft.csv"
        ]
        found_path = next((p for p in possible_paths if os.path.exists(p)), None)
        
        if not found_path:
            print("[⚠️ Reward] Training CSV not found. train_novelty_dist will be 0.0.")
            return

        try:
            df = pd.read_csv(found_path)
            seq_col = None
            # 自动寻找序列列
            for col in df.columns:
                if any(k in col.lower() for k in ['seq', 'sequence', 'aa', 'capid', 'insert', 'aa_sequence']):
                    seq_col = col
                    break
            if seq_col is None: seq_col = df.columns[0]
            
            raw_seqs = df[seq_col].dropna().astype(str).str.strip().tolist()
            
            # ✅ 按序列长度分组归类
            for seq in raw_seqs:
                seq_upper = seq.upper()
                if len(seq_upper) > 0 and all(aa in self.standard_aas for aa in seq_upper):
                    l = len(seq_upper)
                    if l not in self.train_seqs_by_len:
                        self.train_seqs_by_len[l] = []
                    self.train_seqs_by_len[l].append(seq_upper)
                    
            total_loaded = sum(len(v) for v in self.train_seqs_by_len.values())
            print(f"[✅ Reward] Loaded {total_loaded} training seqs from {found_path}.")
            for l, seqs in self.train_seqs_by_len.items():
                print(f"    - Length {l}: {len(seqs)} seqs")
                
        except Exception as e:
            print(f"[❌ Reward] Failed to load training data: {e}")

    def __call__(self, sequences: List[str]) -> Dict[str, List[float]]:
        self.call_count += 1
        num_seqs = len(sequences)
        
        rewards = {
            'format_reward': [0.0] * num_seqs,
            'htfr1_specificity': [0.0] * num_seqs,
            'mtfr1_specificity': [0.0] * num_seqs,
            'de_liver': [0.0] * num_seqs,      
            'transduction': [0.0] * num_seqs,
            'train_novelty_dist': [0.0] * num_seqs,
            'inbatch_diversity': [0.0] * num_seqs,
            'diversity': [0.0] * num_seqs
        }

        valid_indices, valid_sequences = [], []

        for i, seq in enumerate(sequences):
            seq = seq.upper()
            fmt_score = 0.0
            
            # 1. 氨基酸合法性
            if bool(seq) and all(aa in self.standard_aas for aa in seq):
                fmt_score += 0.5
            # 2. 【严格长度校验】
            if len(seq) == self.target_len:
                fmt_score += 0.5
            # 3. 防作弊 (防止连续4个相同氨基酸)
            if len(seq) > 7:
                for aa in self.standard_aas:
                    if aa * 4 in seq:
                        fmt_score -= 1.0
                        break
                        
            rewards['format_reward'][i] = max(0.0, fmt_score)
            
            if fmt_score >= 1.0:
                valid_indices.append(i)
                valid_sequences.append(seq)

        # 批量推理
        if valid_sequences:
            with torch.inference_mode():
                # TFR1 推理不需要 source，使用 batch_id=0 进行纯序列预测
                df_results = self.predictor.predict(valid_sequences, sources=None)

            for row_idx, (_, row) in enumerate(df_results.iterrows()):
                orig_idx = valid_indices[row_idx]
                seq = valid_sequences[row_idx]

                # ✅ TFR1 特异性计算 (Target - HuFC)
                rewards['htfr1_specificity'][orig_idx] = float(row['htfr1_absolute'] - row['hufc_absolute'])
                rewards['mtfr1_specificity'][orig_idx] = float(row['mtfr1_absolute'] - row['hufc_absolute'])
                
                # ✅ TFR1 其他组织靶向性指标
                rewards['de_liver'][orig_idx] = float(-row['liver_enr_absolute']) # 降低肝脏富集
                rewards['transduction'][orig_idx] = float(row['tfr1_brain_enr_absolute']) # 提高脑/TfR1富集

                # # ✅ 只和同等长度的训练集进行比对计算 Novelty
                # ref_seqs = self.train_seqs_by_len.get(len(seq), [])
                # if ref_seqs:
                #     min_train_dist = min(LevDist.distance(seq, t) for t in ref_seqs)
                #     rewards['train_novelty_dist'][orig_idx] = min(1.0, min_train_dist / 15.0)
                # else:
                #     # 如果没有该长度的 SFT 数据，给中性值 0.5
                #     rewards['train_novelty_dist'][orig_idx] = 0.5

                # ✅ 只和同等长度的训练集进行比对计算 Novelty
                ref_seqs = self.train_seqs_by_len.get(len(seq), [])
                if ref_seqs:
                    #  核心优化：如果参考序列超过 5000 条，随机采样 5000 条进行计算
                    # 5000条足以代表该长度的序列分布，且能将 CPU 计算时间从数秒缩短至毫秒级
                    if len(ref_seqs) > 5000:
                        ref_seqs_sample = random.sample(ref_seqs, 5000)
                    else:
                        ref_seqs_sample = ref_seqs
                    
                    min_train_dist = min(LevDist.distance(seq, t) for t in ref_seqs_sample)
                    rewards['train_novelty_dist'][orig_idx] = min(1.0, min_train_dist / 15.0)
                else:
                    # 如果没有该长度的 SFT 数据，给中性值 0.5
                    rewards['train_novelty_dist'][orig_idx] = 0.5

        # =================================================================
        # [✅ 严格复刻模板的双 Diversity 计算]
        # =================================================================
        inbatch_diversity_rewards = []
        seen_in_batch = set()
        dup_count = 0
        for seq in sequences:  # 作用于全量序列，不局限于 valid
            if seq not in seen_in_batch:
                seen_in_batch.add(seq)
                inbatch_diversity_rewards.append(1.0)
            else:
                inbatch_diversity_rewards.append(-1.0)
                dup_count += 1
        rewards['inbatch_diversity'] = inbatch_diversity_rewards

        seen_sequences = set()
        diversity_rewards = []
        for seq in sequences:
            if seq not in seen_sequences:
                seen_sequences.add(seq)
                diversity_rewards.append(1.0)
            else:
                diversity_rewards.append(0.0)
        rewards['diversity'] = diversity_rewards
        # =================================================================

        if self.call_count % 10 == 1 and valid_sequences:
            self._log_reward_stats(rewards, sequences, valid_indices, dup_count)

        return rewards

    def _log_reward_stats(self, rewards: Dict, sequences: List, valid_idx: List, dups: int):
        if not valid_idx: return
            
        print(f"\n[📊 Reward Stats] Call #{self.call_count} | Valid: {len(valid_idx)}/{len(sequences)} | Dups: {dups}")
        for key in ['htfr1_specificity', 'mtfr1_specificity', 'de_liver', 'transduction', 'train_novelty_dist', 'diversity', 'inbatch_diversity']:
            vals = [rewards[key][i] for i in valid_idx]
            if vals:
                arr = np.array(vals)
                print(f"  {key:20s}: mean={arr.mean():6.3f} ± {arr.std():6.3f} |  "
                      f"min={arr.min():6.3f} max={arr.max():6.3f} | neg_ratio={(arr < 0).mean()*100:5.1f}%")
        print("-" * 80)