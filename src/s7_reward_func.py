import pandas as pd
import os
import torch
import numpy as np
from typing import List, Dict
from DualLoRA_inference_code.inference import AAVPredictor

try:
    from rapidfuzz.distance import Levenshtein as LevDist
    USE_FAST_ED = True
except ImportError:
    import Levenshtein as LevDist
    USE_FAST_ED = False

class AAVRewardEvaluator:
    def __init__(self, checkpoint_dir: str, device: str = "cuda:0", train_csv_path: str = "./temp.csv"):
        self.predictor = AAVPredictor(checkpoint_dir=checkpoint_dir, device=device)
        self.standard_aas = set("ACDEFGHIKLMNPQRSTVWY")
        self.device = device

        self.full_wt = "".join(["NPVATESYG", "QVATNHQSAQ", "AQAQTGWVQNQGI", "LPGMVWQDR"])
        self.insert_pos = 19  

        self.train_seqs = []
        self._load_training_data(train_csv_path)
        self.call_count = 0

    def _load_training_data(self, csv_path: str):
        possible_paths = [
            csv_path, os.path.abspath(csv_path),
            os.path.join(os.path.dirname(__file__), "..", csv_path),
            "./temp.csv", "temp.csv"
        ]
        found_path = next((p for p in possible_paths if os.path.exists(p)), None)
        
        if not found_path:
            return

        try:
            for enc in ['utf-8', 'gbk', 'latin1']:
                try:
                    df = pd.read_csv(found_path, encoding=enc)
                    break
                except:
                    continue
            
            insert_col = next((col for col in df.columns if any(k in col.lower() for k in ['insert', 'insertion', '7aa', 'seq7', 'fragment'])), df.columns[0])
            inserts = df[insert_col].dropna().astype(str).str.strip().tolist()
            self.train_seqs = [
                self.full_wt[:self.insert_pos] + ins + self.full_wt[self.insert_pos:]
                for ins in inserts if len(ins) == 7 and all(aa in self.standard_aas for aa in ins.upper())
            ]
            if self.train_seqs:
                self.train_seq_set = set(self.train_seqs)  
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
            'wt_edit_dist': [0.0] * num_seqs,   
            'train_novelty_dist': [0.0] * num_seqs  
        }

        valid_indices, valid_sequences = [], []

        for i, seq in enumerate(sequences):
            seq = seq.upper()
            fmt_score = 0.0
            if bool(seq) and all(aa in self.standard_aas for aa in seq):
                fmt_score += 0.5
            if len(seq) == 48:
                fmt_score += 0.5
                
            # ==============================================================
            # [✅ 防作弊修复] 防止模型通过堆叠单一氨基酸（如 RRRRR）骗取高特异性
            # ==============================================================
            if len(seq) > 7:
                for aa in self.standard_aas:
                    if aa * 4 in seq:  # 连续4个相同的氨基酸
                        fmt_score -= 1.0 # 破坏其合法性，直接打入冷宫
                        break
                        
            rewards['format_reward'][i] = max(0.0, fmt_score)
            
            if fmt_score >= 1.0:
                valid_indices.append(i)
                valid_sequences.append(seq)

        if valid_sequences:
            with torch.inference_mode():
                df_results = self.predictor.predict(valid_sequences, sources=None)

            for row_idx, (_, row) in enumerate(df_results.iterrows()):
                orig_idx = valid_indices[row_idx]
                seq = valid_sequences[row_idx]

                rewards['htfr1_specificity'][orig_idx] = float(row['htfr1_absolute'] - row['hufc_absolute'])
                rewards['mtfr1_specificity'][orig_idx] = float(row['mtfr1_absolute'] - row['hufc_absolute'])
                rewards['de_liver'][orig_idx] = float(-row['liver_enr_absolute'])  
                rewards['transduction'][orig_idx] = float(row['tfr1_brain_enr_absolute'])

                if USE_FAST_ED:
                    wt_dist = LevDist.distance(seq, self.full_wt)
                else:
                    wt_dist = LevDist.distance(seq, self.full_wt)
                
                rewards['wt_edit_dist'][orig_idx] = min(1.0, wt_dist / 20.0)

                if self.train_seqs:
                    min_train_dist = min(LevDist.distance(seq, t) for t in self.train_seqs)
                    rewards['train_novelty_dist'][orig_idx] = min(1.0, min_train_dist / 15.0)

        if self.call_count % 10 == 1 and valid_sequences:
            self._log_reward_stats(rewards, sequences, valid_indices)

        return rewards

    def _log_reward_stats(self, rewards: Dict, sequences: List, valid_idx: List):
        if not valid_idx:
            return
            
        print(f"\n[ Reward Stats] Call #{self.call_count} | Valid: {len(valid_idx)}/{len(sequences)}")
        for key in ['de_liver', 'wt_edit_dist', 'train_novelty_dist', 'htfr1_specificity']:
            vals = [rewards[key][i] for i in valid_idx]
            if vals:
                arr = np.array(vals)
                print(f"  {key:20s}: mean={arr.mean():6.3f} ± {arr.std():6.3f} | "
                      f"min={arr.min():6.3f} max={arr.max():6.3f} | neg_ratio={(arr<0).mean()*100:5.1f}%")
        print("-" * 80)