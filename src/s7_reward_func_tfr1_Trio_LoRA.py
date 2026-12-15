
# import pandas as pd
# import os
# import sys
# import torch
# import importlib.util
# import numpy as np
# from typing import List, Dict, Optional, Tuple
# from pathlib import Path
# import random

# _SCRIPT_DIR = Path(__file__).resolve().parent
# _RLCODE_ROOT = _SCRIPT_DIR.parent
# if str(_RLCODE_ROOT) not in sys.path:
#     sys.path.insert(0, str(_RLCODE_ROOT))

# try:
#     from DualLoRA_inference_code.trio_lora_inference import GaussianRankScaler, TrioLoRAPredictor
# except ImportError:
#     _cand_files = [
#         _RLCODE_ROOT / "DualLoRA_inference_code" / "trio_lora_inference.py",
#         _RLCODE_ROOT / "DualLoRA_inference_code" / "trio_lora_inference.py.py",
#         _RLCODE_ROOT / "TriLoRA_inference_code" / "trio_lora_inference.py",
#     ]
#     _found_mod = next((p for p in _cand_files if p.exists()), None)
#     if _found_mod is None:
#         raise ModuleNotFoundError(f"Cannot find trio_lora_inference in {[str(p) for p in _cand_files]}")
#     _spec = importlib.util.spec_from_file_location("trio_lora_inference", str(_found_mod))
#     _mod = importlib.util.module_from_spec(_spec)
#     sys.modules["trio_lora_inference"] = _mod
#     _spec.loader.exec_module(_mod)
#     GaussianRankScaler = _mod.GaussianRankScaler
#     TrioLoRAPredictor = _mod.TrioLoRAPredictor

# if '__main__' in sys.modules:
#     sys.modules['__main__'].GaussianRankScaler = GaussianRankScaler

# try:
#     from rapidfuzz.distance import Levenshtein as LevDist
#     from rapidfuzz import process as rf_process
#     USE_FAST_ED = True
# except ImportError:
#     import Levenshtein as LevDist
#     rf_process = None
#     USE_FAST_ED = False


# class AAVRewardEvaluator:
#     def __init__(
#         self,
#         checkpoint_dir: str,
#         device: str = "cuda:0",
#         train_csv_path: str = "/home/yyb/python_code/RLCode/src/588_aa_sequences_for_sft.csv",
#         target_len: int = 48,
#         max_len: int = 70,
#         predict_batch_size: int = 384,
#         active_roles: Tuple[str, ...] = ("pulldown", "liver", "brain"),
#         seeds_per_role: Optional[Dict[str, int]] = None,
#         merge_lora: bool = True,
#         compile_models: bool = False,
#         use_lcb: bool = True,
#         lcb_beta_htfr1: float = 0.5,
#         lcb_beta_mtfr1: float = 0.5,
#         lcb_beta_liver: float = 0.5,
#         lcb_beta_brain: float = 0.5,
#         lcb_beta_fitness: float = 0.5,
#         fitness_min_threshold: float = -3.0,
#         fitness_penalty_scale: float = 1.0,
#     ):
#         self.predictor = TrioLoRAPredictor(
#             checkpoint_dir=checkpoint_dir,
#             max_len=max_len,
#             device=device,
#             active_roles=active_roles,
#             seeds_per_role=seeds_per_role,
#             merge_lora=merge_lora,
#             compile_models=compile_models,
#         )
#         self.standard_aas = set("ACDEFGHIKLMNPQRSTVWY")
#         self.device = device
#         self.target_len = target_len
#         self.predict_batch_size = predict_batch_size

#         self.use_lcb = use_lcb
#         self.lcb_beta_htfr1 = lcb_beta_htfr1
#         self.lcb_beta_mtfr1 = lcb_beta_mtfr1
#         self.lcb_beta_liver = lcb_beta_liver
#         self.lcb_beta_brain = lcb_beta_brain
#         self.lcb_beta_fitness = lcb_beta_fitness
#         self.fitness_min_threshold = fitness_min_threshold
#         self.fitness_penalty_scale = fitness_penalty_scale

#         self.train_seqs_by_len = {}
#         self._load_training_data(train_csv_path)
#         self.call_count = 0

#     def _load_training_data(self, csv_path: str):
#         possible_paths = [
#             csv_path, os.path.abspath(csv_path),
#             os.path.join(os.path.dirname(__file__), "..", "..", csv_path),
#             "./588_aa_sequences_for_sft.csv", "588_aa_sequences_for_sft.csv"
#         ]
#         found_path = next((p for p in possible_paths if os.path.exists(p)), None)
#         if not found_path:
#             print("[⚠️ Reward] Training CSV not found. train_novelty_dist will be 0.0.")
#             return

#         try:
#             header = pd.read_csv(found_path, nrows=0)
#             seq_col = next((c for c in header.columns if any(k in c.lower() for k in ['seq', 'sequence', 'aa', 'capid', 'insert', 'aa_sequence'])), header.columns[0])

#             kept_seqs = []
#             max_pool_size = 20000
#             total_matched = 0
#             for chunk in pd.read_csv(found_path, usecols=[seq_col], chunksize=500000):
#                 s_series = chunk[seq_col].dropna().astype(str).str.strip().str.upper()
#                 s_series = s_series[s_series.str.len() == self.target_len]
#                 for s in s_series.tolist():
#                     if all(aa in self.standard_aas for aa in s):
#                         total_matched += 1
#                         if len(kept_seqs) < max_pool_size:
#                             kept_seqs.append(s)
#                         else:
#                             j = random.randrange(total_matched)
#                             if j < max_pool_size:
#                                 kept_seqs[j] = s
#             self.train_seqs_by_len[self.target_len] = kept_seqs
#             print(f"[✅ Reward] Sampled {len(kept_seqs)}/{total_matched} (Len={self.target_len}) novelty refs (~2MB RAM).")
#         except Exception as e:
#             print(f"[❌ Reward] Failed to load training data: {e}")

#     @staticmethod
#     def _trust_region_novelty(dist: float) -> float:
#         if dist < 4.0:
#             return dist / 4.0
#         if dist <= 18.0:
#             return 1.0
#         return max(0.0, 1.0 - (dist - 18.0) / 14.0)

#     def _compute_batch_novelty(self, valid_sequences: List[str]) -> List[float]:
#         ref_seqs = self.train_seqs_by_len.get(self.target_len, [])
#         if not ref_seqs:
#             return [0.5] * len(valid_sequences)
#         ref_seqs_sample = random.sample(ref_seqs, 3000) if len(ref_seqs) > 3000 else ref_seqs
#         if USE_FAST_ED and rf_process is not None:
#             try:
#                 dist_mat = rf_process.cdist(valid_sequences, ref_seqs_sample, scorer=LevDist.distance, workers=4)
#                 return [self._trust_region_novelty(float(d)) for d in dist_mat.min(axis=1)]
#             except Exception:
#                 pass
#         return [self._trust_region_novelty(float(min(LevDist.distance(seq, t) for t in ref_seqs_sample))) for seq in valid_sequences]

#     def __call__(self, sequences: List[str]) -> Dict[str, List[float]]:
#         self.call_count += 1
#         num_seqs = len(sequences)
#         rewards = {
#             'format_reward': [0.0] * num_seqs,
#             'htfr1_specificity': [-5.0] * num_seqs,
#             'mtfr1_specificity': [-5.0] * num_seqs,
#             'de_liver': [-5.0] * num_seqs,
#             'transduction': [-5.0] * num_seqs,
#             'fitness_reward': [-10.0] * num_seqs,
#             'fitness_gate': [-10.0] * num_seqs,
#             'train_novelty_dist': [0.0] * num_seqs,
#             'inbatch_diversity': [-1.0] * num_seqs,
#             'diversity': [0.0] * num_seqs,
#             'htfr1_specificity_raw': [0.0] * num_seqs,
#             'mtfr1_specificity_raw': [0.0] * num_seqs,
#             'de_liver_raw': [0.0] * num_seqs,
#             'htfr1_absolute': [0.0] * num_seqs,
#             'mtfr1_absolute': [0.0] * num_seqs,
#             'hufc_absolute': [0.0] * num_seqs,
#             'fitness_absolute': [0.0] * num_seqs,
#             'fitness_absolute_std': [0.0] * num_seqs,
#             'tfr1_brain_enr_absolute': [0.0] * num_seqs,
#             'liver_enr_absolute': [0.0] * num_seqs,
#             'htfr1_specificity_std': [0.0] * num_seqs,
#             'mtfr1_specificity_std': [0.0] * num_seqs,
#             'de_liver_std': [0.0] * num_seqs,
#             'tfr1_brain_enr_std': [0.0] * num_seqs,
#             'liver_enr_std': [0.0] * num_seqs,
#         }
#         valid_indices, valid_sequences = [], []
#         valid_set = set()
#         for i, seq in enumerate(sequences):
#             seq = seq.upper()
#             fmt_score = 0.0
#             if bool(seq) and all(aa in self.standard_aas for aa in seq):
#                 fmt_score += 0.5
#             if len(seq) == self.target_len:
#                 fmt_score += 0.5
#             if len(seq) > 7:
#                 for aa in self.standard_aas:
#                     if aa * 4 in seq:
#                         fmt_score -= 1.0
#                         break
#             rewards['format_reward'][i] = max(0.0, fmt_score)
#             if fmt_score >= 1.0:
#                 valid_indices.append(i)
#                 valid_sequences.append(seq)
#                 valid_set.add(i)

#         if valid_sequences:
#             with torch.inference_mode():
#                 df_results = self.predictor.predict(valid_sequences, sources=None, batch_size=self.predict_batch_size)
#             novelty_scores = self._compute_batch_novelty(valid_sequences)

#             for row_idx, (_, row) in enumerate(df_results.iterrows()):
#                 orig_idx = valid_indices[row_idx]

#                 ht_spec_mean, ht_spec_std = float(row['htfr1_specificity_mean']), float(row['htfr1_specificity_std'])
#                 mt_spec_mean, mt_spec_std = float(row['mtfr1_specificity_mean']), float(row['mtfr1_specificity_std'])
#                 de_liver_mean, de_liver_std = float(row['de_liver_mean']), float(row['de_liver_std'])
#                 trans_mean, trans_std = float(row['transduction_mean']), float(row['transduction_std'])
#                 fit_mean, fit_std = float(row['fitness_absolute']), float(row['fitness_absolute_std'])

#                 if self.use_lcb:
#                     rewards['htfr1_specificity'][orig_idx] = ht_spec_mean - self.lcb_beta_htfr1 * ht_spec_std
#                     rewards['mtfr1_specificity'][orig_idx] = mt_spec_mean - self.lcb_beta_mtfr1 * mt_spec_std
#                     rewards['de_liver'][orig_idx] = de_liver_mean - self.lcb_beta_liver * de_liver_std
#                     rewards['transduction'][orig_idx] = trans_mean - self.lcb_beta_brain * trans_std
#                     rewards['fitness_reward'][orig_idx] = fit_mean - self.lcb_beta_fitness * fit_std
#                 else:
#                     rewards['htfr1_specificity'][orig_idx] = ht_spec_mean
#                     rewards['mtfr1_specificity'][orig_idx] = mt_spec_mean
#                     rewards['de_liver'][orig_idx] = de_liver_mean
#                     rewards['transduction'][orig_idx] = trans_mean
#                     rewards['fitness_reward'][orig_idx] = fit_mean

#                 rewards['fitness_gate'][orig_idx] = min(0.0, fit_mean - self.fitness_min_threshold) * self.fitness_penalty_scale

#                 rewards['htfr1_specificity_raw'][orig_idx] = ht_spec_mean
#                 rewards['mtfr1_specificity_raw'][orig_idx] = mt_spec_mean
#                 rewards['de_liver_raw'][orig_idx] = de_liver_mean

#                 rewards['htfr1_absolute'][orig_idx] = float(row['htfr1_absolute'])
#                 rewards['mtfr1_absolute'][orig_idx] = float(row['mtfr1_absolute'])
#                 rewards['hufc_absolute'][orig_idx] = float(row['hufc_absolute'])
#                 rewards['fitness_absolute'][orig_idx] = fit_mean
#                 rewards['fitness_absolute_std'][orig_idx] = fit_std
#                 rewards['tfr1_brain_enr_absolute'][orig_idx] = float(row['tfr1_brain_enr_absolute'])
#                 rewards['liver_enr_absolute'][orig_idx] = float(row['liver_enr_absolute'])

#                 rewards['htfr1_specificity_std'][orig_idx] = ht_spec_std
#                 rewards['mtfr1_specificity_std'][orig_idx] = mt_spec_std
#                 rewards['de_liver_std'][orig_idx] = de_liver_std
#                 rewards['tfr1_brain_enr_std'][orig_idx] = trans_std
#                 rewards['liver_enr_std'][orig_idx] = de_liver_std
#                 rewards['train_novelty_dist'][orig_idx] = novelty_scores[row_idx]

#         seen_in_batch = set()
#         seen_sequences = set()
#         dup_count = 0
#         for i, seq in enumerate(sequences):
#             if i not in valid_set:
#                 continue
#             if seq not in seen_in_batch:
#                 seen_in_batch.add(seq)
#                 rewards['inbatch_diversity'][i] = 1.0
#             else:
#                 rewards['inbatch_diversity'][i] = -1.0
#                 dup_count += 1
#             if seq not in seen_sequences:
#                 seen_sequences.add(seq)
#                 rewards['diversity'][i] = 1.0

#         if self.call_count % 10 == 1 and valid_sequences:
#             self._log_reward_stats(rewards, sequences, valid_indices, dup_count)
#         return rewards

#     def _log_reward_stats(self, rewards: Dict, sequences: List, valid_idx: List, dups: int):
#         if not valid_idx:
#             return
#         print(f"\n[📊 Reward Stats (TriLoRA LCB={self.use_lcb})] Call #{self.call_count} | Valid: {len(valid_idx)}/{len(sequences)} | Dups: {dups}")
#         for key in ['htfr1_specificity', 'mtfr1_specificity', 'de_liver', 'transduction',
#                     'fitness_absolute', 'fitness_gate', 'tfr1_brain_enr_std', 'train_novelty_dist', 'diversity']:
#             vals = [rewards[key][i] for i in valid_idx]
#             if vals:
#                 arr = np.array(vals)
#                 print(f"  {key:20s}: mean={arr.mean():6.3f} ± {arr.std():6.3f} |  "
#                       f"min={arr.min():6.3f} max={arr.max():6.3f} | neg_ratio={(arr < 0).mean()*100:5.1f}%")
#         print("-" * 80)

import pandas as pd
import os
import sys
import torch
import importlib.util
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import random

_SCRIPT_DIR = Path(__file__).resolve().parent
_RLCODE_ROOT = _SCRIPT_DIR.parent
if str(_RLCODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_RLCODE_ROOT))

try:
    from DualLoRA_inference_code.trio_lora_inference import GaussianRankScaler, TrioLoRAPredictor
except ImportError:
    _cand_files = [
        _RLCODE_ROOT / "DualLoRA_inference_code" / "trio_lora_inference.py",
        _RLCODE_ROOT / "DualLoRA_inference_code" / "trio_lora_inference.py.py",
        _RLCODE_ROOT / "TriLoRA_inference_code" / "trio_lora_inference.py",
    ]
    _found_mod = next((p for p in _cand_files if p.exists()), None)
    if _found_mod is None:
        raise ModuleNotFoundError(f"Cannot find trio_lora_inference in {[str(p) for p in _cand_files]}")
    _spec = importlib.util.spec_from_file_location("trio_lora_inference", str(_found_mod))
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["trio_lora_inference"] = _mod
    _spec.loader.exec_module(_mod)
    GaussianRankScaler = _mod.GaussianRankScaler
    TrioLoRAPredictor = _mod.TrioLoRAPredictor

if '__main__' in sys.modules:
    sys.modules['__main__'].GaussianRankScaler = GaussianRankScaler

try:
    from rapidfuzz.distance import Levenshtein as LevDist
    from rapidfuzz import process as rf_process
    USE_FAST_ED = True
except ImportError:
    import Levenshtein as LevDist
    rf_process = None
    USE_FAST_ED = False


class AAVRewardEvaluator:
    def __init__(
        self,
        checkpoint_dir: str,
        device: str = "cuda:0",
        train_csv_path: str = "/home/yyb/python_code/RLCode/src/588_aa_sequences_for_sft.csv",
        target_len: int = 48,
        max_len: int = 70,
        predict_batch_size: int = 384,
        active_roles: Tuple[str, ...] = ("pulldown", "liver", "brain"),
        seeds_per_role: Optional[Dict[str, int]] = None,
        merge_lora: bool = True,
        compile_models: bool = False,
        brain_use_norm_space: bool = True,
        use_lcb: bool = True,
        lcb_beta_htfr1: float = 0.5,
        lcb_beta_mtfr1: float = 0.5,
        lcb_beta_liver: float = 0.5,
        lcb_beta_brain: float = 0.5,
        lcb_beta_fitness: float = 0.5,
        fitness_min_threshold: float = -2.5,
        fitness_penalty_scale: float = 1.0,
    ):
        self.predictor = TrioLoRAPredictor(
            checkpoint_dir=checkpoint_dir,
            max_len=max_len,
            device=device,
            active_roles=active_roles,
            seeds_per_role=seeds_per_role,
            merge_lora=merge_lora,
            compile_models=compile_models,
        )
        self.standard_aas = set("ACDEFGHIKLMNPQRSTVWY")
        self.device = device
        self.target_len = target_len
        self.predict_batch_size = predict_batch_size
        self.brain_use_norm_space = brain_use_norm_space

        self.use_lcb = use_lcb
        self.lcb_beta_htfr1 = lcb_beta_htfr1
        self.lcb_beta_mtfr1 = lcb_beta_mtfr1
        self.lcb_beta_liver = lcb_beta_liver
        self.lcb_beta_brain = lcb_beta_brain
        self.lcb_beta_fitness = lcb_beta_fitness
        self.fitness_min_threshold = fitness_min_threshold
        self.fitness_penalty_scale = fitness_penalty_scale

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
            header = pd.read_csv(found_path, nrows=0)
            seq_col = next((c for c in header.columns if any(k in c.lower() for k in ['seq', 'sequence', 'aa', 'capid', 'insert', 'aa_sequence'])), header.columns[0])

            kept_seqs = []
            max_pool_size = 20000
            total_matched = 0
            for chunk in pd.read_csv(found_path, usecols=[seq_col], chunksize=500000):
                s_series = chunk[seq_col].dropna().astype(str).str.strip().str.upper()
                s_series = s_series[s_series.str.len() == self.target_len]
                for s in s_series.tolist():
                    if all(aa in self.standard_aas for aa in s):
                        total_matched += 1
                        if len(kept_seqs) < max_pool_size:
                            kept_seqs.append(s)
                        else:
                            j = random.randrange(total_matched)
                            if j < max_pool_size:
                                kept_seqs[j] = s
            self.train_seqs_by_len[self.target_len] = kept_seqs
            print(f"[✅ Reward] Sampled {len(kept_seqs)}/{total_matched} (Len={self.target_len}) novelty refs (~2MB RAM).")
        except Exception as e:
            print(f"[❌ Reward] Failed to load training data: {e}")

    @staticmethod
    def _trust_region_novelty(dist: float) -> float:
        if dist < 4.0:
            return dist / 4.0
        if dist <= 18.0:
            return 1.0
        return max(0.0, 1.0 - (dist - 18.0) / 14.0)

    def _compute_batch_novelty(self, valid_sequences: List[str]) -> List[float]:
        ref_seqs = self.train_seqs_by_len.get(self.target_len, [])
        if not ref_seqs:
            return [0.5] * len(valid_sequences)
        ref_seqs_sample = random.sample(ref_seqs, 3000) if len(ref_seqs) > 3000 else ref_seqs
        if USE_FAST_ED and rf_process is not None:
            try:
                dist_mat = rf_process.cdist(valid_sequences, ref_seqs_sample, scorer=LevDist.distance, workers=4)
                return [self._trust_region_novelty(float(d)) for d in dist_mat.min(axis=1)]
            except Exception:
                pass
        return [self._trust_region_novelty(float(min(LevDist.distance(seq, t) for t in ref_seqs_sample))) for seq in valid_sequences]

    def __call__(self, sequences: List[str]) -> Dict[str, List[float]]:
        self.call_count += 1
        num_seqs = len(sequences)
        rewards = {
            'format_reward': [0.0] * num_seqs,
            'htfr1_specificity': [-5.0] * num_seqs,
            'mtfr1_specificity': [-5.0] * num_seqs,
            'de_liver': [-5.0] * num_seqs,
            'transduction': [-5.0] * num_seqs,
            'fitness_reward': [-10.0] * num_seqs,
            'fitness_gate': [-10.0] * num_seqs,
            'train_novelty_dist': [0.0] * num_seqs,
            'inbatch_diversity': [-1.0] * num_seqs,
            'diversity': [0.0] * num_seqs,
            'htfr1_specificity_raw': [0.0] * num_seqs,
            'mtfr1_specificity_raw': [0.0] * num_seqs,
            'de_liver_raw': [0.0] * num_seqs,
            'htfr1_absolute': [0.0] * num_seqs,
            'mtfr1_absolute': [0.0] * num_seqs,
            'hufc_absolute': [0.0] * num_seqs,
            'fitness_absolute': [0.0] * num_seqs,
            'fitness_absolute_std': [0.0] * num_seqs,
            'tfr1_brain_enr_norm': [0.0] * num_seqs,
            'tfr1_brain_enr_norm_std': [0.0] * num_seqs,
            'tfr1_brain_enr_absolute': [0.0] * num_seqs,
            'liver_enr_absolute': [0.0] * num_seqs,
            'htfr1_specificity_std': [0.0] * num_seqs,
            'mtfr1_specificity_std': [0.0] * num_seqs,
            'de_liver_std': [0.0] * num_seqs,
            'tfr1_brain_enr_std': [0.0] * num_seqs,
            'liver_enr_std': [0.0] * num_seqs,
        }
        valid_indices, valid_sequences = [], []
        valid_set = set()
        for i, seq in enumerate(sequences):
            seq = seq.upper()
            fmt_score = 0.0
            if bool(seq) and all(aa in self.standard_aas for aa in seq):
                fmt_score += 0.5
            if len(seq) == self.target_len:
                fmt_score += 0.5
            if len(seq) > 7:
                for aa in self.standard_aas:
                    if aa * 4 in seq:
                        fmt_score -= 1.0
                        break
            rewards['format_reward'][i] = max(0.0, fmt_score)
            if fmt_score >= 1.0:
                valid_indices.append(i)
                valid_sequences.append(seq)
                valid_set.add(i)

        if valid_sequences:
            with torch.inference_mode():
                df_results = self.predictor.predict(valid_sequences, sources=None, batch_size=self.predict_batch_size)
            novelty_scores = self._compute_batch_novelty(valid_sequences)

            for row_idx, (_, row) in enumerate(df_results.iterrows()):
                orig_idx = valid_indices[row_idx]

                ht_spec_mean, ht_spec_std = float(row['htfr1_specificity_mean']), float(row['htfr1_specificity_std'])
                mt_spec_mean, mt_spec_std = float(row['mtfr1_specificity_mean']), float(row['mtfr1_specificity_std'])
                de_liver_mean, de_liver_std = float(row['de_liver_mean']), float(row['de_liver_std'])
                fit_mean, fit_std = float(row['fitness_absolute']), float(row['fitness_absolute_std'])

                b_norm_mean = float(row.get('tfr1_brain_enr_norm_mean', row['tfr1_brain_enr_raw_score']))
                b_norm_std = float(row.get('tfr1_brain_enr_norm_std', 0.0))
                rewards['tfr1_brain_enr_norm'][orig_idx] = b_norm_mean
                rewards['tfr1_brain_enr_norm_std'][orig_idx] = b_norm_std

                if self.brain_use_norm_space:
                    trans_mean, trans_std = b_norm_mean, b_norm_std
                else:
                    trans_mean, trans_std = float(row['transduction_mean']), float(row['transduction_std'])

                if self.use_lcb:
                    rewards['htfr1_specificity'][orig_idx] = ht_spec_mean - self.lcb_beta_htfr1 * ht_spec_std
                    rewards['mtfr1_specificity'][orig_idx] = mt_spec_mean - self.lcb_beta_mtfr1 * mt_spec_std
                    rewards['de_liver'][orig_idx] = de_liver_mean - self.lcb_beta_liver * de_liver_std
                    rewards['transduction'][orig_idx] = trans_mean - self.lcb_beta_brain * trans_std
                    rewards['fitness_reward'][orig_idx] = fit_mean - self.lcb_beta_fitness * fit_std
                else:
                    rewards['htfr1_specificity'][orig_idx] = ht_spec_mean
                    rewards['mtfr1_specificity'][orig_idx] = mt_spec_mean
                    rewards['de_liver'][orig_idx] = de_liver_mean
                    rewards['transduction'][orig_idx] = trans_mean
                    rewards['fitness_reward'][orig_idx] = fit_mean

                rewards['fitness_gate'][orig_idx] = min(0.0, fit_mean - self.fitness_min_threshold) * self.fitness_penalty_scale

                rewards['htfr1_specificity_raw'][orig_idx] = ht_spec_mean
                rewards['mtfr1_specificity_raw'][orig_idx] = mt_spec_mean
                rewards['de_liver_raw'][orig_idx] = de_liver_mean

                rewards['htfr1_absolute'][orig_idx] = float(row['htfr1_absolute'])
                rewards['mtfr1_absolute'][orig_idx] = float(row['mtfr1_absolute'])
                rewards['hufc_absolute'][orig_idx] = float(row['hufc_absolute'])
                rewards['fitness_absolute'][orig_idx] = fit_mean
                rewards['fitness_absolute_std'][orig_idx] = fit_std
                rewards['tfr1_brain_enr_absolute'][orig_idx] = float(row['tfr1_brain_enr_absolute'])
                rewards['liver_enr_absolute'][orig_idx] = float(row['liver_enr_absolute'])

                rewards['htfr1_specificity_std'][orig_idx] = ht_spec_std
                rewards['mtfr1_specificity_std'][orig_idx] = mt_spec_std
                rewards['de_liver_std'][orig_idx] = de_liver_std
                rewards['tfr1_brain_enr_std'][orig_idx] = trans_std
                rewards['liver_enr_std'][orig_idx] = de_liver_std
                rewards['train_novelty_dist'][orig_idx] = novelty_scores[row_idx]

        seen_in_batch = set()
        seen_sequences = set()
        dup_count = 0
        for i, seq in enumerate(sequences):
            if i not in valid_set:
                continue
            if seq not in seen_in_batch:
                seen_in_batch.add(seq)
                rewards['inbatch_diversity'][i] = 1.0
            else:
                rewards['inbatch_diversity'][i] = -1.0
                dup_count += 1
            if seq not in seen_sequences:
                seen_sequences.add(seq)
                rewards['diversity'][i] = 1.0

        if self.call_count % 10 == 1 and valid_sequences:
            self._log_reward_stats(rewards, sequences, valid_indices, dup_count)
        return rewards

    def _log_reward_stats(self, rewards: Dict, sequences: List, valid_idx: List, dups: int):
        if not valid_idx:
            return
        space_tag = "NormZ" if self.brain_use_norm_space else "Abs"
        print(f"\n[📊 Reward Stats (TriLoRA LCB={self.use_lcb}, Brain={space_tag})] Call #{self.call_count} | Valid: {len(valid_idx)}/{len(sequences)} | Dups: {dups}")
        for key in ['htfr1_specificity', 'mtfr1_specificity', 'de_liver', 'transduction',
                    'tfr1_brain_enr_absolute', 'fitness_absolute', 'fitness_gate',
                    'tfr1_brain_enr_std', 'train_novelty_dist', 'diversity']:
            vals = [rewards[key][i] for i in valid_idx]
            if vals:
                arr = np.array(vals)
                print(f"  {key:24s}: mean={arr.mean():6.3f} ± {arr.std():6.3f} |  "
                      f"min={arr.min():6.3f} max={arr.max():6.3f} | neg_ratio={(arr < 0).mean()*100:5.1f}%")
        print("-" * 80)