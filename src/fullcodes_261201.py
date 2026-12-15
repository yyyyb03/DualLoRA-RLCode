# s7_reward_func_tfr1_Trio_LoRA.py:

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

# s8_train_specialist_Trio_LoRA
import sys
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import re
import gc
import json
import math
import datetime
import subprocess
import argparse
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True

from pathlib import Path
from typing import List, Dict
import swanlab

sys.path.append("/home/yyb/python_code/RLCode")

from src.s7_reward_func_tfr1_Trio_LoRA import AAVRewardEvaluator
from GPTModel.tokenizer import AminoAcidTokenizer
from GPTModel.GPT_yyb import GPTConfig, GPTModel
from scripts.rl_trainer.gdpo_trainer_yyb1_Trio_LoRA import GDPOAgent, LlmProteinEnv


SWANLAB_PROJECT = "AAV_RL_GDPO_TFR1_multiple_teacher_OPD"


class Tee:
    def __init__(self, filename, mode='a'):
        self.file = open(filename, mode, encoding='utf-8')
        self.stdout = sys.stdout
        sys.stdout = self

    def write(self, message):
        self.stdout.write(message)
        self.file.write(message)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def isatty(self):
        return self.stdout.isatty()

    def close(self):
        if hasattr(self, 'stdout') and sys.stdout is self:
            sys.stdout = self.stdout
        if not self.file.closed:
            self.file.close()


OBJECTIVE_SPECS = {
    "brain": {
        "exp_tag": "Teacher_Brain_Trio_LoRA",
        "active_roles": ("pulldown", "brain"),
        "seeds_per_role": {"pulldown": 1, "brain": 5},
        "reward_weights": {
            "format_reward": 2.0,
            "transduction": 10.0,
            "fitness_gate": 1.5,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        # 使用高精度高斯归一化空间 (R2=0.695, Pearson=0.836)
        "collector_key": "tfr1_brain_enr_norm",
        "collector_min": 0.5,
        "collector_min_fitness": -3.0,
        # 难度高：给足耐心与最低训练轮数
        "early_stop_patience": 10,
        "early_stop_min_delta": 0.02,
        "early_stop_min_iters": 40,
    },
    "de_liver": {
        "exp_tag": "Teacher_DeLiver_Trio_LoRA",
        "active_roles": ("pulldown", "liver", "brain"),
        "seeds_per_role": {"pulldown": 1, "liver": 5, "brain": 1},
        "reward_weights": {
            "format_reward": 2.0,
            "de_liver": 8.0,
            "fitness_reward": 1.5,
            "fitness_gate": 4.0,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.0,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        "collector_key": "de_liver_raw",
        "collector_min": 0.4,
        "collector_min_fitness": -2.5,
        "early_stop_patience": 8,
        "early_stop_min_delta": 0.03,
        "early_stop_min_iters": 25,
    },
    "htfr1": {
        "exp_tag": "Teacher_HTFR1_Trio_LoRA",
        "active_roles": ("pulldown", "brain"),
        "seeds_per_role": {"pulldown": 5, "brain": 1},
        "reward_weights": {
            "format_reward": 2.0,
            "htfr1_specificity": 10.0,
            "fitness_gate": 2.0,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        "collector_key": "htfr1_specificity_raw",
        "collector_min": 0.4,
        "collector_min_fitness": -3.0,
        # 体外靶点学得极快：短耐心早停，防过拟合拉垮 brain
        "early_stop_patience": 6,
        "early_stop_min_delta": 0.05,
        "early_stop_min_iters": 20,
    },
    "mtfr1": {
        "exp_tag": "Teacher_MTFR1_Trio_LoRA",
        "active_roles": ("pulldown", "brain"),
        "seeds_per_role": {"pulldown": 5, "brain": 1},
        "reward_weights": {
            "format_reward": 2.0,
            "mtfr1_specificity": 10.0,
            "fitness_gate": 2.0,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        "collector_key": "mtfr1_specificity_raw",
        "collector_min": 0.3,
        "collector_min_fitness": -3.0,
        "early_stop_patience": 6,
        "early_stop_min_delta": 0.05,
        "early_stop_min_iters": 20,
    },
    "fitness": {
        "exp_tag": "Teacher_Fitness_Trio_LoRA",
        "active_roles": ("pulldown", "brain"),
        "seeds_per_role": {"pulldown": 5, "brain": 1},
        "reward_weights": {
            "format_reward": 2.0,
            "fitness_reward": 10.0,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.20,
        "target_kl": 0.06,
        "collector_key": "fitness_absolute",
        "collector_min": 0.4,
        "collector_min_fitness": None,
        "early_stop_patience": 6,
        "early_stop_min_delta": 0.03,
        "early_stop_min_iters": 20,
    },
    "combined": {
        "exp_tag": "GDPO_TFR1_Trio_LoRA_Combined",
        "active_roles": ("pulldown", "liver", "brain"),
        "seeds_per_role": {"pulldown": 3, "liver": 3, "brain": 5},
        "reward_weights": {
            "format_reward": 2.0,
            "htfr1_specificity": 1.0,
            "mtfr1_specificity": 1.0,
            "de_liver": 1.0,
            "transduction": 12.0,
            "fitness_gate": 2.5,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        },
        "fitness_min_threshold": -2.5,
        "kl_beta": 0.05,
        "max_kl_beta": 0.25,
        "target_kl": 0.06,
        "collector_key": "tfr1_brain_enr_norm",
        "collector_min": 0.5,
        "collector_min_fitness": -2.5,
        "early_stop_patience": 10,
        "early_stop_min_delta": 0.02,
        "early_stop_min_iters": 40,
    },
}


def soft_clip_reward(r: float, max_abs: float = 2.5) -> float:
    return max_abs * math.tanh(r / max_abs)


def shape_specificity(val: float, cap: float = 2.0, penalty_factor: float = 1.5) -> float:
    if val < 0:
        return val * penalty_factor
    return min(val, cap)


def init_swanlab_safe(project: str, experiment_name: str, config: dict, logdir: str):
    try:
        return swanlab.init(
            project=project,
            experiment_name=experiment_name,
            config=config,
            logdir=logdir,
        )
    except Exception as e:
        print(f"⚠️ SwanLab 云端初始化失败 ({e})，自动切换为 mode='local' 本地记录继续训练...")
        try:
            return swanlab.init(
                project=project,
                experiment_name=experiment_name,
                config=config,
                logdir=logdir,
                mode="local",
            )
        except Exception as e2:
            print(f"⚠️ SwanLab 本地初始化仍失败 ({e2})，跳过日志上报继续训练。")
            return None


def load_sft_actor(config_path: str, checkpoint_path: str, vocab_path: str):
    tokenizer = AminoAcidTokenizer(vocab_path=vocab_path)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    config = GPTConfig.from_dict(cfg_dict)
    model = GPTModel(config)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    if list(ckpt.keys())[0].startswith("model."):
        ckpt = {k.replace("model.", "", 1): v for k, v in ckpt.items()}
    model.load_state_dict(ckpt, strict=True)
    return model, tokenizer, config


def build_project_config(targets: List[str], args) -> dict:
    return {
        "exp_group": args.exp_group,
        "swanlab_project": args.swanlab_project,
        "swanlab_mode": args.swanlab_mode,
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "targets": targets,
        "shared_hyperparams": {
            "target_len": args.target_len,
            "num_iterations": args.num_iterations,
            "validate_freq": args.validate_freq,
            "prompt_sample_size": args.prompt_sample_size,
            "n_rollout": args.n_rollout,
            "rollout_batch_size": args.rollout_batch_size,
            "mini_batch_size": args.mini_batch_size,
            "predict_batch_size": args.predict_batch_size,
            "lr": args.lr,
            "merge_lora": args.merge_lora,
            "compile_rm": args.compile_rm,
            "device": args.device,
            "sft_ckpt": args.sft_ckpt,
            "config_path": args.config_path,
            "trio_lora_dir": args.trio_lora_dir,
        },
        "objective_specs": {
            obj: {
                **OBJECTIVE_SPECS[obj],
                "active_roles": list(OBJECTIVE_SPECS[obj]["active_roles"]),
            }
            for obj in targets
        },
    }


def write_teachers_summary(project_dir: Path, targets: List[str]):
    summary = {"project_dir": str(project_dir), "teachers": {}}
    for obj in targets:
        t_dir = project_dir / "teachers" / obj
        manifest_p = t_dir / "best_ckpt_manifest.json"
        best_ckpt = ""
        best_score = None
        stopped_iter = None
        stop_reason = ""
        if manifest_p.exists():
            try:
                with open(manifest_p, "r", encoding="utf-8") as mf:
                    mdata = json.load(mf)
                cand = mdata.get("best_target_ckpt", "")
                if cand and os.path.exists(cand):
                    best_ckpt = cand
                    best_score = mdata.get("best_target_score")
                stopped_iter = mdata.get("stopped_iteration")
                stop_reason = mdata.get("stop_reason", "")
            except Exception:
                pass
        if not best_ckpt:
            cands = list(t_dir.glob(f"best_{obj}_iter_*.pth")) + list(t_dir.glob("best_combined_iter_*.pth"))
            cands.sort(key=lambda p: int(m.group(1)) if (m := re.search(r"iter_(\d+)", p.name)) else -1)
            best_ckpt = str(cands[-1]) if cands else str(t_dir / "final_actor_model.pth")

        csvs = sorted(t_dir.glob("*_collected_high_score_sequences.csv"))
        csv_path = str(csvs[0]) if csvs else ""
        seq_count = 0
        if csvs:
            try:
                with open(csvs[0], "r", encoding="utf-8") as f:
                    seq_count = max(0, sum(1 for _ in f) - 1)
            except Exception:
                pass
        summary["teachers"][obj] = {
            "dir": str(t_dir),
            "best_ckpt": best_ckpt,
            "best_target_score": best_score,
            "stopped_iteration": stopped_iter,
            "stop_reason": stop_reason,
            "collected_csv": csv_path,
            "collected_count": seq_count,
        }
    out_path = project_dir / "teachers_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    print(f"\n📋 Unified project summary saved → {out_path}")
    for obj, info in summary["teachers"].items():
        print(f"   • [{obj:8s}] iters={info['stopped_iteration']} ({info['stop_reason'] or 'max_iter'}) | seqs={info['collected_count']:6d} | best_ckpt={Path(info['best_ckpt']).name}")


def run_objective(
    obj_name: str,
    args,
    project_dir: Path,
    manage_swanlab: bool = True,
    swanlab_prefix: str = "",
    swanlab_step_offset: int = 0,
):
    spec = OBJECTIVE_SPECS[obj_name]
    exp_path = project_dir / "teachers" / obj_name
    exp_path.mkdir(parents=True, exist_ok=True)
    run_name = f"{args.exp_group}_{obj_name}"

    tee = Tee(exp_path / "log.txt", mode='w')
    agent = None
    actor_model = None
    aav_evaluator = None
    env = None

    try:
        print(f"\n{'='*70}\n🚀 Training [{obj_name}] → {exp_path}\n{'='*70}")

        if manage_swanlab:
            init_swanlab_safe(
                project=args.swanlab_project,
                experiment_name=run_name,
                config={
                    "exp_group": args.exp_group,
                    "objective": obj_name,
                    **build_project_config([obj_name], args)["shared_hyperparams"],
                    **spec,
                    "active_roles": list(spec["active_roles"]),
                },
                logdir=str(exp_path),
            )

        actor_model, tokenizer_actor, config = load_sft_actor(
            args.config_path, args.sft_ckpt, args.vocab_path
        )
        with open(exp_path / "model_config.json", 'w') as f:
            json.dump(config.to_dict(), f, indent=4)

        aav_evaluator = AAVRewardEvaluator(
            checkpoint_dir=args.trio_lora_dir,
            device=args.device,
            train_csv_path=args.train_csv,
            target_len=args.target_len,
            max_len=70,
            predict_batch_size=args.predict_batch_size,
            active_roles=spec["active_roles"],
            seeds_per_role=spec["seeds_per_role"],
            merge_lora=args.merge_lora,
            compile_models=args.compile_rm,
            brain_use_norm_space=True,
            use_lcb=True,
            lcb_beta_htfr1=0.5,
            lcb_beta_mtfr1=0.5,
            lcb_beta_liver=0.5,
            lcb_beta_brain=0.5,
            lcb_beta_fitness=0.5,
            fitness_min_threshold=spec.get("fitness_min_threshold", -2.5),
            fitness_penalty_scale=1.0,
        )

        def calculate_gdpo_reward(sequences: List[str]) -> Dict[str, List[float]]:
            rewards = aav_evaluator(sequences)

            for key in ['htfr1_specificity', 'mtfr1_specificity']:
                if key in rewards:
                    rewards[key] = [soft_clip_reward(shape_specificity(s / 3.0, cap=2.0, penalty_factor=1.5), max_abs=2.5) for s in rewards[key]]
            for key in ['de_liver', 'fitness_reward']:
                if key in rewards:
                    rewards[key] = [soft_clip_reward(s / 3.0, max_abs=2.5) for s in rewards[key]]
            if 'transduction' in rewards:
                # 归一化高斯空间已经在 [-3, +3] 尺度，不再做 /2 压缩，保留完整 Z-score 梯度
                rewards['transduction'] = [soft_clip_reward(shape_specificity(s, cap=3.0, penalty_factor=1.2), max_abs=3.0) for s in rewards['transduction']]

            return rewards

        env = LlmProteinEnv(
            tokenizer=tokenizer_actor,
            max_seq_len=args.target_len + 16,
            reward_fn=calculate_gdpo_reward,
        )

        gdpo_config = {
            "actor_critic_model": actor_model,
            "max_seq_len": args.target_len + 16,
            "tokenizer": tokenizer_actor,
            "save_dir": str(exp_path),
            "reward_weights": spec["reward_weights"],
            "objective_name": obj_name,
            "lr": args.lr,
            "clip_epsilon": 0.15,
            "kl_beta": spec["kl_beta"],
            "max_kl_beta": spec["max_kl_beta"],
            "target_kl": spec["target_kl"],
            "n_rollout": args.n_rollout,
            "device": args.device,
            "grpo_epochs": 2,
            "mini_batch_size": args.mini_batch_size,
            "rollout_batch_size": args.rollout_batch_size,
            "n_prompts_valid": 4,
            "t_start": 1.15,
            "t_end": 0.95,
            "step_annealing": 500,
            "entropy_coef": 0.0002,
            "collector_score_key": spec["collector_key"],
            "collector_min_transduction": spec["collector_min"],
            "collector_min_fitness_abs": spec.get("collector_min_fitness"),
            "swanlab_prefix": swanlab_prefix,
            "swanlab_step_offset": swanlab_step_offset,
            "early_stop_patience": spec.get("early_stop_patience", 8) if not args.no_early_stop else 0,
            "early_stop_min_delta": spec.get("early_stop_min_delta", 0.02),
            "early_stop_min_iters": spec.get("early_stop_min_iters", 25),
        }

        agent = GDPOAgent(**gdpo_config)
        with open(args.prompt_file, 'r', encoding="utf-8") as f:
            prompts_list = json.load(f)

        agent.train(
            env=env,
            all_prompts=prompts_list,
            num_iterations=args.num_iterations,
            validate_freq=args.validate_freq,
            train_prompt_sample_size=args.prompt_sample_size,
        )
    finally:
        if manage_swanlab:
            try:
                swanlab.finish()
            except Exception:
                pass
        tee.close()
        del agent, actor_model, aav_evaluator, env
        if hasattr(torch, "_dynamo"):
            try:
                torch._dynamo.reset()
            except Exception:
                pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_targets_via_subprocess(targets: List[str], args, project_dir: Path):
    script_path = os.path.abspath(__file__)
    master_log_path = project_dir / "master.log"

    with open(master_log_path, "w", encoding="utf-8") as master_f:
        for obj in targets:
            cmd = [
                sys.executable, "-u", script_path,
                "--objective", obj,
                "--exp_group", args.exp_group,
                "--swanlab_mode", "per_teacher",
                "--target_len", str(args.target_len),
                "--num_iterations", str(args.num_iterations),
                "--validate_freq", str(args.validate_freq),
                "--prompt_sample_size", str(args.prompt_sample_size),
                "--n_rollout", str(args.n_rollout),
                "--rollout_batch_size", str(args.rollout_batch_size),
                "--mini_batch_size", str(args.mini_batch_size),
                "--predict_batch_size", str(args.predict_batch_size),
                "--lr", str(args.lr),
                "--device", args.device,
                "--log_path", args.log_path,
                "--swanlab_project", args.swanlab_project,
                "--sft_ckpt", args.sft_ckpt,
                "--config_path", args.config_path,
                "--vocab_path", args.vocab_path,
                "--prompt_file", args.prompt_file,
                "--train_csv", args.train_csv,
                "--trio_lora_dir", args.trio_lora_dir,
                "--in_process",
            ]
            if not args.merge_lora:
                cmd.append("--no_merge_lora")
            if args.compile_rm:
                cmd.append("--compile_rm")
            if args.no_early_stop:
                cmd.append("--no_early_stop")

            banner = f"\n🔄 Launching isolated subprocess for [{obj}]...\n"
            print(banner, end="", flush=True)
            master_f.write(banner)

            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                master_f.write(line)
            master_f.flush()
            ret = proc.wait()
            if ret != 0:
                raise subprocess.CalledProcessError(ret, cmd)


def run_targets_single_swanlab_run(targets: List[str], args, project_dir: Path):
    master_tee = Tee(project_dir / "master.log", mode='w')
    try:
        init_swanlab_safe(
            project=args.swanlab_project,
            experiment_name=args.exp_group,
            config=build_project_config(targets, args),
            logdir=str(project_dir),
        )
        for idx, obj in enumerate(targets):
            run_objective(
                obj_name=obj,
                args=args,
                project_dir=project_dir,
                manage_swanlab=False,
                swanlab_prefix=f"{obj}/",
                swanlab_step_offset=idx * args.num_iterations,
            )
    finally:
        try:
            swanlab.finish()
        except Exception:
            pass
        master_tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", type=str, default="combined",
                        choices=["brain", "de_liver", "htfr1", "mtfr1", "fitness", "combined", "all_specialists", "all"])
    parser.add_argument("--exp_group", type=str, default="")
    parser.add_argument("--swanlab_mode", type=str, default="per_teacher", choices=["per_teacher", "single_run"])
    parser.add_argument("--target_len", type=int, default=48)
    parser.add_argument("--num_iterations", type=int, default=150)
    parser.add_argument("--validate_freq", type=int, default=5)
    parser.add_argument("--prompt_sample_size", type=int, default=3)
    parser.add_argument("--n_rollout", type=int, default=128)
    parser.add_argument("--rollout_batch_size", type=int, default=1)
    parser.add_argument("--mini_batch_size", type=int, default=256)
    parser.add_argument("--predict_batch_size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1.5e-6)
    parser.add_argument("--merge_lora", action="store_true", default=True)
    parser.add_argument("--no_merge_lora", dest="merge_lora", action="store_false")
    parser.add_argument("--compile_rm", action="store_true", default=False)
    parser.add_argument("--no_early_stop", action="store_true", default=False)
    parser.add_argument("--in_process", action="store_true", default=False)
    parser.add_argument("--swanlab_project", type=str, default=SWANLAB_PROJECT)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--log_path", type=str, default="tasks/design_AAV/result/exps")
    parser.add_argument("--sft_ckpt", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/pytorch_model.bin")
    parser.add_argument("--config_path", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/model_config.json")
    parser.add_argument("--vocab_path", type=str, default="./GPTModel/vocab.json")
    parser.add_argument("--prompt_file", type=str, default="/home/yyb/python_code/RLCode/aav_prompts_588tfr1.json")
    parser.add_argument("--train_csv", type=str, default="/home/yyb/python_code/RLCode/src/588_aa_sequences_for_sft.csv")
    parser.add_argument("--trio_lora_dir", type=str, default="/home/yyb/python_code/DualLoRA/curriculum_learning_DualLoRA/model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit")
    args = parser.parse_args()

    if args.objective == "all_specialists":
        targets = ["brain", "de_liver", "htfr1", "mtfr1", "fitness"]
    elif args.objective == "all":
        targets = ["brain", "de_liver", "htfr1", "mtfr1", "fitness", "combined"]
    else:
        targets = [args.objective]

    if not args.exp_group:
        args.exp_group = f"MultiTeacher_Trio_LoRA_len{args.target_len}"

    project_dir = Path(args.log_path) / args.exp_group
    project_dir.mkdir(parents=True, exist_ok=True)

    if not args.in_process:
        with open(project_dir / "experiment_config.json", "w", encoding="utf-8") as f:
            json.dump(build_project_config(targets, args), f, indent=4, ensure_ascii=False)

    if len(targets) > 1 and args.swanlab_mode == "single_run":
        run_targets_single_swanlab_run(targets, args, project_dir)
    elif len(targets) > 1 and not args.in_process:
        run_targets_via_subprocess(targets, args, project_dir)
    else:
        for obj in targets:
            run_objective(obj, args, project_dir, manage_swanlab=True)

    if not args.in_process:
        write_teachers_summary(project_dir, targets)
        print(f"📊 SwanLab Project Dashboard: https://swanlab.cn/@Charles_Yuan/{args.swanlab_project}")
        print(f"📁 Unified Project Folder : {project_dir}\n")

#s9_distill_pareto_student
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import re
import sys
import gc
import json
import math
import glob
import random
import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import swanlab

sys.path.append("/home/yyb/python_code/RLCode")

from GPTModel.tokenizer import AminoAcidTokenizer
from GPTModel.GPT_yyb import GPTConfig, GPTModel
from GPTModel.GPT_Pareto_Student import ParetoStudentGPT
from DualLoRA_inference_code.trio_lora_inference import GaussianRankScaler, TrioLoRAPredictor

# 兼容历史上以 __main__.GaussianRankScaler 序列化的 scaler pkl
if "__main__" in sys.modules:
    sys.modules["__main__"].GaussianRankScaler = GaussianRankScaler


OBJECTIVES = ["brain", "de_liver", "htfr1", "mtfr1", "fitness"]

DEFAULT_TEACHER_DIRS = {
    "brain": "tasks/design_AAV/result/exps/Teacher_Brain_Trio_LoRA_len48",
    "de_liver": "tasks/design_AAV/result/exps/Teacher_DeLiver_Trio_LoRA_len48",
    "htfr1": "tasks/design_AAV/result/exps/Teacher_HTFR1_Trio_LoRA_len48",
    "mtfr1": "tasks/design_AAV/result/exps/Teacher_MTFR1_Trio_LoRA_len48",
    "fitness": "tasks/design_AAV/result/exps/Teacher_Fitness_Trio_LoRA_len48",
}


def resolve_teacher_dirs(args) -> Dict[str, str]:
    if args.teachers_root:
        root = Path(args.teachers_root)
        return {
            obj: str((root / "teachers" / obj) if (root / "teachers" / obj).exists() else (root / obj))
            for obj in OBJECTIVES
        }
    return dict(DEFAULT_TEACHER_DIRS)


def _extract_iter_num(p: Path) -> int:
    m = re.search(r"iter_(\d+)", p.name)
    return int(m.group(1)) if m else -1


def find_best_teacher_ckpt(exp_dir: str, objective: str = "") -> str:
    d = Path(exp_dir)
    manifest_p = d / "best_ckpt_manifest.json"
    if manifest_p.exists():
        try:
            with open(manifest_p, "r", encoding="utf-8") as f:
                mdata = json.load(f)
            cand = mdata.get("best_target_ckpt", "")
            if cand and os.path.exists(cand):
                return cand
        except Exception:
            pass

    patterns = [f"best_{objective}_iter_*.pth"] if objective else []
    patterns.extend([
        "best_combined_iter_*.pth",
        "best_transduction_iter_*.pth",
        "iter_*_reward_*.pth",
        "final_actor_model.pth",
    ])
    for pat in patterns:
        cands = list(d.glob(pat))
        if cands:
            cands.sort(key=lambda p: (_extract_iter_num(p), p.stat().st_mtime))
            return str(cands[-1])
    raise FileNotFoundError(f"No teacher checkpoint found in {exp_dir}")


def load_base_gpt(config_path: str, ckpt_path: str, device: str) -> GPTModel:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = GPTConfig.from_dict(json.load(f))
    model = GPTModel(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    if list(ckpt.keys())[0].startswith("model."):
        ckpt = {k.replace("model.", "", 1): v for k, v in ckpt.items()}
    model.load_state_dict(ckpt, strict=True)
    return model.to(device=device).eval()


@torch.inference_mode()
def mode_cache_logits(args):
    out_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AminoAcidTokenizer(vocab_path=args.vocab_path)
    teacher_dirs = resolve_teacher_dirs(args)

    with open(args.prompt_file, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    all_seqs = []
    for obj in OBJECTIVES:
        t_dir = Path(teacher_dirs[obj])
        for csv_p in t_dir.glob("*_collected_high_score_sequences.csv"):
            df = pd.read_csv(csv_p)
            if "sequence" in df.columns:
                all_seqs.extend(df["sequence"].dropna().astype(str).head(args.max_per_teacher).tolist())

    if args.teachers_root:
        comb_dir = Path(args.teachers_root) / "teachers" / "combined"
        if comb_dir.exists():
            for csv_p in comb_dir.glob("*_collected_high_score_sequences.csv"):
                df = pd.read_csv(csv_p)
                if "sequence" in df.columns:
                    all_seqs.extend(df["sequence"].dropna().astype(str).head(args.max_per_teacher).tolist())

    unique_seqs = sorted(list({s.strip().upper() for s in all_seqs if len(s.strip()) == args.target_len}))
    print(f"📦 Collected {len(unique_seqs)} unique {args.target_len}-aa sequences for multi-teacher distillation.")
    if len(unique_seqs) == 0:
        raise RuntimeError("No sequences found in teacher CSVs! Run specialist teachers first.")

    n = len(unique_seqs)
    assigned_prompts = [prompts[i % len(prompts)] for i in range(n)]
    p_enc = tokenizer.batch_encode(assigned_prompts, add_special_tokens=False, return_tensors="pt")
    s_enc = tokenizer.batch_encode(unique_seqs, add_special_tokens=False, return_tensors="pt")

    prompt_ids = p_enc["input_ids"]
    prompt_mask = p_enc["attention_mask"]
    seq_ids = s_enc["input_ids"]
    seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
    eos_col = torch.full((n, 1), tokenizer.eos_id, dtype=torch.long)
    eos_mask = torch.ones((n, 1), dtype=torch.bool)

    input_ids = torch.cat([prompt_ids, seq_ids, eos_col], dim=1)
    attention_mask = torch.cat([prompt_mask, seq_mask, eos_mask], dim=1)
    prompt_len = prompt_ids.size(1)

    torch.save({
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "prompt_len": prompt_len,
        "sequences": unique_seqs
    }, out_dir / "distill_inputs.pt")

    def extract_model_logits(ckpt_path: str, tag: str) -> torch.Tensor:
        print(f"🔍 Extracting full logits for [{tag}] from {ckpt_path} ...")
        model = load_base_gpt(args.config_path, ckpt_path, args.device)
        out_chunks = []
        for start in tqdm(range(0, n, args.cache_batch_size), desc=f"Logits [{tag}]"):
            end = start + args.cache_batch_size
            batch_x = input_ids[start:end, :-1].to(args.device)
            batch_m = attention_mask[start:end, :-1].to(args.device)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                logits, _ = model(batch_x, attention_mask=batch_m, use_cache=False)
            out_chunks.append(logits.to(torch.bfloat16).cpu())
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return torch.cat(out_chunks, dim=0)

    ref_logits = extract_model_logits(args.sft_ckpt, "sft_ref")
    torch.save(ref_logits, out_dir / "logits_ref.pt")

    residual_scales = {}
    for obj in OBJECTIVES:
        ckpt_p = find_best_teacher_ckpt(teacher_dirs[obj], objective=obj)
        t_logits = extract_model_logits(ckpt_p, obj)
        delta = (t_logits.float() - ref_logits.float()).to(torch.bfloat16)
        rms = float(torch.sqrt(torch.mean(delta.float()[:, prompt_len - 1:, :] ** 2)).item())
        residual_scales[obj] = rms
        torch.save(delta, out_dir / f"delta_logits_{obj}.pt")
        del t_logits, delta
        gc.collect()

    with open(out_dir / "residual_meta.json", "w") as f:
        json.dump({"objectives": OBJECTIVES, "rms_scales": residual_scales, "teacher_dirs": teacher_dirs}, f, indent=4)
    print(f"✅ Cached all exact logits & residuals in {out_dir}. Scales: {residual_scales}")


class ResidualDistillDataset(Dataset):
    def __init__(self, cache_dir: Path):
        inp = torch.load(cache_dir / "distill_inputs.pt", map_location="cpu")
        self.input_ids = inp["input_ids"]
        self.attention_mask = inp.get("attention_mask", torch.ones_like(self.input_ids, dtype=torch.bool))
        self.prompt_len = inp["prompt_len"]
        self.ref_logits = torch.load(cache_dir / "logits_ref.pt", map_location="cpu")
        deltas = [torch.load(cache_dir / f"delta_logits_{obj}.pt", map_location="cpu") for obj in OBJECTIVES]
        with open(cache_dir / "residual_meta.json") as f:
            meta = json.load(f)
        scales = [max(meta["rms_scales"][obj], 1e-4) for obj in OBJECTIVES]
        self.delta_stack = torch.stack(
            [(deltas[k].float() / scales[k]).to(torch.bfloat16) for k in range(len(OBJECTIVES))],
            dim=1
        )
        del deltas

    def __len__(self):
        return self.input_ids.size(0)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.attention_mask[idx], self.ref_logits[idx], self.delta_stack[idx]


def mode_train_student(args):
    cache_dir = Path(args.cache_dir)
    save_dir = Path(args.student_save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AminoAcidTokenizer(vocab_path=args.vocab_path)
    forbidden_ids = [
        tid for tid in (tokenizer.pad_id, tokenizer.unk_id, tokenizer.bos_id, tokenizer.sep_id)
        if tid is not None and tid != tokenizer.eos_id
    ]

    swanlab.init(project=args.swanlab_project, experiment_name="Pareto_AdaLN_Student_Distill", config=vars(args), logdir=str(save_dir))

    dataset = ResidualDistillDataset(cache_dir)
    n_samples = len(dataset)

    with open(args.config_path) as f:
        cfg = GPTConfig.from_dict(json.load(f))
    with open(save_dir / "model_config.json", "w") as f:
        json.dump(cfg.to_dict(), f, indent=4)

    student = ParetoStudentGPT(cfg, num_objectives=len(OBJECTIVES))
    student.load_from_sft(args.sft_ckpt)
    student = student.to(args.device)

    ada_params = [p for n, p in student.named_parameters() if "ada_ln" in n]
    base_params = [p for n, p in student.named_parameters() if "ada_ln" not in n]
    optimizer = torch.optim.AdamW([
        {"params": ada_params, "lr": args.student_lr * 2.0, "weight_decay": 0.05},
        {"params": base_params, "lr": args.student_lr, "weight_decay": 0.01},
    ])

    steps_per_epoch = math.ceil(n_samples / args.distill_batch_size)
    total_steps = max(1, args.distill_epochs * steps_per_epoch)
    warmup_steps = max(10, int(0.05 * total_steps))

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    dirichlet = torch.distributions.Dirichlet(torch.ones(len(OBJECTIVES)))
    tau = args.kd_temp
    alpha_res = args.residual_alpha

    best_loss = float("inf")
    global_step = 0
    for ep in range(1, args.distill_epochs + 1):
        student.train()
        total_loss = 0.0
        perm = torch.randperm(n_samples)
        pbar = tqdm(range(0, n_samples, args.distill_batch_size), desc=f"Distill Ep{ep}/{args.distill_epochs}")
        for start in pbar:
            idx = perm[start:start + args.distill_batch_size]
            batch_ids = dataset.input_ids[idx].to(args.device)
            batch_attn = dataset.attention_mask[idx].to(args.device)
            ref_l = dataset.ref_logits[idx].to(args.device, dtype=torch.float32)
            delta_stack = dataset.delta_stack[idx].to(args.device, dtype=torch.float32)
            B = batch_ids.size(0)

            w = dirichlet.sample((B,)).to(args.device)
            if random.random() < 0.2:
                eye_idx = torch.randint(0, len(OBJECTIVES), (B,), device=args.device)
                w = F.one_hot(eye_idx, num_classes=len(OBJECTIVES)).float()

            weighted_delta = torch.einsum("bk,bklv->blv", w, delta_stack)
            target_logits = ref_l + alpha_res * weighted_delta

            inputs_x = batch_ids[:, :-1]
            inputs_m = batch_attn[:, :-1]
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                student_logits, _ = student(inputs_x, preference_w=w, attention_mask=inputs_m, use_cache=False)
            student_logits = student_logits.float()

            if forbidden_ids:
                target_logits = target_logits.clone()
                student_logits = student_logits.clone()
                target_logits[:, :, forbidden_ids] = float("-inf")
                student_logits[:, :, forbidden_ids] = float("-inf")

            mask = torch.zeros_like(inputs_x, dtype=torch.float32)
            mask[:, dataset.prompt_len - 1:] = 1.0
            valid_tokens = mask.sum().clamp(min=1.0)

            p = F.softmax(target_logits / tau, dim=-1)
            q = F.softmax(student_logits / tau, dim=-1)
            m = 0.5 * (p + q)
            log_m = torch.log(m.clamp(min=1e-8))
            log_p = torch.log(p.clamp(min=1e-8))
            log_q = torch.log(q.clamp(min=1e-8))

            jsd_per_token = 0.5 * (p * (log_p - log_m)).sum(dim=-1) + 0.5 * (q * (log_q - log_m)).sum(dim=-1)
            loss = ((jsd_per_token * mask).sum() / valid_tokens) * (tau ** 2)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            global_step += 1
            pbar.set_postfix({"jsd": f"{loss.item():.5f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})
            if global_step % 10 == 0:
                target_ent = -((p * log_p).sum(dim=-1) * mask).sum() / valid_tokens
                swanlab.log({
                    "distill/jsd_loss": loss.item(),
                    "distill/target_entropy": target_ent.item(),
                    "distill/lr": scheduler.get_last_lr()[0],
                }, step=global_step)

        avg_ep_loss = total_loss / max(steps_per_epoch, 1)
        print(f"Epoch {ep} Avg JSD Loss: {avg_ep_loss:.5f}")
        torch.save(student.state_dict(), save_dir / f"pareto_student_ep{ep}.pth")
        if avg_ep_loss < best_loss:
            best_loss = avg_ep_loss
            torch.save(student.state_dict(), save_dir / "pareto_student_best.pth")
            print(f"   -> New Best Student (JSD={best_loss:.5f}) saved to pareto_student_best.pth")

    torch.save(student.state_dict(), save_dir / "pareto_student_final.pth")
    swanlab.finish()
    print(f"🎉 ParetoStudentGPT saved to {save_dir}")


@torch.inference_mode()
def mode_sweep_pareto(args):
    save_dir = Path(args.student_save_dir)
    with open(save_dir / "model_config.json") as f:
        cfg = GPTConfig.from_dict(json.load(f))
    tokenizer = AminoAcidTokenizer(vocab_path=args.vocab_path)
    forbidden_ids = [
        tid for tid in (tokenizer.pad_id, tokenizer.unk_id, tokenizer.bos_id, tokenizer.sep_id)
        if tid is not None and tid != tokenizer.eos_id
    ]

    if args.student_ckpt:
        ckpt_path = Path(args.student_ckpt)
    elif (save_dir / "pareto_student_best.pth").exists():
        ckpt_path = save_dir / "pareto_student_best.pth"
    else:
        ckpt_path = save_dir / "pareto_student_final.pth"
    print(f"🔍 Evaluating ParetoStudentGPT checkpoint: {ckpt_path}")

    student = ParetoStudentGPT(cfg, num_objectives=len(OBJECTIVES))
    student.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
    student = student.to(args.device).eval()

    with open(args.prompt_file) as f:
        prompts = json.load(f)

    # [brain, de_liver, htfr1, mtfr1, fitness]
    presets = {
        "extreme_brain": [0.80, 0.05, 0.05, 0.00, 0.10],
        "extreme_deliver_safe": [0.10, 0.65, 0.05, 0.00, 0.20],
        "brain_plus_deliver": [0.45, 0.35, 0.05, 0.05, 0.10],
        "balanced_pareto": [0.35, 0.20, 0.15, 0.15, 0.15],
        "high_specificity_safe": [0.15, 0.15, 0.30, 0.25, 0.15],
        "high_fitness_anchor": [0.10, 0.10, 0.10, 0.05, 0.65],
    }

    rm = TrioLoRAPredictor(checkpoint_dir=args.trio_lora_dir, max_len=70, device=args.device, merge_lora=True)
    all_dfs = []
    for name, w_list in presets.items():
        batch_prompts = [prompts[i % len(prompts)] for i in range(args.sweep_n)]
        enc = tokenizer.batch_encode(batch_prompts, add_special_tokens=False, return_tensors="pt")
        w = torch.tensor([w_list], dtype=torch.float32, device=args.device).expand(len(batch_prompts), -1)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            out_ids = student.generate(
                input_ids=enc["input_ids"].to(args.device),
                attention_mask=enc["attention_mask"].to(args.device),
                preference_w=w,
                max_length=args.target_len + 16,
                pad_token_id=tokenizer.pad_id,
                eos_token_id=tokenizer.eos_id,
                top_k=50,
                temperature=1.0,
                forbidden_token_ids=forbidden_ids,
            )
        seqs = [s for s in tokenizer.batch_decode(out_ids.tolist(), skip_special_tokens=True) if len(s) == args.target_len]
        if not seqs:
            print(f"[{name}] N=0/{args.sweep_n}")
            continue
        df = rm.predict(seqs, batch_size=384)
        df["preference_preset"] = name
        df["preference_w"] = str(w_list)
        all_dfs.append(df)
        print(
            f"[{name:22s}] N={len(df):3d}/{args.sweep_n} | "
            f"brain={df['tfr1_brain_enr_absolute'].mean():+.3f}±{df['tfr1_brain_enr_absolute_std'].mean():.3f} | "
            f"de_liver={df['de_liver_mean'].mean():+.3f}±{df['de_liver_std'].mean():.3f} | "
            f"htfr1_spec={df['htfr1_specificity_mean'].mean():+.3f} | "
            f"mtfr1_spec={df['mtfr1_specificity_mean'].mean():+.3f} | "
            f"fitness={df['fitness_absolute'].mean():+.3f}"
        )

    if all_dfs:
        out_csv = save_dir / "pareto_sweep_candidates.csv"
        pd.concat(all_dfs, ignore_index=True).to_csv(out_csv, index=False)
        print(f"✅ Saved Pareto sweep candidates to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["cache_logits", "train_student", "sweep_pareto"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--target_len", type=int, default=48)
    parser.add_argument("--teachers_root", type=str, default="tasks/design_AAV/result/exps/MultiTeacher_Trio_LoRA_len48_v2")
    parser.add_argument("--cache_dir", type=str, default="tasks/design_AAV/result/exps/MultiTeacher_Trio_LoRA_len48_v2/distill_cache")
    parser.add_argument("--student_save_dir", type=str, default="tasks/design_AAV/result/exps/MultiTeacher_Trio_LoRA_len48_v2/pareto_student")
    parser.add_argument("--student_ckpt", type=str, default="", help="可选：手动指定 sweep_pareto 使用的权重，如 pareto_student_ep3.pth")
    parser.add_argument("--swanlab_project", type=str, default="AAV_RL_GDPO_TFR1_multiple_teacher_OPD")
    parser.add_argument("--max_per_teacher", type=int, default=15000)
    parser.add_argument("--cache_batch_size", type=int, default=256)
    parser.add_argument("--distill_batch_size", type=int, default=256)
    parser.add_argument("--distill_epochs", type=int, default=10)
    parser.add_argument("--student_lr", type=float, default=2e-5)
    parser.add_argument("--kd_temp", type=float, default=1.5)
    parser.add_argument("--residual_alpha", type=float, default=1.5)
    parser.add_argument("--sweep_n", type=int, default=512)
    parser.add_argument("--sft_ckpt", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/pytorch_model.bin")
    parser.add_argument("--config_path", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/model_config.json")
    parser.add_argument("--vocab_path", type=str, default="./GPTModel/vocab.json")
    parser.add_argument("--prompt_file", type=str, default="/home/yyb/python_code/RLCode/aav_prompts_588tfr1.json")
    parser.add_argument("--trio_lora_dir", type=str, default="/home/yyb/python_code/DualLoRA/curriculum_learning_DualLoRA/model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit")
    args = parser.parse_args()

    if args.mode == "cache_logits":
        mode_cache_logits(args)
    elif args.mode == "train_student":
        mode_train_student(args)
    elif args.mode == "sweep_pareto":
        mode_sweep_pareto(args)

#s10_online_pareto_gdpo
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import gc
import json
import math
import random
import argparse
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import swanlab

sys.path.append("/home/yyb/python_code/RLCode")

from src.s7_reward_func_tfr1_Trio_LoRA import AAVRewardEvaluator
from GPTModel.tokenizer import AminoAcidTokenizer
from GPTModel.GPT_yyb import GPTConfig
from GPTModel.GPT_Pareto_Student import ParetoStudentGPT
from scripts.rl_trainer.env import LlmProteinEnv


OBJECTIVES = ["brain", "de_liver", "htfr1", "mtfr1", "fitness"]
# 对应 s7 rewards 字典里的 LCB 奖励键
OBJ_REWARD_KEYS = ["transduction", "de_liver", "htfr1_specificity", "mtfr1_specificity", "fitness_reward"]

PRESET_WEIGHTS = {
    "balanced_pareto": [0.30, 0.25, 0.15, 0.15, 0.15],
    "all_high_strict": [0.25, 0.25, 0.15, 0.15, 0.20],
    "extreme_brain": [0.65, 0.15, 0.05, 0.05, 0.10],
    "brain_plus_deliver": [0.40, 0.35, 0.05, 0.05, 0.15],
    "high_specificity_safe": [0.20, 0.15, 0.25, 0.25, 0.15],
    "high_fitness_anchor": [0.20, 0.15, 0.10, 0.10, 0.45],
}


def sample_preference_vector(rng: random.Random) -> List[float]:
    p = rng.random()
    if p < 0.60:
        # 集中采样“五项均衡良好”的内部区域
        alphas = [2.5, 2.5, 1.5, 1.5, 2.0]
    elif p < 0.85:
        # 均匀覆盖整个 5 维单纯形探索极端权衡
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0]
    else:
        # 15% 锚定典型设计配方
        return list(rng.choice(list(PRESET_WEIGHTS.values())))
    samples = [rng.gammavariate(a, 1.0) for a in alphas]
    s = sum(samples)
    return [v / s for v in samples]


def soft_clip_reward(r: float, max_abs: float = 3.0) -> float:
    return max_abs * math.tanh(r / max_abs)


def shape_rewards_for_gdpo(rewards: Dict[str, List[float]]) -> Dict[str, List[float]]:
    shaped = dict(rewards)
    for key in ["htfr1_specificity", "mtfr1_specificity", "de_liver", "fitness_reward"]:
        if key in shaped:
            shaped[key] = [soft_clip_reward(s / 3.0, max_abs=2.5) for s in shaped[key]]
    if "transduction" in shaped:
        shaped["transduction"] = [soft_clip_reward(s, max_abs=3.0) for s in shaped["transduction"]]
    return shaped


class OnlineParetoGDPOAgent:
    def __init__(
        self,
        student: ParetoStudentGPT,
        tokenizer: AminoAcidTokenizer,
        save_dir: Path,
        max_seq_len: int = 64,
        lr: float = 1e-6,
        ada_lr_mult: float = 2.0,
        clip_epsilon: float = 0.15,
        kl_beta: float = 0.04,
        max_kl_beta: float = 0.15,
        min_kl_beta: float = 0.01,
        target_kl: float = 0.04,
        n_rollout: int = 96,
        grpo_epochs: int = 2,
        mini_batch_size: int = 256,
        t_start: float = 1.10,
        t_end: float = 0.95,
        step_annealing: int = 300,
        entropy_coef: float = 0.0002,
        adv_clip: float = 3.0,
        chebyshev_coef: float = 0.25,
        safety_weights: Optional[Dict[str, float]] = None,
        device: str = "cuda:0",
    ):
        self.device = device
        self.use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self.tokenizer = tokenizer
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.actor = student.to(self.device)
        for m in self.actor.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0

        ada_params = [p for n, p in self.actor.named_parameters() if "ada_ln" in n]
        base_params = [p for n, p in self.actor.named_parameters() if "ada_ln" not in n]
        self.optimizer = torch.optim.AdamW([
            {"params": ada_params, "lr": lr * ada_lr_mult, "weight_decay": 0.02},
            {"params": base_params, "lr": lr, "weight_decay": 0.01},
        ])

        # 以 s9 蒸馏好的条件化学生模型作 KL 锚点，保留 SFT 先验与多目标条件流形
        self.ref_model: ParetoStudentGPT = deepcopy(self.actor).to(self.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        self.max_seq_len = max_seq_len
        self.clip_epsilon = clip_epsilon
        self.kl_beta = kl_beta
        self.max_kl_beta = max_kl_beta
        self.min_kl_beta = min_kl_beta
        self.target_kl = target_kl
        self.n_rollout = n_rollout
        self.grpo_epochs = grpo_epochs
        self.mini_batch_size = mini_batch_size
        self.t_start = t_start
        self.t_end = t_end
        self.step_annealing = step_annealing
        self.current_temperature = t_start
        self.entropy_coef = entropy_coef
        self.adv_clip = adv_clip
        self.chebyshev_coef = chebyshev_coef
        self.safety_weights = safety_weights or {
            "format_reward": 2.0,
            "fitness_gate": 2.5,
            "train_novelty_dist": 1.0,
            "inbatch_diversity": 1.0,
            "diversity": 1.0,
        }

        self.forbidden_token_ids = [
            tid for tid in (
                self.tokenizer.pad_id,
                self.tokenizer.unk_id,
                self.tokenizer.bos_id,
                self.tokenizer.sep_id,
            ) if tid is not None and tid != self.tokenizer.eos_id
        ]
        self.candidates_csv = self.save_dir / "online_pareto_candidates.csv"
        self._seen_candidates = set()
        self._metrics_rows = []

    def _mask_forbidden_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.forbidden_token_ids:
            return logits
        masked = logits.clone()
        masked[:, self.forbidden_token_ids] = float("-inf")
        return masked

    @torch.no_grad()
    def rollout(
        self,
        env: LlmProteinEnv,
        prompts: List[str],
        pref_vectors: List[List[float]],
        iteration: int,
    ):
        pending_chunks = []
        all_decoded_seqs = []
        orig_reward_fn = env.reward_fn

        try:
            env.reward_fn = lambda seqs: None
            for prompt_str, w_list in tqdm(zip(prompts, pref_vectors), total=len(prompts), desc="Pareto Rollout", leave=False):
                expanded_prompts = [prompt_str] * self.n_rollout
                inputs = self.tokenizer.batch_encode(expanded_prompts, add_special_tokens=False, return_tensors="pt")
                initial_input_ids = inputs["input_ids"].to(self.device)
                running_mask = inputs["attention_mask"].to(self.device).bool()
                B_total, L_prompt = initial_input_ids.shape
                prompt_lengths = torch.full((B_total,), L_prompt, dtype=torch.long, device=self.device)
                w_tensor = torch.tensor([w_list], dtype=torch.float32, device=self.device).expand(B_total, -1)

                current_ids = env.reset(initial_input_ids)
                done_scalar = False
                log_probs_list = []

                self.actor.eval()
                with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
                    logits_prompt, cache = self.actor(
                        input_ids=initial_input_ids,
                        preference_w=w_tensor,
                        attention_mask=running_mask,
                        use_cache=True,
                    )
                logits_t = self._mask_forbidden_logits(logits_prompt[:, -1, :].float())
                action = self.actor._sample_next_token(
                    logits_t, temperature=max(self.current_temperature, 1e-4), top_k=50
                ).squeeze(dim=-1)
                log_prob = Categorical(logits=logits_t).log_prob(action)
                log_probs_list.append(log_prob)
                current_ids, _, done_scalar, info = env.step(action)

                while not done_scalar and current_ids.size(1) < self.max_seq_len:
                    step_input_ids = action.unsqueeze(1).to(self.device)
                    running_mask = torch.cat([running_mask, (~env.is_done).unsqueeze(1)], dim=1)
                    with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
                        logits_step, cache = self.actor(
                            input_ids=step_input_ids,
                            preference_w=w_tensor,
                            attention_mask=running_mask,
                            past_key_values=cache,
                            use_cache=True,
                        )
                    logits_t = self._mask_forbidden_logits(logits_step[:, -1, :].float())
                    action = self.actor._sample_next_token(
                        logits_t, temperature=max(self.current_temperature, 1e-4), top_k=50
                    ).squeeze(dim=-1)
                    log_prob = Categorical(logits=logits_t).log_prob(action)
                    is_done_tensor = env.is_done
                    log_prob = log_prob.masked_fill(is_done_tensor, 0.0)
                    action = action.masked_fill(is_done_tensor, self.tokenizer.pad_id)
                    log_probs_list.append(log_prob)
                    current_ids, _, done_scalar, info = env.step(action)

                del cache, logits_prompt, logits_t, initial_input_ids, running_mask

                all_log_probs_b_t = torch.stack(log_probs_list, dim=0).transpose(0, 1).cpu()
                final_ids_b_l = env._encode_state().cpu()
                seqs_chunk = info.get("final_sequence", [])
                all_decoded_seqs.extend(seqs_chunk)
                pending_chunks.append((final_ids_b_l, all_log_probs_b_t, prompt_lengths.cpu(), w_tensor.cpu()))
        finally:
            env.reward_fn = orig_reward_fn

        raw_rewards = env.reward_fn(all_decoded_seqs)
        shaped = shape_rewards_for_gdpo(raw_rewards)
        self._collect_good_candidates(all_decoded_seqs, raw_rewards, pending_chunks, iteration)

        pre_bn_chunks = []
        offset = 0
        for final_ids_b_l, _, _, w_cpu in pending_chunks:
            B_total = final_ids_b_l.size(0)
            w_dev = w_cpu.to(self.device)  # [B, 5]

            # 1. 5 个生物主目标各自组内标准化，并按该组偏好权重 w 加权
            obj_advs = []
            for k_idx, r_key in enumerate(OBJ_REWARD_KEYS):
                r_vec = torch.tensor(shaped[r_key][offset:offset + B_total], dtype=torch.float32, device=self.device)
                r_vec = torch.nan_to_num(r_vec)
                adv_k = (r_vec - r_vec.mean()) / (r_vec.std() + 1e-4)
                obj_advs.append(adv_k)
            obj_adv_mat = torch.stack(obj_advs, dim=1)  # [B, 5]

            # 线性加权优势 (目标比例 10.0 对齐单教师量级)
            linear_adv = (obj_adv_mat * (w_dev * 10.0)).sum(dim=1)

            # 切比雪夫短板项：惩罚高权重目标里的最弱项，驱动“每个都好”的均衡突破
            if self.chebyshev_coef > 0:
                weighted_obj = obj_adv_mat * w_dev
                active_mask = w_dev > 0.05
                masked_for_min = torch.where(active_mask, weighted_obj, torch.full_like(weighted_obj, 1e6))
                min_obj_adv = masked_for_min.min(dim=1).values
                min_obj_adv = torch.where(min_obj_adv > 1e5, torch.zeros_like(min_obj_adv), min_obj_adv)
                linear_adv = linear_adv + (self.chebyshev_coef * 10.0) * min_obj_adv

            # 2. 安全/门控/新颖/多样性惩罚项
            safety_adv = torch.zeros(B_total, dtype=torch.float32, device=self.device)
            for s_key, s_weight in self.safety_weights.items():
                if s_key in shaped:
                    sv = torch.tensor(shaped[s_key][offset:offset + B_total], dtype=torch.float32, device=self.device)
                    sv = torch.nan_to_num(sv)
                    safety_adv = safety_adv + s_weight * ((sv - sv.mean()) / (sv.std() + 1e-4))

            pre_bn_chunks.append(linear_adv + safety_adv)
            offset += B_total

        all_pre_bn = torch.cat(pre_bn_chunks, dim=0)
        final_advantages = ((all_pre_bn - all_pre_bn.mean()) / (all_pre_bn.std() + 1e-4)).clamp(-self.adv_clip, self.adv_clip).cpu()

        buffer = []
        adv_offset = 0
        for final_ids_b_l, all_log_probs_b_t, prompt_lengths, w_cpu in pending_chunks:
            B_total = final_ids_b_l.size(0)
            for idx in range(B_total):
                buffer.append((
                    final_ids_b_l[idx],
                    all_log_probs_b_t[idx],
                    final_advantages[adv_offset + idx],
                    prompt_lengths[idx],
                    w_cpu[idx],
                ))
            adv_offset += B_total

        valid_idx = [i for i, f in enumerate(raw_rewards.get("format_reward", [])) if f >= 1.0]
        def _vmean(k):
            vals = [raw_rewards[k][i] for i in valid_idx]
            return sum(vals) / len(vals) if vals else 0.0

        train_stats = {
            "train/valid_rate": len(valid_idx) / max(len(all_decoded_seqs), 1),
            "train/brain_norm_mean": _vmean("tfr1_brain_enr_norm"),
            "train/brain_abs_mean": _vmean("tfr1_brain_enr_absolute"),
            "train/de_liver_mean": _vmean("de_liver_raw"),
            "train/htfr1_spec_mean": _vmean("htfr1_specificity_raw"),
            "train/mtfr1_spec_mean": _vmean("mtfr1_specificity_raw"),
            "train/fitness_abs_mean": _vmean("fitness_absolute"),
            "train/novelty_mean": _vmean("train_novelty_dist"),
            "train/diversity_mean": _vmean("diversity"),
        }
        return buffer, train_stats

    def _collect_good_candidates(self, seqs: List[str], raw_rewards: Dict[str, List[float]], pending_chunks, iteration: int):
        w_all = torch.cat([c[3] for c in pending_chunks], dim=0).tolist()
        rows = []
        fmt = raw_rewards.get("format_reward", [])
        fit = raw_rewards.get("fitness_absolute", [])
        bnorm = raw_rewards.get("tfr1_brain_enr_norm", [])
        dl = raw_rewards.get("de_liver_raw", [])
        ht = raw_rewards.get("htfr1_specificity_raw", [])
        mt = raw_rewards.get("mtfr1_specificity_raw", [])
        for i, seq in enumerate(seqs):
            if fmt[i] < 1.0:
                continue
            # 收集满足基本包装且至少有一定综合水准的非支配候选序列
            if fit[i] >= -2.5 and (bnorm[i] > 0.0 or dl[i] > 0.5 or ht[i] > 0.5):
                s = seq.strip().upper()
                if s in self._seen_candidates:
                    continue
                self._seen_candidates.add(s)
                rows.append({
                    "sequence": s,
                    "iteration": iteration,
                    "preference_w": str([round(x, 3) for x in w_all[i]]),
                    "tfr1_brain_enr_norm": bnorm[i],
                    "tfr1_brain_enr_absolute": raw_rewards["tfr1_brain_enr_absolute"][i],
                    "de_liver_raw": dl[i],
                    "htfr1_specificity_raw": ht[i],
                    "mtfr1_specificity_raw": mt[i],
                    "fitness_absolute": fit[i],
                    "tfr1_brain_enr_norm_std": raw_rewards["tfr1_brain_enr_norm_std"][i],
                    "de_liver_std": raw_rewards["de_liver_std"][i],
                    "htfr1_specificity_std": raw_rewards["htfr1_specificity_std"][i],
                })
        if rows:
            df_new = pd.DataFrame(rows)
            header = not self.candidates_csv.exists()
            df_new.to_csv(self.candidates_csv, mode="a", header=header, index=False)

    @torch.no_grad()
    def _precompute_ref_token_logps(self, input_ids_padded: torch.Tensor, w_all: torch.Tensor) -> torch.Tensor:
        self.ref_model.eval()
        N, _ = input_ids_padded.shape
        ref_logps = []
        for start in range(0, N, self.mini_batch_size):
            batch_ids = input_ids_padded[start:start + self.mini_batch_size].to(self.device)
            batch_w = w_all[start:start + self.mini_batch_size].to(self.device)
            inputs_ref = batch_ids[:, :-1].contiguous()
            targets_ref = batch_ids[:, 1:].contiguous()
            attn_mask_ref = (inputs_ref != self.tokenizer.pad_id)
            with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
                logits_ref, _ = self.ref_model(
                    input_ids=inputs_ref, preference_w=batch_w, attention_mask=attn_mask_ref, use_cache=False
                )
            logits_ref_f = logits_ref.float()
            if self.forbidden_token_ids:
                logits_ref_f = logits_ref_f.clone()
                logits_ref_f[:, :, self.forbidden_token_ids] = float("-inf")
            token_logp_ref = F.log_softmax(logits_ref_f, dim=-1).gather(-1, targets_ref.unsqueeze(-1)).squeeze(-1)
            token_logp_ref = torch.where(targets_ref != self.tokenizer.pad_id, token_logp_ref, torch.zeros_like(token_logp_ref))
            ref_logps.append(torch.nan_to_num(token_logp_ref, nan=0.0, posinf=0.0, neginf=-30.0).cpu())
            del logits_ref, logits_ref_f
        return torch.cat(ref_logps, dim=0)

    def optimize(self, buffer) -> Dict[str, float]:
        final_ids_list, old_log_probs_list, advantages_list, prompt_lens_list, w_list = zip(*buffer)
        input_ids_padded = pad_sequence(final_ids_list, batch_first=True, padding_value=self.tokenizer.pad_id, padding_side="right")
        old_log_probs_padded = pad_sequence(old_log_probs_list, batch_first=True, padding_value=0.0, padding_side="right")
        advantages = torch.stack(advantages_list)
        prompt_lengths = torch.stack(prompt_lens_list)
        w_all = torch.stack(w_list)

        ref_token_logps_all = self._precompute_ref_token_logps(input_ids_padded, w_all)
        dataset = TensorDataset(input_ids_padded, old_log_probs_padded, ref_token_logps_all, advantages, prompt_lengths, w_all)
        dataloader = DataLoader(dataset, batch_size=self.mini_batch_size, shuffle=True)

        self.actor.train()
        track_loss, track_surr, track_kl, track_ent, track_ppl = [], [], [], [], []
        for _ in range(self.grpo_epochs):
            for batch in dataloader:
                input_ids, old_log_probs, token_logp_ref, advantages_batch, prompt_len_batch, w_batch = [t.to(self.device) for t in batch]
                B_batch, L_total = input_ids.shape
                targets = input_ids[:, 1:].contiguous()
                inputs_actor = input_ids[:, :-1].contiguous()
                attn_mask_actor = (inputs_actor != self.tokenizer.pad_id)

                with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
                    logits_new, _ = self.actor(
                        input_ids=inputs_actor, preference_w=w_batch, attention_mask=attn_mask_actor, use_cache=False
                    )

                non_pad_mask = (targets != self.tokenizer.pad_id)
                sequence_indices = torch.arange(L_total - 1, device=self.device).unsqueeze(0).expand(B_batch, -1)
                final_mask = non_pad_mask & (sequence_indices >= (prompt_len_batch.unsqueeze(1) - 1))
                final_mask_f = final_mask.float()
                total_valid_tokens = final_mask_f.sum().clamp(min=1e-8)

                logits_new_f = logits_new.float()
                if self.forbidden_token_ids:
                    logits_new_f = logits_new_f.clone()
                    logits_new_f[:, :, self.forbidden_token_ids] = float("-inf")
                log_probs_new_all = F.log_softmax(logits_new_f, dim=-1)
                token_logp_new_raw = log_probs_new_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

                safe_logp_new = torch.where(final_mask, token_logp_new_raw, torch.zeros_like(token_logp_new_raw)).clamp(-30.0, 0.0)
                safe_logp_ref = torch.where(final_mask, token_logp_ref, torch.zeros_like(token_logp_ref)).clamp(-30.0, 0.0)

                aligned_old_logp = torch.zeros_like(safe_logp_new)
                gen_len = old_log_probs.size(1)
                for b in range(B_batch):
                    p_start = int(prompt_len_batch[b].item()) - 1
                    copy_len = min(gen_len, (L_total - 1) - p_start)
                    if copy_len > 0:
                        aligned_old_logp[b, p_start:p_start + copy_len] = old_log_probs[b, :copy_len]
                aligned_old_logp = torch.where(final_mask, aligned_old_logp, torch.zeros_like(aligned_old_logp)).clamp(-30.0, 0.0)

                ratio_tok = torch.exp((safe_logp_new - aligned_old_logp).clamp(-10.0, 10.0))
                adv_tok = advantages_batch.unsqueeze(1)
                pg_loss1 = -adv_tok * ratio_tok
                pg_loss2 = -adv_tok * torch.clamp(ratio_tok, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                pg_loss = torch.max(pg_loss1, pg_loss2)
                pg_loss = torch.where(adv_tok < 0, torch.min(pg_loss, -3.0 * adv_tok), pg_loss)
                surrogate_loss = (pg_loss * final_mask_f).sum() / total_valid_tokens

                log_ratio_kl = (safe_logp_ref - safe_logp_new).clamp(-6.0, 6.0)
                token_kl = (torch.exp(log_ratio_kl) - log_ratio_kl - 1.0).clamp(min=0.0)
                mean_kl = (token_kl * final_mask_f).sum() / total_valid_tokens

                probs_new_all = torch.exp(log_probs_new_all)
                log_probs_safe = torch.where(torch.isfinite(log_probs_new_all), log_probs_new_all, torch.zeros_like(log_probs_new_all))
                mean_entropy = (-(probs_new_all * log_probs_safe).sum(dim=-1) * final_mask_f).sum() / total_valid_tokens

                total_loss = surrogate_loss + self.kl_beta * mean_kl - self.entropy_coef * mean_entropy
                self.optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                for p in self.actor.parameters():
                    if p.grad is not None:
                        p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=1.0, neginf=-1.0)
                self.optimizer.step()

                with torch.no_grad():
                    ppl = torch.exp((-(safe_logp_new * final_mask_f).sum() / total_valid_tokens).clamp(max=20.0))
                    print(f"| Loss:{total_loss.item():.4f} | Surr:{surrogate_loss.item():.4f} | KL:{mean_kl.item():.4f} (beta:{self.kl_beta:.4f}) | Ent:{mean_entropy.item():.4f} | PPL:{ppl.item():.4f}")

                track_loss.append(total_loss.item())
                track_surr.append(surrogate_loss.item())
                track_kl.append(mean_kl.item())
                track_ent.append(mean_entropy.item())
                track_ppl.append(ppl.item())

            epoch_kl = sum(track_kl[-len(dataloader):]) / len(dataloader)
            if epoch_kl > self.target_kl * 1.5:
                self.kl_beta = min(self.max_kl_beta, self.kl_beta * 1.15)
            elif epoch_kl < self.target_kl / 1.5:
                self.kl_beta = max(self.min_kl_beta, self.kl_beta / 1.1)

        return {
            "opt/loss": sum(track_loss) / len(track_loss),
            "opt/surrogate_loss": sum(track_surr) / len(track_surr),
            "opt/kl_divergence": sum(track_kl) / len(track_kl),
            "opt/kl_beta": self.kl_beta,
            "opt/entropy": sum(track_ent) / len(track_ent),
            "opt/perplexity": sum(track_ppl) / len(track_ppl),
        }

    @torch.no_grad()
    def validate_pareto_presets(
        self,
        evaluator: AAVRewardEvaluator,
        val_prompts: List[str],
        n_per_preset: int = 128,
        target_len: int = 48,
    ) -> Tuple[Dict[str, float], float]:
        self.actor.eval()
        all_seqs = []
        preset_slices = {}
        offset = 0

        for name, w_list in PRESET_WEIGHTS.items():
            batch_prompts = [val_prompts[i % len(val_prompts)] for i in range(n_per_preset)]
            enc = self.tokenizer.batch_encode(batch_prompts, add_special_tokens=False, return_tensors="pt")
            w = torch.tensor([w_list], dtype=torch.float32, device=self.device).expand(len(batch_prompts), -1)
            with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
                out_ids = self.actor.generate(
                    input_ids=enc["input_ids"].to(self.device),
                    attention_mask=enc["attention_mask"].to(self.device),
                    preference_w=w,
                    max_length=self.max_seq_len,
                    pad_token_id=self.tokenizer.pad_id,
                    eos_token_id=self.tokenizer.eos_id,
                    top_k=50,
                    temperature=self.t_end,
                    forbidden_token_ids=self.forbidden_token_ids,
                )
            seqs = self.tokenizer.batch_decode(out_ids.tolist(), skip_special_tokens=True)
            preset_slices[name] = (offset, offset + len(seqs))
            offset += len(seqs)
            all_seqs.extend(seqs)

        raw = evaluator(all_seqs)
        val_logs = {}
        print("\n== Pareto Frontier Validation (All Presets) ==")
        for name, (s_idx, e_idx) in preset_slices.items():
            v_idx = [i for i in range(s_idx, e_idx) if raw["format_reward"][i] >= 1.0 and len(all_seqs[i]) == target_len]
            if not v_idx:
                continue
            bn = sum(raw["tfr1_brain_enr_norm"][i] for i in v_idx) / len(v_idx)
            ba = sum(raw["tfr1_brain_enr_absolute"][i] for i in v_idx) / len(v_idx)
            dl = sum(raw["de_liver_raw"][i] for i in v_idx) / len(v_idx)
            ht = sum(raw["htfr1_specificity_raw"][i] for i in v_idx) / len(v_idx)
            mt = sum(raw["mtfr1_specificity_raw"][i] for i in v_idx) / len(v_idx)
            ft = sum(raw["fitness_absolute"][i] for i in v_idx) / len(v_idx)
            print(
                f"  [{name:22s}] N={len(v_idx):3d}/{e_idx-s_idx} | "
                f"brain_norm={bn:+.3f} (abs={ba:+.3f}) | de_liver={dl:+.3f} | "
                f"htfr1={ht:+.3f} | mtfr1={mt:+.3f} | fitness={ft:+.3f}"
            )
            val_logs[f"val_{name}/brain_norm"] = bn
            val_logs[f"val_{name}/de_liver"] = dl
            val_logs[f"val_{name}/htfr1_spec"] = ht
            val_logs[f"val_{name}/mtfr1_spec"] = mt
            val_logs[f"val_{name}/fitness"] = ft

        # 以 balanced_pareto 与 all_high_strict 的均衡综合分作为最优模型判据
        bal_score = (
            val_logs.get("val_balanced_pareto/brain_norm", -5.0)
            + val_logs.get("val_balanced_pareto/de_liver", -5.0)
            + 0.5 * val_logs.get("val_balanced_pareto/htfr1_spec", -5.0)
            + 0.5 * val_logs.get("val_balanced_pareto/mtfr1_spec", -5.0)
            + 0.5 * val_logs.get("val_balanced_pareto/fitness", -5.0)
        )
        val_logs["val/balanced_pareto_sum"] = bal_score
        return val_logs, bal_score

    def train(
        self,
        evaluator: AAVRewardEvaluator,
        all_prompts: List[str],
        num_iterations: int = 300,
        prompt_sample_size: int = 4,
        validate_freq: int = 10,
        target_len: int = 48,
    ):
        env = LlmProteinEnv(tokenizer=self.tokenizer, max_seq_len=self.max_seq_len, reward_fn=evaluator)
        rng = random.Random(42)
        val_prompts = rng.sample(all_prompts, min(4, len(all_prompts)))
        best_bal_score = -float("inf")

        try:
            for iteration in range(1, num_iterations + 1):
                prog = min(1.0, (iteration - 1) / max(1, self.step_annealing - 1))
                self.current_temperature = self.t_start - prog * (self.t_start - self.t_end)
                print(f"\n======== Online Pareto Iteration {iteration}/{num_iterations} [Temp: {self.current_temperature:.4f}] ========")

                prompts_batch = rng.sample(all_prompts, min(prompt_sample_size, len(all_prompts)))
                pref_vectors = [sample_preference_vector(rng) for _ in prompts_batch]
                buffer, train_stats = self.rollout(env, prompts_batch, pref_vectors, iteration=iteration)
                opt_stats = self.optimize(buffer)

                log_payload = {**opt_stats, **train_stats, "opt/temperature": self.current_temperature, "primary/candidates_count": float(len(self._seen_candidates))}

                if iteration % validate_freq == 0:
                    val_logs, bal_score = self.validate_pareto_presets(evaluator, val_prompts, n_per_preset=128, target_len=target_len)
                    log_payload.update(val_logs)
                    if bal_score > best_bal_score:
                        best_bal_score = bal_score
                        best_path = self.save_dir / f"best_pareto_online_iter_{iteration}_bal_{bal_score:.4f}.pth"
                        torch.save(self.actor.state_dict(), best_path)
                        torch.save(self.actor.state_dict(), self.save_dir / "pareto_student_online_best.pth")
                        print(f"-> 🌟 New Best Online Pareto Student (balanced_sum={bal_score:.4f})! Saved.")

                self._metrics_rows.append({"iteration": iteration, **log_payload})
                if iteration % validate_freq == 0:
                    pd.DataFrame(self._metrics_rows).to_csv(self.save_dir / "online_metrics_history.csv", index=False)
                try:
                    swanlab.log(log_payload, step=iteration)
                except Exception as e:
                    print(f"⚠️ SwanLab log warning: {e}")

        except KeyboardInterrupt:
            print("\n⚠️ Interrupted! Saving current online student...")
            torch.save(self.actor.state_dict(), self.save_dir / "pareto_student_online_interrupted.pth")

        torch.save(self.actor.state_dict(), self.save_dir / "pareto_student_online_final.pth")
        if self._metrics_rows:
            pd.DataFrame(self._metrics_rows).to_csv(self.save_dir / "online_metrics_history.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student_dir", type=str, default="tasks/design_AAV/result/exps/MultiTeacher_Trio_LoRA_len48_v2/pareto_student")
    parser.add_argument("--student_ckpt", type=str, default="", help="留空自动加载 pareto_student_best.pth 或 pareto_student_ep3.pth")
    parser.add_argument("--save_dir", type=str, default="tasks/design_AAV/result/exps/MultiTeacher_Trio_LoRA_len48_v2/online_pareto_gdpo")
    parser.add_argument("--swanlab_project", type=str, default="AAV_RL_GDPO_TFR1_multiple_teacher_OPD")
    parser.add_argument("--num_iterations", type=int, default=300)
    parser.add_argument("--validate_freq", type=int, default=10)
    parser.add_argument("--prompt_sample_size", type=int, default=4)
    parser.add_argument("--n_rollout", type=int, default=96)
    parser.add_argument("--mini_batch_size", type=int, default=256)
    parser.add_argument("--predict_batch_size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--chebyshev_coef", type=float, default=0.25)
    parser.add_argument("--target_len", type=int, default=48)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--vocab_path", type=str, default="./GPTModel/vocab.json")
    parser.add_argument("--prompt_file", type=str, default="/home/yyb/python_code/RLCode/aav_prompts_588tfr1.json")
    parser.add_argument("--train_csv", type=str, default="/home/yyb/python_code/RLCode/src/588_aa_sequences_for_sft.csv")
    parser.add_argument("--trio_lora_dir", type=str, default="/home/yyb/python_code/DualLoRA/curriculum_learning_DualLoRA/model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit")
    args = parser.parse_args()

    student_dir = Path(args.student_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(student_dir / "model_config.json", "r", encoding="utf-8") as f:
        cfg = GPTConfig.from_dict(json.load(f))
    with open(save_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=4)

    if args.student_ckpt:
        init_ckpt = Path(args.student_ckpt)
    elif (student_dir / "pareto_student_best.pth").exists():
        init_ckpt = student_dir / "pareto_student_best.pth"
    elif (student_dir / "pareto_student_ep3.pth").exists():
        init_ckpt = student_dir / "pareto_student_ep3.pth"
    else:
        init_ckpt = student_dir / "pareto_student_final.pth"
    print(f"📦 Initializing Online Pareto Student from: {init_ckpt}")

    tokenizer = AminoAcidTokenizer(vocab_path=args.vocab_path)
    student = ParetoStudentGPT(cfg, num_objectives=len(OBJECTIVES))
    student.load_state_dict(torch.load(init_ckpt, map_location="cpu"), strict=True)

    swanlab.init(
        project=args.swanlab_project,
        experiment_name=f"Online_Pareto_GDPO_len{args.target_len}",
        config=vars(args),
        logdir=str(save_dir),
    )

    evaluator = AAVRewardEvaluator(
        checkpoint_dir=args.trio_lora_dir,
        device=args.device,
        train_csv_path=args.train_csv,
        target_len=args.target_len,
        max_len=70,
        predict_batch_size=args.predict_batch_size,
        active_roles=("pulldown", "liver", "brain"),
        seeds_per_role={"pulldown": 5, "liver": 5, "brain": 5},
        merge_lora=True,
        brain_use_norm_space=True,
        use_lcb=True,
        lcb_beta_htfr1=0.5,
        lcb_beta_mtfr1=0.5,
        lcb_beta_liver=0.5,
        lcb_beta_brain=0.5,
        lcb_beta_fitness=0.5,
        fitness_min_threshold=-2.5,
    )

    with open(args.prompt_file, "r", encoding="utf-8") as f:
        all_prompts = json.load(f)

    agent = OnlineParetoGDPOAgent(
        student=student,
        tokenizer=tokenizer,
        save_dir=save_dir,
        max_seq_len=args.target_len + 16,
        lr=args.lr,
        n_rollout=args.n_rollout,
        mini_batch_size=args.mini_batch_size,
        chebyshev_coef=args.chebyshev_coef,
        device=args.device,
    )
    agent.train(
        evaluator=evaluator,
        all_prompts=all_prompts,
        num_iterations=args.num_iterations,
        prompt_sample_size=args.prompt_sample_size,
        validate_freq=args.validate_freq,
        target_len=args.target_len,
    )
    swanlab.finish()


if __name__ == "__main__":
    main()

# gdpo_trainer_yyb1_Trio_LoRA
import json
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple, Optional, Any, Dict
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence
from copy import deepcopy
from tqdm import tqdm
import random
from pathlib import Path
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from GPTModel.GPT_yyb import GPTModel
from GPTModel.load_data import AminoAcidTokenizer
from .env import LlmProteinEnv

KVCache = Optional[List[Dict[str, torch.Tensor]]]
BufferItem = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
BufferType = List[BufferItem]


class SequenceCollector:
    def __init__(
        self,
        save_dir: Path,
        max_memory: int = 500000,
        score_key: str = "tfr1_brain_enr_norm",
        min_score_threshold: float = 0.5,
        min_fitness_abs: Optional[float] = None,
    ):
        self.save_dir = Path(save_dir)
        self.max_memory = max_memory
        self.score_key = score_key
        self.min_score_threshold = min_score_threshold
        self.min_fitness_abs = min_fitness_abs
        self.buffer: List[Dict] = []
        self._seen_seqs: set = set()

        self.exp_name = self.save_dir.name
        self.csv_path = self.save_dir / f"{self.exp_name}_collected_high_score_sequences.csv"
        self._total_collected = 0
        self._dirty = False

    def collect(self, seqs: List[str], rewards_dict: Dict[str, List[float]],
                iteration: int, min_format_score: float = 1.0) -> int:
        n = len(seqs)
        format_scores = rewards_dict.get('format_reward', [0.0] * n)
        target_scores = rewards_dict.get(self.score_key, rewards_dict.get('transduction', [0.0] * n))
        fit_scores = rewards_dict.get('fitness_absolute')

        new_count = 0
        for i in range(n):
            if format_scores[i] < min_format_score:
                continue

            if self.min_fitness_abs is not None and fit_scores is not None and i < len(fit_scores):
                f_val = fit_scores[i]
                if torch.is_tensor(f_val):
                    f_val = f_val.item()
                if float(f_val) < self.min_fitness_abs:
                    continue

            t_score = target_scores[i] if i < len(target_scores) else 0.0
            if torch.is_tensor(t_score):
                t_score = t_score.item()

            if float(t_score) <= self.min_score_threshold:
                continue

            seq = seqs[i].strip().upper()
            if not seq or seq in self._seen_seqs:
                continue

            record = {
                'sequence': seq,
                'iteration': iteration,
                'format_reward': float(format_scores[i]),
            }
            collect_keys = [
                'transduction', 'htfr1_specificity', 'mtfr1_specificity',
                'de_liver', 'fitness_gate', 'train_novelty_dist', 'diversity', 'inbatch_diversity',
                'htfr1_specificity_raw', 'mtfr1_specificity_raw', 'de_liver_raw',
                'htfr1_absolute', 'mtfr1_absolute', 'hufc_absolute', 'fitness_absolute', 'fitness_absolute_std',
                'tfr1_brain_enr_norm', 'tfr1_brain_enr_norm_std',
                'tfr1_brain_enr_absolute', 'liver_enr_absolute',
                'htfr1_specificity_std', 'mtfr1_specificity_std', 'de_liver_std',
                'tfr1_brain_enr_std', 'liver_enr_std',
            ]
            for key in collect_keys:
                if key in rewards_dict and i < len(rewards_dict[key]):
                    val = rewards_dict[key][i]
                    if torch.is_tensor(val):
                        val = val.item()
                    record[key] = float(val)

            self.buffer.append(record)
            self._seen_seqs.add(seq)
            new_count += 1

        if len(self.buffer) > self.max_memory:
            self.buffer.sort(key=lambda x: x.get(self.score_key, 0.0), reverse=True)
            removed = self.buffer[self.max_memory:]
            self.buffer = self.buffer[:self.max_memory]
            for r in removed:
                self._seen_seqs.discard(r['sequence'])

        if new_count > 0:
            self._dirty = True
        self._total_collected += new_count
        return new_count

    def flush(self, force: bool = False) -> int:
        if not self.buffer or (not self._dirty and not force):
            return 0

        import pandas as pd
        df_new = pd.DataFrame(self.buffer)
        if self.csv_path.exists():
            try:
                df_existing = pd.read_csv(self.csv_path)
                df_combined = pd.concat([df_existing, df_new], ignore_index=True).drop_duplicates(subset='sequence', keep='first')
            except Exception:
                df_combined = df_new.drop_duplicates(subset='sequence', keep='first')
        else:
            df_combined = df_new.drop_duplicates(subset='sequence', keep='first')

        if self.score_key in df_combined.columns:
            df_combined = df_combined.sort_values(self.score_key, ascending=False)

        df_combined.to_csv(self.csv_path, index=False)
        self._dirty = False
        total = len(df_combined)
        print(f"[📁 SequenceCollector] Flushed → {self.csv_path.name}")
        print(f"   Total unique seqs ({self.score_key}>{self.min_score_threshold}, fit>={self.min_fitness_abs}): {total} | Session collected: {self._total_collected}")
        if self.score_key in df_combined.columns and total > 0:
            top5 = df_combined[self.score_key].head(5).tolist()
            print(f"   Top-5 {self.score_key}: {[f'{v:.3f}' for v in top5]}")
        return total

    @property
    def total_collected(self) -> int:
        return self._total_collected


def _summarize_rewards_telemetry(rewards_dict: Dict[str, List[float]], obj_name: str, prefix: str) -> Dict[str, float]:
    fmt = rewards_dict.get("format_reward", [])
    n = len(fmt)
    if n == 0:
        return {}
    valid_idx = [i for i, r in enumerate(fmt) if r >= 1.0]
    n_valid = len(valid_idx)
    inbatch_div = rewards_dict.get("inbatch_diversity", [])
    dups = sum(1 for i in valid_idx if i < len(inbatch_div) and inbatch_div[i] < 0)

    def _mean(key: str, default: float = 0.0) -> float:
        vals = rewards_dict.get(key)
        if not vals or n_valid == 0:
            return default
        sub = [float(vals[i]) for i in valid_idx if i < len(vals)]
        return sum(sub) / len(sub) if sub else default

    def _max(key: str, default: float = 0.0) -> float:
        vals = rewards_dict.get(key)
        if not vals or n_valid == 0:
            return default
        sub = [float(vals[i]) for i in valid_idx if i < len(vals)]
        return max(sub) if sub else default

    out = {
        f"{prefix}/valid_rate": n_valid / n,
        f"{prefix}/valid_count": float(n_valid),
        f"{prefix}/dups_count": float(dups),
        f"{prefix}/fitness_abs_mean": _mean("fitness_absolute"),
        f"{prefix}/fitness_gate_mean": _mean("fitness_gate"),
        f"{prefix}/novelty_mean": _mean("train_novelty_dist"),
        f"{prefix}/diversity_mean": _mean("diversity"),
        f"{prefix}/brain_enr_norm_mean": _mean("tfr1_brain_enr_norm"),
        f"{prefix}/brain_enr_norm_max": _max("tfr1_brain_enr_norm"),
        f"{prefix}/brain_enr_abs_mean": _mean("tfr1_brain_enr_absolute"),
        f"{prefix}/brain_transduction_lcb_mean": _mean("transduction"),
        f"{prefix}/brain_epistemic_std_mean": _mean("tfr1_brain_enr_std"),
    }

    if obj_name in ("de_liver", "combined"):
        out.update({
            f"{prefix}/de_liver_raw_mean": _mean("de_liver_raw"),
            f"{prefix}/de_liver_raw_max": _max("de_liver_raw"),
            f"{prefix}/de_liver_lcb_mean": _mean("de_liver"),
            f"{prefix}/liver_enr_abs_mean": _mean("liver_enr_absolute"),
            f"{prefix}/de_liver_epistemic_std_mean": _mean("de_liver_std"),
        })
    if obj_name in ("htfr1", "combined"):
        out.update({
            f"{prefix}/htfr1_spec_raw_mean": _mean("htfr1_specificity_raw"),
            f"{prefix}/htfr1_spec_raw_max": _max("htfr1_specificity_raw"),
            f"{prefix}/htfr1_spec_lcb_mean": _mean("htfr1_specificity"),
            f"{prefix}/htfr1_abs_mean": _mean("htfr1_absolute"),
            f"{prefix}/hufc_abs_mean": _mean("hufc_absolute"),
            f"{prefix}/htfr1_epistemic_std_mean": _mean("htfr1_specificity_std"),
        })
    if obj_name in ("mtfr1", "combined"):
        out.update({
            f"{prefix}/mtfr1_spec_raw_mean": _mean("mtfr1_specificity_raw"),
            f"{prefix}/mtfr1_spec_raw_max": _max("mtfr1_specificity_raw"),
            f"{prefix}/mtfr1_spec_lcb_mean": _mean("mtfr1_specificity"),
            f"{prefix}/mtfr1_abs_mean": _mean("mtfr1_absolute"),
            f"{prefix}/hufc_abs_mean": _mean("hufc_absolute"),
            f"{prefix}/mtfr1_epistemic_std_mean": _mean("mtfr1_specificity_std"),
        })
    if obj_name in ("fitness", "combined"):
        out.update({
            f"{prefix}/fitness_abs_max": _max("fitness_absolute"),
            f"{prefix}/fitness_lcb_mean": _mean("fitness_reward"),
            f"{prefix}/fitness_epistemic_std_mean": _mean("fitness_absolute_std"),
        })

    primary_map = {
        "brain": ("tfr1_brain_enr_norm", "tfr1_brain_enr_norm_std"),
        "de_liver": ("de_liver_raw", "de_liver_std"),
        "htfr1": ("htfr1_specificity_raw", "htfr1_specificity_std"),
        "mtfr1": ("mtfr1_specificity_raw", "mtfr1_specificity_std"),
        "fitness": ("fitness_absolute", "fitness_absolute_std"),
        "combined": ("tfr1_brain_enr_norm", "tfr1_brain_enr_norm_std"),
    }
    p_key, u_key = primary_map.get(obj_name, ("tfr1_brain_enr_norm", "tfr1_brain_enr_norm_std"))
    out[f"{prefix}/primary_score_mean"] = _mean(p_key)
    out[f"{prefix}/primary_score_max"] = _max(p_key)
    out[f"{prefix}/primary_uncertainty_mean"] = _mean(u_key)
    return out


class GDPOAgent:
    def __init__(
        self,
        actor_critic_model: GPTModel,
        max_seq_len: int,
        tokenizer: AminoAcidTokenizer,
        save_dir: str,
        reward_weights: Dict[str, float],
        objective_name: str = "combined",
        lr: float = 1e-6,
        clip_epsilon: float = 0.15,
        kl_beta: float = 0.05,
        max_kl_beta: float = 0.20,
        min_kl_beta: float = 0.01,
        n_rollout: int = 16,
        device: Optional[str] = None,
        grpo_epochs: int = 2,
        mini_batch_size: int = 256,
        rollout_batch_size: int = 1,
        n_prompts_valid: int = 4,
        metric_track: str = "fitness",
        t_start: float = 1.15,
        t_end: float = 0.95,
        step_annealing: int = 500,
        entropy_coef: float = 0.0002,
        target_kl: float = 0.06,
        adv_clip: float = 3.0,
        collector_max_memory: int = 50000,
        collector_score_key: str = "tfr1_brain_enr_norm",
        collector_min_transduction: float = 0.5,
        collector_min_fitness_abs: Optional[float] = None,
        collect_in_rollout: bool = True,
        swanlab_prefix: str = "",
        swanlab_step_offset: int = 0,
        early_stop_patience: int = 8,
        early_stop_min_delta: float = 0.02,
        early_stop_min_iters: int = 25,
        min_entropy_stop: float = 0.25,
        min_diversity_stop: float = 0.80,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self.objective_name = objective_name
        self.swanlab_prefix = swanlab_prefix
        self.swanlab_step_offset = swanlab_step_offset
        self._swanlab_warned = False

        self.early_stop_patience = early_stop_patience
        self.early_stop_min_delta = early_stop_min_delta
        self.early_stop_min_iters = early_stop_min_iters
        self.min_entropy_stop = min_entropy_stop
        self.min_diversity_stop = min_diversity_stop

        self.actor = actor_critic_model.to(self.device)
        for m in self.actor.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
        self.optimizer = optim.AdamW(self.actor.parameters(), lr=lr, weight_decay=0.01)

        self.ref_model: GPTModel = deepcopy(self.actor).to(device=self.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        self.clip_epsilon = clip_epsilon
        self.kl_beta = kl_beta
        self.max_kl_beta = max_kl_beta
        self.min_kl_beta = min_kl_beta
        self.max_seq_len = max_seq_len
        self.n_rollout = n_rollout
        self.tokenizer = tokenizer
        self.grpo_epochs = grpo_epochs
        self.mini_batch_size = mini_batch_size
        self.rollout_batch_size = rollout_batch_size
        self.n_prompt_valid = n_prompts_valid
        self.metric_track = metric_track
        self.best_metric_val = -float('inf')
        self.t_start = t_start
        self.t_end = t_end
        self.step_annealing = step_annealing
        self.current_temperature = t_start

        self.entropy_coef = entropy_coef
        self.target_kl = target_kl
        self.adv_clip = adv_clip
        self.collect_in_rollout = collect_in_rollout

        self.forbidden_token_ids = [
            tid for tid in (
                self.tokenizer.pad_id,
                self.tokenizer.unk_id,
                self.tokenizer.bos_id,
                self.tokenizer.sep_id,
            ) if tid is not None and tid != self.tokenizer.eos_id
        ]

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_jsonl_path = self.save_dir / "metrics_history.jsonl"
        self.metrics_csv_path = self.save_dir / "metrics_history.csv"
        self._metrics_rows: List[Dict[str, Any]] = []

        self.seq_collector = SequenceCollector(
            save_dir=self.save_dir,
            max_memory=collector_max_memory,
            score_key=collector_score_key,
            min_score_threshold=collector_min_transduction,
            min_fitness_abs=collector_min_fitness_abs,
        )

        if not reward_weights:
            raise ValueError("GDPO requires 'reward_weights' to be a non-empty dictionary.")
        self.reward_weights_map = reward_weights
        self.reward_keys = list(self.reward_weights_map.keys())
        self.reward_weights_tensor = torch.tensor(
            [self.reward_weights_map[k] for k in self.reward_keys],
            dtype=torch.float32, device=self.device
        )

    def _format_swanlab_payload(self, data: Dict[str, Any]) -> Dict[str, Any]:
        clean = {k: float(v) if isinstance(v, (int, float)) else v for k, v in data.items()}
        if not self.swanlab_prefix:
            return clean
        tag = self.swanlab_prefix.rstrip("/")
        wrapped = {}
        for k, v in clean.items():
            wrapped[f"{tag}_{k}"] = v
            if k.startswith(("opt/", "primary/")):
                wrapped[k] = v
        return wrapped

    def _record_metrics(self, data: Dict[str, Any], iteration: int, log_step: int):
        row = {"iteration": iteration, "global_step": log_step, "objective": self.objective_name}
        row.update(data)
        self._metrics_rows.append(row)
        try:
            with open(self.metrics_jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"⚠️ Failed to write metrics_history.jsonl: {e}")

        try:
            import swanlab
            payload = self._format_swanlab_payload(data)
            swanlab.log(payload, step=log_step)
        except Exception as e:
            if not self._swanlab_warned:
                print(f"⚠️ SwanLab log warning at step {log_step}: {e}")
                self._swanlab_warned = True

    def _flush_metrics_csv(self):
        if not self._metrics_rows:
            return
        try:
            import pandas as pd
            pd.DataFrame(self._metrics_rows).to_csv(self.metrics_csv_path, index=False)
        except Exception as e:
            print(f"⚠️ Failed to write metrics_history.csv: {e}")

    def log_metrics(self, total_loss, surrogate_loss, mean_kl, entropy, perplexity, kl_beta):
        print(
            f"| Loss:{total_loss:.4f} | Surr:{surrogate_loss:.4f}  "
            f"| KL:{mean_kl:.4f} (beta:{kl_beta:.4f}) | Ent:{entropy:.4f} | PPL:{perplexity:.4f} "
        )

    def _mask_forbidden_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.forbidden_token_ids:
            return logits
        masked = logits.clone()
        masked[:, self.forbidden_token_ids] = float('-inf')
        return masked

    def _batch_step_sampling(self, model, inputs, attention_mask, cache, temperature=1.0):
        model.eval()
        inputs["input_ids"] = inputs["input_ids"].to(device=self.device)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
            logits, next_cache = model(**inputs, attention_mask=attention_mask, past_key_values=cache, use_cache=True)
        logits_t = self._mask_forbidden_logits(logits[:, -1, :].float())
        temp_clamped = max(temperature, 1e-4)
        actions = model._sample_next_token(logits_t, temperature=temp_clamped, top_k=50).squeeze(dim=-1)
        dist_t1 = Categorical(logits=logits_t)
        log_probs = dist_t1.log_prob(actions)
        return actions, log_probs, next_cache

    @torch.no_grad()
    def rollout(self, env: LlmProteinEnv, prompts: List[str], iteration: int = 0) -> Tuple[BufferType, Dict[str, float], Dict[str, float]]:
        pending_chunks = []
        all_decoded_seqs = []
        orig_reward_fn = env.reward_fn

        iterator = range(0, len(prompts), self.rollout_batch_size)
        try:
            env.reward_fn = lambda seqs: None
            for i in tqdm(iterator, desc="Rollout Gen...", leave=False):
                batch_prompts_raw = prompts[i: i + self.rollout_batch_size]
                current_bs = len(batch_prompts_raw)
                expanded_prompts = []
                for p in batch_prompts_raw:
                    expanded_prompts.extend([p] * self.n_rollout)

                inputs = self.tokenizer.batch_encode(expanded_prompts, add_special_tokens=False, return_tensors="pt")
                initial_input_ids = inputs["input_ids"].to(self.device)
                running_mask = inputs["attention_mask"].to(self.device).bool()
                B_total, L_prompt = initial_input_ids.shape
                prompt_lengths = torch.full((B_total,), L_prompt, dtype=torch.long, device=self.device)

                current_ids = env.reset(initial_input_ids)
                done_scalar = False
                log_probs_list = []

                self.actor.eval()
                with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
                    logits_prompt, cache = self.actor.forward(
                        input_ids=initial_input_ids, attention_mask=running_mask, use_cache=True
                    )
                logits_t = self._mask_forbidden_logits(logits_prompt[:, -1, :].float())
                temp_clamped = max(self.current_temperature, 1e-4)
                action = self.actor._sample_next_token(logits_t, temperature=temp_clamped, top_k=50).squeeze(dim=-1)
                policy_dist_t1 = Categorical(logits=logits_t)
                log_prob = policy_dist_t1.log_prob(action)
                log_probs_list.append(log_prob)

                current_ids, _, done_scalar, info = env.step(action)

                while not done_scalar and current_ids.size(1) < self.max_seq_len:
                    step_input_ids = action.unsqueeze(1).to(self.device)
                    running_mask = torch.cat([running_mask, (~env.is_done).unsqueeze(1)], dim=1)
                    action, log_prob, cache = self._batch_step_sampling(
                        self.actor, {"input_ids": step_input_ids}, running_mask, cache, self.current_temperature
                    )
                    is_done_tensor = env.is_done
                    log_prob = log_prob.masked_fill(is_done_tensor, 0.0)
                    action = action.masked_fill(is_done_tensor, self.tokenizer.pad_id)
                    log_probs_list.append(log_prob)
                    current_ids, _, done_scalar, info = env.step(action)

                del cache, logits_prompt, logits_t, initial_input_ids, running_mask

                all_log_probs_b_t = torch.stack(log_probs_list, dim=0).transpose(0, 1).cpu()
                final_ids_b_l = env._encode_state().cpu()
                seqs_chunk = info.get('final_sequence', [])
                all_decoded_seqs.extend(seqs_chunk)
                pending_chunks.append((current_bs, final_ids_b_l, all_log_probs_b_t, prompt_lengths.cpu()))
        finally:
            env.reward_fn = orig_reward_fn

        instant_reward = env.reward_fn(all_decoded_seqs)
        if self.collect_in_rollout and hasattr(self, 'seq_collector') and isinstance(instant_reward, dict):
            self.seq_collector.collect(all_decoded_seqs, instant_reward, iteration=iteration)

        telemetry = _summarize_rewards_telemetry(instant_reward, self.objective_name, prefix="train") if isinstance(instant_reward, dict) else {}

        all_buffer_data = []
        pre_bn_chunks = []
        total_weighted_rewards = 0.0
        total_samples = 0
        component_sums = {k: 0.0 for k in self.reward_keys}

        offset = 0
        for current_bs, final_ids_b_l, all_log_probs_b_t, prompt_lengths in pending_chunks:
            B_total = final_ids_b_l.size(0)
            reward_columns = [
                torch.tensor(instant_reward[key][offset:offset + B_total], dtype=torch.float32, device=self.device)
                for key in self.reward_keys
            ]
            offset += B_total
            rewards_per_func = torch.nan_to_num(torch.stack(reward_columns, dim=1))

            all_reward_advantage = []
            for r_idx in range(len(self.reward_keys)):
                reward_i = rewards_per_func[:, r_idx]
                reward_i_grouped = reward_i.view(current_bs, self.n_rollout)
                mean_grouped = reward_i_grouped.mean(dim=1, keepdim=True)
                std_grouped = reward_i_grouped.std(dim=1, keepdim=True)
                adv_i = (reward_i_grouped - mean_grouped.expand_as(reward_i_grouped)) / (std_grouped.expand_as(reward_i_grouped) + 1e-4)
                all_reward_advantage.append(adv_i.reshape(-1))

            combined_reward_advantage = torch.stack(all_reward_advantage, dim=1)
            pre_bn_adv = (combined_reward_advantage * self.reward_weights_tensor.unsqueeze(0)).nansum(dim=1)
            pre_bn_chunks.append(pre_bn_adv)

            weighted_raw_rewards = (rewards_per_func * self.reward_weights_tensor.unsqueeze(0)).sum(dim=1)
            total_weighted_rewards += weighted_raw_rewards.sum().item()
            for r_idx, key in enumerate(self.reward_keys):
                component_sums[key] += rewards_per_func[:, r_idx].sum().item()
            total_samples += B_total

        all_pre_bn = torch.cat(pre_bn_chunks, dim=0)
        final_advantages = (all_pre_bn - all_pre_bn.mean()) / (all_pre_bn.std() + 1e-4)
        final_advantages = torch.clamp(final_advantages, -self.adv_clip, self.adv_clip).cpu()

        adv_offset = 0
        for _, final_ids_b_l, all_log_probs_b_t, prompt_lengths in pending_chunks:
            B_total = final_ids_b_l.size(0)
            for idx in range(B_total):
                all_buffer_data.append((
                    final_ids_b_l[idx],
                    all_log_probs_b_t[idx],
                    final_advantages[adv_offset + idx],
                    prompt_lengths[idx]
                ))
            adv_offset += B_total

        metrics = {"avg_reward": total_weighted_rewards / total_samples if total_samples > 0 else 0.0}
        for key in self.reward_keys:
            metrics[key] = component_sums[key] / total_samples if total_samples > 0 else 0.0

        return all_buffer_data, metrics, telemetry

    @torch.no_grad()
    def _precompute_ref_token_logps(self, input_ids_padded: torch.Tensor) -> torch.Tensor:
        self.ref_model.eval()
        N, _ = input_ids_padded.shape
        ref_logps = []
        for start in range(0, N, self.mini_batch_size):
            batch_ids = input_ids_padded[start:start + self.mini_batch_size].to(self.device)
            inputs_ref = batch_ids[:, :-1].contiguous()
            targets_ref = batch_ids[:, 1:].contiguous()
            attn_mask_ref = (inputs_ref != self.tokenizer.pad_id)
            with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
                logits_ref, _ = self.ref_model(input_ids=inputs_ref, attention_mask=attn_mask_ref, use_cache=False)
            logits_ref_f = logits_ref.float()
            if self.forbidden_token_ids:
                logits_ref_f = logits_ref_f.clone()
                logits_ref_f[:, :, self.forbidden_token_ids] = float('-inf')
            log_probs_ref_all = F.log_softmax(logits_ref_f, dim=-1)
            token_logp_ref = log_probs_ref_all.gather(-1, targets_ref.unsqueeze(-1)).squeeze(-1)
            valid_target_mask = (targets_ref != self.tokenizer.pad_id)
            token_logp_ref = torch.where(valid_target_mask, token_logp_ref, torch.zeros_like(token_logp_ref))
            token_logp_ref = torch.nan_to_num(token_logp_ref, nan=0.0, posinf=0.0, neginf=-30.0)
            ref_logps.append(token_logp_ref.cpu())
            del logits_ref, logits_ref_f, log_probs_ref_all
        return torch.cat(ref_logps, dim=0)

    def optimize(self, buffer: BufferType) -> Tuple[float, Dict[str, float]]:
        if not buffer:
            return 0.0, {}

        final_ids_list, old_log_probs_list, advantages_list, prompt_lens_list = zip(*buffer)
        input_ids_padded = pad_sequence(final_ids_list, batch_first=True, padding_value=self.tokenizer.pad_id, padding_side='right')
        old_log_probs_padded = pad_sequence(old_log_probs_list, batch_first=True, padding_value=0.0, padding_side='right')
        advantages = torch.stack(advantages_list)
        prompt_lengths = torch.stack(prompt_lens_list)

        ref_token_logps_all = self._precompute_ref_token_logps(input_ids_padded)

        dataset = TensorDataset(input_ids_padded, old_log_probs_padded, ref_token_logps_all, advantages, prompt_lengths)
        dataloader = DataLoader(dataset, batch_size=self.mini_batch_size, shuffle=True)

        self.actor.train()
        track_loss, track_surr, track_kl, track_ent, track_ppl = [], [], [], [], []

        for epoch in range(self.grpo_epochs):
            for batch in dataloader:
                input_ids, old_log_probs, token_logp_ref, advantages_batch, prompt_len_batch = [t.to(self.device) for t in batch]
                B_batch, L_total = input_ids.shape
                targets = input_ids[:, 1:].contiguous()
                inputs_actor = input_ids[:, :-1].contiguous()
                attn_mask_actor = (inputs_actor != self.tokenizer.pad_id)

                with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
                    logits_new, _ = self.actor(input_ids=inputs_actor, attention_mask=attn_mask_actor, use_cache=False)

                non_pad_mask = (targets != self.tokenizer.pad_id)
                sequence_indices = torch.arange(L_total - 1, device=self.device).unsqueeze(0).expand(B_batch, -1)
                non_prompt_mask = (sequence_indices >= (prompt_len_batch.unsqueeze(1) - 1))
                final_mask = non_pad_mask & non_prompt_mask
                final_mask_f = final_mask.float()
                total_valid_tokens = final_mask_f.sum().clamp(min=1e-8)

                logits_new_f = logits_new.float()
                if self.forbidden_token_ids:
                    logits_new_f = logits_new_f.clone()
                    logits_new_f[:, :, self.forbidden_token_ids] = float('-inf')

                log_probs_new_all = F.log_softmax(logits_new_f, dim=-1)
                token_logp_new_raw = log_probs_new_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

                safe_logp_new = torch.where(final_mask, token_logp_new_raw, torch.zeros_like(token_logp_new_raw)).clamp(min=-30.0, max=0.0)
                safe_logp_ref = torch.where(final_mask, token_logp_ref, torch.zeros_like(token_logp_ref)).clamp(min=-30.0, max=0.0)

                aligned_old_logp = torch.zeros_like(safe_logp_new)
                gen_len = old_log_probs.size(1)
                for b in range(B_batch):
                    p_start = int(prompt_len_batch[b].item()) - 1
                    copy_len = min(gen_len, (L_total - 1) - p_start)
                    if copy_len > 0:
                        aligned_old_logp[b, p_start:p_start + copy_len] = old_log_probs[b, :copy_len]
                aligned_old_logp = torch.where(final_mask, aligned_old_logp, torch.zeros_like(aligned_old_logp)).clamp(min=-30.0, max=0.0)

                log_ratio_tok = (safe_logp_new - aligned_old_logp).clamp(min=-10.0, max=10.0)
                ratio_tok = torch.exp(log_ratio_tok)
                adv_tok = advantages_batch.unsqueeze(1)

                pg_loss1 = -adv_tok * ratio_tok
                pg_loss2 = -adv_tok * torch.clamp(ratio_tok, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                pg_loss = torch.max(pg_loss1, pg_loss2)
                pg_loss = torch.where(adv_tok < 0, torch.min(pg_loss, -3.0 * adv_tok), pg_loss)
                surrogate_loss = (pg_loss * final_mask_f).sum() / total_valid_tokens

                log_ratio_kl = (safe_logp_ref - safe_logp_new).clamp(min=-6.0, max=6.0)
                token_kl = (torch.exp(log_ratio_kl) - log_ratio_kl - 1.0).clamp(min=0.0)
                mean_kl_divergence = (token_kl * final_mask_f).sum() / total_valid_tokens
                kl_penalty = self.kl_beta * mean_kl_divergence

                probs_new_all = torch.exp(log_probs_new_all)
                log_probs_safe = torch.where(torch.isfinite(log_probs_new_all), log_probs_new_all, torch.zeros_like(log_probs_new_all))
                entropy_per_token = -(probs_new_all * log_probs_safe).sum(dim=-1)
                mean_entropy = (entropy_per_token * final_mask_f).sum() / total_valid_tokens

                total_loss = surrogate_loss + kl_penalty - (self.entropy_coef * mean_entropy)

                self.optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)

                for param in self.actor.parameters():
                    if param.grad is not None:
                        param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=1.0, neginf=-1.0)

                self.optimizer.step()

                with torch.no_grad():
                    neg_log_lik = -(safe_logp_new * final_mask_f).sum() / total_valid_tokens
                    perplexity = torch.exp(neg_log_lik.clamp(max=20.0))
                    self.log_metrics(
                        total_loss.item(), surrogate_loss.item(),
                        mean_kl_divergence.item(), mean_entropy.item(),
                        perplexity.item(), self.kl_beta
                    )

                track_loss.append(total_loss.item())
                track_surr.append(surrogate_loss.item())
                track_kl.append(mean_kl_divergence.item())
                track_ent.append(mean_entropy.item())
                track_ppl.append(perplexity.item())

                del logits_new, logits_new_f, log_probs_new_all, probs_new_all

            epoch_mean_kl = sum(track_kl[-len(dataloader):]) / len(dataloader)
            if epoch_mean_kl > self.target_kl * 1.5:
                self.kl_beta = min(self.max_kl_beta, self.kl_beta * 1.15)
            elif epoch_mean_kl < self.target_kl / 1.5:
                self.kl_beta = max(self.min_kl_beta, self.kl_beta / 1.1)

        metrics_dict = {
            "loss": sum(track_loss) / len(track_loss),
            "surrogate_loss": sum(track_surr) / len(track_surr),
            "kl_divergence": sum(track_kl) / len(track_kl),
            "entropy": sum(track_ent) / len(track_ent),
            "perplexity": sum(track_ppl) / len(track_ppl),
            "kl_beta": self.kl_beta,
        }
        return metrics_dict["loss"], metrics_dict

    @torch.no_grad()
    def validate(self, env: LlmProteinEnv, prompts: List[str],
                 iteration: int = 0) -> Tuple[Dict[str, float], Dict[str, float]]:
        self.actor.eval()
        val_batch_size = self.rollout_batch_size
        all_seqs = []

        for i in tqdm(range(0, len(prompts), val_batch_size), desc="Validation Gen"):
            batch_prompts = prompts[i: i + val_batch_size]
            val_prompts_expanded = []
            for p in batch_prompts:
                val_prompts_expanded.extend([p] * self.n_rollout)

            inputs = self.tokenizer.batch_encode(val_prompts_expanded, add_special_tokens=False, return_tensors="pt")
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

            with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
                output_ids = self.actor.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=self.max_seq_len,
                    pad_token_id=self.tokenizer.pad_id,
                    eos_token_id=self.tokenizer.eos_id,
                    top_k=50,
                    temperature=self.t_end,
                    forbidden_token_ids=self.forbidden_token_ids,
                )
            seqs = self.tokenizer.batch_decode(output_ids.tolist(), skip_special_tokens=True)
            all_seqs.extend(seqs)
            del input_ids, attention_mask, output_ids

        rewards_dict = env.reward_fn(all_seqs)

        if hasattr(self, 'seq_collector') and self.seq_collector is not None:
            new_count = self.seq_collector.collect(all_seqs, rewards_dict, iteration=iteration)
            if new_count > 0:
                print(f"   [📁 Collected {new_count} new sequences ({self.seq_collector.score_key}>{self.seq_collector.min_score_threshold}) "
                      f"(total unique: {len(self.seq_collector._seen_seqs)})]")

        telemetry = _summarize_rewards_telemetry(rewards_dict, self.objective_name, prefix="val")

        total_valid_seqs = len(all_seqs)
        batch_weighted_sums = [0.0] * total_valid_seqs
        component_sums = {k: 0.0 for k in self.reward_keys}

        for key, weight in self.reward_weights_map.items():
            if key in rewards_dict:
                values = rewards_dict[key]
                for idx, val in enumerate(values):
                    batch_weighted_sums[idx] += val * weight
                    component_sums[key] += val

        metrics = {"avg_reward": sum(batch_weighted_sums) / len(batch_weighted_sums) if batch_weighted_sums else 0.0}
        for k in self.reward_keys:
            metrics[k] = component_sums[k] / total_valid_seqs if total_valid_seqs > 0 else 0.0

        for rk in ("transduction", "htfr1_absolute", "mtfr1_absolute", "fitness_absolute",
                   "tfr1_brain_enr_std", "de_liver_raw", "htfr1_specificity_raw", "mtfr1_specificity_raw",
                   "tfr1_brain_enr_absolute", "tfr1_brain_enr_norm", "tfr1_brain_enr_norm_std"):
            vals = rewards_dict.get(rk, [])
            metrics[f"{rk}_mean"] = sum(vals) / len(vals) if vals else 0.0
            if rk == "transduction":
                metrics["transduction_max"] = max(vals) if vals else 0.0

        return metrics, telemetry

    def _compute_combined_and_tags(self, val_metrics: Dict[str, float], val_telemetry: Dict[str, float]) -> Tuple[float, str]:
        brain_norm = val_telemetry.get("val/brain_enr_norm_mean", val_metrics.get("tfr1_brain_enr_norm_mean", 0.0))
        brain_abs = val_telemetry.get("val/brain_enr_abs_mean", val_metrics.get("tfr1_brain_enr_absolute_mean", 0.0))
        deliver_raw = val_telemetry.get("val/de_liver_raw_mean", val_metrics.get("de_liver_raw_mean", 0.0))
        ht_raw = val_telemetry.get("val/htfr1_spec_raw_mean", val_metrics.get("htfr1_specificity_raw_mean", 0.0))
        mt_raw = val_telemetry.get("val/mtfr1_spec_raw_mean", val_metrics.get("mtfr1_specificity_raw_mean", 0.0))
        fit_abs = val_telemetry.get("val/fitness_abs_mean", val_metrics.get("fitness_absolute_mean", 0.0))
        div = val_telemetry.get("val/diversity_mean", val_metrics.get("diversity", 0.0))

        if self.objective_name == "brain":
            comb = brain_norm + 0.5 * ht_raw + 0.5 * mt_raw + 0.5 * fit_abs
            tags = f"bnorm_{brain_norm:.4f}_babs_{brain_abs:.4f}_ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
        elif self.objective_name == "de_liver":
            comb = deliver_raw + brain_norm + ht_raw + mt_raw + 0.5 * fit_abs
            tags = f"deliver_{deliver_raw:.4f}_bnorm_{brain_norm:.4f}_babs_{brain_abs:.4f}_ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
        elif self.objective_name == "htfr1":
            comb = ht_raw + mt_raw + brain_norm + 0.5 * fit_abs
            tags = f"ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_bnorm_{brain_norm:.4f}_babs_{brain_abs:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
        elif self.objective_name == "mtfr1":
            comb = mt_raw + ht_raw + brain_norm + 0.5 * fit_abs
            tags = f"mt_{mt_raw:.4f}_ht_{ht_raw:.4f}_bnorm_{brain_norm:.4f}_babs_{brain_abs:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
        elif self.objective_name == "fitness":
            comb = fit_abs + brain_norm + ht_raw + mt_raw
            tags = f"fit_{fit_abs:.4f}_bnorm_{brain_norm:.4f}_babs_{brain_abs:.4f}_ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_div_{div:.4f}"
        else:
            comb = brain_norm + deliver_raw + ht_raw + mt_raw + 0.5 * fit_abs
            tags = f"bnorm_{brain_norm:.4f}_babs_{brain_abs:.4f}_deliver_{deliver_raw:.4f}_ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
        return comb, tags

    def _save_manifest(self, manifest: Dict[str, Any]):
        with open(self.save_dir / "best_ckpt_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=4, ensure_ascii=False)

    def train(self, env: LlmProteinEnv, all_prompts: list[str], num_iterations: int,
              train_prompt_sample_size: int = 512, validate_freq: int = 5):
        print(f"--- GDPO (TriLoRA [{self.objective_name}], BF16={self.use_bf16}) Training Started ---")
        self.best_metric_val = -float('inf')
        best_primary_val = -float('inf')
        best_combined_val = -float('inf')

        # 固定验证 Prompt 集合，消除每次验证抽样带来的评估噪音，保证早停和选模客观
        val_rng = random.Random(42)
        if len(all_prompts) > self.n_prompt_valid:
            fixed_val_prompts = val_rng.sample(all_prompts, self.n_prompt_valid)
        else:
            fixed_val_prompts = list(all_prompts)

        best_for_es = -float('inf')
        no_improve_checks = 0
        manifest: Dict[str, Any] = {
            "objective": self.objective_name,
            "best_target_score": -float('inf'),
            "best_target_ckpt": "",
            "best_combined_score": -float('inf'),
            "best_combined_ckpt": "",
            "best_reward_score": -float('inf'),
            "best_reward_ckpt": "",
            "early_stopped": False,
            "stop_reason": "",
            "stopped_iteration": num_iterations,
        }

        try:
            for iteration in range(1, num_iterations + 1):
                if self.t_start == self.t_end or self.step_annealing <= 1:
                    self.current_temperature = self.t_start
                else:
                    progress = min(1.0, (iteration - 1) / (self.step_annealing - 1))
                    self.current_temperature = self.t_start - progress * (self.t_start - self.t_end)

                print(f"\n======== Iteration {iteration}/{num_iterations} [Temp: {self.current_temperature:.4f}] ========")
                current_prompts = list(all_prompts)
                if len(current_prompts) > train_prompt_sample_size:
                    current_prompts = random.sample(current_prompts, train_prompt_sample_size)
                random.shuffle(current_prompts)

                buffer_data, metrics, train_telemetry = self.rollout(env, current_prompts, iteration=iteration)
                print(f"<- Collection Complete. Buffer Size: {len(buffer_data)}.")
                print("-> Optimizing...")
                avg_loss, opt_metrics = self.optimize(buffer_data)
                print(f"<- Optimization Complete. Loss: {avg_loss:.4f}")

                log_step = self.swanlab_step_offset + iteration
                iter_log = {
                    "opt/loss": opt_metrics["loss"],
                    "opt/surrogate_loss": opt_metrics["surrogate_loss"],
                    "opt/kl_divergence": opt_metrics["kl_divergence"],
                    "opt/kl_beta": opt_metrics["kl_beta"],
                    "opt/entropy": opt_metrics["entropy"],
                    "opt/perplexity": opt_metrics["perplexity"],
                    "opt/temperature": self.current_temperature,
                    "train/avg_weighted_reward": metrics["avg_reward"],
                    "primary/train_score_mean": train_telemetry.get("train/primary_score_mean", 0.0),
                    "primary/train_uncertainty_mean": train_telemetry.get("train/primary_uncertainty_mean", 0.0),
                    "primary/collected_unique_seqs": float(len(self.seq_collector._seen_seqs)),
                }
                iter_log.update(train_telemetry)
                for k in self.reward_keys:
                    iter_log[f"train_shaped_reward/{k}"] = metrics[k]

                should_stop = False
                stop_reason = ""

                if iteration % validate_freq == 0:
                    print("== Validating... ==")
                    val_metrics, val_telemetry = self.validate(env, fixed_val_prompts, iteration=iteration)
                    primary_score = val_telemetry.get("val/primary_score_mean", val_metrics.get("avg_reward", 0.0))
                    current_val = val_metrics.get(self.metric_track, val_metrics.get("avg_reward", 0.0))
                    current_combined, tags = self._compute_combined_and_tags(val_metrics, val_telemetry)
                    val_div = val_telemetry.get("val/diversity_mean", 1.0)

                    print(f"== Validation [{self.objective_name} primary={primary_score:.4f}] | combined={current_combined:.4f} | avg_reward={current_val:.4f} ==")
                    print(f"   -> {tags}")

                    is_best_combined = current_combined > best_combined_val
                    is_best_target = primary_score > best_primary_val
                    is_best_iter = current_val > self.best_metric_val

                    saved_path = None
                    if is_best_combined:
                        saved_path = self.save_dir / f"best_combined_iter_{iteration}_sum_{current_combined:.4f}_{tags}.pth"
                    elif is_best_target:
                        saved_path = self.save_dir / f"best_{self.objective_name}_iter_{iteration}_{tags}.pth"
                    elif is_best_iter:
                        saved_path = self.save_dir / f"iter_{iteration}_reward_{current_val:.4f}_{tags}.pth"

                    if saved_path is not None:
                        torch.save(self.actor.state_dict(), saved_path)
                        print(f"-> Saved [{saved_path.name}]")

                    if is_best_combined:
                        best_combined_val = current_combined
                        manifest["best_combined_score"] = float(current_combined)
                        manifest["best_combined_ckpt"] = str(saved_path)
                    if is_best_target:
                        best_primary_val = primary_score
                        manifest["best_target_score"] = float(primary_score)
                        manifest["best_target_ckpt"] = str(saved_path)
                    if is_best_iter:
                        self.best_metric_val = current_val
                        manifest["best_reward_score"] = float(current_val)
                        manifest["best_reward_ckpt"] = str(saved_path)

                    # 动态早停检查
                    if primary_score > (best_for_es + self.early_stop_min_delta):
                        best_for_es = primary_score
                        no_improve_checks = 0
                    elif iteration >= self.early_stop_min_iters:
                        no_improve_checks += 1
                        print(f"   [⏳ EarlyStop Patience] {no_improve_checks}/{self.early_stop_patience} (best={best_for_es:.4f}, cur={primary_score:.4f})")

                    if iteration >= self.early_stop_min_iters:
                        if self.early_stop_patience > 0 and no_improve_checks >= self.early_stop_patience:
                            should_stop = True
                            stop_reason = f"plateau ({no_improve_checks} checks without +{self.early_stop_min_delta} gain)"
                        elif opt_metrics["entropy"] < self.min_entropy_stop:
                            should_stop = True
                            stop_reason = f"entropy_collapse (ent={opt_metrics['entropy']:.3f} < {self.min_entropy_stop})"
                        elif val_div < self.min_diversity_stop:
                            should_stop = True
                            stop_reason = f"diversity_drop (div={val_div:.3f} < {self.min_diversity_stop})"

                    if saved_path is not None or should_stop:
                        manifest["stopped_iteration"] = iteration
                        if should_stop:
                            manifest["early_stopped"] = True
                            manifest["stop_reason"] = stop_reason
                        self._save_manifest(manifest)

                    if hasattr(self, 'seq_collector') and self.seq_collector is not None:
                        self.seq_collector.flush()

                    iter_log.update({
                        "val/avg_weighted_reward": val_metrics.get("avg_reward", 0.0),
                        "val/combined_score": current_combined,
                        "val/best_primary_score": best_primary_val,
                        "val/early_stop_counter": float(no_improve_checks),
                        "primary/val_score_mean": primary_score,
                        "primary/best_val_score": best_primary_val,
                        "primary/collected_unique_seqs": float(len(self.seq_collector._seen_seqs)),
                    })
                    iter_log.update(val_telemetry)

                self._record_metrics(iter_log, iteration=iteration, log_step=log_step)
                if iteration % validate_freq == 0:
                    self._flush_metrics_csv()

                if should_stop:
                    print(f"\n🛑 [Dynamic Early Stopping] [{self.objective_name}] triggered at Iter {iteration}: {stop_reason}")
                    break

        except KeyboardInterrupt:
            print("\n⚠️ 检测到 Ctrl+C，正在紧急保存当前权重、指标与序列...")
            torch.save(self.actor.state_dict(), self.save_dir / "final_actor_model_interrupted.pth")
            self._flush_metrics_csv()
            if hasattr(self, 'seq_collector') and self.seq_collector is not None:
                self.seq_collector.flush(force=True)
            return

        torch.save(self.actor.state_dict(), self.save_dir / "final_actor_model.pth")
        self._flush_metrics_csv()
        if hasattr(self, 'seq_collector') and self.seq_collector is not None:
            self.seq_collector.flush()

# GPT_Pareto_Student

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from GPTModel.GPT_yyb import GPTConfig, Block


class AdaLNModulator(nn.Module):
    """
    将 K 维偏好权重向量 w 映射为每一层的 (gamma1, beta1, alpha1, gamma2, beta2, alpha2)。
    采用 AdaLN-Zero 零初始化，使得训练第 0 步前向输出与原始 SFT GPT 100% 恒等。
    """
    def __init__(self, num_objectives: int, n_embd: int, cond_hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_objectives, cond_hidden),
            nn.SiLU(),
            nn.Linear(cond_hidden, n_embd * 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, preference_w: torch.Tensor):
        params = self.net(preference_w).unsqueeze(1)  # [B, 1, 6*D]
        return torch.chunk(params, 6, dim=-1)


class ParetoBlock(Block):
    def __init__(self, config: GPTConfig, num_objectives: int):
        super().__init__(config)
        self.ada_ln = AdaLNModulator(num_objectives, config.n_embd)

    def forward(
        self,
        x: torch.Tensor,
        preference_w: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Dict[str, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        g1, b1, a1, g2, b2, a2 = self.ada_ln(preference_w)

        h1 = self.ln_1(x) * (1.0 + g1) + b1
        attn_output, next_kv = self.attn(
            h1, attention_mask=attention_mask, past_key_value=past_key_value, use_cache=use_cache
        )
        # 对预训练残差流使用 (1.0 + a1)，保持第 0 步恒等映射
        x = x + (1.0 + a1) * attn_output

        h2 = self.ln_2(x) * (1.0 + g2) + b2
        x = x + (1.0 + a2) * self.mlp(h2)
        return x, next_kv


class ParetoStudentGPT(nn.Module):
    def __init__(self, config: GPTConfig, num_objectives: int = 5):
        super().__init__()
        self.config = config
        self.num_objectives = num_objectives

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([ParetoBlock(config, num_objectives) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

    def load_from_sft(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
        if list(ckpt.keys())[0].startswith("model."):
            ckpt = {k.replace("model.", "", 1): v for k, v in ckpt.items()}
        missing, unexpected = self.load_state_dict(ckpt, strict=False)
        non_ada_missing = [k for k in missing if "ada_ln" not in k]
        print(f"Loaded SFT base into ParetoStudentGPT. Non-AdaLN missing: {non_ada_missing} | Unexpected: {unexpected}")

    def forward(
        self,
        input_ids: torch.Tensor,
        preference_w: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Dict[str, torch.Tensor]]] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ):
        B, T = input_ids.size()
        if past_key_values is not None:
            assert T == 1, "使用 KV Cache 进行增量解码时，输入序列长度 T 必须为 1。"

        if preference_w.dim() == 1:
            preference_w = preference_w.unsqueeze(0).expand(B, -1)
        elif preference_w.size(0) == 1 and B > 1:
            preference_w = preference_w.expand(B, -1)

        x = self.transformer.wte(input_ids)
        preference_w = preference_w.to(device=x.device, dtype=x.dtype)

        next_key_values = []
        all_hidden_states = () if output_hidden_states else None

        for i, block in enumerate(self.transformer.h):
            pkv = past_key_values[i] if past_key_values is not None else None
            x, next_kv = block(
                x,
                preference_w=preference_w,
                attention_mask=attention_mask,
                past_key_value=pkv,
                use_cache=use_cache,
            )
            if use_cache:
                next_key_values.append(next_kv)

        x = self.transformer.ln_f(x)
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (x,)

        logits = self.lm_head(x)
        if output_hidden_states:
            return logits, (next_key_values if use_cache else None), all_hidden_states
        return logits, (next_key_values if use_cache else None)

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        forbidden_token_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        logits = logits.float()
        if forbidden_token_ids:
            logits = logits.clone()
            logits[:, forbidden_token_ids] = float('-inf')

        if temperature == 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits / temperature
        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')
        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        preference_w: torch.Tensor,
        max_length: int,
        pad_token_id: int,
        eos_token_id: int,
        attention_mask: Optional[torch.Tensor] = None,
        top_k: int = 50,
        temperature: float = 1.0,
        forbidden_token_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        self.eval()
        B, T_prompt = input_ids.size()
        if T_prompt >= max_length:
            return input_ids[:, :max_length]

        output_ids = torch.full((B, max_length), pad_token_id, dtype=torch.long, device=input_ids.device)
        output_ids[:, :T_prompt] = input_ids

        has_pad = (attention_mask is not None) and (not torch.all(attention_mask == 1))
        running_mask = attention_mask.bool() if has_pad else None

        logits_prompt, past_key_values = self.forward(
            input_ids,
            preference_w=preference_w,
            attention_mask=running_mask,
            use_cache=True,
        )
        next_tokens = self._sample_next_token(
            logits_prompt[:, -1, :], temperature, top_k, forbidden_token_ids
        )
        is_eos = (next_tokens == eos_token_id).squeeze(-1)
        unfinished = ~is_eos
        output_ids[:, T_prompt] = next_tokens.squeeze(-1)
        T_current = T_prompt + 1

        while T_current < max_length and unfinished.any():
            if running_mask is not None:
                # 持续向右侧追加当前 token 的有效掩码，确保左填充 <PAD> 在整个解码期间始终被屏蔽
                running_mask = torch.cat(
                    [running_mask, torch.ones((B, 1), dtype=torch.bool, device=input_ids.device)],
                    dim=1,
                )

            logits, past_key_values = self.forward(
                next_tokens,
                preference_w=preference_w,
                attention_mask=running_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            next_tokens = self._sample_next_token(
                logits[:, -1, :], temperature, top_k, forbidden_token_ids
            )
            is_eos = (next_tokens == eos_token_id).squeeze(-1)
            next_tokens = next_tokens.masked_fill(~unfinished.unsqueeze(-1), pad_token_id)
            unfinished = unfinished.logical_and(~is_eos)

            output_ids[:, T_current] = next_tokens.squeeze(-1)
            T_current += 1

        if past_key_values is not None:
            for kv in past_key_values:
                if kv is not None:
                    kv['key'] = kv['key'].detach()
                    kv['value'] = kv['value'].detach()
            del past_key_values

        return output_ids[:, :T_current]

# train_TrioLoRA_ensemble_huberloss_brain_warmstart
import sys
import types

# ====================================================================
# 🛡️ 0. 环境净化与 NVML 报错物理屏蔽 (必须放在文件最顶端)
# ====================================================================
_fake_pynvml = types.ModuleType("pynvml")
_fake_pynvml.nvmlInit = lambda *args, **kwargs: 0
_fake_pynvml.nvmlDeviceGetCount = lambda *args, **kwargs: 0
_fake_pynvml.nvmlDeviceGetHandleByIndex = lambda *args, **kwargs: None
_fake_pynvml.nvmlDeviceGetUtilizationRates = lambda *args, **kwargs: None
_fake_pynvml.nvmlShutdown = lambda *args, **kwargs: None
sys.modules["pynvml"] = _fake_pynvml
sys.modules["nvidia_ml_py"] = _fake_pynvml

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
# ====================================================================

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import gc
import json
import random
import pickle
import datetime
import signal
import traceback

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

from transformers import EsmTokenizer, EsmModel
from peft import LoraConfig, get_peft_model, TaskType

from sklearn.model_selection import GroupShuffleSplit
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from torchmetrics import R2Score, PearsonCorrCoef, SpearmanCorrCoef
from scipy.stats import norm
from scipy.interpolate import interp1d
from tqdm import tqdm

import swanlab

warnings.filterwarnings('ignore')

# ====================================================================
# 0. 全局配置
# ====================================================================

MODEL_NAME = r'E:\ai protein design\htfr1_and_mtfr1\yyb_transformer\ESM2_models\esm2_t33_650M_UR50D'
if not os.path.exists(MODEL_NAME):
    MODEL_NAME = 'facebook/esm2_t33_650M_UR50D'

SEEDS = [0, 1, 2, 3, 4]
SPLIT_SEED = 42

BASE_CHECKPOINT_DIR = 'model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit'
SPLIT_CACHE_DIR = os.path.join(BASE_CHECKPOINT_DIR, 'split_cache')
os.makedirs(BASE_CHECKPOINT_DIR, exist_ok=True)
os.makedirs(SPLIT_CACHE_DIR, exist_ok=True)

SWANLAB_PROJECT = "AAV-Capsid-Fitness-Prediction-ensemble-and-distillation"
MODEL_TYPE = (
    "TriLoRA-650M_HuberLoss_BatchEmb32_BrainWarmStartFromPulldown_"
    "FullSkeletonCluster_StrictResume"
)
RUN_PREFIX = "TriLoRA650M_Huber_BrainWarmStart_Ens5"

BATCH_SIZE = 128
GRADIENT_ACCUMULATION_STEPS = 1
USE_GRADIENT_CHECKPOINTING = False  # 显存足够时设为 False 可提速 ~25%；若 OOM 可改回 True
TOKENIZER = EsmTokenizer.from_pretrained(MODEL_NAME)
MAX_LEN = 70
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

EPOCHS_PULLDOWN = 60
EPOCHS_LIVER = 80
EPOCHS_BRAIN = 80
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_DELTA = 1e-4

LOSS_WEIGHTS_PULLDOWN = torch.tensor([1.5, 1.5, 1.0, 1.0]).to(DEVICE)
LOSS_WEIGHTS_LIVER = torch.tensor([1.5]).to(DEVICE)
LOSS_WEIGHTS_BRAIN = torch.tensor([1.25]).to(DEVICE)

NUM_LORA_RANK = 64
LORA_ALPHA = 128

BATCH_DROPOUT_RATE = 0.1
HUBER_BETA = 1.0
LEARNING_RATE = 1e-4
BRAIN_WARMSTART_LR = 5e-5  # Warm-Start 后用稍温和的学习率保护已学到的亲和力特征
WARMSTART_BRAIN_LORA = True
WARMSTART_BRAIN_CNN = True

NUM_WORKERS = 4
if os.name == 'nt':
    NUM_WORKERS = 0

CLUSTER_N_CLUSTERS = "auto"
EMBED_BATCH_SIZE = 16
EMBED_MAX_LEN = 512
CLIP_NORM_PRED = 3.0

WT_570_578 = "NPVATESYG"
WT_579_588 = "QVATNHQSAQ"
WT_589_601 = "AQAQTGWVQNQGI"
WT_602_610 = "LPGMVWQDR"
SKELETON_INSERTION = WT_570_578 + WT_579_588 + "{fragment}" + WT_589_601 + WT_602_610
SKELETON_REPLACEMENT = WT_570_578 + "{fragment}" + WT_602_610

DATA_FILES = {
    'pulldown': {
        'oligo2': 'deduplicated_data/o2_pulldown_log2vrpm_fc_deduplicated.csv',
        'oligo3': 'deduplicated_data/o3_pulldown_log2vrpm_fc_deduplicated.csv',
        'oligo4': 'deduplicated_data/o4_pulldown_log2vrpm_fc_deduplicated.csv',
        'oligo7': 'deduplicated_data/o7_pulldown_log2vrpm_fc_deduplicated.csv',
        'oligoY': 'deduplicated_data/OligoY_pulldown_log2vrpm_fc_deduplicated.csv'
    },
    'invivo': {
        'oligo2_invivo': 'deduplicated_data/o2_invivo.csv',
        'oligo3_invivo': 'deduplicated_data/o3_invivo.csv',
        'oligo4_invivo': 'deduplicated_data/o4_invivo.csv',
    }
}

COLUMN_MAPPING = {
    'pulldown': {
        'log2enr_htfr1': 'htfr1', 'log2enr_mtfr1': 'mtfr1',
        'log2enr_hufc': 'hufc', 'fitness': 'fitness', 'AA_sequence': 'AA_sequence'
    },
    'invivo': {
        'liver_enr': 'liver_enr', 'tfr1_brain_enr': 'tfr1_brain_enr', 'AA_sequence': 'AA_sequence'
    }
}

ALL_TARGETS = ['htfr1', 'mtfr1', 'fitness', 'hufc', 'liver_enr', 'tfr1_brain_enr']
PULLDOWN_TARGETS = ['htfr1', 'mtfr1', 'fitness', 'hufc']
INVIVO_TARGETS = ['liver_enr', 'tfr1_brain_enr']

BATCH_MAP = {}
GLOBAL_SCALERS = {}
CURRENT_LOG_FILE = None

# ====================================================================
# 断点续训配置
# ====================================================================
PROGRESS_FILE = os.path.join(BASE_CHECKPOINT_DIR, "training_progress.json")
ENABLE_RESUME = True


def load_global_progress():
    if ENABLE_RESUME and os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {"completed_seeds": [], "status": "not_started"}


def save_global_progress(progress):
    try:
        with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
            json.dump(progress, f, indent=4, ensure_ascii=False)
    except Exception:
        pass


def save_resume_state(seed_dir, stage, epoch, model, optimizer=None, scaler=None, early_stopping=None):
    path = os.path.join(seed_dir, "resume_state.pth")
    state = {'stage': stage, 'epoch': epoch}
    if model is not None:
        state['model'] = {
            'peft': model.peft_model.state_dict(),
            'head_p': model.head_pulldown.state_dict(),
            'head_l': model.head_liver.state_dict(),
            'head_b': model.head_brain.state_dict()
        }
    if optimizer is not None:
        state['optimizer'] = optimizer.state_dict()
    if scaler is not None:
        state['scaler'] = scaler.state_dict()
    if early_stopping is not None:
        state['es'] = {
            'counter': early_stopping.counter,
            'best_score': early_stopping.best_score,
            'val_loss_min': early_stopping.val_loss_min,
            'early_stop': early_stopping.early_stop,
        }
    torch.save(state, path)


def load_resume_state(seed_dir, model=None, optimizer=None, scaler=None, early_stopping=None):
    path = os.path.join(seed_dir, "resume_state.pth")
    if not os.path.exists(path):
        return "pulldown", 0
    state = torch.load(path, map_location=DEVICE)
    if 'model' in state and model is not None:
        model.peft_model.load_state_dict(state['model']['peft'])
        model.head_pulldown.load_state_dict(state['model']['head_p'])
        model.head_liver.load_state_dict(state['model']['head_l'])
        model.head_brain.load_state_dict(state['model']['head_b'])
    if 'optimizer' in state and optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
    if 'scaler' in state and scaler is not None:
        scaler.load_state_dict(state['scaler'])
    if 'es' in state and early_stopping is not None:
        early_stopping.counter = state['es']['counter']
        early_stopping.best_score = state['es']['best_score']
        early_stopping.val_loss_min = state['es']['val_loss_min']
        early_stopping.early_stop = state['es'].get('early_stop', False)
    return state['stage'], state['epoch']


def signal_handler(signum, frame):
    print(f"\n{'='*90}\n⚠️  收到退出信号 {signum}，正在优雅退出...\n   细粒度状态已保存在每个 Epoch，重新运行将无缝恢复。\n{'='*90}")
    sys.exit(1)


signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)


# ====================================================================
# 1. 基础工具
# ====================================================================

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_log(metrics: dict, step=None):
    global CURRENT_LOG_FILE
    try:
        if step is None:
            swanlab.log(metrics)
        else:
            swanlab.log(metrics, step=step)
    except Exception:
        pass
    try:
        if CURRENT_LOG_FILE is not None:
            record = {"time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "step": step, "metrics": metrics}
            log_data = []
            if os.path.exists(CURRENT_LOG_FILE):
                with open(CURRENT_LOG_FILE, 'r', encoding='utf-8') as f:
                    try:
                        log_data = json.load(f)
                    except json.JSONDecodeError:
                        pass
            log_data.append(record)
            with open(CURRENT_LOG_FILE, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, indent=4, ensure_ascii=False)
    except Exception:
        pass


class GaussianRankScaler:
    def __init__(self):
        self.train_values = None
        self.interp_func = None

    def fit(self, series: pd.Series):
        valid = series.dropna().astype(float).sort_values().values
        if len(valid) == 0:
            raise ValueError("GaussianRankScaler.fit() received empty target column.")
        self.train_values = valid
        ranks = (np.arange(1, len(valid) + 1) - 0.5) / len(valid)
        self.interp_func = interp1d(norm.ppf(ranks), valid, kind='linear', fill_value="extrapolate", bounds_error=False)
        return self

    def transform(self, series) -> np.ndarray:
        if self.train_values is None:
            raise RuntimeError("Not fitted.")
        x = pd.Series(series).values.astype(float)
        out = np.full(len(x), np.nan)
        mask = ~np.isnan(x)
        if mask.sum() == 0:
            return out
        xv = x[mask]
        left = np.searchsorted(self.train_values, xv, side='left')
        right = np.searchsorted(self.train_values, xv, side='right')
        pct = np.clip(
            ((left + right + 1) / 2.0 - 0.5) / len(self.train_values),
            0.5 / len(self.train_values),
            1.0 - 0.5 / len(self.train_values)
        )
        out[mask] = norm.ppf(pct)
        return out

    def fit_transform(self, series: pd.Series) -> np.ndarray:
        return self.fit(series).transform(series)

    def inverse_transform(self, pred_values: np.ndarray) -> np.ndarray:
        return self.interp_func(np.asarray(pred_values)) if self.interp_func else np.asarray(pred_values)


class EarlyStopping:
    def __init__(self, patience=7, delta=0.0, path='checkpoint.pt', verbose=True):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'Val loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving.')
        model.save_trainable_checkpoint(self.path)
        self.val_loss_min = val_loss


# ====================================================================
# 2. 原始数据加载
# ====================================================================

def get_full_skeleton_sequence(seq: str, source: str) -> str:
    seq_len = len(seq)
    if seq_len == 48:
        return seq
    src_str = str(source).lower()
    if 'oligo2' in src_str or 'oligo3' in src_str or 'oligoy' in src_str or abs(seq_len - 7) <= 2:
        return SKELETON_INSERTION.format(fragment=seq)
    return SKELETON_REPLACEMENT.format(fragment=seq)


def load_raw_data():
    global BATCH_MAP
    print("--- Loading raw data and generating Full Sequences ---")

    def load_task_data(task_name):
        data_list = []
        cfg = DATA_FILES[task_name]
        mapping = COLUMN_MAPPING[task_name]
        target_cols = PULLDOWN_TARGETS if task_name == 'pulldown' else INVIVO_TARGETS

        for source_name, file_path in cfg.items():
            if not os.path.exists(file_path):
                continue
            try:
                df = pd.read_csv(file_path).rename(columns=mapping)
                for col in target_cols:
                    if col not in df.columns:
                        df[col] = np.nan
                    else:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                df = df.dropna(subset=['AA_sequence'])
                df['AA_sequence'] = df['AA_sequence'].astype(str).str.upper().str.strip()
                df[target_cols] = df[target_cols].replace([np.inf, -np.inf], np.nan)
                df = df.dropna(subset=target_cols, how='all')
                if len(df) == 0:
                    continue

                df['source'] = source_name
                df['task_type'] = task_name
                df['Full_AA_sequence'] = df.apply(
                    lambda row: get_full_skeleton_sequence(row['AA_sequence'], row['source']), axis=1
                )

                keep = ['AA_sequence', 'Full_AA_sequence', 'source', 'task_type'] + target_cols
                data_list.append(df[keep].copy())
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
        return pd.concat(data_list, ignore_index=True) if data_list else pd.DataFrame()

    df_pulldown = load_task_data('pulldown')
    df_invivo = load_task_data('invivo')
    if len(df_pulldown) == 0 and len(df_invivo) == 0:
        raise RuntimeError("No data loaded.")
    all_sources = sorted(list(set(df_pulldown['source'].unique()) | set(df_invivo['source'].unique())))
    BATCH_MAP = {src: i + 1 for i, src in enumerate(all_sources)}
    return df_pulldown, df_invivo


# ====================================================================
# 3. & 4. 聚类缓存与归一化缩放
# ====================================================================

@torch.no_grad()
def compute_sequence_embeddings(sequences, model_name, batch_size=16, max_len=512, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name).to(device).eval()
    all_embs = []
    for start in tqdm(range(0, len(sequences), batch_size), desc="ESM2 embedding (Full Seq)"):
        batch = sequences[start:start + batch_size]
        encoding = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(device)
        outputs = model(**encoding)
        hidden = outputs.last_hidden_state
        mask = encoding['attention_mask'].unsqueeze(-1).float()
        emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        emb = F.normalize(emb, dim=-1)
        all_embs.append(emb.cpu().numpy())
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return np.vstack(all_embs)


def get_or_create_sequence_split(df_pulldown: pd.DataFrame, df_invivo: pd.DataFrame):
    cache_csv = os.path.join(SPLIT_CACHE_DIR, "sequence_cluster_split.csv")
    meta_json = os.path.join(SPLIT_CACHE_DIR, "sequence_split_meta.json")
    if os.path.exists(cache_csv) and os.path.exists(meta_json):
        df_cache = pd.read_csv(cache_csv)
        return dict(zip(df_cache['AA_sequence'], df_cache['split'])), df_cache

    combined = pd.concat(
        [df_pulldown[['AA_sequence', 'Full_AA_sequence']], df_invivo[['AA_sequence', 'Full_AA_sequence']]]
    ).drop_duplicates(subset=['AA_sequence'])
    unique_seqs_raw, unique_seqs_full = combined['AA_sequence'].tolist(), combined['Full_AA_sequence'].tolist()

    print(f"Clustering based on {len(unique_seqs_full)} FULL structurally correct sequences...")
    embeddings = compute_sequence_embeddings(unique_seqs_full, MODEL_NAME, EMBED_BATCH_SIZE, EMBED_MAX_LEN)
    n_unique = len(unique_seqs_full)

    n_clusters = int(CLUSTER_N_CLUSTERS) if CLUSTER_N_CLUSTERS != "auto" else max(10, min(300, int(np.sqrt(n_unique)) * 2))
    n_clusters = min(n_clusters, n_unique)

    if n_clusters >= n_unique:
        clusters = np.arange(n_unique)
    else:
        pca = PCA(n_components=min(256, embeddings.shape[1]), random_state=SPLIT_SEED)
        kmeans = KMeans(n_clusters=n_clusters, random_state=SPLIT_SEED, n_init=10)
        clusters = kmeans.fit_predict(pca.fit_transform(embeddings))

    unique_df = pd.DataFrame({'AA_sequence': unique_seqs_raw, 'cluster': clusters})
    try:
        split_arr = np.array(['train'] * len(unique_df))
        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=SPLIT_SEED)
        train_idx, test_idx = next(gss_test.split(unique_df, groups=unique_df['cluster']))
        split_arr[test_idx] = 'test'
        train_tmp = unique_df.iloc[train_idx]
        gss_val = GroupShuffleSplit(n_splits=1, test_size=(1.0 / 9.0), random_state=SPLIT_SEED)
        tr_idx_local, val_idx_local = next(gss_val.split(train_tmp, groups=train_tmp['cluster']))
        split_arr[train_idx[val_idx_local]] = 'val'
        unique_df['split'] = split_arr
    except Exception:
        indices = np.arange(len(unique_df))
        np.random.seed(SPLIT_SEED)
        np.random.shuffle(indices)
        n_test, n_val = max(1, int(len(indices) * 0.10)), max(1, int(len(indices) * 0.10))
        split_arr = np.array(['train'] * len(unique_df))
        split_arr[indices[:n_test]] = 'test'
        split_arr[indices[n_test:n_test + n_val]] = 'val'
        unique_df['split'] = split_arr

    unique_df.to_csv(cache_csv, index=False)
    with open(meta_json, 'w', encoding='utf-8') as f:
        json.dump({"split_seed": SPLIT_SEED, "n_unique_sequences": n_unique}, f)
    return dict(zip(unique_df['AA_sequence'], unique_df['split'])), unique_df


def split_dataframe_by_sequence_cache(df: pd.DataFrame, split_map: dict):
    df = df.copy()
    df['split'] = df['AA_sequence'].map(split_map).fillna('train')
    return (
        df[df['split'] == 'train'].drop(columns=['split']).reset_index(drop=True),
        df[df['split'] == 'val'].drop(columns=['split']).reset_index(drop=True),
        df[df['split'] == 'test'].drop(columns=['split']).reset_index(drop=True)
    )


def add_raw_columns(df: pd.DataFrame):
    for col in ALL_TARGETS:
        if col not in df.columns:
            df[col] = np.nan
        df[col + '_raw'] = df[col]


def prepare_normalized_data(df_pulldown: pd.DataFrame, df_invivo: pd.DataFrame):
    global GLOBAL_SCALERS
    split_map, _ = get_or_create_sequence_split(df_pulldown, df_invivo)
    train_p, val_p, test_p = split_dataframe_by_sequence_cache(df_pulldown, split_map)
    train_i, val_i, test_i = split_dataframe_by_sequence_cache(df_invivo, split_map)

    for df in [train_p, val_p, test_p, train_i, val_i, test_i]:
        add_raw_columns(df)

    GLOBAL_SCALERS = {}
    for col in PULLDOWN_TARGETS:
        if train_p[col].notna().sum() > 0:
            GLOBAL_SCALERS[col] = GaussianRankScaler().fit(train_p[col])
            for df in [train_p, val_p, test_p]:
                df[col] = GLOBAL_SCALERS[col].transform(df[col])
    for col in INVIVO_TARGETS:
        if train_i[col].notna().sum() > 0:
            GLOBAL_SCALERS[col] = GaussianRankScaler().fit(train_i[col])
            for df in [train_i, val_i, test_i]:
                df[col] = GLOBAL_SCALERS[col].transform(df[col])

    scaler_path = os.path.join(BASE_CHECKPOINT_DIR, "target_scalers_train_only.pkl")
    batch_map_path = os.path.join(BASE_CHECKPOINT_DIR, "batch_map.json")
    with open(scaler_path, "wb") as f:
        pickle.dump(GLOBAL_SCALERS, f)
    with open(batch_map_path, "w") as f:
        json.dump(BATCH_MAP, f)

    meta = {
        "model_name": MODEL_NAME,
        "architecture": "TriLoRA_BrainWarmStart",
        "max_len": MAX_LEN,
        "num_batches": len(BATCH_MAP),
        "lora_r": NUM_LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "batch_emb_dim": 32,
        "pulldown_target_dim": 3,
        "pulldown_noise_dim": 1,
        "all_targets": ALL_TARGETS,
        "pulldown_targets": PULLDOWN_TARGETS,
        "invivo_targets": INVIVO_TARGETS,
        "scaler_path": os.path.abspath(scaler_path),
        "batch_map_path": os.path.abspath(batch_map_path),
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(BASE_CHECKPOINT_DIR, "ensemble_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)

    return train_p, val_p, test_p, train_i, val_i, test_i


# ====================================================================
# 5. Dataset
# ====================================================================

class AAVDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.full_sequences = self.df['Full_AA_sequence'].astype(str).tolist()
        self.labels = self.df[ALL_TARGETS].values.astype(np.float32)
        raw_cols = [col + '_raw' for col in ALL_TARGETS]
        self.raw_labels = self.df[raw_cols].values.astype(np.float32)
        self.batch_ids = self.df['source'].map(BATCH_MAP).fillna(0).astype(int).values

    def __len__(self):
        return len(self.full_sequences)

    def __getitem__(self, idx):
        full_seq = self.full_sequences[idx]
        enc = self.tokenizer(full_seq, truncation=True, padding='max_length', max_length=self.max_len, return_tensors='pt')
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'labels': torch.tensor(np.nan_to_num(self.labels[idx], nan=0.0), dtype=torch.float32),
            'label_mask': torch.tensor((~np.isnan(self.labels[idx])).astype(np.float32), dtype=torch.float32),
            'raw_labels': torch.tensor(np.nan_to_num(self.raw_labels[idx], nan=0.0), dtype=torch.float32),
            'batch_id': torch.tensor(self.batch_ids[idx], dtype=torch.long),
        }


def make_loader(df, batch_size, shuffle, seed=0):
    gen = torch.Generator().manual_seed(seed)

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    return DataLoader(
        AAVDataset(df, TOKENIZER, MAX_LEN),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        generator=gen,
        worker_init_fn=seed_worker
    )


# ====================================================================
# 6. Model (Tri-LoRA + Brain Warm-Start)
# ====================================================================

class TaskHead(nn.Module):
    def __init__(self, hidden_size, num_batches, target_dim=1, noise_dim=0):
        super().__init__()
        self.batch_emb_dim = 32
        if self.batch_emb_dim > 0:
            self.batch_embedding = nn.Embedding(num_batches + 1, self.batch_emb_dim)
        else:
            self.batch_embedding = None

        self.cnn = nn.Sequential(
            nn.Conv1d(hidden_size, 256, 3, padding=1), nn.GELU(), nn.BatchNorm1d(256),
            nn.Conv1d(256, 128, 3, padding=1), nn.GELU(), nn.BatchNorm1d(128)
        )
        self.global_pool = nn.AdaptiveMaxPool1d(1)

        self.target_dim = target_dim
        self.noise_dim = noise_dim
        head_input_dim = 128 + self.batch_emb_dim

        self.target_regressor = nn.Sequential(
            nn.Linear(head_input_dim, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, target_dim)
        )

        if noise_dim > 0:
            self.noise_regressor = nn.Sequential(
                nn.Linear(head_input_dim, 256), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(256, 128), nn.GELU(), nn.Linear(128, noise_dim)
            )

    def forward(self, sequence_output, batch_ids, batch_dropout_rate=0.0):
        x = self.global_pool(self.cnn(sequence_output.permute(0, 2, 1))).squeeze(-1)
        if self.batch_embedding is not None:
            if self.training and batch_dropout_rate > 0.0:
                mask = torch.rand(batch_ids.size(0), device=batch_ids.device) < batch_dropout_rate
                b_ids = batch_ids.clone()
                b_ids[mask] = 0
            else:
                b_ids = batch_ids
            features = torch.cat([x, self.batch_embedding(b_ids)], dim=1)
        else:
            features = x

        target_preds = self.target_regressor(features)
        if self.noise_dim > 0:
            noise_preds = self.noise_regressor(features)
            return torch.cat([target_preds, noise_preds], dim=-1)
        return target_preds


class AAVTriLoRAModel(nn.Module):
    def __init__(self, base_model_name, num_batches):
        super().__init__()
        self.base = EsmModel.from_pretrained(base_model_name, device_map="auto")
        self.base.config.use_cache = False
        if USE_GRADIENT_CHECKPOINTING:
            self.base.gradient_checkpointing_enable()

        def make_cfg():
            return LoraConfig(
                r=NUM_LORA_RANK,
                lora_alpha=LORA_ALPHA,
                target_modules=["query", "key", "value", "dense", "intermediate.dense", "output.dense"],
                lora_dropout=0.1,
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION
            )

        self.peft_model = get_peft_model(self.base, make_cfg(), adapter_name="pulldown")
        self.peft_model.add_adapter("liver", make_cfg())
        self.peft_model.add_adapter("brain", make_cfg())

        hs = self.base.config.hidden_size
        self.head_pulldown = TaskHead(hs, num_batches, target_dim=3, noise_dim=1)
        self.head_liver = TaskHead(hs, num_batches, target_dim=1, noise_dim=0)
        self.head_brain = TaskHead(hs, num_batches, target_dim=1, noise_dim=0)

    def set_active_adapter(self, name):
        if self.peft_model.active_adapter != name:
            self.peft_model.set_adapter(name)

    @torch.no_grad()
    def warm_start_brain_from_pulldown(self, copy_lora=True, copy_cnn=True):
        """
        将 Phase 1 学到的 TFR1/体外结合知识温和迁移给 brain 分支：
        1. 拷贝 pulldown LoRA 权重 -> brain LoRA；
        2. 拷贝 head_pulldown.cnn 与隐藏特征线性层 -> head_brain（不拷贝输出头和 batch_embedding，避免污染体内量纲与批次）。
        """
        if copy_lora:
            param_dict = dict(self.peft_model.named_parameters())
            copied = 0
            for name, param in param_dict.items():
                if ".pulldown." in name:
                    brain_name = name.replace(".pulldown.", ".brain.")
                    if brain_name in param_dict:
                        param_dict[brain_name].data.copy_(param.data)
                        copied += 1
            print(f"🧠 [Warm-Start] Copied {copied} LoRA tensors: pulldown -> brain")

        if copy_cnn:
            self.head_brain.cnn.load_state_dict(self.head_pulldown.cnn.state_dict())
            self.head_brain.target_regressor[0].load_state_dict(self.head_pulldown.target_regressor[0].state_dict())
            self.head_brain.target_regressor[3].load_state_dict(self.head_pulldown.target_regressor[3].state_dict())
            print("🧠 [Warm-Start] Copied head_pulldown.cnn & MLP feature layers (0, 3) -> head_brain")

    def save_trainable_checkpoint(self, path):
        torch.save({
            'peft_state_dict': self.peft_model.state_dict(),
            'head_pulldown': self.head_pulldown.state_dict(),
            'head_liver': self.head_liver.state_dict(),
            'head_brain': self.head_brain.state_dict()
        }, path)

    def load_trainable_checkpoint(self, path):
        ckpt = torch.load(path, map_location=DEVICE)
        if 'peft_state_dict' in ckpt:
            self.peft_model.load_state_dict(ckpt['peft_state_dict'], strict=False)
        if 'head_pulldown' in ckpt:
            self.head_pulldown.load_state_dict(ckpt['head_pulldown'])
        if 'head_liver' in ckpt:
            self.head_liver.load_state_dict(ckpt['head_liver'])
        if 'head_brain' in ckpt:
            self.head_brain.load_state_dict(ckpt['head_brain'])

    def forward(self, input_ids, attention_mask, batch_ids, adapter_name="pulldown", batch_dropout=0.0):
        self.set_active_adapter(adapter_name)
        outputs = self.peft_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        dev = self.head_pulldown.cnn[0].weight.device
        seq_out = outputs.hidden_states[-1].to(dev) * attention_mask.to(dev).unsqueeze(-1)

        if adapter_name == "pulldown":
            preds = self.head_pulldown(seq_out, batch_ids.to(dev), batch_dropout)
        elif adapter_name == "liver":
            preds = self.head_liver(seq_out, batch_ids.to(dev), batch_dropout)
        else:
            preds = self.head_brain(seq_out, batch_ids.to(dev), batch_dropout)
        return preds.to(dev)


# ====================================================================
# 7. Loss / Metrics
# ====================================================================

def masked_huber_loss(preds, labels, mask, beta=1.0, weights=None):
    loss = nn.SmoothL1Loss(reduction='none', beta=beta)(preds, labels) * mask
    if weights is not None:
        loss = loss * weights.view(1, -1)
    valid_count = mask.sum()
    return loss.sum() / valid_count if valid_count > 0 else preds.sum() * 0.0


def calculate_metrics_numpy(preds_np, labels_np, k_list=(0.01, 0.10)):
    if len(preds_np) < 5:
        return {}
    preds_np, labels_np = np.asarray(preds_np, dtype=float), np.asarray(labels_np, dtype=float)
    metrics = {}
    p_t, l_t = torch.tensor(preds_np, dtype=torch.float32), torch.tensor(labels_np, dtype=torch.float32)
    try:
        if torch.std(p_t) > 0 and torch.std(l_t) > 0:
            metrics['Pearson'] = PearsonCorrCoef()(p_t, l_t).item()
            metrics['Spearman'] = SpearmanCorrCoef()(p_t, l_t).item()
        else:
            metrics['Pearson'], metrics['Spearman'] = 0.0, 0.0
        metrics['R2'] = R2Score()(p_t, l_t).item()
    except Exception:
        metrics['Pearson'], metrics['Spearman'], metrics['R2'] = 0.0, 0.0, 0.0
    metrics['RMSE'] = float(np.sqrt(np.mean((preds_np - labels_np) ** 2)))
    metrics['MAE'] = float(np.mean(np.abs(preds_np - labels_np)))
    n_valid = len(labels_np)
    for k_frac in k_list:
        k = int(n_valid * k_frac)
        if k < 1:
            metrics[f'Top{int(k_frac * 100)}pct_Recall'] = 0.0
            continue
        intersection = len(set(np.argsort(labels_np)[-k:]).intersection(set(np.argsort(preds_np)[-k:])))
        metrics[f'Top{int(k_frac * 100)}pct_Recall'] = intersection / k
    return metrics


def compute_target_metrics(pred, label):
    mask = np.isfinite(pred) & np.isfinite(label)
    if mask.sum() < 5:
        return {}
    return calculate_metrics_numpy(pred[mask], label[mask])


def calibration_metrics(pred, label, n_bins=10):
    mask = np.isfinite(pred) & np.isfinite(label)
    if mask.sum() < max(50, n_bins * 5):
        return {}
    p, y = pred[mask], label[mask]
    try:
        quantiles = np.quantile(p, np.linspace(0, 1, n_bins + 1))
        quantiles[0] -= 1e-6
        quantiles[-1] += 1e-6
        idx = np.digitize(p, quantiles) - 1
        bin_pred, bin_label = [], []
        for b in range(n_bins):
            sel = idx == b
            if sel.sum() > 0:
                bin_pred.append(p[sel].mean())
                bin_label.append(y[sel].mean())
        if len(bin_pred) < 3:
            return {}
        slope, intercept = np.polyfit(np.array(bin_pred), np.array(bin_label), 1)
        return {
            'calibration_slope': float(slope),
            'calibration_intercept': float(intercept),
            'calibration_ece': float(np.mean(np.abs(np.array(bin_pred) - np.array(bin_label))))
        }
    except Exception:
        return {}


def norm_to_abs(pred_norm, target_names):
    pred_norm = np.nan_to_num(pred_norm, nan=0.0, posinf=CLIP_NORM_PRED, neginf=-CLIP_NORM_PRED)
    pred_norm = np.clip(pred_norm, -CLIP_NORM_PRED, CLIP_NORM_PRED)
    out = np.full(pred_norm.shape, np.nan)
    for j, name in enumerate(target_names):
        out[:, j] = GLOBAL_SCALERS[name].inverse_transform(pred_norm[:, j]) if name in GLOBAL_SCALERS else pred_norm[:, j]
    return out


def log_metrics_for_target(prefix, target_name, pred, label):
    metrics = compute_target_metrics(pred, label)
    if not metrics:
        return {}
    log_dict = {f"{prefix}/{target_name}/{k}": float(v) for k, v in metrics.items()}
    for k, v in calibration_metrics(pred, label).items():
        log_dict[f"{prefix}/{target_name}/{k}"] = float(v)
    safe_log(log_dict)
    return metrics


def derive_pulldown_objectives(pred_abs_p, labels_raw_p):
    return {
        'htfr1_specificity': (pred_abs_p[:, 0] - pred_abs_p[:, 3], labels_raw_p[:, 0] - labels_raw_p[:, 3]),
        'mtfr1_specificity': (pred_abs_p[:, 1] - pred_abs_p[:, 3], labels_raw_p[:, 1] - labels_raw_p[:, 3])
    }


def derive_invivo_objectives(pred_abs_i, labels_raw_i):
    return {'de_liver': (-pred_abs_i[:, 0], -labels_raw_i[:, 0]), 'transduction': (pred_abs_i[:, 1], labels_raw_i[:, 1])}


def print_derived_metrics_table(title, metrics_dict):
    if not metrics_dict:
        return
    print(f"\n{'='*90}\n  {title}\n{'='*90}\n{'Target':<25} {'Spearman':>10} {'Pearson':>10} {'R2':>10} {'RMSE':>10} {'Top10%':>10}\n" + "-" * 90)
    for name, m in metrics_dict.items():
        if isinstance(m, dict):
            print(f"{name:<25} {m.get('Spearman', 0.0):>10.4f} {m.get('Pearson', 0.0):>10.4f} {m.get('R2', 0.0):>10.4f} {m.get('RMSE', 0.0):>10.4f} {m.get('Top10pct_Recall', 0.0):>10.4f}")
    print("=" * 90)


# ====================================================================
# 8. 评估函数
# ====================================================================

def evaluate_model_metrics(model, loader, adapter_name, device, task_prefix="Validation", seed_prefix=""):
    model.eval()
    if adapter_name == 'pulldown':
        target_names, col_indices, target_weights = PULLDOWN_TARGETS, [0, 1, 2, 3], LOSS_WEIGHTS_PULLDOWN
    elif adapter_name == 'liver':
        target_names, col_indices, target_weights = ['liver_enr'], [4], LOSS_WEIGHTS_LIVER
    else:
        target_names, col_indices, target_weights = ['tfr1_brain_enr'], [5], LOSS_WEIGHTS_BRAIN

    collected = {n: {'p': [], 'l': []} for n in target_names}
    total_loss, valid_b = 0.0, 0

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Eval {task_prefix} {adapter_name}", leave=False):
            ids, mask, bids = batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['batch_id'].to(device)
            labs, l_mask = batch['labels'][:, col_indices].to(device), batch['label_mask'][:, col_indices].to(device)
            with autocast():
                preds = model(ids, mask, bids, adapter_name=adapter_name, batch_dropout=0.0)
                loss = masked_huber_loss(preds, labs, l_mask, beta=HUBER_BETA, weights=target_weights)

            if l_mask.sum() > 0:
                total_loss += loss.item()
                valid_b += 1
            p_np, l_np, m_np = preds.float().cpu().numpy(), labs.float().cpu().numpy(), l_mask.cpu().numpy()
            if p_np.ndim == 1:
                p_np = p_np.reshape(-1, 1)

            for i, n in enumerate(target_names):
                v_idx = np.where(m_np[:, i] == 1)[0]
                if len(v_idx) > 0:
                    collected[n]['p'].extend(p_np[v_idx, i])
                    collected[n]['l'].extend(l_np[v_idx, i])

    avg_loss = total_loss / valid_b if valid_b > 0 else 0.0
    prefix = f"{seed_prefix}/{task_prefix}" if seed_prefix else task_prefix
    final_metrics = {f"{prefix}/{adapter_name}/Loss": avg_loss}

    for n in target_names:
        p, l = np.array(collected[n]['p']), np.array(collected[n]['l'])
        if len(p) > 10:
            met = calculate_metrics_numpy(p, l)
            for k, v in met.items():
                final_metrics[f"{prefix}/{adapter_name}/{n}_{k}"] = v
    return final_metrics, avg_loss


# ====================================================================
# 9. Training utilities
# ====================================================================

def train_one_epoch(model, loader, optimizer, scaler, adapter_name, epoch, target_weights):
    model.train()
    model.set_active_adapter(adapter_name)
    if adapter_name == 'pulldown':
        col_indices = [0, 1, 2, 3]
    elif adapter_name == 'liver':
        col_indices = [4]
    else:
        col_indices = [5]

    total_loss = 0.0
    optimizer.zero_grad()
    for i, b in enumerate(tqdm(loader, desc=f"Train {adapter_name} Ep{epoch}")):
        ids, mask, bids = b['input_ids'].to(DEVICE), b['attention_mask'].to(DEVICE), b['batch_id'].to(DEVICE)
        labs, l_mask = b['labels'][:, col_indices].to(DEVICE), b['label_mask'][:, col_indices].to(DEVICE)

        with autocast():
            preds = model(ids, mask, bids, adapter_name=adapter_name, batch_dropout=BATCH_DROPOUT_RATE)
            loss = masked_huber_loss(preds, labs, l_mask, beta=HUBER_BETA, weights=target_weights) / GRADIENT_ACCUMULATION_STEPS

        scaler.scale(loss).backward()

        if (i + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
    return total_loss / max(len(loader), 1)


def collect_predictions(model, loader, adapter_name):
    model.eval()
    if adapter_name == 'pulldown':
        col_indices = [0, 1, 2, 3]
    elif adapter_name == 'liver':
        col_indices = [4]
    else:
        col_indices = [5]

    preds_list, l_list, r_list, m_list = [], [], [], []
    with torch.no_grad():
        for b in tqdm(loader, desc=f"Collect predictions [{adapter_name}]"):
            ids, mask, bids = b['input_ids'].to(DEVICE), b['attention_mask'].to(DEVICE), b['batch_id'].to(DEVICE)
            with autocast():
                preds = model(ids, mask, bids, adapter_name=adapter_name, batch_dropout=0.0)

            p_np = preds.float().cpu().numpy()
            if p_np.ndim == 1:
                p_np = p_np.reshape(-1, 1)

            preds_list.append(p_np)
            l_list.append(b['labels'][:, col_indices].numpy())
            r_list.append(b['raw_labels'][:, col_indices].numpy())
            m_list.append(b['label_mask'][:, col_indices].numpy())
    return np.concatenate(preds_list), np.concatenate(l_list), np.concatenate(r_list), np.concatenate(m_list)


# ====================================================================
# 10. 指标记录
# ====================================================================

def log_seed_metrics(preds_p_abs, preds_i_abs, labels_p_raw, labels_i_raw, seed):
    print(f"Seed {seed}: logging single-model test metrics ...")
    for j, target in enumerate(PULLDOWN_TARGETS):
        log_metrics_for_target(f"Seed_{seed}/TestAbs/pulldown", target, preds_p_abs[:, j], labels_p_raw[:, j])
    for j, target in enumerate(INVIVO_TARGETS):
        log_metrics_for_target(f"Seed_{seed}/TestAbs/invivo", target, preds_i_abs[:, j], labels_i_raw[:, j])

    derived_p = derive_pulldown_objectives(preds_p_abs, labels_p_raw)
    derived_i = derive_invivo_objectives(preds_i_abs, labels_i_raw)
    derived_metrics = {}
    for name, (pred, label) in {**derived_p, **derived_i}.items():
        m = log_metrics_for_target(f"Seed_{seed}/TestAbsDerived", name, pred, label)
        if m:
            derived_metrics[name] = m

    abs_sp = [compute_target_metrics(preds_p_abs[:, j], labels_p_raw[:, j]).get('Spearman', 0.0) for j in range(len(PULLDOWN_TARGETS))]
    abs_sp += [compute_target_metrics(preds_i_abs[:, j], labels_i_raw[:, j]).get('Spearman', 0.0) for j in range(len(INVIVO_TARGETS))]
    drv_sp = [v.get('Spearman', 0.0) for v in derived_metrics.values() if isinstance(v, dict)]

    quality = {
        f"Seed_{seed}/Quality/mean_abs_spearman": float(np.mean(abs_sp)) if abs_sp else 0.0,
        f"Seed_{seed}/Quality/mean_derived_spearman": float(np.mean(drv_sp)) if drv_sp else 0.0,
        **{f"Seed_{seed}/Quality/{k}_spearman": derived_metrics.get(k, {}).get('Spearman', 0.0) for k in ['transduction', 'htfr1_specificity', 'mtfr1_specificity', 'de_liver']}
    }
    safe_log(quality)
    with open(os.path.join(BASE_CHECKPOINT_DIR, f"seed_{seed}", "seed_quality.json"), "w") as f:
        json.dump(quality, f, indent=4)
    print_derived_metrics_table(f"Seed {seed} | Derived Objectives (Test Set)", derived_metrics)


# ====================================================================
# 11. 单个 seed 训练 (修复 Resume Bug + Brain Warm-Start)
# ====================================================================

def train_seed(seed, train_p, val_p, test_p, train_i, val_i, test_i):
    global CURRENT_LOG_FILE
    seed_dir = os.path.join(BASE_CHECKPOINT_DIR, f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    CURRENT_LOG_FILE = os.path.join(seed_dir, "metrics.json")

    seed_everything(seed)
    train_loader_p, val_loader_p, test_loader_p = [make_loader(d, BATCH_SIZE, s, seed) for d, s in zip([train_p, val_p, test_p], [True, False, False])]
    train_loader_i, val_loader_i, test_loader_i = [make_loader(d, BATCH_SIZE, s, seed) for d, s in zip([train_i, val_i, test_i], [True, False, False])]

    model = AAVTriLoRAModel(MODEL_NAME, len(BATCH_MAP))
    model.head_pulldown.to(DEVICE)
    model.head_liver.to(DEVICE)
    model.head_brain.to(DEVICE)
    scaler = GradScaler()
    es = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, delta=EARLY_STOPPING_DELTA, path=os.path.join(seed_dir, "temp_best.pth"))

    # 🌟 修复：初始化时不传入 optimizer，避免参数组数量不匹配崩溃
    current_stage, start_epoch = load_resume_state(seed_dir, model=model, optimizer=None, scaler=scaler, early_stopping=es)
    print(f"\n{'='*90}\n  Seed {seed} | Resuming from: Stage=[{current_stage}], Epoch=[{start_epoch}]\n{'='*90}")

    if current_stage == "completed":
        print(f"✅ Seed {seed} is fully completed.")
        npz = np.load(os.path.join(seed_dir, "test_predictions.npz"))
        log_seed_metrics(npz['preds_p_abs'], npz['preds_i_abs'], npz['labels_p_raw'], npz['labels_i_raw'], seed)
        return seed_dir

    try:
        # ----- Phase 1: Pulldown -----
        best_p_path = os.path.join(seed_dir, "best_pulldown.pth")
        if current_stage == "pulldown":
            es.path = best_p_path
            for n, p in model.named_parameters():
                p.requires_grad = ('pulldown' in n or 'head_pulldown' in n)
            opt_p = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
            if start_epoch > 0:
                load_resume_state(seed_dir, model=None, optimizer=opt_p, scaler=scaler, early_stopping=es)

            for ep in range(start_epoch, EPOCHS_PULLDOWN):
                tr_loss = train_one_epoch(model, train_loader_p, opt_p, scaler, 'pulldown', ep, LOSS_WEIGHTS_PULLDOWN)
                val_metrics, val_loss = evaluate_model_metrics(model, val_loader_p, 'pulldown', DEVICE, "Validation", f"Seed_{seed}")
                val_metrics[f"Seed_{seed}/Train/pulldown_loss"] = tr_loss
                safe_log(val_metrics, step=ep)
                es(val_loss, model)
                save_resume_state(seed_dir, "pulldown", ep + 1, model, opt_p, scaler, es)
                if es.early_stop:
                    break

            del opt_p
            torch.cuda.empty_cache()
            current_stage = "liver"
            start_epoch = 0
            if os.path.exists(best_p_path):
                model.load_trainable_checkpoint(best_p_path)

            scaler = GradScaler()
            es = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, delta=EARLY_STOPPING_DELTA, path=os.path.join(seed_dir, "best_liver.pth"))
            save_resume_state(seed_dir, "liver", 0, model, optimizer=None, scaler=scaler, early_stopping=es)

        # ----- Phase 2: Liver -----
        best_l_path = os.path.join(seed_dir, "best_liver.pth")
        if current_stage == "liver":
            es.path = best_l_path
            for n, p in model.named_parameters():
                p.requires_grad = ('liver' in n or 'head_liver' in n)
            opt_l = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
            if start_epoch > 0:
                load_resume_state(seed_dir, model=None, optimizer=opt_l, scaler=scaler, early_stopping=es)

            for ep in range(start_epoch, EPOCHS_LIVER):
                tr_loss = train_one_epoch(model, train_loader_i, opt_l, scaler, 'liver', ep, LOSS_WEIGHTS_LIVER)
                val_metrics, val_loss = evaluate_model_metrics(model, val_loader_i, 'liver', DEVICE, "Validation", f"Seed_{seed}")
                val_metrics[f"Seed_{seed}/Train/liver_loss"] = tr_loss
                safe_log(val_metrics, step=ep + EPOCHS_PULLDOWN)
                es(val_loss, model)
                save_resume_state(seed_dir, "liver", ep + 1, model, opt_l, scaler, es)
                if es.early_stop:
                    break

            del opt_l
            torch.cuda.empty_cache()
            current_stage = "brain"
            start_epoch = 0
            if os.path.exists(best_l_path):
                model.load_trainable_checkpoint(best_l_path)

            # 🌟 核心：在进入 brain 阶段的最初时刻，从 best pulldown 继承 TFR1 亲和力特征
            model.warm_start_brain_from_pulldown(copy_lora=WARMSTART_BRAIN_LORA, copy_cnn=WARMSTART_BRAIN_CNN)

            scaler = GradScaler()
            es = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, delta=EARLY_STOPPING_DELTA, path=os.path.join(seed_dir, "best_brain.pth"))
            save_resume_state(seed_dir, "brain", 0, model, optimizer=None, scaler=scaler, early_stopping=es)

        # ----- Phase 3: Brain -----
        best_b_path = os.path.join(seed_dir, "best_brain.pth")
        if current_stage == "brain":
            es.path = best_b_path
            for n, p in model.named_parameters():
                p.requires_grad = ('brain' in n or 'head_brain' in n)
            opt_b = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=BRAIN_WARMSTART_LR)
            if start_epoch > 0:
                load_resume_state(seed_dir, model=None, optimizer=opt_b, scaler=scaler, early_stopping=es)

            for ep in range(start_epoch, EPOCHS_BRAIN):
                tr_loss = train_one_epoch(model, train_loader_i, opt_b, scaler, 'brain', ep, LOSS_WEIGHTS_BRAIN)
                val_metrics, val_loss = evaluate_model_metrics(model, val_loader_i, 'brain', DEVICE, "Validation", f"Seed_{seed}")
                val_metrics[f"Seed_{seed}/Train/brain_loss"] = tr_loss
                safe_log(val_metrics, step=ep + EPOCHS_PULLDOWN + EPOCHS_LIVER)
                es(val_loss, model)
                save_resume_state(seed_dir, "brain", ep + 1, model, opt_b, scaler, es)
                if es.early_stop:
                    break

            del opt_b
            torch.cuda.empty_cache()
            current_stage = "predict"
            if os.path.exists(best_b_path):
                model.load_trainable_checkpoint(best_b_path)
            save_resume_state(seed_dir, "predict", 0, model, optimizer=None, scaler=None, early_stopping=None)

        # ----- Final Predict -----
        if current_stage == "predict":
            model.save_trainable_checkpoint(os.path.join(seed_dir, "final_trio_lora.pth"))
            model.save_trainable_checkpoint(os.path.join(seed_dir, "final_dual_lora.pth"))  # 向后兼容

            p_pn, l_pn, r_pn, m_pn = collect_predictions(model, test_loader_p, 'pulldown')
            p_ln, l_ln, r_ln, m_ln = collect_predictions(model, test_loader_i, 'liver')
            p_bn, l_bn, r_bn, m_bn = collect_predictions(model, test_loader_i, 'brain')

            p_in = np.concatenate([p_ln, p_bn], axis=1)
            r_in = np.concatenate([r_ln, r_bn], axis=1)

            preds_p_abs = norm_to_abs(p_pn, PULLDOWN_TARGETS)
            preds_i_abs = norm_to_abs(p_in, INVIVO_TARGETS)

            np.savez_compressed(
                os.path.join(seed_dir, "test_predictions.npz"),
                preds_p_norm=p_pn, preds_p_abs=preds_p_abs, labels_p_raw=r_pn,
                preds_i_norm=p_in, preds_i_abs=preds_i_abs, labels_i_raw=r_in
            )

            npz = np.load(os.path.join(seed_dir, "test_predictions.npz"))
            log_seed_metrics(npz['preds_p_abs'], npz['preds_i_abs'], npz['labels_p_raw'], npz['labels_i_raw'], seed)
            save_resume_state(seed_dir, "completed", 0, model, optimizer=None, scaler=None, early_stopping=None)

    except Exception as e:
        print(f"\n❌ Seed {seed} failed: {e}")
        traceback.print_exc()
        raise
    finally:
        del model
        torch.cuda.empty_cache()
        gc.collect()

    return seed_dir


# ====================================================================
# 12. Ensemble evaluation & 统一集成权重导出
# ====================================================================

def export_unified_ensemble_checkpoint(seed_dirs, save_dir):
    """
    将 5 个种子的 TriLoRA LoRA 权重 (转为 FP16 节省体积) 与全部 Head 打包为统一的
    final_trio_lora_ensemble.pth，供强化学习单底座秒级加载。
    """
    out_path = os.path.join(save_dir, "final_trio_lora_ensemble.pth")
    seed_checkpoints = {}

    for sd in seed_dirs:
        seed_name = os.path.basename(sd)
        ckpt_path = None
        for cand in ("final_trio_lora.pth", "final_dual_lora.pth", "best_brain.pth"):
            p = os.path.join(sd, cand)
            if os.path.exists(p):
                ckpt_path = p
                break
        if ckpt_path is None:
            print(f"[Warning] No checkpoint found in {sd}, skipping unified export.")
            continue

        ckpt = torch.load(ckpt_path, map_location="cpu")
        lora_only = {
            k: (v.half() if torch.is_floating_point(v) else v)
            for k, v in ckpt.get("peft_state_dict", {}).items()
            if "lora_" in k
        }
        seed_checkpoints[seed_name] = {
            "peft_lora_state_dict": lora_only,
            "head_pulldown": ckpt["head_pulldown"],
            "head_liver": ckpt["head_liver"],
            "head_brain": ckpt["head_brain"],
        }

    bundle = {
        "num_seeds": len(seed_checkpoints),
        "model_config": {
            "base_model_name": MODEL_NAME,
            "num_batches": len(BATCH_MAP),
            "lora_r": NUM_LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "batch_emb_dim": 32,
            "pulldown_target_dim": 3,
            "pulldown_noise_dim": 1,
        },
        "seed_checkpoints": seed_checkpoints,
    }
    torch.save(bundle, out_path)
    print(f"📦 Unified TriLoRA 5-seed ensemble saved to {out_path}")


def evaluate_ensemble(seed_dirs):
    global CURRENT_LOG_FILE
    ens_dir = os.path.join(BASE_CHECKPOINT_DIR, "ensemble")
    os.makedirs(ens_dir, exist_ok=True)
    CURRENT_LOG_FILE = os.path.join(ens_dir, "ensemble_metrics.json")

    data = [np.load(os.path.join(d, "test_predictions.npz")) for d in seed_dirs]

    p_abs = np.stack([d['preds_p_abs'] for d in data], axis=0)
    i_abs = np.stack([d['preds_i_abs'] for d in data], axis=0)
    l_pr, l_ir = data[0]['labels_p_raw'], data[0]['labels_i_raw']

    p_mean, p_std = np.mean(p_abs, axis=0), np.std(p_abs, axis=0)
    i_mean, i_std = np.mean(i_abs, axis=0), np.std(i_abs, axis=0)

    summary = {"num_seeds": len(data), "seed_dirs": seed_dirs, "targets": {}, "derived_targets": {}, "reliability_policy": {}}

    def log_uncertainties(prefix, target_idx, mean, std, label):
        mask = np.isfinite(mean) & np.isfinite(std) & np.isfinite(label)
        if mask.sum() >= 20:
            err = np.abs(mean[mask] - label[mask])
            unc_epistemic = calculate_metrics_numpy(std[mask], err)
            safe_log({
                f"Ensemble/Uncertainty/{prefix}/mean_std_epistemic": float(np.mean(std[mask])),
                f"Ensemble/Uncertainty/{prefix}/epistemic_error_spearman": unc_epistemic.get('Spearman', 0.0)
            })

    for j, t in enumerate(PULLDOWN_TARGETS):
        m = log_metrics_for_target("Ensemble/TestAbs/pulldown", t, p_mean[:, j], l_pr[:, j])
        if 'Spearman' in m:
            summary["targets"][t] = m
        log_uncertainties(t, j, p_mean[:, j], p_std[:, j], l_pr[:, j])

    for j, t in enumerate(INVIVO_TARGETS):
        m = log_metrics_for_target("Ensemble/TestAbs/invivo", t, i_mean[:, j], l_ir[:, j])
        if 'Spearman' in m:
            summary["targets"][t] = m
        log_uncertainties(t, j, i_mean[:, j], i_std[:, j], l_ir[:, j])

    ht_spec, mt_spec = p_mean[:, 0] - p_mean[:, 3], p_mean[:, 1] - p_mean[:, 3]
    de_liv, trans = -i_mean[:, 0], i_mean[:, 1]
    l_ht, l_mt = l_pr[:, 0] - l_pr[:, 3], l_pr[:, 1] - l_pr[:, 3]
    l_dl, l_tr = -l_ir[:, 0], l_ir[:, 1]

    for name, pred, label in [("htfr1_specificity", ht_spec, l_ht), ("mtfr1_specificity", mt_spec, l_mt),
                              ("de_liver", de_liv, l_dl), ("transduction", trans, l_tr)]:
        summary["derived_targets"][name] = log_metrics_for_target("Ensemble/TestAbsDerived", name, pred, label)

    seed_ht_spec = p_abs[:, :, 0] - p_abs[:, :, 3]
    seed_mt_spec = p_abs[:, :, 1] - p_abs[:, :, 3]
    seed_de_liv = -i_abs[:, :, 0]
    seed_trans = i_abs[:, :, 1]

    for name, seed_preds, label in [
        ("htfr1_specificity", seed_ht_spec, l_ht),
        ("mtfr1_specificity", seed_mt_spec, l_mt),
        ("de_liver", seed_de_liv, l_dl),
        ("transduction", seed_trans, l_tr)
    ]:
        mean_p = np.mean(seed_preds, axis=0)
        std_p = np.std(seed_preds, axis=0)
        log_uncertainties(name, 0, mean_p, std_p, label)

    for name, m in summary["derived_targets"].items():
        sp = m.get('Spearman', 0.0) if m else 0.0
        if not np.isfinite(sp):
            policy = "monitor_only"
        elif sp >= 0.75:
            policy = "primary_reward"
        elif sp >= 0.60:
            policy = "primary_reward_with_uncertainty"
        elif sp >= 0.45:
            policy = "constraint_or_auxiliary"
        else:
            policy = "monitor_only"
        summary["reliability_policy"][name] = {"spearman": float(sp), "policy": policy}

    safe_log({f"Ensemble/Reliability/{k}_spearman": summary["derived_targets"].get(k, {}).get("Spearman", 0.0) for k in ['transduction', 'htfr1_specificity', 'mtfr1_specificity', 'de_liver']})

    with open(os.path.join(BASE_CHECKPOINT_DIR, "ensemble_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print_derived_metrics_table("Ensemble | Derived Objectives (Test Set)", summary["derived_targets"])
    export_unified_ensemble_checkpoint(seed_dirs, BASE_CHECKPOINT_DIR)


# ====================================================================
# 13. Main
# ====================================================================

def main():
    print("=" * 100)
    print("TriLoRA (3-Stage Decoupled + Brain Warm-Start) 5-Seed Ensemble with Huber Loss")
    print("=" * 100)

    os.environ['SWANLAB_LOG_LEVEL'] = 'ERROR'
    seed_everything(SPLIT_SEED)

    swanlab.init(
        project=SWANLAB_PROJECT,
        name=RUN_PREFIX,
        config={
            "num_seeds": len(SEEDS),
            "seeds": SEEDS,
            "model_name": MODEL_NAME,
            "learning_rate": LEARNING_RATE,
            "brain_warmstart_lr": BRAIN_WARMSTART_LR,
            "warmstart_brain_lora": WARMSTART_BRAIN_LORA,
            "warmstart_brain_cnn": WARMSTART_BRAIN_CNN,
            "use_gradient_checkpointing": USE_GRADIENT_CHECKPOINTING,
            "epochs_pulldown": EPOCHS_PULLDOWN,
            "epochs_liver": EPOCHS_LIVER,
            "epochs_brain": EPOCHS_BRAIN,
            "loss_function": "HuberLoss",
            "architecture": "TriLoRA_BrainWarmStart",
            "resume_enabled": ENABLE_RESUME,
            "disable_nvml_monitor": True,
        },
        logdir=BASE_CHECKPOINT_DIR
    )

    progress = load_global_progress()
    df_pulldown, df_invivo = load_raw_data()
    train_p, val_p, test_p, train_i, val_i, test_i = prepare_normalized_data(df_pulldown, df_invivo)

    seed_dirs = []
    for seed in SEEDS:
        progress["current_seed"] = seed
        progress["status"] = "training"
        save_global_progress(progress)
        try:
            seed_dir = train_seed(seed, train_p, val_p, test_p, train_i, val_i, test_i)
            seed_dirs.append(seed_dir)
            if seed not in progress["completed_seeds"]:
                progress["completed_seeds"].append(seed)
            progress["current_seed"] = None
            progress["status"] = "idle"
            save_global_progress(progress)
        except Exception:
            progress["status"] = "error"
            save_global_progress(progress)
            raise

    progress["status"] = "ensemble_evaluation"
    save_global_progress(progress)
    evaluate_ensemble(seed_dirs)
    progress["status"] = "completed"
    save_global_progress(progress)

    swanlab.finish()
    print("\n🎉 All done.")


if __name__ == "__main__":
    main()

# trio_lora_inference
import os
import gc
import json
import pickle
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import EsmTokenizer, EsmModel
from peft import LoraConfig, get_peft_model, TaskType
from scipy.stats import norm
from scipy.interpolate import interp1d

warnings.filterwarnings('ignore')

MODEL_NAME = '/home/yyb/python_code/RLCode/DualLoRA_inference_code/ESM2_models/esm2_t33_650M_UR50D'
if not os.path.exists(MODEL_NAME):
    MODEL_NAME = 'facebook/esm2_t33_650M_UR50D'

CLIP_NORM_PRED = 3.0


class GaussianRankScaler:
    def __init__(self):
        self.train_values = None
        self.interp_func = None

    def fit_transform(self, series: pd.Series) -> np.ndarray:
        pass

    def inverse_transform(self, pred_values: np.ndarray) -> np.ndarray:
        if self.interp_func is None:
            return pred_values
        return self.interp_func(np.asarray(pred_values))


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "GaussianRankScaler":
            return GaussianRankScaler
        return super().find_class(module, name)


class TaskHead(nn.Module):
    def __init__(self, hidden_size: int, num_batches: int, target_dim: int = 1, noise_dim: int = 0, batch_emb_dim: int = 32):
        super().__init__()
        self.batch_emb_dim = batch_emb_dim
        self.batch_embedding = nn.Embedding(num_batches + 1, self.batch_emb_dim) if self.batch_emb_dim > 0 else None

        self.cnn = nn.Sequential(
            nn.Conv1d(hidden_size, 256, 3, padding=1), nn.GELU(), nn.BatchNorm1d(256),
            nn.Conv1d(256, 128, 3, padding=1), nn.GELU(), nn.BatchNorm1d(128)
        )
        self.global_pool = nn.AdaptiveMaxPool1d(1)
        self.target_dim = target_dim
        self.noise_dim = noise_dim
        head_input_dim = 128 + self.batch_emb_dim

        self.target_regressor = nn.Sequential(
            nn.Linear(head_input_dim, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, target_dim)
        )
        if noise_dim > 0:
            self.noise_regressor = nn.Sequential(
                nn.Linear(head_input_dim, 256), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(256, 128), nn.GELU(), nn.Linear(128, noise_dim)
            )

    def forward(self, sequence_output, batch_ids, batch_dropout_rate=0.0):
        x = self.global_pool(self.cnn(sequence_output.permute(0, 2, 1))).squeeze(-1)
        if self.batch_embedding is not None:
            batch_ids = batch_ids.to(self.batch_embedding.weight.device)
            features = torch.cat([x, self.batch_embedding(batch_ids)], dim=1)
        else:
            features = x

        target_preds = self.target_regressor(features)
        if self.noise_dim > 0:
            return torch.cat([target_preds, self.noise_regressor(features)], dim=-1)
        return target_preds


class SharedBackboneTriLoRAEnsemble(nn.Module):
    def __init__(
        self,
        base_model_name: str,
        num_batches: int,
        role_seeds: Dict[str, List[str]],
        lora_r: int = 64,
        lora_alpha: int = 128,
        batch_emb_dim: int = 32,
        pulldown_target_dim: int = 3,
        pulldown_noise_dim: int = 1,
        device: torch.device = torch.device("cuda:0"),
    ):
        super().__init__()
        self.device = device
        self.role_seeds = role_seeds

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.backbone_dtype = dtype
        print(f"Loading SINGLE shared {dtype} ESM2-650M backbone...")
        base = EsmModel.from_pretrained(base_model_name, torch_dtype=dtype)
        base.config.use_cache = False

        def make_cfg():
            return LoraConfig(
                r=lora_r, lora_alpha=lora_alpha,
                target_modules=["query", "key", "value", "dense", "intermediate.dense", "output.dense"],
                lora_dropout=0.1, bias="none", task_type=TaskType.FEATURE_EXTRACTION,
            )

        all_adapters = []
        for role, s_list in role_seeds.items():
            for s_name in s_list:
                all_adapters.append(f"{s_name}_{role}")
        assert len(all_adapters) > 0, "At least one adapter must be active!"

        self.peft_model = get_peft_model(base, make_cfg(), adapter_name=all_adapters[0])
        for ad_name in all_adapters[1:]:
            self.peft_model.add_adapter(ad_name, make_cfg())

        hs = base.config.hidden_size
        self.heads = nn.ModuleDict()
        unique_seeds = sorted(list({s for s_list in role_seeds.values() for s in s_list}))
        for s_name in unique_seeds:
            sub = nn.ModuleDict()
            if s_name in role_seeds.get("pulldown", []):
                sub["pulldown"] = TaskHead(hs, num_batches, target_dim=pulldown_target_dim, noise_dim=pulldown_noise_dim, batch_emb_dim=batch_emb_dim)
            if s_name in role_seeds.get("liver", []):
                sub["liver"] = TaskHead(hs, num_batches, target_dim=1, noise_dim=0, batch_emb_dim=batch_emb_dim)
            if s_name in role_seeds.get("brain", []):
                sub["brain"] = TaskHead(hs, num_batches, target_dim=1, noise_dim=0, batch_emb_dim=batch_emb_dim)
            self.heads[s_name] = sub

    def load_seed_weights(self, s_name: str, peft_sd: dict, head_p: dict, head_l: dict, head_b: dict):
        remapped = {}
        active_for_seed = [r for r, sl in self.role_seeds.items() if s_name in sl]
        for k, v in peft_sd.items():
            if "lora_" not in k:
                continue
            for r in active_for_seed:
                if f".{r}." in k:
                    remapped[k.replace(f".{r}.", f".{s_name}_{r}.")] = v
        if remapped:
            self.peft_model.load_state_dict(remapped, strict=False)

        if "pulldown" in active_for_seed:
            self.heads[s_name]["pulldown"].load_state_dict(head_p)
        if "liver" in active_for_seed:
            self.heads[s_name]["liver"].load_state_dict(head_l)
        if "brain" in active_for_seed:
            self.heads[s_name]["brain"].load_state_dict(head_b)

    def finalize_device_and_dtype(self):
        self.peft_model.to(device=self.device, dtype=self.backbone_dtype)
        self.heads.to(device=self.device, dtype=torch.float32)
        self.eval()

    @torch.inference_mode()
    def forward_adapter(self, s_name: str, role: str, input_ids: torch.Tensor, attention_mask: torch.Tensor, batch_ids: torch.Tensor) -> torch.Tensor:
        ad_name = f"{s_name}_{role}"
        if self.peft_model.active_adapter != ad_name:
            self.peft_model.set_adapter(ad_name)
        outputs = self.peft_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False)
        seq_out = (outputs.last_hidden_state * attention_mask.unsqueeze(-1)).float()
        return self.heads[s_name][role](seq_out, batch_ids, batch_dropout_rate=0.0)


class MergedTriLoRAEnsemble(nn.Module):
    def __init__(
        self,
        base_model_name: str,
        num_batches: int,
        role_seeds: Dict[str, List[str]],
        lora_r: int = 64,
        lora_alpha: int = 128,
        batch_emb_dim: int = 32,
        pulldown_target_dim: int = 3,
        pulldown_noise_dim: int = 1,
        device: torch.device = torch.device("cuda:0"),
        compile_models: bool = False,
    ):
        super().__init__()
        self.device = device
        self.role_seeds = role_seeds
        self.lora_scaling = float(lora_alpha) / float(lora_r)
        self.compile_models = compile_models

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.backbone_dtype = dtype
        total_adapters = sum(len(v) for v in role_seeds.values())
        print(f"🚀 [Fast Merged Mode] Loading base {dtype} ESM2-650M and cloning for {total_adapters} adapters...")

        self.base_template = EsmModel.from_pretrained(base_model_name, torch_dtype=dtype)
        self.base_template.config.use_cache = False
        hs = self.base_template.config.hidden_size

        self.backbones = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        unique_seeds = sorted(list({s for s_list in role_seeds.values() for s in s_list}))
        for s_name in unique_seeds:
            sub = nn.ModuleDict()
            if s_name in role_seeds.get("pulldown", []):
                sub["pulldown"] = TaskHead(hs, num_batches, target_dim=pulldown_target_dim, noise_dim=pulldown_noise_dim, batch_emb_dim=batch_emb_dim)
                self.backbones[f"{s_name}_pulldown"] = deepcopy(self.base_template)
            if s_name in role_seeds.get("liver", []):
                sub["liver"] = TaskHead(hs, num_batches, target_dim=1, noise_dim=0, batch_emb_dim=batch_emb_dim)
                self.backbones[f"{s_name}_liver"] = deepcopy(self.base_template)
            if s_name in role_seeds.get("brain", []):
                sub["brain"] = TaskHead(hs, num_batches, target_dim=1, noise_dim=0, batch_emb_dim=batch_emb_dim)
                self.backbones[f"{s_name}_brain"] = deepcopy(self.base_template)
            self.heads[s_name] = sub

        del self.base_template
        gc.collect()

    @torch.no_grad()
    def load_seed_weights(self, s_name: str, peft_sd: dict, head_p: dict, head_l: dict, head_b: dict):
        active_for_seed = [r for r, sl in self.role_seeds.items() if s_name in sl]
        for r in active_for_seed:
            ad_name = f"{s_name}_{r}"
            backbone = self.backbones[ad_name]
            suffix_a = f".lora_A.{r}.weight"
            suffix_b = f".lora_B.{r}.weight"
            merged_layers = 0
            for k, lora_a in peft_sd.items():
                if not k.endswith(suffix_a):
                    continue
                kb = k[:-len(suffix_a)] + suffix_b
                if kb not in peft_sd:
                    continue
                lora_b = peft_sd[kb]
                mod_path = k[:-len(suffix_a)]
                if mod_path.startswith("base_model.model."):
                    mod_path = mod_path[len("base_model.model."):]
                elif mod_path.startswith("base_model."):
                    mod_path = mod_path[len("base_model."):]
                target_mod = backbone.get_submodule(mod_path)
                delta = self.lora_scaling * (lora_b.float() @ lora_a.float())
                assert delta.shape == target_mod.weight.shape, f"Shape mismatch at {mod_path}: {delta.shape} vs {target_mod.weight.shape}"
                target_mod.weight.data = (target_mod.weight.data.float() + delta).to(dtype=self.backbone_dtype)
                merged_layers += 1
            print(f"   ✅ Merged {merged_layers} LoRA layers into standalone {self.backbone_dtype} [{ad_name}]")

        if "pulldown" in active_for_seed:
            self.heads[s_name]["pulldown"].load_state_dict(head_p)
        if "liver" in active_for_seed:
            self.heads[s_name]["liver"].load_state_dict(head_l)
        if "brain" in active_for_seed:
            self.heads[s_name]["brain"].load_state_dict(head_b)

    def finalize_device_and_dtype(self):
        self.backbones.to(device=self.device, dtype=self.backbone_dtype)
        self.heads.to(device=self.device, dtype=torch.float32)
        self.eval()
        if self.compile_models and hasattr(torch, "compile"):
            print("⚡ Compiling merged ESM2 backbones with torch.compile (mode='default', dynamic=True)...")
            for ad_name in list(self.backbones.keys()):
                self.backbones[ad_name] = torch.compile(self.backbones[ad_name], mode="default", dynamic=True)

    @torch.inference_mode()
    def forward_adapter(self, s_name: str, role: str, input_ids: torch.Tensor, attention_mask: torch.Tensor, batch_ids: torch.Tensor) -> torch.Tensor:
        ad_name = f"{s_name}_{role}"
        outputs = self.backbones[ad_name](input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False)
        seq_out = (outputs.last_hidden_state.clone() * attention_mask.unsqueeze(-1)).float()
        return self.heads[s_name][role](seq_out, batch_ids, batch_dropout_rate=0.0)


class TrioLoRAPredictor:
    def __init__(
        self,
        checkpoint_dir: str,
        base_model_name: str = MODEL_NAME,
        max_len: int = 70,
        device: Optional[str] = None,
        active_roles: Tuple[str, ...] = ("pulldown", "liver", "brain"),
        seeds_per_role: Optional[Dict[str, int]] = None,
        merge_lora: bool = True,
        compile_models: bool = False,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = torch.device(device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.active_roles = tuple(active_roles)

        meta_path = self.checkpoint_dir / "ensemble_metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)
            cand_model = self.meta.get("model_name", base_model_name)
            if os.path.exists(cand_model):
                base_model_name = cand_model
        else:
            self.meta = {}

        self.max_len = self.meta.get("max_len", max_len)

        batch_map_path = self.checkpoint_dir / "batch_map.json"
        if batch_map_path.exists():
            with open(batch_map_path, "r", encoding="utf-8") as f:
                self.batch_map = json.load(f)
        else:
            self.batch_map = {
                'oligo2': 1, 'oligo2_invivo': 2, 'oligo3': 3, 'oligo3_invivo': 4,
                'oligo4': 5, 'oligo4_invivo': 6, 'oligo7': 7, 'oligoY': 8,
            }
        self.num_batches = self.meta.get("num_batches", len(self.batch_map))

        scaler_path = next((self.checkpoint_dir / c for c in ("target_scalers_train_only.pkl", "target_scalers.pkl") if (self.checkpoint_dir / c).exists()), None)
        if scaler_path is None:
            raise FileNotFoundError(f"No target scaler .pkl found in {checkpoint_dir}")
        with open(scaler_path, 'rb') as f:
            self.scalers = _CompatUnpickler(f).load()

        self.tokenizer = EsmTokenizer.from_pretrained(base_model_name)
        seeds_per_role = seeds_per_role or {}

        unified_path = self.checkpoint_dir / "final_trio_lora_ensemble.pth"
        if unified_path.exists():
            print(f"✅ Loading unified ensemble: {unified_path}")
            bundle = torch.load(unified_path, map_location="cpu")
            seed_ckpts = bundle["seed_checkpoints"]
            m_cfg = bundle.get("model_config", {})
            all_seed_names = sorted(list(seed_ckpts.keys()))
            self.role_seeds = {
                r: all_seed_names[:min(seeds_per_role.get(r, len(all_seed_names)), len(all_seed_names))]
                for r in self.active_roles
            }
            if merge_lora:
                self.ensemble_model = MergedTriLoRAEnsemble(
                    base_model_name=base_model_name,
                    num_batches=m_cfg.get("num_batches", self.num_batches),
                    role_seeds=self.role_seeds,
                    lora_r=m_cfg.get("lora_r", 64),
                    lora_alpha=m_cfg.get("lora_alpha", 128),
                    batch_emb_dim=m_cfg.get("batch_emb_dim", 32),
                    pulldown_target_dim=m_cfg.get("pulldown_target_dim", 3),
                    pulldown_noise_dim=m_cfg.get("pulldown_noise_dim", 1),
                    device=self.device,
                    compile_models=compile_models,
                )
            else:
                self.ensemble_model = SharedBackboneTriLoRAEnsemble(
                    base_model_name=base_model_name,
                    num_batches=m_cfg.get("num_batches", self.num_batches),
                    role_seeds=self.role_seeds,
                    lora_r=m_cfg.get("lora_r", 64),
                    lora_alpha=m_cfg.get("lora_alpha", 128),
                    batch_emb_dim=m_cfg.get("batch_emb_dim", 32),
                    pulldown_target_dim=m_cfg.get("pulldown_target_dim", 3),
                    pulldown_noise_dim=m_cfg.get("pulldown_noise_dim", 1),
                    device=self.device,
                )
            needed_seeds = sorted(list({s for sl in self.role_seeds.values() for s in sl}))
            for s_name in needed_seeds:
                sc = seed_ckpts[s_name]
                self.ensemble_model.load_seed_weights(
                    s_name, sc["peft_lora_state_dict"],
                    sc["head_pulldown"], sc["head_liver"], sc["head_brain"],
                )
            del bundle, seed_ckpts
        else:
            seed_dirs = sorted([d for d in self.checkpoint_dir.glob("seed_*") if d.is_dir()]) or [self.checkpoint_dir]
            all_seed_names = [d.name if d != self.checkpoint_dir else "seed_0" for d in seed_dirs]
            self.role_seeds = {
                r: all_seed_names[:min(seeds_per_role.get(r, len(all_seed_names)), len(all_seed_names))]
                for r in self.active_roles
            }
            if merge_lora:
                self.ensemble_model = MergedTriLoRAEnsemble(
                    base_model_name=base_model_name,
                    num_batches=self.num_batches,
                    role_seeds=self.role_seeds,
                    lora_r=self.meta.get("lora_r", 64),
                    lora_alpha=self.meta.get("lora_alpha", 128),
                    batch_emb_dim=self.meta.get("batch_emb_dim", 32),
                    pulldown_target_dim=self.meta.get("pulldown_target_dim", 3),
                    pulldown_noise_dim=self.meta.get("pulldown_noise_dim", 1),
                    device=self.device,
                    compile_models=compile_models,
                )
            else:
                self.ensemble_model = SharedBackboneTriLoRAEnsemble(
                    base_model_name=base_model_name,
                    num_batches=self.num_batches,
                    role_seeds=self.role_seeds,
                    lora_r=self.meta.get("lora_r", 64),
                    lora_alpha=self.meta.get("lora_alpha", 128),
                    batch_emb_dim=self.meta.get("batch_emb_dim", 32),
                    pulldown_target_dim=self.meta.get("pulldown_target_dim", 3),
                    pulldown_noise_dim=self.meta.get("pulldown_noise_dim", 1),
                    device=self.device,
                )
            needed_set = {s for sl in self.role_seeds.values() for s in sl}
            for s_name, s_dir in zip(all_seed_names, seed_dirs):
                if s_name not in needed_set:
                    continue
                ckpt = self._load_and_merge_seed_dir(s_dir)
                self.ensemble_model.load_seed_weights(
                    s_name, ckpt["peft_state_dict"],
                    ckpt["head_pulldown"], ckpt["head_liver"], ckpt["head_brain"],
                )
                del ckpt

        self.ensemble_model.finalize_device_and_dtype()
        gc.collect()
        torch.cuda.empty_cache()

        self.WT_570_578, self.WT_579_588 = "NPVATESYG", "QVATNHQSAQ"
        self.WT_589_601, self.WT_602_610 = "AQAQTGWVQNQGI", "LPGMVWQDR"
        self.skeleton_insertion = self.WT_570_578 + self.WT_579_588 + "{fragment}" + self.WT_589_601 + self.WT_602_610
        self.skeleton_replacement = self.WT_570_578 + "{fragment}" + self.WT_602_610
        print(f"🚀 TrioLoRAPredictor ready (merge_lora={merge_lora})! Active roles & seeds: { {r: len(v) for r, v in self.role_seeds.items()} }")

    def _load_and_merge_seed_dir(self, s_dir: Path) -> dict:
        for cand in ("final_trio_lora.pth", "final_dual_lora.pth", "best_brain.pth"):
            p = s_dir / cand
            if p.exists():
                return torch.load(p, map_location="cpu")
        merged_peft, merged = {}, {}
        for role, fname, head_key in [
            ("pulldown", "best_pulldown.pth", "head_pulldown"),
            ("liver", "best_liver.pth", "head_liver"),
            ("brain", "best_brain.pth", "head_brain"),
        ]:
            p = s_dir / fname
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint in {s_dir}: {fname}")
            c = torch.load(p, map_location="cpu")
            for k, v in c["peft_state_dict"].items():
                if f".{role}." in k:
                    merged_peft[k] = v
            merged[head_key] = c[head_key]
        merged["peft_state_dict"] = merged_peft
        return merged

    def _build_inputs(self, sequences: List[str], sources: List[Optional[str]]):
        full_seqs, batch_ids = [], []
        for seq, src in zip(sequences, sources):
            s = str(seq).upper().strip()
            bid = self.batch_map.get(str(src), 0) if src is not None else 0
            if src is None or len(s) == 48:
                full_seqs.append(s)
            else:
                src_str = str(src).lower()
                if 'oligo2' in src_str or 'oligo3' in src_str or 'oligoy' in src_str or abs(len(s) - 7) <= 2:
                    full_seqs.append(self.skeleton_insertion.format(fragment=s))
                else:
                    full_seqs.append(self.skeleton_replacement.format(fragment=s))
            batch_ids.append(bid)
        return full_seqs, batch_ids

    def _norm_to_abs(self, pred_norm: np.ndarray, target_names: List[str]) -> np.ndarray:
        pred_norm = np.nan_to_num(pred_norm, nan=0.0, posinf=CLIP_NORM_PRED, neginf=-CLIP_NORM_PRED)
        pred_norm = np.clip(pred_norm, -CLIP_NORM_PRED, CLIP_NORM_PRED)
        out = np.full(pred_norm.shape, np.nan, dtype=float)
        for j, name in enumerate(target_names):
            out[:, j] = self.scalers[name].inverse_transform(pred_norm[:, j]) if name in self.scalers else pred_norm[:, j]
        return out

    @torch.inference_mode()
    def predict(self, sequences: List[str], sources: Optional[List[str]] = None, batch_size: int = 384, num_workers: int = 0) -> pd.DataFrame:
        if sources is None:
            sources = [None] * len(sequences)
        n_total = len(sequences)
        full_seqs, batch_ids_list = self._build_inputs(sequences, sources)
        pulldown_targets = ['htfr1', 'mtfr1', 'fitness', 'hufc']

        enc = self.tokenizer(full_seqs, truncation=True, padding=True, max_length=self.max_len, return_tensors='pt')
        all_input_ids = enc['input_ids'].to(self.device, non_blocking=True)
        all_attn_mask = enc['attention_mask'].to(self.device, non_blocking=True)
        all_batch_ids = torch.tensor(batch_ids_list, dtype=torch.long, device=self.device)

        role_outputs = {r: {s: [] for s in sl} for r, sl in self.role_seeds.items()}
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            ids_b, mask_b, bids_b = all_input_ids[start:end], all_attn_mask[start:end], all_batch_ids[start:end]
            for r, sl in self.role_seeds.items():
                for s_name in sl:
                    out = self.ensemble_model.forward_adapter(s_name, r, ids_b, mask_b, bids_b)
                    if r in ("liver", "brain"):
                        out = out.reshape(-1, 1)
                    role_outputs[r][s_name].append(out)

        del all_input_ids, all_attn_mask, all_batch_ids

        df_results = pd.DataFrame({
            'sequence': sequences,
            'source': sources if sources[0] is not None else ['Unknown'] * n_total
        })

        if "pulldown" in self.role_seeds:
            sl = self.role_seeds["pulldown"]
            p_norm = torch.stack([torch.cat(role_outputs["pulldown"][s], dim=0) for s in sl], dim=0).cpu().numpy()
            p_abs = np.stack([self._norm_to_abs(p_norm[k], pulldown_targets) for k in range(len(sl))], axis=0)
            p_mean, p_std = np.mean(p_abs, axis=0), np.std(p_abs, axis=0)
            for j, col in enumerate(pulldown_targets):
                df_results[f'{col}_raw_score'] = np.mean(p_norm[:, :, j], axis=0)
                df_results[f'{col}_absolute'] = p_mean[:, j]
                df_results[f'{col}_absolute_mean'] = p_mean[:, j]
                df_results[f'{col}_absolute_std'] = p_std[:, j]
            ht_spec = p_abs[:, :, 0] - p_abs[:, :, 3]
            mt_spec = p_abs[:, :, 1] - p_abs[:, :, 3]
            df_results['htfr1_specificity_mean'], df_results['htfr1_specificity_std'] = np.mean(ht_spec, axis=0), np.std(ht_spec, axis=0)
            df_results['mtfr1_specificity_mean'], df_results['mtfr1_specificity_std'] = np.mean(mt_spec, axis=0), np.std(mt_spec, axis=0)
        else:
            for col in pulldown_targets + ['htfr1_specificity', 'mtfr1_specificity']:
                if col in pulldown_targets:
                    df_results[f'{col}_raw_score'] = 0.0
                    df_results[f'{col}_absolute'] = 0.0
                    df_results[f'{col}_absolute_mean'] = 0.0
                    df_results[f'{col}_absolute_std'] = 0.0
                else:
                    df_results[f'{col}_mean'] = 0.0
                    df_results[f'{col}_std'] = 0.0

        if "liver" in self.role_seeds:
            sl = self.role_seeds["liver"]
            l_norm = torch.stack([torch.cat(role_outputs["liver"][s], dim=0) for s in sl], dim=0).cpu().numpy()
            l_abs = np.stack([self._norm_to_abs(l_norm[k], ['liver_enr']) for k in range(len(sl))], axis=0)[:, :, 0]
            df_results['liver_enr_raw_score'] = np.mean(l_norm[:, :, 0], axis=0)
            df_results['liver_enr_absolute'] = np.mean(l_abs, axis=0)
            df_results['liver_enr_absolute_mean'] = np.mean(l_abs, axis=0)
            df_results['liver_enr_absolute_std'] = np.std(l_abs, axis=0)
            df_results['de_liver_mean'] = np.mean(-l_abs, axis=0)
            df_results['de_liver_std'] = np.std(-l_abs, axis=0)
        else:
            for k in ('liver_enr_raw_score', 'liver_enr_absolute', 'liver_enr_absolute_mean', 'liver_enr_absolute_std', 'de_liver_mean', 'de_liver_std'):
                df_results[k] = 0.0

        if "brain" in self.role_seeds:
            sl = self.role_seeds["brain"]
            b_norm = torch.stack([torch.cat(role_outputs["brain"][s], dim=0) for s in sl], dim=0).cpu().numpy()
            b_norm_clipped = np.clip(
                np.nan_to_num(b_norm[:, :, 0], nan=0.0, posinf=CLIP_NORM_PRED, neginf=-CLIP_NORM_PRED),
                -CLIP_NORM_PRED, CLIP_NORM_PRED
            )
            b_abs = np.stack([self._norm_to_abs(b_norm[k], ['tfr1_brain_enr']) for k in range(len(sl))], axis=0)[:, :, 0]
            df_results['tfr1_brain_enr_raw_score'] = np.mean(b_norm[:, :, 0], axis=0)
            df_results['tfr1_brain_enr_norm_mean'] = np.mean(b_norm_clipped, axis=0)
            df_results['tfr1_brain_enr_norm_std'] = np.std(b_norm_clipped, axis=0)
            df_results['tfr1_brain_enr_absolute'] = np.mean(b_abs, axis=0)
            df_results['tfr1_brain_enr_absolute_mean'] = np.mean(b_abs, axis=0)
            df_results['tfr1_brain_enr_absolute_std'] = np.std(b_abs, axis=0)
            df_results['transduction_mean'] = np.mean(b_abs, axis=0)
            df_results['transduction_std'] = np.std(b_abs, axis=0)
        else:
            for k in (
                'tfr1_brain_enr_raw_score', 'tfr1_brain_enr_norm_mean', 'tfr1_brain_enr_norm_std',
                'tfr1_brain_enr_absolute', 'tfr1_brain_enr_absolute_mean', 'tfr1_brain_enr_absolute_std',
                'transduction_mean', 'transduction_std'
            ):
                df_results[k] = 0.0

        return df_results


AAVPredictor = TrioLoRAPredictor

#env
import torch
from typing import List, Tuple, Callable, Optional
from torch.distributions import Categorical
import sys
import copy
from GPTModel.load_data import AminoAcidTokenizer

class LlmProteinEnv(object):
    def __init__(
            self, 
            tokenizer: AminoAcidTokenizer,
            max_seq_len: int, 
            reward_fn: Callable[[List[str]], float]):
        
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.reward_fn = reward_fn
        self.eos_id = tokenizer.eos_id 
        
        self.batch_size = 0
        self.device = None
        self.is_done: torch.Tensor = None

    def reset(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        self.device = prompt_ids.device
        self.batch_size = prompt_ids.size(0)
        # current_ids: (B, L)
        self.current_ids: torch.Tensor = prompt_ids.clone()
        
        # is_done: (B,)
        self.is_done: torch.Tensor = torch.zeros(
            (self.batch_size, ), dtype=torch.bool, device=self.device)
        
        return self._encode_state()

    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, bool, dict]:
        """
            执行一步动作。
            Args:
                action: 动作ID张量, 形状必须为 (B,)
            Returns:
                next_state, instant_reward (B,), done_mask (标量), info
        """
        
        instant_reward = torch.zeros_like(action, dtype=torch.float)
        info: dict = {'final_reward': torch.zeros_like(action, dtype=torch.float)}
        
        if self.is_done.all():
            return self._encode_state(), instant_reward, True, info
        
        self.current_ids = torch.cat([self.current_ids, action.unsqueeze(dim=1)], dim=1)
        is_eos = (action == self.eos_id)
        is_max_len = (self.current_ids.size(1) >= self.max_seq_len)
        self.is_done = self.is_done | is_eos | is_max_len
        done_scalar: bool = self.is_done.all().item()
        
        if done_scalar:
            ids: torch.Tensor = self.current_ids.tolist()
            seqs: list[str] = self.tokenizer.batch_decode(sequences_ids=ids, skip_special_tokens=True)
            final_rewards: List[float] = self.reward_fn(seqs)
            if isinstance(final_rewards, list):
                instant_reward = torch.tensor(final_rewards, dtype=torch.float, device=self.device)
                info['final_reward'] = instant_reward.clone()
            if isinstance(final_rewards, dict):
                instant_reward = final_rewards
                info['final_reward'] = copy.deepcopy(instant_reward)
            
            info['final_sequence'] = seqs
        
        # next_state
        next_state = self._encode_state()

        return next_state, instant_reward, done_scalar, info

    def _encode_state(self) -> torch.Tensor:
        return self.current_ids
    