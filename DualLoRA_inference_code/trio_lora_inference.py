
# import os
# import gc
# import json
# import pickle
# import warnings
# from copy import deepcopy
# from pathlib import Path
# from typing import Dict, List, Optional, Tuple

# import numpy as np
# import pandas as pd
# import torch
# import torch.nn as nn
# from transformers import EsmTokenizer, EsmModel
# from peft import LoraConfig, get_peft_model, TaskType
# from scipy.stats import norm
# from scipy.interpolate import interp1d

# warnings.filterwarnings('ignore')

# MODEL_NAME = '/home/yyb/python_code/RLCode/DualLoRA_inference_code/ESM2_models/esm2_t33_650M_UR50D'
# if not os.path.exists(MODEL_NAME):
#     MODEL_NAME = 'facebook/esm2_t33_650M_UR50D'

# CLIP_NORM_PRED = 3.0


# class GaussianRankScaler:
#     def __init__(self):
#         self.train_values = None
#         self.interp_func = None

#     def fit_transform(self, series: pd.Series) -> np.ndarray:
#         pass

#     def inverse_transform(self, pred_values: np.ndarray) -> np.ndarray:
#         if self.interp_func is None:
#             return pred_values
#         return self.interp_func(np.asarray(pred_values))


# class _CompatUnpickler(pickle.Unpickler):
#     def find_class(self, module, name):
#         if name == "GaussianRankScaler":
#             return GaussianRankScaler
#         return super().find_class(module, name)


# class TaskHead(nn.Module):
#     def __init__(self, hidden_size: int, num_batches: int, target_dim: int = 1, noise_dim: int = 0, batch_emb_dim: int = 32):
#         super().__init__()
#         self.batch_emb_dim = batch_emb_dim
#         self.batch_embedding = nn.Embedding(num_batches + 1, self.batch_emb_dim) if self.batch_emb_dim > 0 else None

#         self.cnn = nn.Sequential(
#             nn.Conv1d(hidden_size, 256, 3, padding=1), nn.GELU(), nn.BatchNorm1d(256),
#             nn.Conv1d(256, 128, 3, padding=1), nn.GELU(), nn.BatchNorm1d(128)
#         )
#         self.global_pool = nn.AdaptiveMaxPool1d(1)
#         self.target_dim = target_dim
#         self.noise_dim = noise_dim
#         head_input_dim = 128 + self.batch_emb_dim

#         self.target_regressor = nn.Sequential(
#             nn.Linear(head_input_dim, 256), nn.GELU(), nn.Dropout(0.3),
#             nn.Linear(256, 128), nn.GELU(), nn.Linear(128, target_dim)
#         )
#         if noise_dim > 0:
#             self.noise_regressor = nn.Sequential(
#                 nn.Linear(head_input_dim, 256), nn.GELU(), nn.Dropout(0.3),
#                 nn.Linear(256, 128), nn.GELU(), nn.Linear(128, noise_dim)
#             )

#     def forward(self, sequence_output, batch_ids, batch_dropout_rate=0.0):
#         x = self.global_pool(self.cnn(sequence_output.permute(0, 2, 1))).squeeze(-1)
#         if self.batch_embedding is not None:
#             batch_ids = batch_ids.to(self.batch_embedding.weight.device)
#             features = torch.cat([x, self.batch_embedding(batch_ids)], dim=1)
#         else:
#             features = x

#         target_preds = self.target_regressor(features)
#         if self.noise_dim > 0:
#             return torch.cat([target_preds, self.noise_regressor(features)], dim=-1)
#         return target_preds


# class SharedBackboneTriLoRAEnsemble(nn.Module):
#     def __init__(
#         self,
#         base_model_name: str,
#         num_batches: int,
#         role_seeds: Dict[str, List[str]],
#         lora_r: int = 64,
#         lora_alpha: int = 128,
#         batch_emb_dim: int = 32,
#         pulldown_target_dim: int = 3,
#         pulldown_noise_dim: int = 1,
#         device: torch.device = torch.device("cuda:0"),
#     ):
#         super().__init__()
#         self.device = device
#         self.role_seeds = role_seeds

#         dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
#         self.backbone_dtype = dtype
#         print(f"Loading SINGLE shared {dtype} ESM2-650M backbone...")
#         base = EsmModel.from_pretrained(base_model_name, torch_dtype=dtype)
#         base.config.use_cache = False

#         def make_cfg():
#             return LoraConfig(
#                 r=lora_r, lora_alpha=lora_alpha,
#                 target_modules=["query", "key", "value", "dense", "intermediate.dense", "output.dense"],
#                 lora_dropout=0.1, bias="none", task_type=TaskType.FEATURE_EXTRACTION,
#             )

#         all_adapters = []
#         for role, s_list in role_seeds.items():
#             for s_name in s_list:
#                 all_adapters.append(f"{s_name}_{role}")
#         assert len(all_adapters) > 0, "At least one adapter must be active!"

#         self.peft_model = get_peft_model(base, make_cfg(), adapter_name=all_adapters[0])
#         for ad_name in all_adapters[1:]:
#             self.peft_model.add_adapter(ad_name, make_cfg())

#         hs = base.config.hidden_size
#         self.heads = nn.ModuleDict()
#         unique_seeds = sorted(list({s for s_list in role_seeds.values() for s in s_list}))
#         for s_name in unique_seeds:
#             sub = nn.ModuleDict()
#             if s_name in role_seeds.get("pulldown", []):
#                 sub["pulldown"] = TaskHead(hs, num_batches, target_dim=pulldown_target_dim, noise_dim=pulldown_noise_dim, batch_emb_dim=batch_emb_dim)
#             if s_name in role_seeds.get("liver", []):
#                 sub["liver"] = TaskHead(hs, num_batches, target_dim=1, noise_dim=0, batch_emb_dim=batch_emb_dim)
#             if s_name in role_seeds.get("brain", []):
#                 sub["brain"] = TaskHead(hs, num_batches, target_dim=1, noise_dim=0, batch_emb_dim=batch_emb_dim)
#             self.heads[s_name] = sub

#     def load_seed_weights(self, s_name: str, peft_sd: dict, head_p: dict, head_l: dict, head_b: dict):
#         remapped = {}
#         active_for_seed = [r for r, sl in self.role_seeds.items() if s_name in sl]
#         for k, v in peft_sd.items():
#             if "lora_" not in k:
#                 continue
#             for r in active_for_seed:
#                 if f".{r}." in k:
#                     remapped[k.replace(f".{r}.", f".{s_name}_{r}.")] = v
#         if remapped:
#             self.peft_model.load_state_dict(remapped, strict=False)

#         if "pulldown" in active_for_seed:
#             self.heads[s_name]["pulldown"].load_state_dict(head_p)
#         if "liver" in active_for_seed:
#             self.heads[s_name]["liver"].load_state_dict(head_l)
#         if "brain" in active_for_seed:
#             self.heads[s_name]["brain"].load_state_dict(head_b)

#     def finalize_device_and_dtype(self):
#         self.peft_model.to(device=self.device, dtype=self.backbone_dtype)
#         self.heads.to(device=self.device, dtype=torch.float32)
#         self.eval()

#     @torch.inference_mode()
#     def forward_adapter(self, s_name: str, role: str, input_ids: torch.Tensor, attention_mask: torch.Tensor, batch_ids: torch.Tensor) -> torch.Tensor:
#         ad_name = f"{s_name}_{role}"
#         if self.peft_model.active_adapter != ad_name:
#             self.peft_model.set_adapter(ad_name)
#         outputs = self.peft_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False)
#         seq_out = (outputs.last_hidden_state * attention_mask.unsqueeze(-1)).float()
#         return self.heads[s_name][role](seq_out, batch_ids, batch_dropout_rate=0.0)


# class MergedTriLoRAEnsemble(nn.Module):
#     def __init__(
#         self,
#         base_model_name: str,
#         num_batches: int,
#         role_seeds: Dict[str, List[str]],
#         lora_r: int = 64,
#         lora_alpha: int = 128,
#         batch_emb_dim: int = 32,
#         pulldown_target_dim: int = 3,
#         pulldown_noise_dim: int = 1,
#         device: torch.device = torch.device("cuda:0"),
#         compile_models: bool = False,
#     ):
#         super().__init__()
#         self.device = device
#         self.role_seeds = role_seeds
#         self.lora_scaling = float(lora_alpha) / float(lora_r)
#         self.compile_models = compile_models

#         dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
#         self.backbone_dtype = dtype
#         total_adapters = sum(len(v) for v in role_seeds.values())
#         print(f"🚀 [Fast Merged Mode] Loading base {dtype} ESM2-650M and cloning for {total_adapters} adapters...")

#         self.base_template = EsmModel.from_pretrained(base_model_name, torch_dtype=dtype)
#         self.base_template.config.use_cache = False
#         hs = self.base_template.config.hidden_size

#         self.backbones = nn.ModuleDict()
#         self.heads = nn.ModuleDict()
#         unique_seeds = sorted(list({s for s_list in role_seeds.values() for s in s_list}))
#         for s_name in unique_seeds:
#             sub = nn.ModuleDict()
#             if s_name in role_seeds.get("pulldown", []):
#                 sub["pulldown"] = TaskHead(hs, num_batches, target_dim=pulldown_target_dim, noise_dim=pulldown_noise_dim, batch_emb_dim=batch_emb_dim)
#                 self.backbones[f"{s_name}_pulldown"] = deepcopy(self.base_template)
#             if s_name in role_seeds.get("liver", []):
#                 sub["liver"] = TaskHead(hs, num_batches, target_dim=1, noise_dim=0, batch_emb_dim=batch_emb_dim)
#                 self.backbones[f"{s_name}_liver"] = deepcopy(self.base_template)
#             if s_name in role_seeds.get("brain", []):
#                 sub["brain"] = TaskHead(hs, num_batches, target_dim=1, noise_dim=0, batch_emb_dim=batch_emb_dim)
#                 self.backbones[f"{s_name}_brain"] = deepcopy(self.base_template)
#             self.heads[s_name] = sub

#         del self.base_template
#         gc.collect()

#     @torch.no_grad()
#     def load_seed_weights(self, s_name: str, peft_sd: dict, head_p: dict, head_l: dict, head_b: dict):
#         active_for_seed = [r for r, sl in self.role_seeds.items() if s_name in sl]
#         for r in active_for_seed:
#             ad_name = f"{s_name}_{r}"
#             backbone = self.backbones[ad_name]
#             suffix_a = f".lora_A.{r}.weight"
#             suffix_b = f".lora_B.{r}.weight"
#             merged_layers = 0
#             for k, lora_a in peft_sd.items():
#                 if not k.endswith(suffix_a):
#                     continue
#                 kb = k[:-len(suffix_a)] + suffix_b
#                 if kb not in peft_sd:
#                     continue
#                 lora_b = peft_sd[kb]
#                 mod_path = k[:-len(suffix_a)]
#                 if mod_path.startswith("base_model.model."):
#                     mod_path = mod_path[len("base_model.model."):]
#                 elif mod_path.startswith("base_model."):
#                     mod_path = mod_path[len("base_model."):]
#                 target_mod = backbone.get_submodule(mod_path)
#                 delta = self.lora_scaling * (lora_b.float() @ lora_a.float())
#                 assert delta.shape == target_mod.weight.shape, f"Shape mismatch at {mod_path}: {delta.shape} vs {target_mod.weight.shape}"
#                 target_mod.weight.data = (target_mod.weight.data.float() + delta).to(dtype=self.backbone_dtype)
#                 merged_layers += 1
#             print(f"   ✅ Merged {merged_layers} LoRA layers into standalone {self.backbone_dtype} [{ad_name}]")

#         if "pulldown" in active_for_seed:
#             self.heads[s_name]["pulldown"].load_state_dict(head_p)
#         if "liver" in active_for_seed:
#             self.heads[s_name]["liver"].load_state_dict(head_l)
#         if "brain" in active_for_seed:
#             self.heads[s_name]["brain"].load_state_dict(head_b)

#     def finalize_device_and_dtype(self):
#         self.backbones.to(device=self.device, dtype=self.backbone_dtype)
#         self.heads.to(device=self.device, dtype=torch.float32)
#         self.eval()
#         if self.compile_models and hasattr(torch, "compile"):
#             print("⚡ Compiling merged ESM2 backbones with torch.compile (mode='default', dynamic=True)...")
#             for ad_name in list(self.backbones.keys()):
#                 self.backbones[ad_name] = torch.compile(self.backbones[ad_name], mode="default", dynamic=True)

#     @torch.inference_mode()
#     def forward_adapter(self, s_name: str, role: str, input_ids: torch.Tensor, attention_mask: torch.Tensor, batch_ids: torch.Tensor) -> torch.Tensor:
#         ad_name = f"{s_name}_{role}"
#         outputs = self.backbones[ad_name](input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False)
#         seq_out = (outputs.last_hidden_state.clone() * attention_mask.unsqueeze(-1)).float()
#         return self.heads[s_name][role](seq_out, batch_ids, batch_dropout_rate=0.0)


# class TrioLoRAPredictor:
#     def __init__(
#         self,
#         checkpoint_dir: str,
#         base_model_name: str = MODEL_NAME,
#         max_len: int = 70,
#         device: Optional[str] = None,
#         active_roles: Tuple[str, ...] = ("pulldown", "liver", "brain"),
#         seeds_per_role: Optional[Dict[str, int]] = None,
#         merge_lora: bool = True,
#         compile_models: bool = False,
#     ):
#         self.checkpoint_dir = Path(checkpoint_dir)
#         self.device = torch.device(device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu"))
#         self.active_roles = tuple(active_roles)

#         meta_path = self.checkpoint_dir / "ensemble_metadata.json"
#         if meta_path.exists():
#             with open(meta_path, "r", encoding="utf-8") as f:
#                 self.meta = json.load(f)
#             cand_model = self.meta.get("model_name", base_model_name)
#             if os.path.exists(cand_model):
#                 base_model_name = cand_model
#         else:
#             self.meta = {}

#         self.max_len = self.meta.get("max_len", max_len)

#         batch_map_path = self.checkpoint_dir / "batch_map.json"
#         if batch_map_path.exists():
#             with open(batch_map_path, "r", encoding="utf-8") as f:
#                 self.batch_map = json.load(f)
#         else:
#             self.batch_map = {
#                 'oligo2': 1, 'oligo2_invivo': 2, 'oligo3': 3, 'oligo3_invivo': 4,
#                 'oligo4': 5, 'oligo4_invivo': 6, 'oligo7': 7, 'oligoY': 8,
#             }
#         self.num_batches = self.meta.get("num_batches", len(self.batch_map))

#         scaler_path = next((self.checkpoint_dir / c for c in ("target_scalers_train_only.pkl", "target_scalers.pkl") if (self.checkpoint_dir / c).exists()), None)
#         if scaler_path is None:
#             raise FileNotFoundError(f"No target scaler .pkl found in {checkpoint_dir}")
#         with open(scaler_path, 'rb') as f:
#             self.scalers = _CompatUnpickler(f).load()

#         self.tokenizer = EsmTokenizer.from_pretrained(base_model_name)
#         seeds_per_role = seeds_per_role or {}

#         unified_path = self.checkpoint_dir / "final_trio_lora_ensemble.pth"
#         if unified_path.exists():
#             print(f"✅ Loading unified ensemble: {unified_path}")
#             bundle = torch.load(unified_path, map_location="cpu")
#             seed_ckpts = bundle["seed_checkpoints"]
#             m_cfg = bundle.get("model_config", {})
#             all_seed_names = sorted(list(seed_ckpts.keys()))
#             self.role_seeds = {
#                 r: all_seed_names[:min(seeds_per_role.get(r, len(all_seed_names)), len(all_seed_names))]
#                 for r in self.active_roles
#             }
#             if merge_lora:
#                 self.ensemble_model = MergedTriLoRAEnsemble(
#                     base_model_name=base_model_name,
#                     num_batches=m_cfg.get("num_batches", self.num_batches),
#                     role_seeds=self.role_seeds,
#                     lora_r=m_cfg.get("lora_r", 64),
#                     lora_alpha=m_cfg.get("lora_alpha", 128),
#                     batch_emb_dim=m_cfg.get("batch_emb_dim", 32),
#                     pulldown_target_dim=m_cfg.get("pulldown_target_dim", 3),
#                     pulldown_noise_dim=m_cfg.get("pulldown_noise_dim", 1),
#                     device=self.device,
#                     compile_models=compile_models,
#                 )
#             else:
#                 self.ensemble_model = SharedBackboneTriLoRAEnsemble(
#                     base_model_name=base_model_name,
#                     num_batches=m_cfg.get("num_batches", self.num_batches),
#                     role_seeds=self.role_seeds,
#                     lora_r=m_cfg.get("lora_r", 64),
#                     lora_alpha=m_cfg.get("lora_alpha", 128),
#                     batch_emb_dim=m_cfg.get("batch_emb_dim", 32),
#                     pulldown_target_dim=m_cfg.get("pulldown_target_dim", 3),
#                     pulldown_noise_dim=m_cfg.get("pulldown_noise_dim", 1),
#                     device=self.device,
#                 )
#             needed_seeds = sorted(list({s for sl in self.role_seeds.values() for s in sl}))
#             for s_name in needed_seeds:
#                 sc = seed_ckpts[s_name]
#                 self.ensemble_model.load_seed_weights(
#                     s_name, sc["peft_lora_state_dict"],
#                     sc["head_pulldown"], sc["head_liver"], sc["head_brain"],
#                 )
#             del bundle, seed_ckpts
#         else:
#             seed_dirs = sorted([d for d in self.checkpoint_dir.glob("seed_*") if d.is_dir()]) or [self.checkpoint_dir]
#             all_seed_names = [d.name if d != self.checkpoint_dir else "seed_0" for d in seed_dirs]
#             self.role_seeds = {
#                 r: all_seed_names[:min(seeds_per_role.get(r, len(all_seed_names)), len(all_seed_names))]
#                 for r in self.active_roles
#             }
#             if merge_lora:
#                 self.ensemble_model = MergedTriLoRAEnsemble(
#                     base_model_name=base_model_name,
#                     num_batches=self.num_batches,
#                     role_seeds=self.role_seeds,
#                     lora_r=self.meta.get("lora_r", 64),
#                     lora_alpha=self.meta.get("lora_alpha", 128),
#                     batch_emb_dim=self.meta.get("batch_emb_dim", 32),
#                     pulldown_target_dim=self.meta.get("pulldown_target_dim", 3),
#                     pulldown_noise_dim=self.meta.get("pulldown_noise_dim", 1),
#                     device=self.device,
#                     compile_models=compile_models,
#                 )
#             else:
#                 self.ensemble_model = SharedBackboneTriLoRAEnsemble(
#                     base_model_name=base_model_name,
#                     num_batches=self.num_batches,
#                     role_seeds=self.role_seeds,
#                     lora_r=self.meta.get("lora_r", 64),
#                     lora_alpha=self.meta.get("lora_alpha", 128),
#                     batch_emb_dim=self.meta.get("batch_emb_dim", 32),
#                     pulldown_target_dim=self.meta.get("pulldown_target_dim", 3),
#                     pulldown_noise_dim=self.meta.get("pulldown_noise_dim", 1),
#                     device=self.device,
#                 )
#             needed_set = {s for sl in self.role_seeds.values() for s in sl}
#             for s_name, s_dir in zip(all_seed_names, seed_dirs):
#                 if s_name not in needed_set:
#                     continue
#                 ckpt = self._load_and_merge_seed_dir(s_dir)
#                 self.ensemble_model.load_seed_weights(
#                     s_name, ckpt["peft_state_dict"],
#                     ckpt["head_pulldown"], ckpt["head_liver"], ckpt["head_brain"],
#                 )
#                 del ckpt

#         self.ensemble_model.finalize_device_and_dtype()
#         gc.collect()
#         torch.cuda.empty_cache()

#         self.WT_570_578, self.WT_579_588 = "NPVATESYG", "QVATNHQSAQ"
#         self.WT_589_601, self.WT_602_610 = "AQAQTGWVQNQGI", "LPGMVWQDR"
#         self.skeleton_insertion = self.WT_570_578 + self.WT_579_588 + "{fragment}" + self.WT_589_601 + self.WT_602_610
#         self.skeleton_replacement = self.WT_570_578 + "{fragment}" + self.WT_602_610
#         print(f"🚀 TrioLoRAPredictor ready (merge_lora={merge_lora})! Active roles & seeds: { {r: len(v) for r, v in self.role_seeds.items()} }")

#     def _load_and_merge_seed_dir(self, s_dir: Path) -> dict:
#         for cand in ("final_trio_lora.pth", "final_dual_lora.pth", "best_brain.pth"):
#             p = s_dir / cand
#             if p.exists():
#                 return torch.load(p, map_location="cpu")
#         merged_peft, merged = {}, {}
#         for role, fname, head_key in [
#             ("pulldown", "best_pulldown.pth", "head_pulldown"),
#             ("liver", "best_liver.pth", "head_liver"),
#             ("brain", "best_brain.pth", "head_brain"),
#         ]:
#             p = s_dir / fname
#             if not p.exists():
#                 raise FileNotFoundError(f"Missing checkpoint in {s_dir}: {fname}")
#             c = torch.load(p, map_location="cpu")
#             for k, v in c["peft_state_dict"].items():
#                 if f".{role}." in k:
#                     merged_peft[k] = v
#             merged[head_key] = c[head_key]
#         merged["peft_state_dict"] = merged_peft
#         return merged

#     def _build_inputs(self, sequences: List[str], sources: List[Optional[str]]):
#         full_seqs, batch_ids = [], []
#         for seq, src in zip(sequences, sources):
#             s = str(seq).upper().strip()
#             bid = self.batch_map.get(str(src), 0) if src is not None else 0
#             if src is None or len(s) == 48:
#                 full_seqs.append(s)
#             else:
#                 src_str = str(src).lower()
#                 if 'oligo2' in src_str or 'oligo3' in src_str or 'oligoy' in src_str or abs(len(s) - 7) <= 2:
#                     full_seqs.append(self.skeleton_insertion.format(fragment=s))
#                 else:
#                     full_seqs.append(self.skeleton_replacement.format(fragment=s))
#             batch_ids.append(bid)
#         return full_seqs, batch_ids

#     def _norm_to_abs(self, pred_norm: np.ndarray, target_names: List[str]) -> np.ndarray:
#         pred_norm = np.nan_to_num(pred_norm, nan=0.0, posinf=CLIP_NORM_PRED, neginf=-CLIP_NORM_PRED)
#         pred_norm = np.clip(pred_norm, -CLIP_NORM_PRED, CLIP_NORM_PRED)
#         out = np.full(pred_norm.shape, np.nan, dtype=float)
#         for j, name in enumerate(target_names):
#             out[:, j] = self.scalers[name].inverse_transform(pred_norm[:, j]) if name in self.scalers else pred_norm[:, j]
#         return out

#     @torch.inference_mode()
#     def predict(self, sequences: List[str], sources: Optional[List[str]] = None, batch_size: int = 384, num_workers: int = 0) -> pd.DataFrame:
#         if sources is None:
#             sources = [None] * len(sequences)
#         n_total = len(sequences)
#         full_seqs, batch_ids_list = self._build_inputs(sequences, sources)
#         pulldown_targets = ['htfr1', 'mtfr1', 'fitness', 'hufc']

#         enc = self.tokenizer(full_seqs, truncation=True, padding=True, max_length=self.max_len, return_tensors='pt')
#         all_input_ids = enc['input_ids'].to(self.device, non_blocking=True)
#         all_attn_mask = enc['attention_mask'].to(self.device, non_blocking=True)
#         all_batch_ids = torch.tensor(batch_ids_list, dtype=torch.long, device=self.device)

#         role_outputs = {r: {s: [] for s in sl} for r, sl in self.role_seeds.items()}
#         for start in range(0, n_total, batch_size):
#             end = min(start + batch_size, n_total)
#             ids_b, mask_b, bids_b = all_input_ids[start:end], all_attn_mask[start:end], all_batch_ids[start:end]
#             for r, sl in self.role_seeds.items():
#                 for s_name in sl:
#                     out = self.ensemble_model.forward_adapter(s_name, r, ids_b, mask_b, bids_b)
#                     if r in ("liver", "brain"):
#                         out = out.reshape(-1, 1)
#                     role_outputs[r][s_name].append(out)

#         del all_input_ids, all_attn_mask, all_batch_ids

#         df_results = pd.DataFrame({
#             'sequence': sequences,
#             'source': sources if sources[0] is not None else ['Unknown'] * n_total
#         })

#         if "pulldown" in self.role_seeds:
#             sl = self.role_seeds["pulldown"]
#             p_norm = torch.stack([torch.cat(role_outputs["pulldown"][s], dim=0) for s in sl], dim=0).cpu().numpy()
#             p_abs = np.stack([self._norm_to_abs(p_norm[k], pulldown_targets) for k in range(len(sl))], axis=0)
#             p_mean, p_std = np.mean(p_abs, axis=0), np.std(p_abs, axis=0)
#             for j, col in enumerate(pulldown_targets):
#                 df_results[f'{col}_raw_score'] = np.mean(p_norm[:, :, j], axis=0)
#                 df_results[f'{col}_absolute'] = p_mean[:, j]
#                 df_results[f'{col}_absolute_mean'] = p_mean[:, j]
#                 df_results[f'{col}_absolute_std'] = p_std[:, j]
#             ht_spec = p_abs[:, :, 0] - p_abs[:, :, 3]
#             mt_spec = p_abs[:, :, 1] - p_abs[:, :, 3]
#             df_results['htfr1_specificity_mean'], df_results['htfr1_specificity_std'] = np.mean(ht_spec, axis=0), np.std(ht_spec, axis=0)
#             df_results['mtfr1_specificity_mean'], df_results['mtfr1_specificity_std'] = np.mean(mt_spec, axis=0), np.std(mt_spec, axis=0)
#         else:
#             for col in pulldown_targets + ['htfr1_specificity', 'mtfr1_specificity']:
#                 if col in pulldown_targets:
#                     df_results[f'{col}_raw_score'] = 0.0
#                     df_results[f'{col}_absolute'] = 0.0
#                     df_results[f'{col}_absolute_mean'] = 0.0
#                     df_results[f'{col}_absolute_std'] = 0.0
#                 else:
#                     df_results[f'{col}_mean'] = 0.0
#                     df_results[f'{col}_std'] = 0.0

#         if "liver" in self.role_seeds:
#             sl = self.role_seeds["liver"]
#             l_norm = torch.stack([torch.cat(role_outputs["liver"][s], dim=0) for s in sl], dim=0).cpu().numpy()
#             l_abs = np.stack([self._norm_to_abs(l_norm[k], ['liver_enr']) for k in range(len(sl))], axis=0)[:, :, 0]
#             df_results['liver_enr_raw_score'] = np.mean(l_norm[:, :, 0], axis=0)
#             df_results['liver_enr_absolute'] = np.mean(l_abs, axis=0)
#             df_results['liver_enr_absolute_mean'] = np.mean(l_abs, axis=0)
#             df_results['liver_enr_absolute_std'] = np.std(l_abs, axis=0)
#             df_results['de_liver_mean'] = np.mean(-l_abs, axis=0)
#             df_results['de_liver_std'] = np.std(-l_abs, axis=0)
#         else:
#             for k in ('liver_enr_raw_score', 'liver_enr_absolute', 'liver_enr_absolute_mean', 'liver_enr_absolute_std', 'de_liver_mean', 'de_liver_std'):
#                 df_results[k] = 0.0

#         if "brain" in self.role_seeds:
#             sl = self.role_seeds["brain"]
#             b_norm = torch.stack([torch.cat(role_outputs["brain"][s], dim=0) for s in sl], dim=0).cpu().numpy()
#             b_norm_clipped = np.clip(
#                 np.nan_to_num(b_norm[:, :, 0], nan=0.0, posinf=CLIP_NORM_PRED, neginf=-CLIP_NORM_PRED),
#                 -CLIP_NORM_PRED, CLIP_NORM_PRED
#             )
#             b_abs = np.stack([self._norm_to_abs(b_norm[k], ['tfr1_brain_enr']) for k in range(len(sl))], axis=0)[:, :, 0]
#             df_results['tfr1_brain_enr_raw_score'] = np.mean(b_norm[:, :, 0], axis=0)
#             df_results['tfr1_brain_enr_norm_mean'] = np.mean(b_norm_clipped, axis=0)
#             df_results['tfr1_brain_enr_norm_std'] = np.std(b_norm_clipped, axis=0)
#             df_results['tfr1_brain_enr_absolute'] = np.mean(b_abs, axis=0)
#             df_results['tfr1_brain_enr_absolute_mean'] = np.mean(b_abs, axis=0)
#             df_results['tfr1_brain_enr_absolute_std'] = np.std(b_abs, axis=0)
#             df_results['transduction_mean'] = np.mean(b_abs, axis=0)
#             df_results['transduction_std'] = np.std(b_abs, axis=0)
#         else:
#             for k in (
#                 'tfr1_brain_enr_raw_score', 'tfr1_brain_enr_norm_mean', 'tfr1_brain_enr_norm_std',
#                 'tfr1_brain_enr_absolute', 'tfr1_brain_enr_absolute_mean', 'tfr1_brain_enr_absolute_std',
#                 'transduction_mean', 'transduction_std'
#             ):
#                 df_results[k] = 0.0

#         return df_results


# AAVPredictor = TrioLoRAPredictor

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


# ==========================================
# 新增：批量推理与保存 CSV 的封装函数
# ==========================================
def predict_and_save_to_csv(
    sequences: List[str],
    output_csv_path: str,
    checkpoint_dir: str,
    sources: Optional[List[str]] = None,
    base_model_name: str = MODEL_NAME,
    batch_size: int = 128,
    **predictor_kwargs
):
    """
    对给定的一个或多个序列进行推理，并将结果以 AA_sequence 和所有预测列的形式保存为 CSV。
    
    参数:
        sequences: 包含一个或多个氨基酸序列的列表。
        output_csv_path: 输出 CSV 文件的路径。
        checkpoint_dir: 模型权重和配置所在的目录。
        sources: 可选，与 sequences 等长的列表，指定每个序列的来源(batch)。
        base_model_name: ESM2 基础模型名称或路径。
        batch_size: 推理时的 batch size (根据显存调整)。
        **predictor_kwargs: 传递给 TrioLoRAPredictor 的其他参数 (如 merge_lora, device 等)。
    """
    print(f"🚀 初始化预测器，加载权重自: {checkpoint_dir}")
    predictor = TrioLoRAPredictor(
        checkpoint_dir=checkpoint_dir,
        base_model_name=base_model_name,
        **predictor_kwargs
    )
    
    print(f"🔍 开始对 {len(sequences)} 个序列进行推理...")
    df_results = predictor.predict(
        sequences=sequences,
        sources=sources,
        batch_size=batch_size
    )
    
    # 将 'sequence' 列重命名为 'AA_sequence'
    if 'sequence' in df_results.columns:
        df_results = df_results.rename(columns={'sequence': 'AA_sequence'})
        
    # 保存为 CSV (使用 utf-8-sig 防止 Excel 打开时中文/特殊字符乱码)
    df_results.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
    print(f"✅ 推理完成！结果已保存至: {output_csv_path}")
    
    return df_results


# ==========================================
# 使用示例
# ==========================================
if __name__ == '__main__':
    # ================= 配置区域 =================
    # 1. 设置你的模型权重目录 (请替换为实际路径)
    CHECKPOINT_DIR = "/home/yyb/python_code/DualLoRA/curriculum_learning_DualLoRA/model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit"  
    # /home/yyb/python_code/DualLoRA/curriculum_learning_DualLoRA/model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit
    # 2. 设置输出 CSV 文件路径
    OUTPUT_CSV = "inference_results.csv"
    
    # 3. 输入你要推理的序列（支持多个，直接放在列表中即可）
    # 示例：输入两个序列，你可以直接修改或追加这个列表
    seqs_to_predict = [
        "NPVATESYGQVATNHQSAQAQAQTGWVQNQGILPGMVWQDR", # 序列 1 #AAV9
        # 序列 2

        "NPVATESYGQVATNHQSAQTYTKSEIAQAQTGWVQNQGILPGMVWQDR", #ref+
        "NPVATESYGQVATNHQSAQVYTKSDTAQAQTGWVQNQGILPGMVWQDR", #ref+
        "NPVATESYGQVATNHQSAQQYTKSITAQAQTGWVQNQGILPGMVWQDR", #ref+
        "NPVATESYGQVATNHQSAQLHKLGPNAQAQTGWVQNQGILPGMVWQDR", #ref+
        "NPVATESYGQVATNHQSAQYSRIGPNAQAQTGWVQNQGILPGMVWQDR", #ref+
        "NPVATESYGQVATNHQSAQVYTKHEMAQAQTGWVQNQGILPGMVWQDR", #ref+
        "NPVATESYGQVATNHQSAQQYIKSVPAQAQTGWVQNQGILPGMVWQDR", #ref+
        "NPVATESYGQVATNHQEAQYSRIGPNNQAQTGWVQNQGILPGMVWQDR", #ref+,CAP-X
        "NPVATESYGQVATNHQSAQLFNSNRFAQAQTGWVQNQGILPGMVWQDR", #ref-
        "NPVATESYGQVATNHQSAQRGSFSLIAQAQTGWVQNQGILPGMVWQDR", #ref-
        "NPVATESYGQVATNHQSAQLVDPLSCAQAQTGWVQNQGILPGMVWQDR"  #ref-


        # "MAGVQSGESTQ...", # 可以继续添加更多序列
    ]
    
    # 如果你想从外部文件读取序列，可以取消下面代码的注释：
    # 方式 A: 从 txt 文件读取 (每行一个序列)
    # with open("sequences.txt", "r") as f:
    #     seqs_to_predict = [line.strip() for line in f if line.strip()]
    
    # 方式 B: 从 fasta 文件读取 (需要安装 biopython: pip install biopython)
    # from Bio import SeqIO
    # seqs_to_predict = [str(record.seq) for record in SeqIO.parse("sequences.fasta", "fasta")]

    # 4. 设置序列对应的 source (可选)
    # 如果不知道 source，可以全部设为 None；如果有明确的来源，请传入等长的列表，如 ['oligo2', 'oligo3']
    sources = [None] * len(seqs_to_predict)
    
    # 5. 其他推理参数
    BATCH_SIZE = 128  # 根据 GPU 显存大小调整，显存小则调低
    
    # ================= 执行推理 =================
    predict_and_save_to_csv(
        sequences=seqs_to_predict,
        output_csv_path=OUTPUT_CSV,
        checkpoint_dir=CHECKPOINT_DIR,
        sources=sources,
        batch_size=BATCH_SIZE
    )