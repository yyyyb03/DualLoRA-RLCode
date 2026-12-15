

# 流程分 3 条命令（每步显存都只需 < 15 GB！）：

# #     python src/s9_distill_pareto_student.py --mode cache_logits（收集各子教师高分序列，依次用 SFT 与 5 个子教师算好 33 维全量 Logits 存盘，~1 GB）

# #     python src/s9_distill_pareto_student.py --mode train_student（用 Logit Residual 能量组合 + 对称 JSD 蒸馏出 ParetoStudentGPT）

# #     python src/s9_distill_pareto_student.py --mode sweep_pareto（拨动不同权重旋钮生成序列，并用 TriLoRA 验证 Pareto 前沿效果）



# import os
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# import re
# import sys
# import gc
# import json
# import glob
# import random
# import argparse
# from pathlib import Path
# from typing import Dict, List

# import numpy as np
# import pandas as pd
# import torch
# import torch.nn.functional as F
# from torch.utils.data import Dataset, DataLoader
# from tqdm import tqdm
# import swanlab

# sys.path.append("/home/yyb/python_code/RLCode")

# from GPTModel.tokenizer import AminoAcidTokenizer
# from GPTModel.GPT_yyb import GPTConfig, GPTModel
# from GPTModel.GPT_Pareto_Student import ParetoStudentGPT
# from DualLoRA_inference_code.trio_lora_inference import TrioLoRAPredictor


# OBJECTIVES = ["brain", "de_liver", "htfr1", "mtfr1", "fitness"]

# DEFAULT_TEACHER_DIRS = {
#     "brain": "tasks/design_AAV/result/exps/Teacher_Brain_Trio_LoRA_len48",
#     "de_liver": "tasks/design_AAV/result/exps/Teacher_DeLiver_Trio_LoRA_len48",
#     "htfr1": "tasks/design_AAV/result/exps/Teacher_HTFR1_Trio_LoRA_len48",
#     "mtfr1": "tasks/design_AAV/result/exps/Teacher_MTFR1_Trio_LoRA_len48",
#     "fitness": "tasks/design_AAV/result/exps/Teacher_Fitness_Trio_LoRA_len48",
# }


# def resolve_teacher_dirs(args) -> Dict[str, str]:
#     if args.teachers_root:
#         root = Path(args.teachers_root)
#         return {
#             obj: str((root / "teachers" / obj) if (root / "teachers" / obj).exists() else (root / obj))
#             for obj in OBJECTIVES
#         }
#     return dict(DEFAULT_TEACHER_DIRS)


# def _extract_iter_num(p: Path) -> int:
#     m = re.search(r"iter_(\d+)", p.name)
#     return int(m.group(1)) if m else -1


# def find_best_teacher_ckpt(exp_dir: str, objective: str = "") -> str:
#     d = Path(exp_dir)
#     manifest_p = d / "best_ckpt_manifest.json"
#     if manifest_p.exists():
#         try:
#             with open(manifest_p, "r", encoding="utf-8") as f:
#                 mdata = json.load(f)
#             cand = mdata.get("best_target_ckpt", "")
#             if cand and os.path.exists(cand):
#                 return cand
#         except Exception:
#             pass

#     patterns = [f"best_{objective}_iter_*.pth"] if objective else []
#     patterns.extend([
#         "best_combined_iter_*.pth",
#         "best_transduction_iter_*.pth",
#         "iter_*_reward_*.pth",
#         "final_actor_model.pth",
#     ])
#     for pat in patterns:
#         cands = list(d.glob(pat))
#         if cands:
#             cands.sort(key=lambda p: (_extract_iter_num(p), p.stat().st_mtime))
#             return str(cands[-1])
#     raise FileNotFoundError(f"No teacher checkpoint found in {exp_dir}")


# def load_base_gpt(config_path: str, ckpt_path: str, device: str) -> GPTModel:
#     with open(config_path, "r", encoding="utf-8") as f:
#         cfg = GPTConfig.from_dict(json.load(f))
#     model = GPTModel(cfg)
#     ckpt = torch.load(ckpt_path, map_location="cpu")
#     if "model_state_dict" in ckpt:
#         ckpt = ckpt["model_state_dict"]
#     if list(ckpt.keys())[0].startswith("model."):
#         ckpt = {k.replace("model.", "", 1): v for k, v in ckpt.items()}
#     model.load_state_dict(ckpt, strict=True)
#     return model.to(device=device).eval()


# @torch.inference_mode()
# def mode_cache_logits(args):
#     out_dir = Path(args.cache_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     tokenizer = AminoAcidTokenizer(vocab_path=args.vocab_path)
#     teacher_dirs = resolve_teacher_dirs(args)

#     with open(args.prompt_file, "r", encoding="utf-8") as f:
#         prompts = json.load(f)

#     all_seqs = []
#     for obj in OBJECTIVES:
#         t_dir = Path(teacher_dirs[obj])
#         for csv_p in t_dir.glob("*_collected_high_score_sequences.csv"):
#             df = pd.read_csv(csv_p)
#             if "sequence" in df.columns:
#                 all_seqs.extend(df["sequence"].dropna().astype(str).head(args.max_per_teacher).tolist())

#     if args.teachers_root:
#         comb_dir = Path(args.teachers_root) / "teachers" / "combined"
#         if comb_dir.exists():
#             for csv_p in comb_dir.glob("*_collected_high_score_sequences.csv"):
#                 df = pd.read_csv(csv_p)
#                 if "sequence" in df.columns:
#                     all_seqs.extend(df["sequence"].dropna().astype(str).head(args.max_per_teacher).tolist())

#     unique_seqs = sorted(list({s.strip().upper() for s in all_seqs if len(s.strip()) == args.target_len}))
#     print(f"📦 Collected {len(unique_seqs)} unique {args.target_len}-aa sequences for multi-teacher distillation.")
#     if len(unique_seqs) == 0:
#         raise RuntimeError("No sequences found in teacher CSVs! Run specialist teachers first.")

#     n = len(unique_seqs)
#     assigned_prompts = [prompts[i % len(prompts)] for i in range(n)]
#     p_enc = tokenizer.batch_encode(assigned_prompts, add_special_tokens=False, return_tensors="pt")
#     s_enc = tokenizer.batch_encode(unique_seqs, add_special_tokens=False, return_tensors="pt")

#     prompt_ids = p_enc["input_ids"]
#     prompt_mask = p_enc["attention_mask"]
#     seq_ids = s_enc["input_ids"]
#     seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
#     eos_col = torch.full((n, 1), tokenizer.eos_id, dtype=torch.long)
#     eos_mask = torch.ones((n, 1), dtype=torch.bool)

#     input_ids = torch.cat([prompt_ids, seq_ids, eos_col], dim=1)
#     attention_mask = torch.cat([prompt_mask, seq_mask, eos_mask], dim=1)
#     prompt_len = prompt_ids.size(1)

#     torch.save({
#         "input_ids": input_ids,
#         "attention_mask": attention_mask,
#         "prompt_len": prompt_len,
#         "sequences": unique_seqs
#     }, out_dir / "distill_inputs.pt")

#     def extract_model_logits(ckpt_path: str, tag: str) -> torch.Tensor:
#         print(f"🔍 Extracting full logits for [{tag}] from {ckpt_path} ...")
#         model = load_base_gpt(args.config_path, ckpt_path, args.device)
#         out_chunks = []
#         for start in tqdm(range(0, n, args.cache_batch_size), desc=f"Logits [{tag}]"):
#             end = start + args.cache_batch_size
#             batch_x = input_ids[start:end, :-1].to(args.device)
#             batch_m = attention_mask[start:end, :-1].to(args.device)
#             with torch.cuda.amp.autocast(dtype=torch.bfloat16):
#                 logits, _ = model(batch_x, attention_mask=batch_m, use_cache=False)
#             out_chunks.append(logits.to(torch.bfloat16).cpu())
#         del model
#         gc.collect()
#         torch.cuda.empty_cache()
#         return torch.cat(out_chunks, dim=0)

#     ref_logits = extract_model_logits(args.sft_ckpt, "sft_ref")
#     torch.save(ref_logits, out_dir / "logits_ref.pt")

#     residual_scales = {}
#     for obj in OBJECTIVES:
#         ckpt_p = find_best_teacher_ckpt(teacher_dirs[obj], objective=obj)
#         t_logits = extract_model_logits(ckpt_p, obj)
#         delta = (t_logits.float() - ref_logits.float()).to(torch.bfloat16)
#         rms = float(torch.sqrt(torch.mean(delta.float()[:, prompt_len - 1:, :] ** 2)).item())
#         residual_scales[obj] = rms
#         torch.save(delta, out_dir / f"delta_logits_{obj}.pt")
#         del t_logits, delta
#         gc.collect()

#     with open(out_dir / "residual_meta.json", "w") as f:
#         json.dump({"objectives": OBJECTIVES, "rms_scales": residual_scales, "teacher_dirs": teacher_dirs}, f, indent=4)
#     print(f"✅ Cached all exact logits & residuals in {out_dir}. Scales: {residual_scales}")


# class ResidualDistillDataset(Dataset):
#     def __init__(self, cache_dir: Path):
#         inp = torch.load(cache_dir / "distill_inputs.pt", map_location="cpu")
#         self.input_ids = inp["input_ids"]
#         self.attention_mask = inp.get("attention_mask", torch.ones_like(self.input_ids, dtype=torch.bool))
#         self.prompt_len = inp["prompt_len"]
#         self.ref_logits = torch.load(cache_dir / "logits_ref.pt", map_location="cpu")
#         deltas = [torch.load(cache_dir / f"delta_logits_{obj}.pt", map_location="cpu") for obj in OBJECTIVES]
#         with open(cache_dir / "residual_meta.json") as f:
#             meta = json.load(f)
#         scales = [max(meta["rms_scales"][obj], 1e-4) for obj in OBJECTIVES]
#         self.delta_stack = torch.stack(
#             [(deltas[k].float() / scales[k]).to(torch.bfloat16) for k in range(len(OBJECTIVES))],
#             dim=1
#         )
#         del deltas

#     def __len__(self):
#         return self.input_ids.size(0)

#     def __getitem__(self, idx):
#         return self.input_ids[idx], self.attention_mask[idx], self.ref_logits[idx], self.delta_stack[idx]


# def mode_train_student(args):
#     cache_dir = Path(args.cache_dir)
#     save_dir = Path(args.student_save_dir)
#     save_dir.mkdir(parents=True, exist_ok=True)

#     swanlab.init(project=args.swanlab_project, experiment_name="Pareto_AdaLN_Student_Distill", config=vars(args), logdir=str(save_dir))

#     dataset = ResidualDistillDataset(cache_dir)
#     loader = DataLoader(dataset, batch_size=args.distill_batch_size, shuffle=True, num_workers=0)

#     with open(args.config_path) as f:
#         cfg = GPTConfig.from_dict(json.load(f))
#     with open(save_dir / "model_config.json", "w") as f:
#         json.dump(cfg.to_dict(), f, indent=4)

#     student = ParetoStudentGPT(cfg, num_objectives=len(OBJECTIVES))
#     student.load_from_sft(args.sft_ckpt)
#     student = student.to(args.device)

#     ada_params = [p for n, p in student.named_parameters() if "ada_ln" in n]
#     base_params = [p for n, p in student.named_parameters() if "ada_ln" not in n]
#     optimizer = torch.optim.AdamW([
#         {"params": ada_params, "lr": args.student_lr * 5.0},
#         {"params": base_params, "lr": args.student_lr},
#     ], weight_decay=0.01)

#     dirichlet = torch.distributions.Dirichlet(torch.ones(len(OBJECTIVES)))
#     tau = args.kd_temp
#     alpha_res = args.residual_alpha

#     global_step = 0
#     for ep in range(1, args.distill_epochs + 1):
#         student.train()
#         total_loss = 0.0
#         for batch_ids, batch_attn, ref_l, delta_stack in tqdm(loader, desc=f"Distill Ep{ep}/{args.distill_epochs}"):
#             batch_ids = batch_ids.to(args.device)
#             batch_attn = batch_attn.to(args.device)
#             ref_l = ref_l.to(args.device, dtype=torch.float32)
#             delta_stack = delta_stack.to(args.device, dtype=torch.float32)
#             B = batch_ids.size(0)

#             w = dirichlet.sample((B,)).to(args.device)
#             if random.random() < 0.2:
#                 eye_idx = torch.randint(0, len(OBJECTIVES), (B,), device=args.device)
#                 w = F.one_hot(eye_idx, num_classes=len(OBJECTIVES)).float()

#             weighted_delta = torch.einsum("bk,bklv->blv", w, delta_stack)
#             target_logits = ref_l + alpha_res * weighted_delta

#             inputs_x = batch_ids[:, :-1]
#             inputs_m = batch_attn[:, :-1]
#             with torch.cuda.amp.autocast(dtype=torch.bfloat16):
#                 student_logits, _ = student(inputs_x, preference_w=w, attention_mask=inputs_m, use_cache=False)
#             student_logits = student_logits.float()

#             mask = torch.zeros_like(inputs_x, dtype=torch.float32)
#             mask[:, dataset.prompt_len - 1:] = 1.0
#             valid_tokens = mask.sum().clamp(min=1.0)

#             p = F.softmax(target_logits / tau, dim=-1)
#             q = F.softmax(student_logits / tau, dim=-1)
#             m = 0.5 * (p + q)
#             log_m = torch.log(m.clamp(min=1e-8))
#             log_p = F.log_softmax(target_logits / tau, dim=-1)
#             log_q = F.log_softmax(student_logits / tau, dim=-1)

#             jsd_per_token = 0.5 * (p * (log_p - log_m)).sum(dim=-1) + 0.5 * (q * (log_q - log_m)).sum(dim=-1)
#             loss = ((jsd_per_token * mask).sum() / valid_tokens) * (tau ** 2)

#             optimizer.zero_grad(set_to_none=True)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
#             optimizer.step()

#             total_loss += loss.item()
#             global_step += 1
#             if global_step % 20 == 0:
#                 target_ent = -((p * log_p).sum(dim=-1) * mask).sum() / valid_tokens
#                 swanlab.log({"distill/jsd_loss": loss.item(), "distill/target_entropy": target_ent.item()}, step=global_step)

#         avg_ep_loss = total_loss / max(len(loader), 1)
#         print(f"Epoch {ep} Avg JSD Loss: {avg_ep_loss:.5f}")
#         torch.save(student.state_dict(), save_dir / f"pareto_student_ep{ep}.pth")

#     torch.save(student.state_dict(), save_dir / "pareto_student_final.pth")
#     swanlab.finish()
#     print(f"🎉 ParetoStudentGPT saved to {save_dir / 'pareto_student_final.pth'}")


# @torch.inference_mode()
# def mode_sweep_pareto(args):
#     save_dir = Path(args.student_save_dir)
#     with open(save_dir / "model_config.json") as f:
#         cfg = GPTConfig.from_dict(json.load(f))
#     tokenizer = AminoAcidTokenizer(vocab_path=args.vocab_path)
#     forbidden_ids = [
#         tid for tid in (tokenizer.pad_id, tokenizer.unk_id, tokenizer.bos_id, tokenizer.sep_id)
#         if tid is not None and tid != tokenizer.eos_id
#     ]

#     student = ParetoStudentGPT(cfg, num_objectives=len(OBJECTIVES))
#     student.load_state_dict(torch.load(save_dir / "pareto_student_final.pth", map_location="cpu"), strict=True)
#     student = student.to(args.device).eval()

#     with open(args.prompt_file) as f:
#         prompts = json.load(f)

#     presets = {
#         "extreme_brain": [0.80, 0.05, 0.05, 0.00, 0.10],
#         "brain_plus_deliver": [0.45, 0.35, 0.05, 0.05, 0.10],
#         "balanced_pareto": [0.35, 0.20, 0.15, 0.15, 0.15],
#         "high_specificity_safe": [0.20, 0.20, 0.25, 0.20, 0.15],
#     }

#     rm = TrioLoRAPredictor(checkpoint_dir=args.trio_lora_dir, max_len=70, device=args.device)
#     all_dfs = []
#     for name, w_list in presets.items():
#         batch_prompts = [prompts[i % len(prompts)] for i in range(args.sweep_n)]
#         enc = tokenizer.batch_encode(batch_prompts, add_special_tokens=False, return_tensors="pt")
#         w = torch.tensor([w_list], dtype=torch.float32, device=args.device).expand(len(batch_prompts), -1)
#         with torch.cuda.amp.autocast(dtype=torch.bfloat16):
#             out_ids = student.generate(
#                 input_ids=enc["input_ids"].to(args.device),
#                 attention_mask=enc["attention_mask"].to(args.device),
#                 preference_w=w,
#                 max_length=args.target_len + 16,
#                 pad_token_id=tokenizer.pad_id,
#                 eos_token_id=tokenizer.eos_id,
#                 top_k=50,
#                 temperature=1.0,
#                 forbidden_token_ids=forbidden_ids,
#             )
#         seqs = [s for s in tokenizer.batch_decode(out_ids.tolist(), skip_special_tokens=True) if len(s) == args.target_len]
#         if not seqs:
#             continue
#         df = rm.predict(seqs, batch_size=384)
#         df["preference_preset"] = name
#         df["preference_w"] = str(w_list)
#         all_dfs.append(df)
#         print(
#             f"[{name}] N={len(df)}/{args.sweep_n} | "
#             f"brain={df['tfr1_brain_enr_absolute'].mean():.3f}±{df['tfr1_brain_enr_absolute_std'].mean():.3f} | "
#             f"de_liver={df['de_liver_mean'].mean():.3f}±{df['de_liver_std'].mean():.3f} | "
#             f"htfr1_spec={df['htfr1_specificity_mean'].mean():.3f} | "
#             f"fitness={df['fitness_absolute'].mean():.3f}"
#         )

#     if all_dfs:
#         pd.concat(all_dfs, ignore_index=True).to_csv(save_dir / "pareto_sweep_candidates.csv", index=False)
#         print(f"✅ Saved Pareto sweep candidates to {save_dir / 'pareto_sweep_candidates.csv'}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--mode", type=str, required=True, choices=["cache_logits", "train_student", "sweep_pareto"])
#     parser.add_argument("--device", type=str, default="cuda:0")
#     parser.add_argument("--target_len", type=int, default=48)
#     parser.add_argument("--teachers_root", type=str, default="tasks/design_AAV/result/exps/MultiTeacher_Trio_LoRA_len48",
#                         help="统一项目根目录（其下包含 teachers/{brain,de_liver,htfr1,mtfr1,fitness}）")
#     parser.add_argument("--cache_dir", type=str, default="tasks/design_AAV/result/exps/MultiTeacher_Trio_LoRA_len48/distill_cache")
#     parser.add_argument("--student_save_dir", type=str, default="tasks/design_AAV/result/exps/MultiTeacher_Trio_LoRA_len48/pareto_student")
#     parser.add_argument("--swanlab_project", type=str, default="AAV_RL_GDPO_TFR1_multiple_teacher_OPD")
#     parser.add_argument("--max_per_teacher", type=int, default=15000)
#     parser.add_argument("--cache_batch_size", type=int, default=256)
#     parser.add_argument("--distill_batch_size", type=int, default=64)
#     parser.add_argument("--distill_epochs", type=int, default=10)
#     parser.add_argument("--student_lr", type=float, default=2e-5)
#     parser.add_argument("--kd_temp", type=float, default=1.5)
#     parser.add_argument("--residual_alpha", type=float, default=1.5)
#     parser.add_argument("--sweep_n", type=int, default=512)
#     parser.add_argument("--sft_ckpt", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/pytorch_model.bin")
#     parser.add_argument("--config_path", type=str, default="/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/model_config.json")
#     parser.add_argument("--vocab_path", type=str, default="./GPTModel/vocab.json")
#     parser.add_argument("--prompt_file", type=str, default="/home/yyb/python_code/RLCode/aav_prompts_588tfr1.json")
#     parser.add_argument("--trio_lora_dir", type=str, default="/home/yyb/python_code/DualLoRA/curriculum_learning_DualLoRA/model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit")
#     args = parser.parse_args()

#     if args.mode == "cache_logits":
#         mode_cache_logits(args)
#     elif args.mode == "train_student":
#         mode_train_student(args)
#     elif args.mode == "sweep_pareto":
#         mode_sweep_pareto(args)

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