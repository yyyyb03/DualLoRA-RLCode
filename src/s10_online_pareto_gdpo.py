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