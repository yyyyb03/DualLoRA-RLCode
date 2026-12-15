

# import json
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from typing import List, Tuple, Optional, Any, Dict
# from torch.distributions import Categorical
# from torch.nn.utils.rnn import pad_sequence
# from copy import deepcopy
# from tqdm import tqdm
# import random
# from pathlib import Path
# import torch.nn.functional as F
# from torch.utils.data import TensorDataset, DataLoader
# from GPTModel.GPT_yyb import GPTModel
# from GPTModel.load_data import AminoAcidTokenizer
# from .env import LlmProteinEnv

# KVCache = Optional[List[Dict[str, torch.Tensor]]]
# BufferItem = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
# BufferType = List[BufferItem]


# class SequenceCollector:
#     def __init__(
#         self,
#         save_dir: Path,
#         max_memory: int = 500000,
#         score_key: str = "tfr1_brain_enr_absolute",
#         min_score_threshold: float = 0.0,
#         min_fitness_abs: Optional[float] = None,
#     ):
#         self.save_dir = Path(save_dir)
#         self.max_memory = max_memory
#         self.score_key = score_key
#         self.min_score_threshold = min_score_threshold
#         self.min_fitness_abs = min_fitness_abs
#         self.buffer: List[Dict] = []
#         self._seen_seqs: set = set()

#         self.exp_name = self.save_dir.name
#         self.csv_path = self.save_dir / f"{self.exp_name}_collected_high_score_sequences.csv"
#         self._total_collected = 0
#         self._dirty = False

#     def collect(self, seqs: List[str], rewards_dict: Dict[str, List[float]],
#                 iteration: int, min_format_score: float = 1.0) -> int:
#         n = len(seqs)
#         format_scores = rewards_dict.get('format_reward', [0.0] * n)
#         target_scores = rewards_dict.get(self.score_key, rewards_dict.get('transduction', [0.0] * n))
#         fit_scores = rewards_dict.get('fitness_absolute')

#         new_count = 0
#         for i in range(n):
#             if format_scores[i] < min_format_score:
#                 continue

#             if self.min_fitness_abs is not None and fit_scores is not None and i < len(fit_scores):
#                 f_val = fit_scores[i]
#                 if torch.is_tensor(f_val):
#                     f_val = f_val.item()
#                 if float(f_val) < self.min_fitness_abs:
#                     continue

#             t_score = target_scores[i] if i < len(target_scores) else 0.0
#             if torch.is_tensor(t_score):
#                 t_score = t_score.item()

#             if float(t_score) <= self.min_score_threshold:
#                 continue

#             seq = seqs[i].strip().upper()
#             if not seq or seq in self._seen_seqs:
#                 continue

#             record = {
#                 'sequence': seq,
#                 'iteration': iteration,
#                 'format_reward': float(format_scores[i]),
#             }
#             collect_keys = [
#                 'transduction', 'htfr1_specificity', 'mtfr1_specificity',
#                 'de_liver', 'fitness_gate', 'train_novelty_dist', 'diversity', 'inbatch_diversity',
#                 'htfr1_specificity_raw', 'mtfr1_specificity_raw', 'de_liver_raw',
#                 'htfr1_absolute', 'mtfr1_absolute', 'hufc_absolute', 'fitness_absolute', 'fitness_absolute_std',
#                 'tfr1_brain_enr_absolute', 'liver_enr_absolute',
#                 'htfr1_specificity_std', 'mtfr1_specificity_std', 'de_liver_std',
#                 'tfr1_brain_enr_std', 'liver_enr_std',
#             ]
#             for key in collect_keys:
#                 if key in rewards_dict and i < len(rewards_dict[key]):
#                     val = rewards_dict[key][i]
#                     if torch.is_tensor(val):
#                         val = val.item()
#                     record[key] = float(val)

#             self.buffer.append(record)
#             self._seen_seqs.add(seq)
#             new_count += 1

#         if len(self.buffer) > self.max_memory:
#             self.buffer.sort(key=lambda x: x.get(self.score_key, 0.0), reverse=True)
#             removed = self.buffer[self.max_memory:]
#             self.buffer = self.buffer[:self.max_memory]
#             for r in removed:
#                 self._seen_seqs.discard(r['sequence'])

#         if new_count > 0:
#             self._dirty = True
#         self._total_collected += new_count
#         return new_count

#     def flush(self, force: bool = False) -> int:
#         if not self.buffer or (not self._dirty and not force):
#             return 0

#         import pandas as pd
#         df_new = pd.DataFrame(self.buffer)
#         if self.csv_path.exists():
#             try:
#                 df_existing = pd.read_csv(self.csv_path)
#                 df_combined = pd.concat([df_existing, df_new], ignore_index=True).drop_duplicates(subset='sequence', keep='first')
#             except Exception:
#                 df_combined = df_new.drop_duplicates(subset='sequence', keep='first')
#         else:
#             df_combined = df_new.drop_duplicates(subset='sequence', keep='first')

#         if self.score_key in df_combined.columns:
#             df_combined = df_combined.sort_values(self.score_key, ascending=False)

#         df_combined.to_csv(self.csv_path, index=False)
#         self._dirty = False
#         total = len(df_combined)
#         print(f"[📁 SequenceCollector] Flushed → {self.csv_path.name}")
#         print(f"   Total unique seqs ({self.score_key}>{self.min_score_threshold}, fit>={self.min_fitness_abs}): {total} | Session collected: {self._total_collected}")
#         if self.score_key in df_combined.columns and total > 0:
#             top5 = df_combined[self.score_key].head(5).tolist()
#             print(f"   Top-5 {self.score_key}: {[f'{v:.3f}' for v in top5]}")
#         return total

#     @property
#     def total_collected(self) -> int:
#         return self._total_collected


# def _summarize_rewards_telemetry(rewards_dict: Dict[str, List[float]], obj_name: str, prefix: str) -> Dict[str, float]:
#     fmt = rewards_dict.get("format_reward", [])
#     n = len(fmt)
#     if n == 0:
#         return {}
#     valid_idx = [i for i, r in enumerate(fmt) if r >= 1.0]
#     n_valid = len(valid_idx)
#     inbatch_div = rewards_dict.get("inbatch_diversity", [])
#     dups = sum(1 for i in valid_idx if i < len(inbatch_div) and inbatch_div[i] < 0)

#     def _mean(key: str, default: float = 0.0) -> float:
#         vals = rewards_dict.get(key)
#         if not vals or n_valid == 0:
#             return default
#         sub = [float(vals[i]) for i in valid_idx if i < len(vals)]
#         return sum(sub) / len(sub) if sub else default

#     def _max(key: str, default: float = 0.0) -> float:
#         vals = rewards_dict.get(key)
#         if not vals or n_valid == 0:
#             return default
#         sub = [float(vals[i]) for i in valid_idx if i < len(vals)]
#         return max(sub) if sub else default

#     # 所有子教师统一记录通用指标 + brain 伴随监测指标
#     out = {
#         f"{prefix}/valid_rate": n_valid / n,
#         f"{prefix}/valid_count": float(n_valid),
#         f"{prefix}/dups_count": float(dups),
#         f"{prefix}/fitness_abs_mean": _mean("fitness_absolute"),
#         f"{prefix}/fitness_gate_mean": _mean("fitness_gate"),
#         f"{prefix}/novelty_mean": _mean("train_novelty_dist"),
#         f"{prefix}/diversity_mean": _mean("diversity"),
#         f"{prefix}/brain_enr_abs_mean": _mean("tfr1_brain_enr_absolute"),
#         f"{prefix}/brain_enr_abs_max": _max("tfr1_brain_enr_absolute"),
#         f"{prefix}/brain_transduction_lcb_mean": _mean("transduction"),
#         f"{prefix}/brain_epistemic_std_mean": _mean("tfr1_brain_enr_std"),
#     }

#     if obj_name in ("de_liver", "combined"):
#         out.update({
#             f"{prefix}/de_liver_raw_mean": _mean("de_liver_raw"),
#             f"{prefix}/de_liver_raw_max": _max("de_liver_raw"),
#             f"{prefix}/de_liver_lcb_mean": _mean("de_liver"),
#             f"{prefix}/liver_enr_abs_mean": _mean("liver_enr_absolute"),
#             f"{prefix}/de_liver_epistemic_std_mean": _mean("de_liver_std"),
#         })
#     if obj_name in ("htfr1", "combined"):
#         out.update({
#             f"{prefix}/htfr1_spec_raw_mean": _mean("htfr1_specificity_raw"),
#             f"{prefix}/htfr1_spec_raw_max": _max("htfr1_specificity_raw"),
#             f"{prefix}/htfr1_spec_lcb_mean": _mean("htfr1_specificity"),
#             f"{prefix}/htfr1_abs_mean": _mean("htfr1_absolute"),
#             f"{prefix}/hufc_abs_mean": _mean("hufc_absolute"),
#             f"{prefix}/htfr1_epistemic_std_mean": _mean("htfr1_specificity_std"),
#         })
#     if obj_name in ("mtfr1", "combined"):
#         out.update({
#             f"{prefix}/mtfr1_spec_raw_mean": _mean("mtfr1_specificity_raw"),
#             f"{prefix}/mtfr1_spec_raw_max": _max("mtfr1_specificity_raw"),
#             f"{prefix}/mtfr1_spec_lcb_mean": _mean("mtfr1_specificity"),
#             f"{prefix}/mtfr1_abs_mean": _mean("mtfr1_absolute"),
#             f"{prefix}/hufc_abs_mean": _mean("hufc_absolute"),
#             f"{prefix}/mtfr1_epistemic_std_mean": _mean("mtfr1_specificity_std"),
#         })
#     if obj_name in ("fitness", "combined"):
#         out.update({
#             f"{prefix}/fitness_abs_max": _max("fitness_absolute"),
#             f"{prefix}/fitness_lcb_mean": _mean("fitness_reward"),
#             f"{prefix}/fitness_epistemic_std_mean": _mean("fitness_absolute_std"),
#         })

#     primary_map = {
#         "brain": ("tfr1_brain_enr_absolute", "tfr1_brain_enr_std"),
#         "de_liver": ("de_liver_raw", "de_liver_std"),
#         "htfr1": ("htfr1_specificity_raw", "htfr1_specificity_std"),
#         "mtfr1": ("mtfr1_specificity_raw", "mtfr1_specificity_std"),
#         "fitness": ("fitness_absolute", "fitness_absolute_std"),
#         "combined": ("tfr1_brain_enr_absolute", "tfr1_brain_enr_std"),
#     }
#     p_key, u_key = primary_map.get(obj_name, ("tfr1_brain_enr_absolute", "tfr1_brain_enr_std"))
#     out[f"{prefix}/primary_score_mean"] = _mean(p_key)
#     out[f"{prefix}/primary_score_max"] = _max(p_key)
#     out[f"{prefix}/primary_uncertainty_mean"] = _mean(u_key)
#     return out


# class GDPOAgent:
#     def __init__(
#         self,
#         actor_critic_model: GPTModel,
#         max_seq_len: int,
#         tokenizer: AminoAcidTokenizer,
#         save_dir: str,
#         reward_weights: Dict[str, float],
#         objective_name: str = "combined",
#         lr: float = 1e-6,
#         clip_epsilon: float = 0.15,
#         kl_beta: float = 0.05,
#         max_kl_beta: float = 0.20,
#         min_kl_beta: float = 0.01,
#         n_rollout: int = 16,
#         device: Optional[str] = None,
#         grpo_epochs: int = 2,
#         mini_batch_size: int = 256,
#         rollout_batch_size: int = 1,
#         n_prompts_valid: int = 4,
#         metric_track: str = "fitness",
#         t_start: float = 1.15,
#         t_end: float = 0.95,
#         step_annealing: int = 500,
#         entropy_coef: float = 0.0002,
#         target_kl: float = 0.06,
#         adv_clip: float = 3.0,
#         collector_max_memory: int = 50000,
#         collector_score_key: str = "tfr1_brain_enr_absolute",
#         collector_min_transduction: float = 0.1,
#         collector_min_fitness_abs: Optional[float] = None,
#         collect_in_rollout: bool = True,
#         swanlab_prefix: str = "",
#         swanlab_step_offset: int = 0,
#     ):
#         self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#         self.use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
#         self.objective_name = objective_name
#         self.swanlab_prefix = swanlab_prefix
#         self.swanlab_step_offset = swanlab_step_offset
#         self._swanlab_warned = False

#         self.actor = actor_critic_model.to(self.device)
#         for m in self.actor.modules():
#             if isinstance(m, nn.Dropout):
#                 m.p = 0.0
#         self.optimizer = optim.AdamW(self.actor.parameters(), lr=lr, weight_decay=0.01)

#         self.ref_model: GPTModel = deepcopy(self.actor).to(device=self.device)
#         self.ref_model.eval()
#         for p in self.ref_model.parameters():
#             p.requires_grad = False

#         self.clip_epsilon = clip_epsilon
#         self.kl_beta = kl_beta
#         self.max_kl_beta = max_kl_beta
#         self.min_kl_beta = min_kl_beta
#         self.max_seq_len = max_seq_len
#         self.n_rollout = n_rollout
#         self.tokenizer = tokenizer
#         self.grpo_epochs = grpo_epochs
#         self.mini_batch_size = mini_batch_size
#         self.rollout_batch_size = rollout_batch_size
#         self.n_prompt_valid = n_prompts_valid
#         self.metric_track = metric_track
#         self.best_metric_val = -float('inf')
#         self.t_start = t_start
#         self.t_end = t_end
#         self.step_annealing = step_annealing
#         self.current_temperature = t_start

#         self.entropy_coef = entropy_coef
#         self.target_kl = target_kl
#         self.adv_clip = adv_clip
#         self.collect_in_rollout = collect_in_rollout

#         self.forbidden_token_ids = [
#             tid for tid in (
#                 self.tokenizer.pad_id,
#                 self.tokenizer.unk_id,
#                 self.tokenizer.bos_id,
#                 self.tokenizer.sep_id,
#             ) if tid is not None and tid != self.tokenizer.eos_id
#         ]

#         self.save_dir = Path(save_dir)
#         self.save_dir.mkdir(parents=True, exist_ok=True)
#         self.metrics_jsonl_path = self.save_dir / "metrics_history.jsonl"
#         self.metrics_csv_path = self.save_dir / "metrics_history.csv"
#         self._metrics_rows: List[Dict[str, Any]] = []

#         self.seq_collector = SequenceCollector(
#             save_dir=self.save_dir,
#             max_memory=collector_max_memory,
#             score_key=collector_score_key,
#             min_score_threshold=collector_min_transduction,
#             min_fitness_abs=collector_min_fitness_abs,
#         )

#         if not reward_weights:
#             raise ValueError("GDPO requires 'reward_weights' to be a non-empty dictionary.")
#         self.reward_weights_map = reward_weights
#         self.reward_keys = list(self.reward_weights_map.keys())
#         self.reward_weights_tensor = torch.tensor(
#             [self.reward_weights_map[k] for k in self.reward_keys],
#             dtype=torch.float32, device=self.device
#         )

#     def _format_swanlab_payload(self, data: Dict[str, Any]) -> Dict[str, Any]:
#         clean = {k: float(v) if isinstance(v, (int, float)) else v for k, v in data.items()}
#         if not self.swanlab_prefix:
#             return clean
#         tag = self.swanlab_prefix.rstrip("/")
#         wrapped = {}
#         for k, v in clean.items():
#             wrapped[f"{tag}_{k}"] = v
#             if k.startswith(("opt/", "primary/")):
#                 wrapped[k] = v
#         return wrapped

#     def _record_metrics(self, data: Dict[str, Any], iteration: int, log_step: int):
#         row = {"iteration": iteration, "global_step": log_step, "objective": self.objective_name}
#         row.update(data)
#         self._metrics_rows.append(row)
#         try:
#             with open(self.metrics_jsonl_path, "a", encoding="utf-8") as f:
#                 f.write(json.dumps(row, ensure_ascii=False) + "\n")
#         except Exception as e:
#             print(f"⚠️ Failed to write metrics_history.jsonl: {e}")

#         try:
#             import swanlab
#             payload = self._format_swanlab_payload(data)
#             swanlab.log(payload, step=log_step)
#         except Exception as e:
#             if not self._swanlab_warned:
#                 print(f"⚠️ SwanLab log warning at step {log_step}: {e}")
#                 self._swanlab_warned = True

#     def _flush_metrics_csv(self):
#         if not self._metrics_rows:
#             return
#         try:
#             import pandas as pd
#             pd.DataFrame(self._metrics_rows).to_csv(self.metrics_csv_path, index=False)
#         except Exception as e:
#             print(f"⚠️ Failed to write metrics_history.csv: {e}")

#     def log_metrics(self, total_loss, surrogate_loss, mean_kl, entropy, perplexity, kl_beta):
#         print(
#             f"| Loss:{total_loss:.4f} | Surr:{surrogate_loss:.4f}  "
#             f"| KL:{mean_kl:.4f} (beta:{kl_beta:.4f}) | Ent:{entropy:.4f} | PPL:{perplexity:.4f} "
#         )

#     def _mask_forbidden_logits(self, logits: torch.Tensor) -> torch.Tensor:
#         if not self.forbidden_token_ids:
#             return logits
#         masked = logits.clone()
#         masked[:, self.forbidden_token_ids] = float('-inf')
#         return masked

#     def _batch_step_sampling(self, model, inputs, attention_mask, cache, temperature=1.0):
#         model.eval()
#         inputs["input_ids"] = inputs["input_ids"].to(device=self.device)
#         with torch.no_grad(), torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
#             logits, next_cache = model(**inputs, attention_mask=attention_mask, past_key_values=cache, use_cache=True)
#         logits_t = self._mask_forbidden_logits(logits[:, -1, :].float())
#         temp_clamped = max(temperature, 1e-4)
#         actions = model._sample_next_token(logits_t, temperature=temp_clamped, top_k=50).squeeze(dim=-1)
#         dist_t1 = Categorical(logits=logits_t)
#         log_probs = dist_t1.log_prob(actions)
#         return actions, log_probs, next_cache

#     @torch.no_grad()
#     def rollout(self, env: LlmProteinEnv, prompts: List[str], iteration: int = 0) -> Tuple[BufferType, Dict[str, float], Dict[str, float]]:
#         pending_chunks = []
#         all_decoded_seqs = []
#         orig_reward_fn = env.reward_fn

#         iterator = range(0, len(prompts), self.rollout_batch_size)
#         try:
#             env.reward_fn = lambda seqs: None
#             for i in tqdm(iterator, desc="Rollout Gen...", leave=False):
#                 batch_prompts_raw = prompts[i: i + self.rollout_batch_size]
#                 current_bs = len(batch_prompts_raw)
#                 expanded_prompts = []
#                 for p in batch_prompts_raw:
#                     expanded_prompts.extend([p] * self.n_rollout)

#                 inputs = self.tokenizer.batch_encode(expanded_prompts, add_special_tokens=False, return_tensors="pt")
#                 initial_input_ids = inputs["input_ids"].to(self.device)
#                 running_mask = inputs["attention_mask"].to(self.device).bool()
#                 B_total, L_prompt = initial_input_ids.shape
#                 prompt_lengths = torch.full((B_total,), L_prompt, dtype=torch.long, device=self.device)

#                 current_ids = env.reset(initial_input_ids)
#                 done_scalar = False
#                 log_probs_list = []

#                 self.actor.eval()
#                 with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
#                     logits_prompt, cache = self.actor.forward(
#                         input_ids=initial_input_ids, attention_mask=running_mask, use_cache=True
#                     )
#                 logits_t = self._mask_forbidden_logits(logits_prompt[:, -1, :].float())
#                 temp_clamped = max(self.current_temperature, 1e-4)
#                 action = self.actor._sample_next_token(logits_t, temperature=temp_clamped, top_k=50).squeeze(dim=-1)
#                 policy_dist_t1 = Categorical(logits=logits_t)
#                 log_prob = policy_dist_t1.log_prob(action)
#                 log_probs_list.append(log_prob)

#                 current_ids, _, done_scalar, info = env.step(action)

#                 while not done_scalar and current_ids.size(1) < self.max_seq_len:
#                     step_input_ids = action.unsqueeze(1).to(self.device)
#                     running_mask = torch.cat([running_mask, (~env.is_done).unsqueeze(1)], dim=1)
#                     action, log_prob, cache = self._batch_step_sampling(
#                         self.actor, {"input_ids": step_input_ids}, running_mask, cache, self.current_temperature
#                     )
#                     is_done_tensor = env.is_done
#                     log_prob = log_prob.masked_fill(is_done_tensor, 0.0)
#                     action = action.masked_fill(is_done_tensor, self.tokenizer.pad_id)
#                     log_probs_list.append(log_prob)
#                     current_ids, _, done_scalar, info = env.step(action)

#                 del cache, logits_prompt, logits_t, initial_input_ids, running_mask

#                 all_log_probs_b_t = torch.stack(log_probs_list, dim=0).transpose(0, 1).cpu()
#                 final_ids_b_l = env._encode_state().cpu()
#                 seqs_chunk = info.get('final_sequence', [])
#                 all_decoded_seqs.extend(seqs_chunk)
#                 pending_chunks.append((current_bs, final_ids_b_l, all_log_probs_b_t, prompt_lengths.cpu()))
#         finally:
#             env.reward_fn = orig_reward_fn

#         instant_reward = env.reward_fn(all_decoded_seqs)
#         if self.collect_in_rollout and hasattr(self, 'seq_collector') and isinstance(instant_reward, dict):
#             self.seq_collector.collect(all_decoded_seqs, instant_reward, iteration=iteration)

#         telemetry = _summarize_rewards_telemetry(instant_reward, self.objective_name, prefix="train") if isinstance(instant_reward, dict) else {}

#         all_buffer_data = []
#         pre_bn_chunks = []
#         total_weighted_rewards = 0.0
#         total_samples = 0
#         component_sums = {k: 0.0 for k in self.reward_keys}

#         offset = 0
#         for current_bs, final_ids_b_l, all_log_probs_b_t, prompt_lengths in pending_chunks:
#             B_total = final_ids_b_l.size(0)
#             reward_columns = [
#                 torch.tensor(instant_reward[key][offset:offset + B_total], dtype=torch.float32, device=self.device)
#                 for key in self.reward_keys
#             ]
#             offset += B_total
#             rewards_per_func = torch.nan_to_num(torch.stack(reward_columns, dim=1))

#             all_reward_advantage = []
#             for r_idx in range(len(self.reward_keys)):
#                 reward_i = rewards_per_func[:, r_idx]
#                 reward_i_grouped = reward_i.view(current_bs, self.n_rollout)
#                 mean_grouped = reward_i_grouped.mean(dim=1, keepdim=True)
#                 std_grouped = reward_i_grouped.std(dim=1, keepdim=True)
#                 adv_i = (reward_i_grouped - mean_grouped.expand_as(reward_i_grouped)) / (std_grouped.expand_as(reward_i_grouped) + 1e-4)
#                 all_reward_advantage.append(adv_i.reshape(-1))

#             combined_reward_advantage = torch.stack(all_reward_advantage, dim=1)
#             pre_bn_adv = (combined_reward_advantage * self.reward_weights_tensor.unsqueeze(0)).nansum(dim=1)
#             pre_bn_chunks.append(pre_bn_adv)

#             weighted_raw_rewards = (rewards_per_func * self.reward_weights_tensor.unsqueeze(0)).sum(dim=1)
#             total_weighted_rewards += weighted_raw_rewards.sum().item()
#             for r_idx, key in enumerate(self.reward_keys):
#                 component_sums[key] += rewards_per_func[:, r_idx].sum().item()
#             total_samples += B_total

#         all_pre_bn = torch.cat(pre_bn_chunks, dim=0)
#         final_advantages = (all_pre_bn - all_pre_bn.mean()) / (all_pre_bn.std() + 1e-4)
#         final_advantages = torch.clamp(final_advantages, -self.adv_clip, self.adv_clip).cpu()

#         adv_offset = 0
#         for _, final_ids_b_l, all_log_probs_b_t, prompt_lengths in pending_chunks:
#             B_total = final_ids_b_l.size(0)
#             for idx in range(B_total):
#                 all_buffer_data.append((
#                     final_ids_b_l[idx],
#                     all_log_probs_b_t[idx],
#                     final_advantages[adv_offset + idx],
#                     prompt_lengths[idx]
#                 ))
#             adv_offset += B_total

#         metrics = {"avg_reward": total_weighted_rewards / total_samples if total_samples > 0 else 0.0}
#         for key in self.reward_keys:
#             metrics[key] = component_sums[key] / total_samples if total_samples > 0 else 0.0

#         return all_buffer_data, metrics, telemetry

#     @torch.no_grad()
#     def _precompute_ref_token_logps(self, input_ids_padded: torch.Tensor) -> torch.Tensor:
#         self.ref_model.eval()
#         N, _ = input_ids_padded.shape
#         ref_logps = []
#         for start in range(0, N, self.mini_batch_size):
#             batch_ids = input_ids_padded[start:start + self.mini_batch_size].to(self.device)
#             inputs_ref = batch_ids[:, :-1].contiguous()
#             targets_ref = batch_ids[:, 1:].contiguous()
#             attn_mask_ref = (inputs_ref != self.tokenizer.pad_id)
#             with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
#                 logits_ref, _ = self.ref_model(input_ids=inputs_ref, attention_mask=attn_mask_ref, use_cache=False)
#             logits_ref_f = logits_ref.float()
#             if self.forbidden_token_ids:
#                 logits_ref_f = logits_ref_f.clone()
#                 logits_ref_f[:, :, self.forbidden_token_ids] = float('-inf')
#             log_probs_ref_all = F.log_softmax(logits_ref_f, dim=-1)
#             token_logp_ref = log_probs_ref_all.gather(-1, targets_ref.unsqueeze(-1)).squeeze(-1)
#             valid_target_mask = (targets_ref != self.tokenizer.pad_id)
#             token_logp_ref = torch.where(valid_target_mask, token_logp_ref, torch.zeros_like(token_logp_ref))
#             token_logp_ref = torch.nan_to_num(token_logp_ref, nan=0.0, posinf=0.0, neginf=-30.0)
#             ref_logps.append(token_logp_ref.cpu())
#             del logits_ref, logits_ref_f, log_probs_ref_all
#         return torch.cat(ref_logps, dim=0)

#     def optimize(self, buffer: BufferType) -> Tuple[float, Dict[str, float]]:
#         if not buffer:
#             return 0.0, {}

#         final_ids_list, old_log_probs_list, advantages_list, prompt_lens_list = zip(*buffer)
#         input_ids_padded = pad_sequence(final_ids_list, batch_first=True, padding_value=self.tokenizer.pad_id, padding_side='right')
#         old_log_probs_padded = pad_sequence(old_log_probs_list, batch_first=True, padding_value=0.0, padding_side='right')
#         advantages = torch.stack(advantages_list)
#         prompt_lengths = torch.stack(prompt_lens_list)

#         ref_token_logps_all = self._precompute_ref_token_logps(input_ids_padded)

#         dataset = TensorDataset(input_ids_padded, old_log_probs_padded, ref_token_logps_all, advantages, prompt_lengths)
#         dataloader = DataLoader(dataset, batch_size=self.mini_batch_size, shuffle=True)

#         self.actor.train()
#         track_loss, track_surr, track_kl, track_ent, track_ppl = [], [], [], [], []

#         for epoch in range(self.grpo_epochs):
#             for batch in dataloader:
#                 input_ids, old_log_probs, token_logp_ref, advantages_batch, prompt_len_batch = [t.to(self.device) for t in batch]
#                 B_batch, L_total = input_ids.shape
#                 targets = input_ids[:, 1:].contiguous()
#                 inputs_actor = input_ids[:, :-1].contiguous()
#                 attn_mask_actor = (inputs_actor != self.tokenizer.pad_id)

#                 with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
#                     logits_new, _ = self.actor(input_ids=inputs_actor, attention_mask=attn_mask_actor, use_cache=False)

#                 non_pad_mask = (targets != self.tokenizer.pad_id)
#                 sequence_indices = torch.arange(L_total - 1, device=self.device).unsqueeze(0).expand(B_batch, -1)
#                 non_prompt_mask = (sequence_indices >= (prompt_len_batch.unsqueeze(1) - 1))
#                 final_mask = non_pad_mask & non_prompt_mask
#                 final_mask_f = final_mask.float()
#                 total_valid_tokens = final_mask_f.sum().clamp(min=1e-8)

#                 logits_new_f = logits_new.float()
#                 if self.forbidden_token_ids:
#                     logits_new_f = logits_new_f.clone()
#                     logits_new_f[:, :, self.forbidden_token_ids] = float('-inf')

#                 log_probs_new_all = F.log_softmax(logits_new_f, dim=-1)
#                 token_logp_new_raw = log_probs_new_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

#                 safe_logp_new = torch.where(final_mask, token_logp_new_raw, torch.zeros_like(token_logp_new_raw)).clamp(min=-30.0, max=0.0)
#                 safe_logp_ref = torch.where(final_mask, token_logp_ref, torch.zeros_like(token_logp_ref)).clamp(min=-30.0, max=0.0)

#                 aligned_old_logp = torch.zeros_like(safe_logp_new)
#                 gen_len = old_log_probs.size(1)
#                 for b in range(B_batch):
#                     p_start = int(prompt_len_batch[b].item()) - 1
#                     copy_len = min(gen_len, (L_total - 1) - p_start)
#                     if copy_len > 0:
#                         aligned_old_logp[b, p_start:p_start + copy_len] = old_log_probs[b, :copy_len]
#                 aligned_old_logp = torch.where(final_mask, aligned_old_logp, torch.zeros_like(aligned_old_logp)).clamp(min=-30.0, max=0.0)

#                 log_ratio_tok = (safe_logp_new - aligned_old_logp).clamp(min=-10.0, max=10.0)
#                 ratio_tok = torch.exp(log_ratio_tok)
#                 adv_tok = advantages_batch.unsqueeze(1)

#                 pg_loss1 = -adv_tok * ratio_tok
#                 pg_loss2 = -adv_tok * torch.clamp(ratio_tok, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
#                 pg_loss = torch.max(pg_loss1, pg_loss2)
#                 pg_loss = torch.where(adv_tok < 0, torch.min(pg_loss, -3.0 * adv_tok), pg_loss)
#                 surrogate_loss = (pg_loss * final_mask_f).sum() / total_valid_tokens

#                 log_ratio_kl = (safe_logp_ref - safe_logp_new).clamp(min=-6.0, max=6.0)
#                 token_kl = (torch.exp(log_ratio_kl) - log_ratio_kl - 1.0).clamp(min=0.0)
#                 mean_kl_divergence = (token_kl * final_mask_f).sum() / total_valid_tokens
#                 kl_penalty = self.kl_beta * mean_kl_divergence

#                 probs_new_all = torch.exp(log_probs_new_all)
#                 log_probs_safe = torch.where(torch.isfinite(log_probs_new_all), log_probs_new_all, torch.zeros_like(log_probs_new_all))
#                 entropy_per_token = -(probs_new_all * log_probs_safe).sum(dim=-1)
#                 mean_entropy = (entropy_per_token * final_mask_f).sum() / total_valid_tokens

#                 total_loss = surrogate_loss + kl_penalty - (self.entropy_coef * mean_entropy)

#                 self.optimizer.zero_grad(set_to_none=True)
#                 total_loss.backward()
#                 nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)

#                 for param in self.actor.parameters():
#                     if param.grad is not None:
#                         param.grad = torch.nan_to_num(param.grad, nan=0.0, posinf=1.0, neginf=-1.0)

#                 self.optimizer.step()

#                 with torch.no_grad():
#                     neg_log_lik = -(safe_logp_new * final_mask_f).sum() / total_valid_tokens
#                     perplexity = torch.exp(neg_log_lik.clamp(max=20.0))
#                     self.log_metrics(
#                         total_loss.item(), surrogate_loss.item(),
#                         mean_kl_divergence.item(), mean_entropy.item(),
#                         perplexity.item(), self.kl_beta
#                     )

#                 track_loss.append(total_loss.item())
#                 track_surr.append(surrogate_loss.item())
#                 track_kl.append(mean_kl_divergence.item())
#                 track_ent.append(mean_entropy.item())
#                 track_ppl.append(perplexity.item())

#                 del logits_new, logits_new_f, log_probs_new_all, probs_new_all

#             epoch_mean_kl = sum(track_kl[-len(dataloader):]) / len(dataloader)
#             if epoch_mean_kl > self.target_kl * 1.5:
#                 self.kl_beta = min(self.max_kl_beta, self.kl_beta * 1.15)
#             elif epoch_mean_kl < self.target_kl / 1.5:
#                 self.kl_beta = max(self.min_kl_beta, self.kl_beta / 1.1)

#         metrics_dict = {
#             "loss": sum(track_loss) / len(track_loss),
#             "surrogate_loss": sum(track_surr) / len(track_surr),
#             "kl_divergence": sum(track_kl) / len(track_kl),
#             "entropy": sum(track_ent) / len(track_ent),
#             "perplexity": sum(track_ppl) / len(track_ppl),
#             "kl_beta": self.kl_beta,
#         }
#         return metrics_dict["loss"], metrics_dict

#     @torch.no_grad()
#     def validate(self, env: LlmProteinEnv, prompts: List[str],
#                  iteration: int = 0) -> Tuple[Dict[str, float], Dict[str, float]]:
#         self.actor.eval()
#         val_batch_size = self.rollout_batch_size
#         all_seqs = []

#         for i in tqdm(range(0, len(prompts), val_batch_size), desc="Validation Gen"):
#             batch_prompts = prompts[i: i + val_batch_size]
#             val_prompts_expanded = []
#             for p in batch_prompts:
#                 val_prompts_expanded.extend([p] * self.n_rollout)

#             inputs = self.tokenizer.batch_encode(val_prompts_expanded, add_special_tokens=False, return_tensors="pt")
#             input_ids = inputs["input_ids"].to(self.device)
#             attention_mask = inputs["attention_mask"].to(self.device)

#             with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
#                 output_ids = self.actor.generate(
#                     input_ids=input_ids,
#                     attention_mask=attention_mask,
#                     max_length=self.max_seq_len,
#                     pad_token_id=self.tokenizer.pad_id,
#                     eos_token_id=self.tokenizer.eos_id,
#                     top_k=50,
#                     temperature=self.t_end,
#                     forbidden_token_ids=self.forbidden_token_ids,
#                 )
#             seqs = self.tokenizer.batch_decode(output_ids.tolist(), skip_special_tokens=True)
#             all_seqs.extend(seqs)
#             del input_ids, attention_mask, output_ids

#         rewards_dict = env.reward_fn(all_seqs)

#         if hasattr(self, 'seq_collector') and self.seq_collector is not None:
#             new_count = self.seq_collector.collect(all_seqs, rewards_dict, iteration=iteration)
#             if new_count > 0:
#                 print(f"   [📁 Collected {new_count} new sequences ({self.seq_collector.score_key}>{self.seq_collector.min_score_threshold}) "
#                       f"(total unique: {len(self.seq_collector._seen_seqs)})]")

#         telemetry = _summarize_rewards_telemetry(rewards_dict, self.objective_name, prefix="val")

#         total_valid_seqs = len(all_seqs)
#         batch_weighted_sums = [0.0] * total_valid_seqs
#         component_sums = {k: 0.0 for k in self.reward_keys}

#         for key, weight in self.reward_weights_map.items():
#             if key in rewards_dict:
#                 values = rewards_dict[key]
#                 for idx, val in enumerate(values):
#                     batch_weighted_sums[idx] += val * weight
#                     component_sums[key] += val

#         metrics = {"avg_reward": sum(batch_weighted_sums) / len(batch_weighted_sums) if batch_weighted_sums else 0.0}
#         for k in self.reward_keys:
#             metrics[k] = component_sums[k] / total_valid_seqs if total_valid_seqs > 0 else 0.0

#         for rk in ("transduction", "htfr1_absolute", "mtfr1_absolute", "fitness_absolute",
#                    "tfr1_brain_enr_std", "de_liver_raw", "htfr1_specificity_raw", "mtfr1_specificity_raw",
#                    "tfr1_brain_enr_absolute"):
#             vals = rewards_dict.get(rk, [])
#             metrics[f"{rk}_mean"] = sum(vals) / len(vals) if vals else 0.0
#             if rk == "transduction":
#                 metrics["transduction_max"] = max(vals) if vals else 0.0

#         return metrics, telemetry

#     def _compute_combined_and_tags(self, val_metrics: Dict[str, float], val_telemetry: Dict[str, float]) -> Tuple[float, str]:
#         """所有子教师统一在文件名中保留 brain / ht / mt / fit / div，de_liver 与 combined 额外含 deliver。"""
#         brain_abs = val_telemetry.get("val/brain_enr_abs_mean", val_metrics.get("tfr1_brain_enr_absolute_mean", 0.0))
#         deliver_raw = val_telemetry.get("val/de_liver_raw_mean", val_metrics.get("de_liver_raw_mean", 0.0))
#         ht_raw = val_telemetry.get("val/htfr1_spec_raw_mean", val_metrics.get("htfr1_specificity_raw_mean", 0.0))
#         mt_raw = val_telemetry.get("val/mtfr1_spec_raw_mean", val_metrics.get("mtfr1_specificity_raw_mean", 0.0))
#         fit_abs = val_telemetry.get("val/fitness_abs_mean", val_metrics.get("fitness_absolute_mean", 0.0))
#         div = val_telemetry.get("val/diversity_mean", val_metrics.get("diversity", 0.0))

#         if self.objective_name == "brain":
#             comb = brain_abs + ht_raw + mt_raw + 0.5 * fit_abs
#             tags = f"brain_{brain_abs:.4f}_ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
#         elif self.objective_name == "de_liver":
#             comb = deliver_raw + brain_abs + ht_raw + mt_raw + 0.5 * fit_abs
#             tags = f"deliver_{deliver_raw:.4f}_brain_{brain_abs:.4f}_ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
#         elif self.objective_name == "htfr1":
#             comb = ht_raw + mt_raw + brain_abs + 0.5 * fit_abs
#             tags = f"ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_brain_{brain_abs:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
#         elif self.objective_name == "mtfr1":
#             comb = mt_raw + ht_raw + brain_abs + 0.5 * fit_abs
#             tags = f"mt_{mt_raw:.4f}_ht_{ht_raw:.4f}_brain_{brain_abs:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
#         elif self.objective_name == "fitness":
#             comb = fit_abs + brain_abs + ht_raw + mt_raw
#             tags = f"fit_{fit_abs:.4f}_brain_{brain_abs:.4f}_ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_div_{div:.4f}"
#         else:
#             comb = brain_abs + deliver_raw + ht_raw + mt_raw + 0.5 * fit_abs
#             tags = f"brain_{brain_abs:.4f}_deliver_{deliver_raw:.4f}_ht_{ht_raw:.4f}_mt_{mt_raw:.4f}_fit_{fit_abs:.4f}_div_{div:.4f}"
#         return comb, tags

#     def _save_manifest(self, manifest: Dict[str, Any]):
#         with open(self.save_dir / "best_ckpt_manifest.json", "w", encoding="utf-8") as f:
#             json.dump(manifest, f, indent=4, ensure_ascii=False)

#     def train(self, env: LlmProteinEnv, all_prompts: list[str], num_iterations: int,
#               train_prompt_sample_size: int = 512, validate_freq: int = 5):
#         print(f"--- GDPO (TriLoRA [{self.objective_name}], BF16={self.use_bf16}) Training Started ---")
#         self.best_metric_val = -float('inf')
#         best_primary_val = -float('inf')
#         best_combined_val = -float('inf')
#         manifest: Dict[str, Any] = {
#             "objective": self.objective_name,
#             "best_target_score": -float('inf'),
#             "best_target_ckpt": "",
#             "best_combined_score": -float('inf'),
#             "best_combined_ckpt": "",
#             "best_reward_score": -float('inf'),
#             "best_reward_ckpt": "",
#         }

#         try:
#             for iteration in range(1, num_iterations + 1):
#                 if self.t_start == self.t_end or self.step_annealing <= 1:
#                     self.current_temperature = self.t_start
#                 else:
#                     progress = min(1.0, (iteration - 1) / (self.step_annealing - 1))
#                     self.current_temperature = self.t_start - progress * (self.t_start - self.t_end)

#                 print(f"\n======== Iteration {iteration}/{num_iterations} [Temp: {self.current_temperature:.4f}] ========")
#                 current_prompts = list(all_prompts)
#                 if len(current_prompts) > train_prompt_sample_size:
#                     current_prompts = random.sample(current_prompts, train_prompt_sample_size)
#                 random.shuffle(current_prompts)

#                 buffer_data, metrics, train_telemetry = self.rollout(env, current_prompts, iteration=iteration)
#                 print(f"<- Collection Complete. Buffer Size: {len(buffer_data)}.")
#                 print("-> Optimizing...")
#                 avg_loss, opt_metrics = self.optimize(buffer_data)
#                 print(f"<- Optimization Complete. Loss: {avg_loss:.4f}")

#                 log_step = self.swanlab_step_offset + iteration
#                 iter_log = {
#                     "opt/loss": opt_metrics["loss"],
#                     "opt/surrogate_loss": opt_metrics["surrogate_loss"],
#                     "opt/kl_divergence": opt_metrics["kl_divergence"],
#                     "opt/kl_beta": opt_metrics["kl_beta"],
#                     "opt/entropy": opt_metrics["entropy"],
#                     "opt/perplexity": opt_metrics["perplexity"],
#                     "opt/temperature": self.current_temperature,
#                     "train/avg_weighted_reward": metrics["avg_reward"],
#                     "primary/train_score_mean": train_telemetry.get("train/primary_score_mean", 0.0),
#                     "primary/train_uncertainty_mean": train_telemetry.get("train/primary_uncertainty_mean", 0.0),
#                     "primary/collected_unique_seqs": float(len(self.seq_collector._seen_seqs)),
#                 }
#                 iter_log.update(train_telemetry)
#                 for k in self.reward_keys:
#                     iter_log[f"train_shaped_reward/{k}"] = metrics[k]

#                 if iteration % validate_freq == 0:
#                     print("== Validating... ==")
#                     val_subset = random.choices(all_prompts, k=self.n_prompt_valid) if len(all_prompts) > self.n_prompt_valid else all_prompts
#                     val_metrics, val_telemetry = self.validate(env, val_subset, iteration=iteration)
#                     primary_score = val_telemetry.get("val/primary_score_mean", val_metrics.get("avg_reward", 0.0))
#                     current_val = val_metrics.get(self.metric_track, val_metrics.get("avg_reward", 0.0))
#                     current_combined, tags = self._compute_combined_and_tags(val_metrics, val_telemetry)

#                     print(f"== Validation [{self.objective_name} primary={primary_score:.4f}] | combined={current_combined:.4f} | avg_reward={current_val:.4f} ==")
#                     print(f"   -> {tags}")

#                     is_best_combined = current_combined > best_combined_val
#                     is_best_target = primary_score > best_primary_val
#                     is_best_iter = current_val > self.best_metric_val

#                     saved_path = None
#                     if is_best_combined:
#                         saved_path = self.save_dir / f"best_combined_iter_{iteration}_sum_{current_combined:.4f}_{tags}.pth"
#                     elif is_best_target:
#                         saved_path = self.save_dir / f"best_{self.objective_name}_iter_{iteration}_{tags}.pth"
#                     elif is_best_iter:
#                         saved_path = self.save_dir / f"iter_{iteration}_reward_{current_val:.4f}_{tags}.pth"

#                     if saved_path is not None:
#                         torch.save(self.actor.state_dict(), saved_path)
#                         print(f"-> Saved [{saved_path.name}]")

#                     if is_best_combined:
#                         best_combined_val = current_combined
#                         manifest["best_combined_score"] = float(current_combined)
#                         manifest["best_combined_ckpt"] = str(saved_path)
#                     if is_best_target:
#                         best_primary_val = primary_score
#                         manifest["best_target_score"] = float(primary_score)
#                         manifest["best_target_ckpt"] = str(saved_path)
#                     if is_best_iter:
#                         self.best_metric_val = current_val
#                         manifest["best_reward_score"] = float(current_val)
#                         manifest["best_reward_ckpt"] = str(saved_path)

#                     if saved_path is not None:
#                         self._save_manifest(manifest)

#                     if hasattr(self, 'seq_collector') and self.seq_collector is not None:
#                         self.seq_collector.flush()

#                     iter_log.update({
#                         "val/avg_weighted_reward": val_metrics.get("avg_reward", 0.0),
#                         "val/combined_score": current_combined,
#                         "val/best_primary_score": best_primary_val,
#                         "primary/val_score_mean": primary_score,
#                         "primary/best_val_score": best_primary_val,
#                         "primary/collected_unique_seqs": float(len(self.seq_collector._seen_seqs)),
#                     })
#                     iter_log.update(val_telemetry)

#                 self._record_metrics(iter_log, iteration=iteration, log_step=log_step)
#                 if iteration % validate_freq == 0:
#                     self._flush_metrics_csv()

#         except KeyboardInterrupt:
#             print("\n⚠️ 检测到 Ctrl+C，正在紧急保存当前权重、指标与序列...")
#             torch.save(self.actor.state_dict(), self.save_dir / "final_actor_model_interrupted.pth")
#             self._flush_metrics_csv()
#             if hasattr(self, 'seq_collector') and self.seq_collector is not None:
#                 self.seq_collector.flush(force=True)
#             return

#         torch.save(self.actor.state_dict(), self.save_dir / "final_actor_model.pth")
#         self._flush_metrics_csv()
#         if hasattr(self, 'seq_collector') and self.seq_collector is not None:
#             self.seq_collector.flush()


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
