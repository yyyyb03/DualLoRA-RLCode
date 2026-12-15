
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
#     ):
#         self.save_dir = Path(save_dir)
#         self.max_memory = max_memory
#         self.score_key = score_key
#         self.min_score_threshold = min_score_threshold
#         self.buffer: List[Dict] = []
#         self._seen_seqs: set = set()

#         self.exp_name = self.save_dir.name
#         self.csv_path = self.save_dir / f"{self.exp_name}_collected_high_score_sequences.csv"
#         self._total_collected = 0

#     def collect(self, seqs: List[str], rewards_dict: Dict[str, List[float]],
#                 iteration: int, min_format_score: float = 1.0) -> int:
#         n = len(seqs)
#         format_scores = rewards_dict.get('format_reward', [0.0] * n)
#         target_scores = rewards_dict.get(self.score_key, rewards_dict.get('transduction', [0.0] * n))

#         new_count = 0
#         for i in range(n):
#             if format_scores[i] < min_format_score:
#                 continue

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
#                 'htfr1_absolute', 'mtfr1_absolute', 'hufc_absolute', 'fitness_absolute',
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

#         self._total_collected += new_count
#         return new_count

#     def flush(self) -> int:
#         if not self.buffer:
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
#         total = len(df_combined)
#         print(f"[📁 SequenceCollector] Flushed → {self.csv_path.name}")
#         print(f"   Total unique seqs ({self.score_key}>{self.min_score_threshold}): {total} | Session collected: {self._total_collected}")
#         if self.score_key in df_combined.columns and total > 0:
#             top5 = df_combined[self.score_key].head(5).tolist()
#             print(f"   Top-5 {self.score_key}: {[f'{v:.3f}' for v in top5]}")
#         return total

#     @property
#     def total_collected(self) -> int:
#         return self._total_collected


# class GDPOAgent:
#     def __init__(
#         self,
#         actor_critic_model: GPTModel,
#         max_seq_len: int,
#         tokenizer: AminoAcidTokenizer,
#         save_dir: str,
#         reward_weights: Dict[str, float],
#         lr: float = 1e-6,
#         clip_epsilon: float = 0.15,
#         kl_beta: float = 0.05,
#         n_rollout: int = 16,
#         device: Optional[str] = None,
#         grpo_epochs: int = 2,
#         mini_batch_size: int = 128,
#         rollout_batch_size: int = 3,
#         n_prompts_valid: int = 4,
#         metric_track: str = "fitness",
#         t_start: float = 1.15,
#         t_end: float = 0.95,
#         step_annealing: int = 300,
#         entropy_coef: float = 0.0001,
#         target_kl: float = 0.03,
#         adv_clip: float = 3.0,
#         collector_max_memory: int = 50000,
#         collector_score_key: str = "tfr1_brain_enr_absolute",
#         collector_min_transduction: float = -0.2,
#         collect_in_rollout: bool = True,
#     ):
#         self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#         self.use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

#         self.actor = actor_critic_model.to(self.device)
#         for m in self.actor.modules():
#             if isinstance(m, nn.Dropout):
#                 m.p = 0.0
#         self.optimizer = optim.AdamW(self.actor.parameters(), lr=lr, weight_decay=0.01)

#         # 保持 float32，前向走 autocast(bfloat16)，确保与 actor 精度完全一致且不损坏 RoPE
#         self.ref_model: GPTModel = deepcopy(self.actor).to(device=self.device)
#         self.ref_model.eval()
#         for p in self.ref_model.parameters():
#             p.requires_grad = False

#         self.clip_epsilon = clip_epsilon
#         self.kl_beta = kl_beta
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

#         # 生成时禁止在氨基酸位置采出特殊控制符（仅保留 eos_id 合法）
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

#         self.seq_collector = SequenceCollector(
#             save_dir=self.save_dir,
#             max_memory=collector_max_memory,
#             score_key=collector_score_key,
#             min_score_threshold=collector_min_transduction,
#         )

#         if not reward_weights:
#             raise ValueError("GDPO requires 'reward_weights' to be a non-empty dictionary.")
#         self.reward_weights_map = reward_weights
#         self.reward_keys = list(self.reward_weights_map.keys())
#         self.reward_weights_tensor = torch.tensor(
#             [self.reward_weights_map[k] for k in self.reward_keys],
#             dtype=torch.float32, device=self.device
#         )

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
#     def rollout(self, env: LlmProteinEnv, prompts: List[str], iteration: int = 0) -> Tuple[BufferType, Dict[str, float], List[float]]:
#         all_buffer_data = []
#         total_weighted_rewards = 0.0
#         total_samples = 0
#         component_sums = {k: 0.0 for k in self.reward_keys}

#         iterator = range(0, len(prompts), self.rollout_batch_size)
#         for i in tqdm(iterator, desc="Rollout (GDPO-TriLoRA)...", leave=False):
#             batch_prompts_raw = prompts[i: i + self.rollout_batch_size]
#             current_bs = len(batch_prompts_raw)
#             expanded_prompts = []
#             for p in batch_prompts_raw:
#                 expanded_prompts.extend([p] * self.n_rollout)

#             inputs = self.tokenizer.batch_encode(expanded_prompts, add_special_tokens=False, return_tensors="pt")
#             initial_input_ids = inputs["input_ids"].to(self.device)
#             running_mask = inputs["attention_mask"].to(self.device).bool()
#             B_total, L_prompt = initial_input_ids.shape
#             prompt_lengths = torch.full((B_total,), L_prompt, dtype=torch.long, device=self.device)

#             current_ids = env.reset(initial_input_ids)
#             done_scalar = False
#             log_probs_list = []

#             self.actor.eval()
#             with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
#                 logits_prompt, cache = self.actor.forward(
#                     input_ids=initial_input_ids, attention_mask=running_mask, use_cache=True
#                 )
#             logits_t = self._mask_forbidden_logits(logits_prompt[:, -1, :].float())
#             temp_clamped = max(self.current_temperature, 1e-4)
#             action = self.actor._sample_next_token(logits_t, temperature=temp_clamped, top_k=50).squeeze(dim=-1)
#             policy_dist_t1 = Categorical(logits=logits_t)
#             log_prob = policy_dist_t1.log_prob(action)
#             log_probs_list.append(log_prob)

#             current_ids, instant_reward, done_scalar, info = env.step(action)

#             while not done_scalar and current_ids.size(1) < self.max_seq_len:
#                 step_input_ids = action.unsqueeze(1).to(self.device)
#                 running_mask = torch.cat([running_mask, (~env.is_done).unsqueeze(1)], dim=1)
#                 action, log_prob, cache = self._batch_step_sampling(
#                     self.actor, {"input_ids": step_input_ids}, running_mask, cache, self.current_temperature
#                 )
#                 is_done_tensor = env.is_done
#                 log_prob = log_prob.masked_fill(is_done_tensor, 0.0)
#                 action = action.masked_fill(is_done_tensor, self.tokenizer.pad_id)
#                 log_probs_list.append(log_prob)
#                 current_ids, instant_reward, done_scalar, info = env.step(action)

#             del cache, logits_prompt, logits_t, initial_input_ids, running_mask

#             if self.collect_in_rollout and hasattr(self, 'seq_collector') and 'final_sequence' in info and isinstance(instant_reward, dict):
#                 self.seq_collector.collect(info['final_sequence'], instant_reward, iteration=iteration)

#             reward_columns = []
#             for key in self.reward_keys:
#                 vals = instant_reward[key]
#                 reward_columns.append(torch.tensor(vals, dtype=torch.float32, device=self.device))
#             rewards_per_func = torch.stack(reward_columns, dim=1)
#             rewards_per_func_filter = torch.nan_to_num(rewards_per_func)

#             transduction_values = []
#             if 'transduction' in self.reward_keys:
#                 trans_idx = self.reward_keys.index('transduction')
#                 transduction_values = rewards_per_func_filter[:, trans_idx].cpu().tolist()

#             all_reward_advantage = []
#             for r_idx in range(len(self.reward_keys)):
#                 reward_i = rewards_per_func_filter[:, r_idx]
#                 reward_i_grouped = reward_i.view(current_bs, self.n_rollout)
#                 mean_grouped = reward_i_grouped.mean(dim=1, keepdim=True)
#                 std_grouped = reward_i_grouped.std(dim=1, keepdim=True)
#                 adv_i = (reward_i_grouped - mean_grouped.expand_as(reward_i_grouped)) / (std_grouped.expand_as(reward_i_grouped) + 1e-4)
#                 all_reward_advantage.append(adv_i.reshape(-1))

#             combined_reward_advantage = torch.stack(all_reward_advantage, dim=1)
#             pre_bn_advantages = (combined_reward_advantage * self.reward_weights_tensor.unsqueeze(0)).nansum(dim=1)
#             bn_advantages_mean = pre_bn_advantages.mean()
#             bn_advantages_std = pre_bn_advantages.std()
#             final_advantages = (pre_bn_advantages - bn_advantages_mean) / (bn_advantages_std + 1e-4)
#             final_advantages = torch.clamp(final_advantages, -self.adv_clip, self.adv_clip)

#             weighted_raw_rewards = (rewards_per_func_filter * self.reward_weights_tensor.unsqueeze(0)).sum(dim=1)
#             total_weighted_rewards += weighted_raw_rewards.sum().item()
#             for r_idx, key in enumerate(self.reward_keys):
#                 component_sums[key] += rewards_per_func_filter[:, r_idx].sum().item()
#             total_samples += B_total

#             all_log_probs_b_t = torch.stack(log_probs_list, dim=0).transpose(0, 1)
#             final_ids_b_l = env._encode_state()
#             for idx in range(B_total):
#                 all_buffer_data.append((
#                     final_ids_b_l[idx].cpu(),
#                     all_log_probs_b_t[idx].cpu(),
#                     final_advantages[idx].cpu(),
#                     prompt_lengths[idx].cpu()
#                 ))

#         metrics = {"avg_reward": total_weighted_rewards / total_samples if total_samples > 0 else 0.0}
#         for key in self.reward_keys:
#             metrics[key] = component_sums[key] / total_samples if total_samples > 0 else 0.0

#         return all_buffer_data, metrics, transduction_values

#     def optimize(self, buffer: BufferType) -> Tuple[float, Dict[str, float]]:
#         if not buffer:
#             return 0.0, {}

#         final_ids_list, old_log_probs_list, advantages_list, prompt_lens_list = zip(*buffer)
#         input_ids_padded = pad_sequence(final_ids_list, batch_first=True, padding_value=self.tokenizer.pad_id, padding_side='right')
#         old_log_probs_padded = pad_sequence(old_log_probs_list, batch_first=True, padding_value=0.0, padding_side='right')
#         advantages = torch.stack(advantages_list)
#         prompt_lengths = torch.stack(prompt_lens_list)

#         dataset = TensorDataset(input_ids_padded, old_log_probs_padded, advantages, prompt_lengths)
#         dataloader = DataLoader(dataset, batch_size=self.mini_batch_size, shuffle=True)

#         self.actor.train()
#         track_loss, track_surr, track_kl, track_ent = [], [], [], []

#         for epoch in range(self.grpo_epochs):
#             for batch in dataloader:
#                 input_ids, old_log_probs, advantages_batch, prompt_len_batch = [t.to(self.device) for t in batch]
#                 B_batch, L_total = input_ids.shape
#                 targets = input_ids[:, 1:].contiguous()
#                 inputs_actor = input_ids[:, :-1].contiguous()
#                 attn_mask_actor = (inputs_actor != self.tokenizer.pad_id)

#                 with torch.cuda.amp.autocast(enabled=self.use_bf16, dtype=torch.bfloat16):
#                     logits_new, _ = self.actor(input_ids=inputs_actor, attention_mask=attn_mask_actor, use_cache=False)
#                     with torch.no_grad():
#                         logits_ref, _ = self.ref_model(input_ids=inputs_actor, attention_mask=attn_mask_actor, use_cache=False)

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
#                 token_logp_new = log_probs_new_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

#                 with torch.no_grad():
#                     logits_ref_f = logits_ref.float()
#                     if self.forbidden_token_ids:
#                         logits_ref_f = logits_ref_f.clone()
#                         logits_ref_f[:, :, self.forbidden_token_ids] = float('-inf')
#                     log_probs_ref_all = F.log_softmax(logits_ref_f, dim=-1)
#                     token_logp_ref = log_probs_ref_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

#                 # 对齐 old_log_probs 到 targets 的每个生成 token 位置 (从 prompt_len_batch - 1 开始)
#                 aligned_old_logp = torch.zeros_like(token_logp_new)
#                 gen_len = old_log_probs.size(1)
#                 for b in range(B_batch):
#                     p_start = int(prompt_len_batch[b].item()) - 1
#                     copy_len = min(gen_len, (L_total - 1) - p_start)
#                     if copy_len > 0:
#                         aligned_old_logp[b, p_start:p_start + copy_len] = old_log_probs[b, :copy_len]

#                 # Token-level GRPO/PPO 比率 + Dual-Clip 彻底防止 Surr 尖峰
#                 log_ratio_tok = (token_logp_new - aligned_old_logp).clamp(min=-10.0, max=10.0)
#                 ratio_tok = torch.exp(log_ratio_tok)
#                 adv_tok = advantages_batch.unsqueeze(1)

#                 pg_loss1 = -adv_tok * ratio_tok
#                 pg_loss2 = -adv_tok * torch.clamp(ratio_tok, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
#                 pg_loss = torch.max(pg_loss1, pg_loss2)
#                 # Dual-clip: 防止 A < 0 且 ratio 较大时损失无界增长
#                 pg_loss = torch.where(adv_tok < 0, torch.min(pg_loss, -3.0 * adv_tok), pg_loss)
#                 surrogate_loss = (pg_loss * final_mask_f).sum() / total_valid_tokens

#                 # 防爆炸 k3 KL（范围收窄至 [-6, 6]）
#                 log_ratio_kl = (token_logp_ref - token_logp_new).clamp(min=-6.0, max=6.0)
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

#                 track_loss.append(total_loss.item())
#                 track_surr.append(surrogate_loss.item())
#                 track_kl.append(mean_kl_divergence.item())
#                 track_ent.append(mean_entropy.item())

#                 with torch.no_grad():
#                     masked_token_logp_new = token_logp_new * final_mask_f
#                     neg_log_lik = -masked_token_logp_new.sum() / total_valid_tokens
#                     perplexity = torch.exp(neg_log_lik.clamp(max=20.0))
#                     self.log_metrics(
#                         total_loss.item(), surrogate_loss.item(),
#                         mean_kl_divergence.item(), mean_entropy.item(),
#                         perplexity.item(), self.kl_beta
#                     )

#                 del logits_new, logits_ref, log_probs_new_all, log_probs_ref_all, probs_new_all

#             epoch_mean_kl = sum(track_kl[-len(dataloader):]) / len(dataloader)
#             if epoch_mean_kl > self.target_kl * 1.5:
#                 self.kl_beta = min(0.5, self.kl_beta * 1.2)
#             elif epoch_mean_kl < self.target_kl / 1.5:
#                 self.kl_beta = max(0.005, self.kl_beta / 1.2)

#         metrics_dict = {
#             "surrogate_loss": sum(track_surr) / len(track_surr),
#             "kl_divergence": sum(track_kl) / len(track_kl),
#             "entropy": sum(track_ent) / len(track_ent),
#             "kl_beta": self.kl_beta
#         }
#         avg_total_loss = sum(track_loss) / len(track_loss) if track_loss else 0.0
#         return avg_total_loss, metrics_dict

#     @torch.no_grad()
#     def validate(self, env: LlmProteinEnv, prompts: List[str],
#                  iteration: int = 0) -> Dict[str, float]:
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

#         # 一次性打分所有验证序列，减少 ESM2 权重重复读取开销（提速 ~4x）
#         rewards_dict = env.reward_fn(all_seqs)

#         if hasattr(self, 'seq_collector') and self.seq_collector is not None:
#             new_count = self.seq_collector.collect(all_seqs, rewards_dict, iteration=iteration)
#             if new_count > 0:
#                 print(f"   [📁 Collected {new_count} new sequences ({self.seq_collector.score_key}>{self.seq_collector.min_score_threshold}) "
#                       f"(total unique: {len(self.seq_collector._seen_seqs)})]")

#         total_valid_seqs = len(all_seqs)
#         batch_weighted_sums = [0.0] * total_valid_seqs
#         component_sums = {k: 0.0 for k in self.reward_keys}

#         for key, weight in self.reward_weights_map.items():
#             if key in rewards_dict:
#                 values = rewards_dict[key]
#                 for idx, val in enumerate(values):
#                     batch_weighted_sums[idx] += val * weight
#                     component_sums[key] += val

#         transduction_values = rewards_dict.get('transduction', [])
#         htfr1_absolute_values = rewards_dict.get('htfr1_absolute', [])
#         mtfr1_absolute_values = rewards_dict.get('mtfr1_absolute', [])
#         fitness_absolute_values = rewards_dict.get('fitness_absolute', [])
#         brain_std_values = rewards_dict.get('tfr1_brain_enr_std', [])

#         metrics = {"avg_reward": sum(batch_weighted_sums) / len(batch_weighted_sums) if batch_weighted_sums else 0.0}
#         for k in self.reward_keys:
#             metrics[k] = component_sums[k] / total_valid_seqs if total_valid_seqs > 0 else 0.0

#         metrics["transduction_mean"] = sum(transduction_values) / len(transduction_values) if transduction_values else 0.0
#         metrics["transduction_max"] = max(transduction_values) if transduction_values else 0.0
#         metrics["htfr1_absolute_mean"] = sum(htfr1_absolute_values) / len(htfr1_absolute_values) if htfr1_absolute_values else 0.0
#         metrics["mtfr1_absolute_mean"] = sum(mtfr1_absolute_values) / len(mtfr1_absolute_values) if mtfr1_absolute_values else 0.0
#         metrics["fitness_absolute_mean"] = sum(fitness_absolute_values) / len(fitness_absolute_values) if fitness_absolute_values else 0.0
#         metrics["tfr1_brain_enr_std_mean"] = sum(brain_std_values) / len(brain_std_values) if brain_std_values else 0.0

#         return metrics

#     def train(self, env: LlmProteinEnv, all_prompts: list[str], num_iterations: int,
#               train_prompt_sample_size: int = 512, validate_freq: int = 5):
#         print(f"--- GDPO (TriLoRA, BF16={self.use_bf16}) Training Started ---")
#         self.best_metric_val = -float('inf')
#         best_transduction_val = -float('inf')
#         best_combined_specificity_transduction_val = -float('inf')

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

#                 buffer_data, metrics, transduction_values = self.rollout(env, current_prompts, iteration=iteration)
#                 print(f"<- Collection Complete. Buffer Size: {len(buffer_data)}.")
#                 print("-> Optimizing...")
#                 avg_loss, opt_metrics = self.optimize(buffer_data)
#                 print(f"<- Optimization Complete. Loss: {avg_loss:.4f}")

#                 try:
#                     import swanlab
#                     log_data = {"train/avg_weighted_reward": metrics['avg_reward'], "train/avg_loss": avg_loss}
#                     for k, v in opt_metrics.items():
#                         log_data[f"train/{k}"] = v
#                     for k in self.reward_keys:
#                         log_data[f"train/{k}"] = metrics[k]
#                     swanlab.log(log_data, step=iteration)
#                 except Exception:
#                     pass

#                 if iteration % validate_freq == 0:
#                     print("== Validating... ==")
#                     val_subset = random.choices(all_prompts, k=self.n_prompt_valid) if len(all_prompts) > self.n_prompt_valid else all_prompts
#                     val_metrics = self.validate(env, val_subset, iteration=iteration)
#                     current_val = val_metrics.get(self.metric_track, val_metrics.get("avg_reward", 0.0))
#                     print(f"== Validation [{self.metric_track}]: {current_val:.4f} ==")

#                     print(f"   -> htfr1_abs: {val_metrics.get('htfr1_absolute_mean', 0.0):.4f} | "
#                           f"mtfr1_abs: {val_metrics.get('mtfr1_absolute_mean', 0.0):.4f} | "
#                           f"transduction: {val_metrics.get('transduction_mean', 0.0):.4f} | "
#                           f"fitness: {val_metrics.get('fitness_absolute_mean', 0.0):.4f}")

#                     if current_val > self.best_metric_val:
#                         self.best_metric_val = current_val
#                         save_path = self.save_dir / f"iter_{iteration}_{self.metric_track}_{current_val:.4f}.pth"
#                         torch.save(self.actor.state_dict(), save_path)

#                     current_transduction = val_metrics.get("transduction_mean", val_metrics.get("transduction", 0.0))
#                     htfr1_mean = val_metrics.get("htfr1_absolute_mean", val_metrics.get("htfr1_specificity", 0.0))
#                     mtfr1_mean = val_metrics.get("mtfr1_absolute_mean", val_metrics.get("mtfr1_specificity", 0.0))
#                     diversity = val_metrics.get("diversity", val_metrics.get("inbatch_diversity", 0.0))

#                     if current_transduction > best_transduction_val:
#                         best_transduction_val = current_transduction
#                         trans_save_path = self.save_dir / f"best_transduction_iter_{iteration}_transduction_mean_{current_transduction:.4f}_ht_{htfr1_mean:.4f}_mt_{mtfr1_mean:.4f}_div_{diversity:.4f}.pth"
#                         torch.save(self.actor.state_dict(), trans_save_path)
#                         print(f"-> New Best Transduction (mean: {current_transduction:.4f})! Saved.")

#                     current_combined_val = (
#                         val_metrics.get("htfr1_specificity", htfr1_mean)
#                         + val_metrics.get("mtfr1_specificity", mtfr1_mean)
#                         + val_metrics.get("transduction", current_transduction)
#                     )
#                     if current_combined_val > best_combined_specificity_transduction_val:
#                         best_combined_specificity_transduction_val = current_combined_val
#                         combined_save_path = self.save_dir / f"best_combined_iter_{iteration}_sum_{current_combined_val:.4f}_trans_{current_transduction:.4f}_ht_{htfr1_mean:.4f}_mt_{mtfr1_mean:.4f}_div_{diversity:.4f}.pth"
#                         torch.save(self.actor.state_dict(), combined_save_path)
#                         print(f"-> New Best Combined (sum: {current_combined_val:.4f})! Saved.")

#                     if hasattr(self, 'seq_collector') and self.seq_collector is not None:
#                         self.seq_collector.flush()

#                     try:
#                         import swanlab
#                         swanlab.log({
#                             "validation/avg_weighted_reward": val_metrics.get("avg_reward", 0.0),
#                             "validation/transduction_mean": val_metrics.get("transduction_mean", 0.0),
#                             "validation/transduction_max": val_metrics.get("transduction_max", 0.0),
#                             "validation/combined_specificity_transduction": current_combined_val,
#                             "validation/htfr1_absolute_mean": val_metrics.get("htfr1_absolute_mean", 0.0),
#                             "validation/mtfr1_absolute_mean": val_metrics.get("mtfr1_absolute_mean", 0.0),
#                             "validation/fitness_absolute_mean": val_metrics.get("fitness_absolute_mean", 0.0),
#                             "validation/tfr1_brain_enr_std_mean": val_metrics.get("tfr1_brain_enr_std_mean", 0.0),
#                             "collector/total_unique_seqs": len(self.seq_collector._seen_seqs) if hasattr(self, 'seq_collector') else 0,
#                         }, step=iteration)
#                     except Exception:
#                         pass

#         except KeyboardInterrupt:
#             print("\n⚠️ 检测到 Ctrl+C，正在紧急保存当前权重与序列...")
#             torch.save(self.actor.state_dict(), self.save_dir / "final_actor_model_interrupted.pth")
#             if hasattr(self, 'seq_collector') and self.seq_collector is not None:
#                 self.seq_collector.flush()
#             return

#         torch.save(self.actor.state_dict(), self.save_dir / "final_actor_model.pth")
#         if hasattr(self, 'seq_collector') and self.seq_collector is not None:
#             self.seq_collector.flush()

import sys
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import math
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
from pathlib import Path
from typing import List, Dict, Any
import swanlab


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
        self.file.close()
        if hasattr(sys, 'stdout'):
            sys.stdout = self.stdout


sys.path.append("/home/yyb/python_code/RLCode")

from src.s7_reward_func_tfr1_Trio_LoRA import AAVRewardEvaluator
from GPTModel.tokenizer import AminoAcidTokenizer
from GPTModel.GPT_yyb import GPTConfig, GPTModel
from scripts.rl_trainer.gdpo_trainer_yyb1_Trio_LoRA import GDPOAgent, LlmProteinEnv

TARGET_LENGTHS = [48]
BASE_EXP_NAME = "GDPO_TFR1_Trio_LoRA_Re_SFT_htfr1_1_mtfr1_1_brain_15_stable"
LOG_PATH = "tasks/design_AAV/result/exps"
DEVICE = "cuda:0"
NUM_ITERATIONS = 5000
VALIDATE_FREQ = 5
PROMPT_SAMPLE_SIZE = 6

initial_checkpoint_path: str = "/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/pytorch_model.bin"
config_path: str = "/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/model_config.json"
prompt_file_path: str = "/home/yyb/python_code/RLCode/aav_prompts_588tfr1.json"
TRIO_LORA_CHECKPOINT_DIR = "/home/yyb/python_code/DualLoRA/curriculum_learning_DualLoRA/model_checkpoints/TriLoRA_650M_Ensemble5_HuberLoss_BrainWarmStart_ClusterSplit"

USE_LCB_UNCERTAINTY = True
LCB_BETA_HTFR1 = 0.5
LCB_BETA_MTFR1 = 0.5
LCB_BETA_LIVER = 0.5
LCB_BETA_BRAIN = 0.5

_cached_model = None
_cached_config = None
_cached_tokenizer = None


def soft_clip_reward(r: float, max_abs: float = 2.5) -> float:
    return max_abs * math.tanh(r / max_abs)


def shape_specificity(val: float, cap: float = 1.5, penalty_factor: float = 1.5) -> float:
    if val < 0:
        return val * penalty_factor
    return min(val, cap)


def load_model(model_config: GPTConfig, checkpoint_path: str) -> GPTModel:
    model = GPTModel(model_config)
    checkpoint: dict = torch.load(f=checkpoint_path, map_location="cpu")
    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    if list(checkpoint.keys())[0].startswith("model."):
        checkpoint = {key.replace("model.", "", 1): value for key, value in checkpoint.items()}
    model.load_state_dict(state_dict=checkpoint, strict=True)
    return model


def get_actor_model():
    global _cached_model, _cached_config, _cached_tokenizer
    if _cached_model is None:
        print("Loading Amino Acid Tokenizer...")
        _cached_tokenizer = AminoAcidTokenizer(vocab_path="./GPTModel/vocab.json")

        print(f"Loading Actor config from: {config_path}")
        with open(file=config_path, mode="r", encoding="utf-8") as file:
            config_dict = json.load(file)
        _cached_config = GPTConfig.from_dict(config_dict)

        print("Initializing Actor Model (Base SFT)...")
        _cached_model = load_model(model_config=_cached_config, checkpoint_path=initial_checkpoint_path)

    return _cached_model, _cached_tokenizer, _cached_config


print("=" * 60)
print("🚀 Starting Sequential GDPO Training (Trio_LoRA Ensemble RM) for Lengths: {}".format(TARGET_LENGTHS))
print("=" * 60)

for TARGET_LEN in TARGET_LENGTHS:
    exp_name = f"{BASE_EXP_NAME}_len{TARGET_LEN}"
    exp_path = Path(LOG_PATH).joinpath(exp_name)
    exp_path.mkdir(parents=True, exist_ok=True)

    log_file = exp_path / "log.txt"
    tee = Tee(log_file, mode='w')
    print(f"\n📦 [{exp_name}] Logging to {log_file}")

    swanlab.init(
        project="AAV_RL_GDPO_TFR1_multiple_teacher_OPD",
        experiment_name=exp_name,
        config={
            "exp_name": exp_name,
            "device": DEVICE,
            "target_len": TARGET_LEN,
            "reward_model_type": "Trio_LoRA_Ensemble5",
            "trio_lora_checkpoint_dir": TRIO_LORA_CHECKPOINT_DIR,
            "use_lcb_uncertainty": USE_LCB_UNCERTAINTY,
            "lcb_betas": {
                "htfr1": LCB_BETA_HTFR1,
                "mtfr1": LCB_BETA_MTFR1,
                "liver": LCB_BETA_LIVER,
                "brain": LCB_BETA_BRAIN,
            },
        },
        logdir=str(exp_path)
    )

    actor_model, tokenizer_actor, config = get_actor_model()

    with open(exp_path.joinpath("model_config.json"), 'w') as f:
        json.dump(config.__dict__ if hasattr(config, '__dict__') else vars(config), f, indent=4)

    print(f"Loading AAV Reward Evaluator (Trio_LoRA, Len={TARGET_LEN})...")
    aav_evaluator = AAVRewardEvaluator(
        checkpoint_dir=TRIO_LORA_CHECKPOINT_DIR,
        device=DEVICE,
        train_csv_path="/home/yyb/python_code/RLCode/src/588_aa_sequences_for_sft.csv",
        target_len=TARGET_LEN,
        max_len=70,
        predict_batch_size=384,
        active_roles=("pulldown", "liver", "brain"),
        seeds_per_role={"pulldown": 3, "liver": 3, "brain": 5},
        use_lcb=USE_LCB_UNCERTAINTY,
        lcb_beta_htfr1=LCB_BETA_HTFR1,
        lcb_beta_mtfr1=LCB_BETA_MTFR1,
        lcb_beta_liver=LCB_BETA_LIVER,
        lcb_beta_brain=LCB_BETA_BRAIN,
    )

    def calculate_gdpo_reward(sequences: List[str]) -> Dict[str, List[float]]:
        rewards = aav_evaluator(sequences)

        for key in ['htfr1_specificity', 'mtfr1_specificity', 'de_liver']:
            if key in rewards:
                rewards[key] = [soft_clip_reward(shape_specificity(s / 3.0, cap=2.0, penalty_factor=1.5), max_abs=2.5) for s in rewards[key]]

        if 'transduction' in rewards:
            rewards['transduction'] = [soft_clip_reward(shape_specificity(s / 2.0, cap=2.5, penalty_factor=1.5), max_abs=2.5) for s in rewards['transduction']]

        if rewards.get('format_reward') and any(rewards['format_reward']):
            valid_mask = [r >= 1.0 for r in rewards['format_reward']]
            valid_count = sum(valid_mask)
            # 仅统计合法序列中的重复数，不把非法序列地板分 (-1.0) 误计为重复
            dup_count = sum(
                1 for i in range(len(sequences))
                if valid_mask[i] and rewards['inbatch_diversity'][i] < 0
            )

            if valid_count > 0:
                stats = {}
                for key in ['htfr1_specificity', 'mtfr1_specificity', 'de_liver', 'transduction',
                            'fitness_absolute', 'fitness_gate', 'tfr1_brain_enr_std', 'htfr1_specificity_std',
                            'train_novelty_dist', 'diversity', 'inbatch_diversity']:
                    if key in rewards:
                        valid_vals = [rewards[key][i] for i in range(len(sequences)) if valid_mask[i]]
                        if valid_vals:
                            stats[f'{key}_mean'] = sum(valid_vals) / len(valid_vals)
                            stats[f'{key}_std'] = (sum((x - stats[f'{key}_mean']) ** 2 for x in valid_vals) / len(valid_vals)) ** 0.5
                            stats[f'{key}_min'] = min(valid_vals)
                            stats[f'{key}_max'] = max(valid_vals)

                swanlab.log({
                    "reward_stats/valid_seq_count": valid_count,
                    "reward_stats/format_rate": valid_count / len(sequences),
                    "reward_stats/batch_duplicates": dup_count,
                    **{f"rewards/{k}": v for k, v in stats.items()}
                }, step=None)

                print(f"[Reward Stats] Valid: {valid_count}/{len(sequences)} | Dups: {dup_count} | "
                      f"htfr1: {stats.get('htfr1_specificity_mean', 0):.3f}±{stats.get('htfr1_specificity_std', 0):.3f} | "
                      f"mtfr1: {stats.get('mtfr1_specificity_mean', 0):.3f}±{stats.get('mtfr1_specificity_std', 0):.3f} | "
                      f"transduction: {stats.get('transduction_mean', 0):.3f}±{stats.get('transduction_std', 0):.3f} | "
                      f"brain_unc: {stats.get('tfr1_brain_enr_std_mean', 0):.3f} | "
                      f"novelty: {stats.get('train_novelty_dist_mean', 0):.3f} | "
                      f"diversity: {stats.get('diversity_mean', 0):.3f}")

        return rewards

    reward_weights_config: Dict[str, float] = {
        "format_reward": 1.0,
        "htfr1_specificity": 1.0,
        "mtfr1_specificity": 1.0,
        "de_liver": 1.0,
        "transduction": 10.0,
        "fitness_gate": 1.0,
        "train_novelty_dist": 1.0,
        "inbatch_diversity": 1.0,
        "diversity": 1.0,
    }

    print(f"Initializing GDPO RL Environment (Len={TARGET_LEN})...")
    env = LlmProteinEnv(
        tokenizer=tokenizer_actor,
        max_seq_len=TARGET_LEN + 16,
        reward_fn=calculate_gdpo_reward,
    )

    gdpo_config: Dict[str, Any] = {
        "actor_critic_model": actor_model,
        "max_seq_len": TARGET_LEN + 16,
        "tokenizer": tokenizer_actor,
        "save_dir": str(exp_path),
        "reward_weights": reward_weights_config,
        "lr": 1e-6,
        "clip_epsilon": 0.15,
        "kl_beta": 0.05,
        "target_kl": 0.03,
        "n_rollout": 64,
        "device": DEVICE,
        "grpo_epochs": 2,
        "mini_batch_size": 128,
        "rollout_batch_size": 3,
        "n_prompts_valid": 4,
        "t_start": 1.15,
        "t_end": 0.95,
        "step_annealing": 300,
        "entropy_coef": 0.0001,
    }

    swanlab.config.update({
        "reward_weights": reward_weights_config,
        "gdpo_config": {k: v for k, v in gdpo_config.items() if k not in ("actor_critic_model", "tokenizer")},
        "num_iterations": NUM_ITERATIONS,
        "validate_freq": VALIDATE_FREQ,
        "train_prompt_sample_size": PROMPT_SAMPLE_SIZE,
        "target_seq_len": TARGET_LEN
    })

    print(f"Initializing GDPO Agent (Len={TARGET_LEN})...")
    agent = GDPOAgent(**gdpo_config)

    print(f"Loading Prompts from: {prompt_file_path}")
    with open(prompt_file_path, 'r', encoding="utf-8") as f:
        prompts_list: List[str] = json.load(f)

    print(f"▶️ Starting GDPO Training (Trio_LoRA, Len={TARGET_LEN}) for {NUM_ITERATIONS} iters...")
    agent.train(
        env=env,
        all_prompts=prompts_list,
        num_iterations=NUM_ITERATIONS,
        validate_freq=VALIDATE_FREQ,
        train_prompt_sample_size=PROMPT_SAMPLE_SIZE
    )

    print(f"✅ GDPO Training Completed for Length {TARGET_LEN}!")
    swanlab.finish()
    tee.close()

print("=" * 60)
print("🏁 ALL LENGTHS TRAINED SUCCESSFULLY!")
print("=" * 60)