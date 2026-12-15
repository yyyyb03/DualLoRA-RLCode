# import torch
# import torch.nn as nn
# import torch.optim as optim
# from typing import List, Tuple, Optional, Any, Dict, Union
# from torch.distributions import Categorical
# from torch.nn.utils.rnn import pad_sequence
# from copy import deepcopy
# from tqdm import tqdm
# import random
# from pathlib import Path
# import torch.nn.functional as F
# from torch.utils.data import TensorDataset, DataLoader
# from GPTModel.GPT_yyb import GPTModel
# from GPTModel.load_data import AminoAcidDataset, AminoAcidTokenizer
# from .env import LlmProteinEnv

# # Type definition for KV Cache
# KVCache = Optional[List[Dict[str, torch.Tensor]]]
# # Buffer Item: (final_ids_tensor, old_log_probs_tensor, advantages_tensor, prompt_length_tensor)
# BufferItem = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
# BufferType = List[BufferItem]

# class GDPOAgent:
#     def __init__(
#         self,
#         actor_critic_model: GPTModel,
#         max_seq_len: int,
#         tokenizer: AminoAcidTokenizer,
#         save_dir: str,
#         reward_weights: Dict[str, float],
#         lr: float = 1e-6,
#         clip_epsilon: float = 0.2,
#         kl_beta: float = 0.05,
#         n_rollout: int = 16,
#         device: Optional[str] = None,
#         grpo_epochs: int = 4,
#         mini_batch_size: int = 64,
#         rollout_batch_size: int = 2,
#         n_prompts_valid: int = 8,
#         metric_track: str = "fitness",
#         t_start: float = 1.2,
#         t_end: float = 1.0,
#         step_annealing: int = 300,
#         # [🌟 优化 1: 新增防崩塌超参数]
#         entropy_coef: float = 0.05,      # 熵正则化系数（迫使模型保持探索性，极其重要）
#         target_kl: float = 0.05,         # 目标 KL 散度（用于自适应调整 kl_beta）
#         adv_clip: float = 3.0            # Advantage 截断范围，防止单步更新过大
#     ):
#         self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#         self.actor = actor_critic_model.to(self.device)
#         self.optimizer = optim.Adam(self.actor.parameters(), lr)
        
#         self.ref_model: GPTModel = deepcopy(self.actor).to(self.device)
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
         
#         # [🌟 防崩塌参数赋值]
#         self.entropy_coef = entropy_coef
#         self.target_kl = target_kl
#         self.adv_clip = adv_clip

#         self.save_dir = Path(save_dir)
#         self.save_dir.mkdir(parents=True, exist_ok=True)

#         # 新增：Rollout 调用计数器，用于控制 MARA 日志频率
#         self.rollout_call_count = 0

#         if not reward_weights:
#             raise ValueError("GDPO requires 'reward_weights' to be a non-empty dictionary.")
            
#         self.reward_weights_map = reward_weights
#         self.reward_keys = self.reward_weights_map.keys()
        
#         self.reward_weights_tensor = torch.tensor(
#             [self.reward_weights_map[k] for k in self.reward_keys], 
#             dtype=torch.float32, device=self.device
#         )

#     def log_metrics(self, total_loss, surrogate_loss, mean_kl, entropy, perplexity, kl_beta):
#         print(
#             f"| Loss:{total_loss:.4f} | Surr:{surrogate_loss:.4f}  "
#             f"| KL:{mean_kl:.4f} (beta:{kl_beta:.4f}) | Ent:{entropy:.4f} | PPL:{perplexity:.4f} "
#         )
        
#     def _batch_step_sampling(self, model, inputs, cache, temperature=1.0):
#         model.eval()
#         inputs["input_ids"] = inputs["input_ids"].to(device=self.device)
#         with torch.no_grad():
#             logits, next_cache = model(**inputs, past_key_values=cache, use_cache=True) 
#         logits_t = logits[:, -1, :]
#         temp_clamped = max(temperature, 1e-4)
#         actions = model._sample_next_token(logits_t, temperature=temp_clamped, top_k=50).squeeze(dim=-1)
#         dist_t1 = Categorical(logits=logits_t)
#         log_probs = dist_t1.log_prob(actions)
#         return actions, log_probs, next_cache

#     @torch.no_grad()
#     def rollout(self, env: LlmProteinEnv, prompts: List[str]) -> Tuple[BufferType, Dict[str, float]]:
#         self.rollout_call_count += 1
#         all_buffer_data = []
#         total_weighted_rewards = 0.0
#         total_samples = 0
#         component_sums = {k: 0.0 for k in self.reward_keys}
        
#         # 🌟 新增：用于在 rollout 过程中收集 MARA 相关的统计指标
#         mara_taus = []
#         mara_good_counts = []
#         mara_anchor_logps = []
#         mara_anchor_scores = []

#         iterator = range(0, len(prompts), self.rollout_batch_size)
#         for i in tqdm(iterator, desc="Rollout (GDPO)...", leave=False):
#             batch_prompts_raw = prompts[i : i+self.rollout_batch_size]
#             current_bs = len(batch_prompts_raw)
#             expanded_prompts = []
#             for p in batch_prompts_raw:
#                 expanded_prompts.extend([p] * self.n_rollout)
            
#             inputs = self.tokenizer.batch_encode(expanded_prompts, add_special_tokens=False, return_tensors="pt")
#             initial_input_ids = inputs["input_ids"].to(self.device)
#             initial_attn_mask = inputs["attention_mask"].to(self.device)
#             B_total, L_prompt = initial_input_ids.shape
#             prompt_lengths = torch.full((B_total, ), L_prompt, dtype=torch.long, device=self.device)
            
#             current_ids = env.reset(initial_input_ids)
#             done_scalar = False
#             log_probs_list = []
            
#             logits_prompt, cache = self.actor.forward(input_ids=initial_input_ids, attention_mask=initial_attn_mask, use_cache=True)
#             logits_t = logits_prompt[:, -1, :]
            
#             temp_clamped = max(self.current_temperature, 1e-4)
#             sampling_dist = Categorical(logits=logits_t / temp_clamped)
#             action = sampling_dist.sample()
#             policy_dist_t1 = Categorical(logits=logits_t)
#             log_prob = policy_dist_t1.log_prob(action)
#             log_probs_list.append(log_prob)
            
#             current_ids, instant_reward, done_scalar, info = env.step(action)
            
#             while not done_scalar and current_ids.size(1) < self.max_seq_len:
#                 step_input_ids = action.unsqueeze(1).to(self.device)
#                 action, log_prob, cache = self._batch_step_sampling(self.actor, {"input_ids": step_input_ids}, cache, self.current_temperature)
#                 is_done_tensor = env.is_done
#                 log_prob = log_prob.masked_fill(is_done_tensor, 0.0)
#                 action = action.masked_fill(is_done_tensor, self.tokenizer.pad_id)
#                 log_probs_list.append(log_prob)
#                 current_ids, instant_reward, done_scalar, info = env.step(action)
             
#             reward_columns = []
#             for key in self.reward_keys:
#                 vals = instant_reward[key]
#                 reward_columns.append(torch.tensor(vals, dtype=torch.float32, device=self.device))
            
#             rewards_per_func = torch.stack(reward_columns, dim=1)
#             rewards_per_func_filter = torch.nan_to_num(rewards_per_func)

#             # ==================== [🌟 MARA 模式锚定奖励增强实现] ====================
#             try:
#                 format_idx = list(self.reward_keys).index('format_reward')
#                 has_format = True
#             except ValueError:
#                 has_format = False

#             # 提取所有性能相关的指标索引与权重（不干扰多样性和格式指标）
#             perf_indices = [r_idx for r_idx, key in enumerate(self.reward_keys) 
#                             if key not in ['inbatch_diversity', 'diversity', 'format_reward']]
#             perf_weights = [self.reward_weights_map[key] for key in self.reward_keys 
#                             if key not in ['inbatch_diversity', 'diversity', 'format_reward']]
            
#             if perf_indices:
#                 perf_weights_tensor = torch.tensor(perf_weights, dtype=torch.float32, device=self.device)
#                 # 计算当前 Batch 所有序列的加权性能分
#                 perf_scores = (rewards_per_func_filter[:, perf_indices] * perf_weights_tensor.unsqueeze(0)).sum(dim=1)
                
#                 # 获取格式正确的合法序列掩码
#                 if has_format:
#                     is_valid = (rewards_per_func_filter[:, format_idx] >= 1.0)
#                 else:
#                     is_valid = torch.ones(B_total, dtype=torch.bool, device=self.device)
                
#                 valid_perf_scores = perf_scores[is_valid]
                
#                 # 动态自适应设定阈值 tau (取合法序列的前 20% 分位数，即 80th 百分位) [2]
#                 if len(valid_perf_scores) > 0:
#                     tau = torch.quantile(valid_perf_scores, 0.80).item()
#                     is_good = is_valid & (perf_scores >= tau)
#                 else:
#                     tau = float('inf')
#                     is_good = torch.zeros(B_total, dtype=torch.bool, device=self.device)
                
#                 good_indices = torch.where(is_good)[0]
#                 if len(good_indices) > 0:
#                     # 计算所有生成序列在参考模型（SFT 模型）下的 sequence-level 对数概率
#                     input_ids_ref = env._encode_state().to(self.device)
#                     targets_ref = input_ids_ref[:, 1:].contiguous()
#                     inputs_ref = input_ids_ref[:, :-1].contiguous()
                    
#                     with torch.no_grad():
#                         logits_ref, _ = self.ref_model(input_ids=inputs_ref, attention_mask=None, use_cache=False)
                        
#                         non_pad_mask = (targets_ref != self.tokenizer.pad_id)
#                         sequence_indices = torch.arange(input_ids_ref.size(1) - 1, device=self.device).unsqueeze(0).expand(B_total, -1)
#                         non_prompt_mask = (sequence_indices >= (prompt_lengths.unsqueeze(1) - 1))
#                         final_mask_ref = non_pad_mask & non_prompt_mask
                        
#                         log_probs_ref_all = F.log_softmax(logits_ref, dim=-1)
#                         token_logp_ref = log_probs_ref_all.gather(-1, targets_ref.unsqueeze(-1)).squeeze(-1)
#                         seq_logp_ref = (token_logp_ref * final_mask_ref.float()).sum(dim=1) # (B_total,)
                    
#                     # 寻找锚定序列 z (优秀序列中参考对数概率最大的，代表最符合生物物理先验) [2, 6]
#                     good_logp_ref = seq_logp_ref[good_indices]
#                     best_good_idx = torch.argmax(good_logp_ref).item()
#                     z_idx = good_indices[best_good_idx].item()
                    
#                     logp_ref_z = seq_logp_ref[z_idx].item()
#                     rewards_z = rewards_per_func_filter[z_idx].clone()
                    
#                     # 应用 MARA 奖励公式，改写优秀序列的核心性能指标 [2, 6]
#                     beta = self.kl_beta
#                     for idx in good_indices:
#                         logp_ref_y = seq_logp_ref[idx].item()
#                         delta_logp = logp_ref_z - logp_ref_y
#                         rewards_per_func_filter[idx, perf_indices] = rewards_z[perf_indices] + beta * delta_logp
                        
#                         # 🌟 新增：累积当前 Batch 的 MARA 状态数据
#                     mara_good_counts.append(len(good_indices))
#                     mara_taus.append(tau)
#                     mara_anchor_logps.append(logp_ref_z)
#                     mara_anchor_scores.append(perf_scores[z_idx].item())

#                     # 打印 MARA 状态（每 10 次 Rollout 打印一次）
#                     if self.rollout_call_count % 10 == 1:
#                         print(f"\n[🌟 MARA Active] Total Seq: {B_total} | Good (>=tau): {len(good_indices)}")
#                         print(f"  - Dynamic Threshold (tau, 80th percentile): {tau:.4f}")
#                         print(f"  - Selected Anchor Index: {z_idx} (Ref LogP: {logp_ref_z:.4f})")
#                         print(f"  - Anchor Raw Performance Score: {perf_scores[z_idx]:.4f}")
#                         print(f"  - Anchor Core Rewards: {rewards_z[perf_indices].cpu().tolist()}")
#             # ======================================================================

#             transduction_values = []
#             try:
#                 trans_idx = list(self.reward_keys).index('transduction')
#                 transduction_values = rewards_per_func_filter[:, trans_idx].cpu().tolist()
#             except ValueError:
#                 pass
                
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
            
#             # [🌟 优化 2: 裁切极端 Advantage，防止梯度爆炸]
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
            
#         # 🌟 新增：计算并挂载 MARA 的 Rollout 平均指标
#         if mara_taus:
#             metrics["mara/threshold_tau"] = sum(mara_taus) / len(mara_taus)
#             # 记录在当前批次中，有多少比例的生成序列被判定为“优秀序列”并受到 MARA 保护
#             metrics["mara/good_sequences_ratio"] = (sum(mara_good_counts) / len(mara_good_counts)) / B_total
#             metrics["mara/anchor_ref_logp"] = sum(mara_anchor_logps) / len(mara_anchor_logps)
#             metrics["mara/anchor_perf_score"] = sum(mara_anchor_scores) / len(mara_anchor_scores)
#         else:
#             metrics["mara/threshold_tau"] = 0.0
#             metrics["mara/good_sequences_ratio"] = 0.0
#             metrics["mara/anchor_ref_logp"] = 0.0
#             metrics["mara/anchor_perf_score"] = 0.0
                
              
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
        
#         # 记录优化过程中的指标
#         track_loss, track_surr, track_kl, track_ent = [], [], [], []
        
#         for epoch in range(self.grpo_epochs):
#             for batch in dataloader:
#                 input_ids, old_log_probs, advantages_batch, prompt_len_batch = [t.to(self.device) for t in batch]
                
#                 B_batch, L_total = input_ids.shape
#                 targets = input_ids[:, 1:].contiguous()
#                 inputs_actor = input_ids[:, :-1].contiguous()
                
#                 logits_new, _ = self.actor(input_ids=inputs_actor, attention_mask=None, use_cache=False)
#                 with torch.no_grad():
#                     logits_ref, _ = self.ref_model(input_ids=inputs_actor, attention_mask=None, use_cache=False) 
                
#                 non_pad_mask = (targets != self.tokenizer.pad_id)
#                 sequence_indices = torch.arange(L_total-1, device=self.device).unsqueeze(0).expand(B_batch, -1)
#                 non_prompt_mask = (sequence_indices >= (prompt_len_batch.unsqueeze(1) - 1))
#                 final_mask = non_pad_mask & non_prompt_mask
#                 total_valid_tokens = final_mask.float().sum().clamp(min=1e-8)
                
#                 log_probs_new_all = F.log_softmax(logits_new, dim=-1)
#                 # clamp 防止 exp(log_prob) 下溢/上溢
#                 log_probs_clamped = log_probs_new_all.clamp(min=-1e8, max=0)  # log_prob 理论 ≤ 0
#                 probs_new_all = torch.exp(log_probs_clamped)

#                 token_logp_new = log_probs_new_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                
#                 with torch.no_grad():
#                     log_probs_ref_all = F.log_softmax(logits_ref, dim=-1)
#                     token_logp_ref = log_probs_ref_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                
#                 masked_token_logp_new = token_logp_new * final_mask.float()
#                 seq_logp_new = masked_token_logp_new.sum(dim=1)
#                 seq_logp_old = old_log_probs.sum(dim=1)
                
#                 # 1. Surrogate Loss (PPO)
#                 ratio = torch.exp(seq_logp_new - seq_logp_old).clamp(1e-8, 1e8)
#                 surr1 = ratio * advantages_batch
#                 surr2 = torch.clamp(ratio, 1.0-self.clip_epsilon, 1.0+self.clip_epsilon) * advantages_batch
#                 surrogate_loss = -torch.min(surr1, surr2).mean()

#                 # [🔧 修复：KL 计算防止 exp 溢出]
#                 log_ratio_kl = (token_logp_ref - token_logp_new).clamp(min=-50, max=50)
#                 # KL ≈ exp(ratio) - ratio - 1，exp 输入限制避免溢出
#                 token_kl = (torch.exp(log_ratio_kl) - log_ratio_kl - 1.0).clamp(min=0)  # KL ≥ 0
#                 mean_kl_divergence = (token_kl * final_mask.float()).sum() / total_valid_tokens
#                 kl_penalty = self.kl_beta * mean_kl_divergence
                
#                 # [🌟 优化 3: 将 Entropy 移出 no_grad，并加入 Loss 强制模型探索]
#                 probs_new_all = torch.exp(log_probs_new_all)
#                 # 计算每个 Token 分布的熵 H(x) = -sum(p * log_p)
#                 # 熵: H = -Σ p*log(p)，log(p) 已 clamp 避免 -inf
#                 entropy_per_token = -(probs_new_all * log_probs_clamped).sum(dim=-1)
#                 mean_entropy = (entropy_per_token * final_mask.float()).sum() / total_valid_tokens
                
#                 # 核心改动：Total Loss = 代理损失 + KL惩罚 - 熵奖励
#                 total_loss = surrogate_loss + kl_penalty - (self.entropy_coef * mean_entropy)
                
#                 self.optimizer.zero_grad()
#                 total_loss.backward()
#                 nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)

#                 for name, param in self.actor.named_parameters():
#                     if param.grad is not None:
#                         # 复数梯度 → 取实部
#                         if torch.is_complex(param.grad):
#                             print(f"⚠️ Complex gradient in {name}, taking real part")
#                             param.grad = param.grad.real
#                         # NaN/Inf → 截断
#                         param.grad = torch.nan_to_num(
#                             param.grad, 
#                             nan=0.0, 
#                             posinf=1.0, 
#                             neginf=-1.0
#                         )
#                         # 可选：梯度范数监控
#                         grad_norm = param.grad.norm()
#                         if grad_norm > 10.0:
#                             print(f"⚠️ Large gradient norm in {name}: {grad_norm:.2f}")
                
#                 self.optimizer.step()
                
#                 # 记录指标
#                 track_loss.append(total_loss.item())
#                 track_surr.append(surrogate_loss.item())
#                 track_kl.append(mean_kl_divergence.item())
#                 track_ent.append(mean_entropy.item())

#                 with torch.no_grad():
#                     neg_log_lik = -masked_token_logp_new.sum() / total_valid_tokens
#                     perplexity = torch.exp(neg_log_lik)
#                     self.log_metrics(
#                         total_loss.item(), surrogate_loss.item(),
#                         mean_kl_divergence.item(), mean_entropy.item(), 
#                         perplexity.item(), self.kl_beta
#                     )
            
#             # [🌟 优化 4: 自适应 KL 调节 (Adaptive KL Controller)]
#             # 防止奖励信号过强导致 KL 爆掉
#             epoch_mean_kl = sum(track_kl[-len(dataloader):]) / len(dataloader)
#             if epoch_mean_kl > self.target_kl * 1.5:
#                 self.kl_beta = min(0.5, self.kl_beta * 1.2)  # 偏离太大，加大惩罚
#             elif epoch_mean_kl < self.target_kl / 1.5:
#                 self.kl_beta = max(0.005, self.kl_beta / 1.2) # 偏离很小，减小惩罚鼓励探索
        
#         # [🌟 优化 5: 修复 Return Bug，返回字典供外部解包和 SwanLab 记录]
#         metrics_dict = {
#             "surrogate_loss": sum(track_surr) / len(track_surr),
#             "kl_divergence": sum(track_kl) / len(track_kl),
#             "entropy": sum(track_ent) / len(track_ent),
#             "kl_beta": self.kl_beta
#         }
#         avg_total_loss = sum(track_loss) / len(track_loss) if track_loss else 0.0
        
#         return avg_total_loss, metrics_dict

#     @torch.no_grad()
#     def validate(self, env: LlmProteinEnv, prompts: List[str]) -> Dict[str, float]:
#         self.actor.eval()
#         all_weighted_rewards = []
#         val_batch_size = self.rollout_batch_size 
#         component_sums = {k: 0.0 for k in self.reward_keys}
#         total_valid_seqs = 0
        
#         # 新增：收集各项指标的值（用于计算均值和最大值）
#         transduction_values = []   
#         htfr1_values = []  
#         mtfr1_values = []  
        
#         for i in tqdm(range(0, len(prompts), val_batch_size), desc="Validation"):
#             batch_prompts = prompts[i : i+val_batch_size]
#             val_prompts_expanded = []
#             for p in batch_prompts:
#                 val_prompts_expanded.extend([p] * self.n_rollout)

#             inputs = self.tokenizer.batch_encode(val_prompts_expanded, add_special_tokens=False, return_tensors="pt")
#             input_ids = inputs["input_ids"].to(self.device)
#             attention_mask = inputs["attention_mask"].to(self.device)
            
#             output_ids = self.actor.generate(
#                 input_ids=input_ids,
#                 attention_mask=attention_mask,
#                 max_length=self.max_seq_len,
#                 pad_token_id=self.tokenizer.pad_id,
#                 eos_token_id=self.tokenizer.pad_id,
#                 top_k=100, 
#                 temperature=self.t_end
#             )
#             seqs = self.tokenizer.batch_decode(output_ids.tolist(), skip_special_tokens=True)
#             rewards_dict = env.reward_fn(seqs)
#             current_batch_total = len(seqs)
#             total_valid_seqs += current_batch_total
#             batch_weighted_sums = [0.0] * current_batch_total
            
#             # 记录 transduction 值
#             if 'transduction' in rewards_dict:
#                 trans_vals = rewards_dict['transduction']
#                 transduction_values.extend(trans_vals)
                
#             # ✅ 修复：兼容 htfr1 / htfr1_absolute 和 mtfr1 / mtfr1_absolute
#             htfr1_key = 'htfr1_absolute' if 'htfr1_absolute' in rewards_dict else 'htfr1'
#             mtfr1_key = 'mtfr1_absolute' if 'mtfr1_absolute' in rewards_dict else 'mtfr1'
            
#             if htfr1_key in rewards_dict:
#                 htfr1_vals = rewards_dict[htfr1_key]
#                 htfr1_values.extend(htfr1_vals if isinstance(htfr1_vals, list) else [htfr1_vals])
#             if mtfr1_key in rewards_dict:
#                 mtfr1_vals = rewards_dict[mtfr1_key]
#                 mtfr1_values.extend(mtfr1_vals if isinstance(mtfr1_vals, list) else [mtfr1_vals])
            
#             for key, weight in self.reward_weights_map.items():
#                 # 动态匹配 rewards_dict 中的实际 key
#                 actual_reward_key = key
#                 if key == 'htfr1' and htfr1_key in rewards_dict:
#                     actual_reward_key = htfr1_key
#                 elif key == 'mtfr1' and mtfr1_key in rewards_dict:
#                     actual_reward_key = mtfr1_key
                    
#                 if actual_reward_key in rewards_dict:
#                     values = rewards_dict[actual_reward_key] 
#                     for idx, val in enumerate(values):
#                         batch_weighted_sums[idx] += val * weight
#                         component_sums[key] += val
                        
#             all_weighted_rewards.extend(batch_weighted_sums)

#         metrics = {"avg_reward": sum(all_weighted_rewards) / len(all_weighted_rewards) if all_weighted_rewards else 0.0}
#         for k in self.reward_keys:
#             metrics[k] = component_sums[k] / total_valid_seqs if total_valid_seqs > 0 else 0.0
        
#         # 新增：加入 transduction 的统计
#         if transduction_values:
#             metrics["transduction_mean"] = sum(transduction_values) / len(transduction_values)
#             metrics["transduction_max"] = max(transduction_values)
#         else:
#             metrics["transduction_mean"] = 0.0
#             metrics["transduction_max"] = 0.0
            
#         # ✅ 修复：正确计算 htfr1 和 mtfr1 的统计
#         if htfr1_values:
#             metrics["htfr1_mean"] = sum(htfr1_values) / len(htfr1_values)
#             metrics["htfr1_max"] = max(htfr1_values)
#         else:
#             metrics["htfr1_mean"] = metrics.get("htfr1", 0.0)
#             metrics["htfr1_max"] = 0.0
            
#         if mtfr1_values:
#             metrics["mtfr1_mean"] = sum(mtfr1_values) / len(mtfr1_values)
#             metrics["mtfr1_max"] = max(mtfr1_values)
#         else:
#             metrics["mtfr1_mean"] = metrics.get("mtfr1", 0.0)
#             metrics["mtfr1_max"] = 0.0
        
#         return metrics

#     def train(self, env: LlmProteinEnv, all_prompts: list[str], num_iterations: int, train_prompt_sample_size: int = 512, validate_freq: int = 5):
#         print(f"--- GDPO Training Started ---")
#         self.best_metric_val = -float('inf')
#         # 新增：跟踪 transduction 最佳值（使用均值，也可以改为 max）
#         best_transduction_val = -float('inf')
        
#         # [🌟 新增] 跟踪 htfr1_specificity + mtfr1_specificity + transduction 最佳值
#         best_combined_specificity_transduction_val = -float('inf')
        
#         for iteration in range(1, num_iterations+1):
#             if self.t_start == self.t_end or self.step_annealing <= 1:
#                 self.current_temperature = self.t_start
#             else:
#                 progress = min(1.0, (iteration - 1) / (self.step_annealing - 1))
#                 self.current_temperature = self.t_start - progress * (self.t_start - self.t_end)

#             print(f"\n======== Iteration {iteration}/{num_iterations} [Temp: {self.current_temperature:.4f}] ========")
            
#             current_prompts = list(all_prompts)
#             if len(current_prompts) > train_prompt_sample_size:
#                 current_prompts = random.sample(current_prompts, train_prompt_sample_size)
#             random.shuffle(current_prompts)
            
#             buffer_data, metrics, transduction_values = self.rollout(env, current_prompts)
#             print(f"<- Collection Complete. Buffer Size: {len(buffer_data)}.")
            
#             print("-> Optimizing...")
#             avg_loss, opt_metrics = self.optimize(buffer_data)
#             print(f"<- Optimization Complete. Loss: {avg_loss:.4f}")
            
#             try:
#                 import swanlab
#                 log_data = {
#                     "train/avg_weighted_reward": metrics['avg_reward'],
#                     "train/avg_loss": avg_loss,
#                 }
#                 for k, v in opt_metrics.items():
#                     log_data[f"train/{k}"] = v
#                 for k in self.reward_keys:
#                     log_data[f"train/{k}"] = metrics[k]
                
#                 # 🌟 新增：自动检测并上传所有以 'mara/' 开头的关键指标
#                 for k, v in metrics.items():
#                     if k.startswith("mara/"):
#                         log_data[k] = v
                        
#                 swanlab.log(log_data, step=iteration)
#             except Exception as e:
#                 pass

#             if iteration % validate_freq == 0:
#                 print(f"== Validating... ==")
#                 val_subset = random.choices(all_prompts, k=self.n_prompt_valid) if len(all_prompts) > self.n_prompt_valid else all_prompts
#                 val_metrics = self.validate(env, val_subset)
#                 current_val = val_metrics.get(self.metric_track, val_metrics.get("avg_reward", 0.0))
                
#                 print(f"== Validation [{self.metric_track}]: {current_val:.4f} ==")
                
#                 # ✅ 修复：终端打印使用修正后的 key (htfr1_mean / mtfr1_mean)
#                 print(f"   -> htfr1_mean: {val_metrics.get('htfr1_mean', 0.0):.4f} | "
#                       f"mtfr1_mean: {val_metrics.get('mtfr1_mean', 0.0):.4f} | "
#                       f"transduction_mean: {val_metrics.get('transduction_mean', 0.0):.4f}")
                
#                 try:
#                     import swanlab
#                     swanlab.log({"validation/avg_weighted_reward": val_metrics.get("avg_reward", 0.0)}, step=iteration)
#                 except Exception:
#                     pass

#                 if current_val > self.best_metric_val:
#                     print(f"New Best Model! {self.metric_track} improved: {self.best_metric_val:.4f} -> {current_val:.4f}")
#                     self.best_metric_val = current_val
#                     save_path = self.save_dir / f"iter_{iteration}_{self.metric_track}_{current_val:.4f}.pth"
#                     torch.save(self.actor.state_dict(), save_path)

#                 # 新增：保存 transduction 最佳模型（使用平均值）
#                 current_transduction = val_metrics.get("transduction_mean", 0.0)
#                 if current_transduction > best_transduction_val:
#                     best_transduction_val = current_transduction
#                     trans_save_path = self.save_dir / f"best_transduction_iter_{iteration}_transduction_mean_{current_transduction:.4f}.pth"
#                     torch.save(self.actor.state_dict(), trans_save_path)
#                     print(f"-> New Best Transduction (mean: {current_transduction:.4f})! Saved to {trans_save_path}")
                
#                 # [🌟 新增] 保存 htfr1_specificity + mtfr1_specificity + transduction 最大的 checkpoint
#                 current_htfr1 = val_metrics.get("htfr1_specificity", 0.0)
#                 current_mtfr1 = val_metrics.get("mtfr1_specificity", 0.0)
#                 current_transduction_for_combined = val_metrics.get("transduction", val_metrics.get("transduction_mean", 0.0))
#                 current_combined_val = current_htfr1 + current_mtfr1 + current_transduction_for_combined
                
#                 if current_combined_val > best_combined_specificity_transduction_val:
#                     best_combined_specificity_transduction_val = current_combined_val
#                     combined_save_path = self.save_dir / f"best_combined_iter_{iteration}_sum_{current_combined_val:.4f}.pth"
#                     torch.save(self.actor.state_dict(), combined_save_path)
#                     print(f"-> New Best Combined (htfr1+mtfr1+transduction: {current_combined_val:.4f})! Saved to {combined_save_path}")
                
#                 # ✅ 修复：SwanLab 记录使用修正后的 key，同时兼容 absolute 后缀命名
#                 try:
#                     import swanlab
#                     swanlab.log({
#                         "validation/avg_weighted_reward": val_metrics.get("avg_reward", 0.0),
#                         "validation/transduction_mean": val_metrics.get("transduction_mean", 0.0),
#                         "validation/transduction_max": val_metrics.get("transduction_max", 0.0),
#                         "validation/combined_specificity_transduction": current_combined_val,
#                         # ✅ 修复：使用正确的 key 记录均值和最大值，兼容 absolute 命名
#                         "validation/htfr1_mean": val_metrics.get("htfr1_mean", 0.0),
#                         "validation/htfr1_max": val_metrics.get("htfr1_max", 0.0),
#                         "validation/mtfr1_mean": val_metrics.get("mtfr1_mean", 0.0),
#                         "validation/mtfr1_max": val_metrics.get("mtfr1_max", 0.0),
#                         "validation/htfr1_absolute_mean": val_metrics.get("htfr1_mean", 0.0),
#                         "validation/mtfr1_absolute_mean": val_metrics.get("mtfr1_mean", 0.0)
#                     }, step=iteration)
#                 except Exception:
#                     pass


import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple, Optional, Any, Dict, Union
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence
from copy import deepcopy
from tqdm import tqdm
import random
from pathlib import Path
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from GPTModel.GPT_yyb import GPTModel
from GPTModel.load_data import AminoAcidDataset, AminoAcidTokenizer
from .env import LlmProteinEnv

# Type definition for KV Cache
KVCache = Optional[List[Dict[str, torch.Tensor]]]
# Buffer Item: (final_ids_tensor, old_log_probs_tensor, advantages_tensor, prompt_length_tensor)
BufferItem = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
BufferType = List[BufferItem]

class GDPOAgent:
    def __init__(
        self,
        actor_critic_model: GPTModel,
        max_seq_len: int,
        tokenizer: AminoAcidTokenizer,
        save_dir: str,
        reward_weights: Dict[str, float],
        lr: float = 1e-6,
        clip_epsilon: float = 0.2,
        kl_beta: float = 0.05,
        n_rollout: int = 16,
        device: Optional[str] = None,
        grpo_epochs: int = 4,
        mini_batch_size: int = 64,
        rollout_batch_size: int = 2,
        n_prompts_valid: int = 8,
        metric_track: str = "fitness",
        t_start: float = 1.2,
        t_end: float = 1.0,
        step_annealing: int = 300,
        entropy_coef: float = 0.05,      # 熵正则化系数
        target_kl: float = 0.05,         # 目标 KL 散度
        adv_clip: float = 3.0            # Advantage 截断范围
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = actor_critic_model.to(self.device)
        self.optimizer = optim.Adam(self.actor.parameters(), lr)
        
        self.ref_model: GPTModel = deepcopy(self.actor).to(self.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        self.clip_epsilon = clip_epsilon
        self.kl_beta = kl_beta
        self.max_seq_len = max_seq_len
        self.n_rollout = n_rollout
        self.tokenizer = tokenizer
        
        # 强制转换为整型，防止任何配置解析器将它们读作浮点数（如 4.0）导致后续 random.choices 报错
        self.grpo_epochs = int(grpo_epochs)
        self.mini_batch_size = int(mini_batch_size)
        self.rollout_batch_size = int(rollout_batch_size)
        self.n_prompt_valid = int(n_prompts_valid)

        self.metric_track = metric_track
        self.best_metric_val = -float('inf') 
        
        self.t_start = t_start
        self.t_end = t_end
        self.step_annealing = step_annealing
        self.current_temperature = t_start
         
        self.entropy_coef = entropy_coef
        self.target_kl = target_kl
        self.adv_clip = adv_clip

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.rollout_call_count = 0

        if not reward_weights:
            raise ValueError("GDPO requires 'reward_weights' to be a non-empty dictionary.")
            
        self.reward_weights_map = reward_weights
        self.reward_keys = self.reward_weights_map.keys()
        
        self.reward_weights_tensor = torch.tensor(
            [self.reward_weights_map[k] for k in self.reward_keys], 
            dtype=torch.float32, device=self.device
        )

    def log_metrics(self, total_loss, surrogate_loss, mean_kl, entropy, perplexity, kl_beta):
        print(
            f"| Loss:{total_loss:.4f} | Surr:{surrogate_loss:.4f}  "
            f"| KL:{mean_kl:.4f} (beta:{kl_beta:.4f}) | Ent:{entropy:.4f} | PPL:{perplexity:.4f} "
        )
        
    def _batch_step_sampling(self, model, inputs, cache, temperature=1.0):
        model.eval()
        inputs["input_ids"] = inputs["input_ids"].to(device=self.device)
        with torch.no_grad():
            logits, next_cache = model(**inputs, past_key_values=cache, use_cache=True) 
        logits_t = logits[:, -1, :]
        temp_clamped = max(temperature, 1e-4)
        actions = model._sample_next_token(logits_t, temperature=temp_clamped, top_k=50).squeeze(dim=-1)
        dist_t1 = Categorical(logits=logits_t)
        log_probs = dist_t1.log_prob(actions)
        return actions, log_probs, next_cache

    @torch.no_grad()
    def rollout(self, env: LlmProteinEnv, prompts: List[str]) -> Tuple[BufferType, Dict[str, float]]:
        self.rollout_call_count += 1
        all_buffer_data = []
        total_weighted_rewards = 0.0
        total_samples = 0
        component_sums = {k: 0.0 for k in self.reward_keys}
        
        mara_taus = []
        mara_good_counts = []
        mara_anchor_logps = []
        mara_anchor_scores = []

        iterator = range(0, len(prompts), self.rollout_batch_size)
        for i in tqdm(iterator, desc="Rollout (GDPO)...", leave=False):
            batch_prompts_raw = prompts[i : i+self.rollout_batch_size]
            current_bs = len(batch_prompts_raw)
            expanded_prompts = []
            for p in batch_prompts_raw:
                expanded_prompts.extend([p] * self.n_rollout)
            
            inputs = self.tokenizer.batch_encode(expanded_prompts, add_special_tokens=False, return_tensors="pt")
            initial_input_ids = inputs["input_ids"].to(self.device)
            initial_attn_mask = inputs["attention_mask"].to(self.device)
            B_total, L_prompt = initial_input_ids.shape
            prompt_lengths = torch.full((B_total, ), L_prompt, dtype=torch.long, device=self.device)
            
            current_ids = env.reset(initial_input_ids)
            done_scalar = False
            log_probs_list = []
            
            logits_prompt, cache = self.actor.forward(input_ids=initial_input_ids, attention_mask=initial_attn_mask, use_cache=True)
            logits_t = logits_prompt[:, -1, :]
            
            temp_clamped = max(self.current_temperature, 1e-4)
            sampling_dist = Categorical(logits=logits_t / temp_clamped)
            action = sampling_dist.sample()
            policy_dist_t1 = Categorical(logits=logits_t)
            log_prob = policy_dist_t1.log_prob(action)
            log_probs_list.append(log_prob)
            
            current_ids, instant_reward, done_scalar, info = env.step(action)
            
            while not done_scalar and current_ids.size(1) < self.max_seq_len:
                step_input_ids = action.unsqueeze(1).to(self.device)
                action, log_prob, cache = self._batch_step_sampling(self.actor, {"input_ids": step_input_ids}, cache, self.current_temperature)
                is_done_tensor = env.is_done
                log_prob = log_prob.masked_fill(is_done_tensor, 0.0)
                action = action.masked_fill(is_done_tensor, self.tokenizer.pad_id)
                log_probs_list.append(log_prob)
                current_ids, instant_reward, done_scalar, info = env.step(action)
             
            reward_columns = []
            for key in self.reward_keys:
                vals = instant_reward[key]
                reward_columns.append(torch.tensor(vals, dtype=torch.float32, device=self.device))
            
            rewards_per_func = torch.stack(reward_columns, dim=1)
            rewards_per_func_filter = torch.nan_to_num(rewards_per_func)

            try:
                format_idx = list(self.reward_keys).index('format_reward')
                has_format = True
            except ValueError:
                has_format = False

            perf_indices = [r_idx for r_idx, key in enumerate(self.reward_keys) 
                            if key not in ['inbatch_diversity', 'diversity', 'format_reward']]
            perf_weights = [self.reward_weights_map[key] for key in self.reward_keys 
                            if key not in ['inbatch_diversity', 'diversity', 'format_reward']]
            
            if perf_indices:
                perf_weights_tensor = torch.tensor(perf_weights, dtype=torch.float32, device=self.device)
                perf_scores = (rewards_per_func_filter[:, perf_indices] * perf_weights_tensor.unsqueeze(0)).sum(dim=1)
                
                if has_format:
                    is_valid = (rewards_per_func_filter[:, format_idx] >= 1.0)
                else:
                    is_valid = torch.ones(B_total, dtype=torch.bool, device=self.device)
                
                valid_perf_scores = perf_scores[is_valid]
                
                if len(valid_perf_scores) > 0:
                    tau = torch.quantile(valid_perf_scores, 0.80).item()
                    is_good = is_valid & (perf_scores >= tau)
                else:
                    tau = float('inf')
                    is_good = torch.zeros(B_total, dtype=torch.bool, device=self.device)
                
                good_indices = torch.where(is_good)[0]
                if len(good_indices) > 0:
                    input_ids_ref = env._encode_state().to(self.device)
                    targets_ref = input_ids_ref[:, 1:].contiguous()
                    inputs_ref = input_ids_ref[:, :-1].contiguous()
                    
                    with torch.no_grad():
                        logits_ref, _ = self.ref_model(input_ids=inputs_ref, attention_mask=None, use_cache=False)
                        
                        non_pad_mask = (targets_ref != self.tokenizer.pad_id)
                        sequence_indices = torch.arange(input_ids_ref.size(1) - 1, device=self.device).unsqueeze(0).expand(B_total, -1)
                        non_prompt_mask = (sequence_indices >= (prompt_lengths.unsqueeze(1) - 1))
                        final_mask_ref = non_pad_mask & non_prompt_mask
                        
                        log_probs_ref_all = F.log_softmax(logits_ref, dim=-1)
                        token_logp_ref = log_probs_ref_all.gather(-1, targets_ref.unsqueeze(-1)).squeeze(-1)
                        seq_logp_ref = (token_logp_ref * final_mask_ref.float()).sum(dim=1)
                    
                    good_logp_ref = seq_logp_ref[good_indices]
                    best_good_idx = torch.argmax(good_logp_ref).item()
                    z_idx = good_indices[best_good_idx].item()
                    
                    logp_ref_z = seq_logp_ref[z_idx].item()
                    rewards_z = rewards_per_func_filter[z_idx].clone()
                    
                    beta = self.kl_beta
                    for idx in good_indices:
                        logp_ref_y = seq_logp_ref[idx].item()
                        delta_logp = logp_ref_z - logp_ref_y
                        rewards_per_func_filter[idx, perf_indices] = rewards_z[perf_indices] + beta * delta_logp
                        
                    mara_good_counts.append(len(good_indices))
                    mara_taus.append(tau)
                    mara_anchor_logps.append(logp_ref_z)
                    mara_anchor_scores.append(perf_scores[z_idx].item())

                    if self.rollout_call_count % 10 == 1:
                        print(f"\n[🌟 MARA Active] Total Seq: {B_total} | Good (>=tau): {len(good_indices)}")
                        print(f"  - Dynamic Threshold (tau, 80th percentile): {tau:.4f}")
                        print(f"  - Selected Anchor Index: {z_idx} (Ref LogP: {logp_ref_z:.4f})")
                        print(f"  - Anchor Raw Performance Score: {perf_scores[z_idx]:.4f}")
                        print(f"  - Anchor Core Rewards: {rewards_z[perf_indices].cpu().tolist()}")

            transduction_values = []
            try:
                trans_idx = list(self.reward_keys).index('transduction')
                transduction_values = rewards_per_func_filter[:, trans_idx].cpu().tolist()
            except ValueError:
                pass
                
            all_reward_advantage = []
            for r_idx in range(len(self.reward_keys)):
                reward_i = rewards_per_func_filter[:, r_idx]
                reward_i_grouped = reward_i.view(current_bs, self.n_rollout)
                mean_grouped = reward_i_grouped.mean(dim=1, keepdim=True)
                std_grouped = reward_i_grouped.std(dim=1, keepdim=True)
                adv_i = (reward_i_grouped - mean_grouped.expand_as(reward_i_grouped)) / (std_grouped.expand_as(reward_i_grouped) + 1e-4)
                all_reward_advantage.append(adv_i.reshape(-1))

            combined_reward_advantage = torch.stack(all_reward_advantage, dim=1)
            pre_bn_advantages = (combined_reward_advantage * self.reward_weights_tensor.unsqueeze(0)).nansum(dim=1)
            bn_advantages_mean = pre_bn_advantages.mean()
            bn_advantages_std = pre_bn_advantages.std()
            final_advantages = (pre_bn_advantages - bn_advantages_mean) / (bn_advantages_std + 1e-4)
            
            final_advantages = torch.clamp(final_advantages, -self.adv_clip, self.adv_clip)
            
            weighted_raw_rewards = (rewards_per_func_filter * self.reward_weights_tensor.unsqueeze(0)).sum(dim=1)
            total_weighted_rewards += weighted_raw_rewards.sum().item()
            
            for r_idx, key in enumerate(self.reward_keys):
                component_sums[key] += rewards_per_func_filter[:, r_idx].sum().item()

            total_samples += B_total
            
            all_log_probs_b_t = torch.stack(log_probs_list, dim=0).transpose(0, 1)
            final_ids_b_l = env._encode_state()
            
            for idx in range(B_total):
                all_buffer_data.append((
                    final_ids_b_l[idx].cpu(),
                    all_log_probs_b_t[idx].cpu(),
                    final_advantages[idx].cpu(),
                    prompt_lengths[idx].cpu()
                ))
                
        metrics = {"avg_reward": total_weighted_rewards / total_samples if total_samples > 0 else 0.0}
        for key in self.reward_keys:
            metrics[key] = component_sums[key] / total_samples if total_samples > 0 else 0.0
            
        if mara_taus:
            metrics["mara/threshold_tau"] = sum(mara_taus) / len(mara_taus)
            metrics["mara/good_sequences_ratio"] = (sum(mara_good_counts) / len(mara_good_counts)) / B_total
            metrics["mara/anchor_ref_logp"] = sum(mara_anchor_logps) / len(mara_anchor_logps)
            metrics["mara/anchor_perf_score"] = sum(mara_anchor_scores) / len(mara_anchor_scores)
        else:
            metrics["mara/threshold_tau"] = 0.0
            metrics["mara/good_sequences_ratio"] = 0.0
            metrics["mara/anchor_ref_logp"] = 0.0
            metrics["mara/anchor_perf_score"] = 0.0
                
        return all_buffer_data, metrics, transduction_values

    def optimize(self, buffer: BufferType) -> Tuple[float, Dict[str, float]]:
        if not buffer:
            return 0.0, {}
            
        final_ids_list, old_log_probs_list, advantages_list, prompt_lens_list = zip(*buffer)
        
        input_ids_padded = pad_sequence(final_ids_list, batch_first=True, padding_value=self.tokenizer.pad_id, padding_side='right')
        old_log_probs_padded = pad_sequence(old_log_probs_list, batch_first=True, padding_value=0.0, padding_side='right')
        advantages = torch.stack(advantages_list)
        prompt_lengths = torch.stack(prompt_lens_list)
        
        dataset = TensorDataset(input_ids_padded, old_log_probs_padded, advantages, prompt_lengths)
        dataloader = DataLoader(dataset, batch_size=self.mini_batch_size, shuffle=True)
        
        self.actor.train()
        
        track_loss, track_surr, track_kl, track_ent = [], [], [], []
        
        for epoch in range(self.grpo_epochs):
            for batch in dataloader:
                input_ids, old_log_probs, advantages_batch, prompt_len_batch = [t.to(self.device) for t in batch]
                
                B_batch, L_total = input_ids.shape
                targets = input_ids[:, 1:].contiguous()
                inputs_actor = input_ids[:, :-1].contiguous()
                
                logits_new, _ = self.actor(input_ids=inputs_actor, attention_mask=None, use_cache=False)
                with torch.no_grad():
                    logits_ref, _ = self.ref_model(input_ids=inputs_actor, attention_mask=None, use_cache=False) 
                
                non_pad_mask = (targets != self.tokenizer.pad_id)
                sequence_indices = torch.arange(L_total-1, device=self.device).unsqueeze(0).expand(B_batch, -1)
                non_prompt_mask = (sequence_indices >= (prompt_len_batch.unsqueeze(1) - 1))
                final_mask = non_pad_mask & non_prompt_mask
                total_valid_tokens = final_mask.float().sum().clamp(min=1e-8)
                
                log_probs_new_all = F.log_softmax(logits_new, dim=-1)
                log_probs_clamped = log_probs_new_all.clamp(min=-1e8, max=0)
                probs_new_all = torch.exp(log_probs_clamped)

                token_logp_new = log_probs_new_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                
                with torch.no_grad():
                    log_probs_ref_all = F.log_softmax(logits_ref, dim=-1)
                    token_logp_ref = log_probs_ref_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                
                masked_token_logp_new = token_logp_new * final_mask.float()
                seq_logp_new = masked_token_logp_new.sum(dim=1)
                seq_logp_old = old_log_probs.sum(dim=1)
                
                ratio = torch.exp(seq_logp_new - seq_logp_old).clamp(1e-8, 1e8)
                surr1 = ratio * advantages_batch
                surr2 = torch.clamp(ratio, 1.0-self.clip_epsilon, 1.0+self.clip_epsilon) * advantages_batch
                surrogate_loss = -torch.min(surr1, surr2).mean()

                log_ratio_kl = (token_logp_ref - token_logp_new).clamp(min=-50, max=50)
                token_kl = (torch.exp(log_ratio_kl) - log_ratio_kl - 1.0).clamp(min=0)
                mean_kl_divergence = (token_kl * final_mask.float()).sum() / total_valid_tokens
                kl_penalty = self.kl_beta * mean_kl_divergence
                
                probs_new_all = torch.exp(log_probs_new_all)
                entropy_per_token = -(probs_new_all * log_probs_clamped).sum(dim=-1)
                mean_entropy = (entropy_per_token * final_mask.float()).sum() / total_valid_tokens
                
                total_loss = surrogate_loss + kl_penalty - (self.entropy_coef * mean_entropy)
                
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)

                for name, param in self.actor.named_parameters():
                    if param.grad is not None:
                        if torch.is_complex(param.grad):
                            print(f"⚠️ Complex gradient in {name}, taking real part")
                            param.grad = param.grad.real
                        param.grad = torch.nan_to_num(
                            param.grad, 
                            nan=0.0, 
                            posinf=1.0, 
                            neginf=-1.0
                        )
                        grad_norm = param.grad.norm()
                        if grad_norm > 10.0:
                            print(f"⚠️ Large gradient norm in {name}: {grad_norm:.2f}")
                
                self.optimizer.step()
                
                track_loss.append(total_loss.item())
                track_surr.append(surrogate_loss.item())
                track_kl.append(mean_kl_divergence.item())
                track_ent.append(mean_entropy.item())

                with torch.no_grad():
                    neg_log_lik = -masked_token_logp_new.sum() / total_valid_tokens
                    perplexity = torch.exp(neg_log_lik)
                    self.log_metrics(
                        total_loss.item(), surrogate_loss.item(),
                        mean_kl_divergence.item(), mean_entropy.item(), 
                        perplexity.item(), self.kl_beta
                    )
            
            epoch_mean_kl = sum(track_kl[-len(dataloader):]) / len(dataloader)
            if epoch_mean_kl > self.target_kl * 1.5:
                self.kl_beta = min(0.5, self.kl_beta * 1.2)
            elif epoch_mean_kl < self.target_kl / 1.5:
                self.kl_beta = max(0.005, self.kl_beta / 1.2)
        
        metrics_dict = {
            "surrogate_loss": sum(track_surr) / len(track_surr),
            "kl_divergence": sum(track_kl) / len(track_kl),
            "entropy": sum(track_ent) / len(track_ent),
            "kl_beta": self.kl_beta
        }
        avg_total_loss = sum(track_loss) / len(track_loss) if track_loss else 0.0
        
        return avg_total_loss, metrics_dict

    @torch.no_grad()
    def validate(self, env: LlmProteinEnv, prompts: List[str]) -> Dict[str, float]:
        self.actor.eval()
        all_weighted_rewards = []
        val_batch_size = self.rollout_batch_size 
        component_sums = {k: 0.0 for k in self.reward_keys}
        total_valid_seqs = 0
        
        transduction_values = []   
        htfr1_values = []  
        mtfr1_values = []  

        # 辅助函数：将任意张量、数组、标量或列表安全并递归地转换为纯 Python 浮点数列表
        def _clean_float_list(vals) -> List[float]:
            if vals is None:
                return []
            if torch.is_tensor(vals):
                vals = vals.detach().cpu().tolist()
            elif hasattr(vals, 'tolist'): # NumPy Array
                vals = vals.tolist()
            
            if isinstance(vals, (list, tuple)):
                flat = []
                for x in vals:
                    if torch.is_tensor(x):
                        flat.append(float(x.item()))
                    elif hasattr(x, 'item'):
                        flat.append(float(x.item()))
                    else:
                        flat.append(float(x))
                return flat
            try:
                return [float(vals)]
            except (TypeError, ValueError):
                return []
        
        for i in tqdm(range(0, len(prompts), val_batch_size), desc="Validation"):
            batch_prompts = prompts[i : i+val_batch_size]
            val_prompts_expanded = []
            for p in batch_prompts:
                val_prompts_expanded.extend([p] * self.n_rollout)

            inputs = self.tokenizer.batch_encode(val_prompts_expanded, add_special_tokens=False, return_tensors="pt")
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)
            
            output_ids = self.actor.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=self.max_seq_len,
                pad_token_id=self.tokenizer.pad_id,
                eos_token_id=self.tokenizer.pad_id,
                top_k=100, 
                temperature=self.t_end
            )
            seqs = self.tokenizer.batch_decode(output_ids.tolist(), skip_special_tokens=True)
            rewards_dict = env.reward_fn(seqs)
            current_batch_total = len(seqs)
            total_valid_seqs += current_batch_total
            batch_weighted_sums = [0.0] * current_batch_total
            
            if 'transduction' in rewards_dict:
                transduction_values.extend(_clean_float_list(rewards_dict['transduction']))
                
            # 🌟 修复：动态寻找 rewards_dict 中模糊关联 htfr1 / mtfr1 的所有可能键名
            htfr1_key = None
            for k in rewards_dict.keys():
                if k == 'htfr1' or k.startswith('htfr1_'):
                    htfr1_key = k
                    break
            
            mtfr1_key = None
            for k in rewards_dict.keys():
                if k == 'mtfr1' or k.startswith('mtfr1_'):
                    mtfr1_key = k
                    break
            
            if htfr1_key is not None:
                htfr1_values.extend(_clean_float_list(rewards_dict[htfr1_key]))
            if mtfr1_key is not None:
                mtfr1_values.extend(_clean_float_list(rewards_dict[mtfr1_key]))
            
            for key, weight in self.reward_weights_map.items():
                # 🌟 修复：如果权重映射键包含 'htfr1' 或 'mtfr1' (比如 htfr1_specificity)，则动态匹配对应的实际键名
                actual_reward_key = key
                if 'htfr1' in key and htfr1_key is not None:
                    actual_reward_key = htfr1_key
                elif 'mtfr1' in key and mtfr1_key is not None:
                    actual_reward_key = mtfr1_key
                    
                if actual_reward_key in rewards_dict:
                    clean_vals = _clean_float_list(rewards_dict[actual_reward_key])
                    for idx, val in enumerate(clean_vals):
                        if idx < len(batch_weighted_sums):
                            batch_weighted_sums[idx] += val * weight
                            component_sums[key] += val
                        
            all_weighted_rewards.extend(batch_weighted_sums)

        metrics = {"avg_reward": sum(all_weighted_rewards) / len(all_weighted_rewards) if all_weighted_rewards else 0.0}
        for k in self.reward_keys:
            metrics[k] = component_sums[k] / total_valid_seqs if total_valid_seqs > 0 else 0.0
        
        if transduction_values:
            metrics["transduction_mean"] = sum(transduction_values) / len(transduction_values)
            metrics["transduction_max"] = max(transduction_values)
        else:
            metrics["transduction_mean"] = 0.0
            metrics["transduction_max"] = 0.0
            
        # 🌟 修复：统一计算并保存纯 Python 浮点数，且以全称冗余的方式写入 metrics 字典
        if htfr1_values:
            htfr1_mean_val = sum(htfr1_values) / len(htfr1_values)
            htfr1_max_val = max(htfr1_values)
        else:
            htfr1_mean_val = metrics.get("htfr1", metrics.get("htfr1_specificity", 0.0))
            htfr1_max_val = 0.0
            
        if mtfr1_values:
            mtfr1_mean_val = sum(mtfr1_values) / len(mtfr1_values)
            mtfr1_max_val = max(mtfr1_values)
        else:
            mtfr1_mean_val = metrics.get("mtfr1", metrics.get("mtfr1_specificity", 0.0))
            mtfr1_max_val = 0.0

        # 为所有命名场景都映射正确的非零值
        for key in ["htfr1", "htfr1_mean", "htfr1_specificity", "htfr1_specificity_mean", "htfr1_absolute", "htfr1_absolute_mean"]:
            metrics[key] = htfr1_mean_val
        metrics["htfr1_max"] = htfr1_max_val

        for key in ["mtfr1", "mtfr1_mean", "mtfr1_specificity", "mtfr1_specificity_mean", "mtfr1_absolute", "mtfr1_absolute_mean"]:
            metrics[key] = mtfr1_mean_val
        metrics["mtfr1_max"] = mtfr1_max_val
        
        return metrics

    def train(self, env: LlmProteinEnv, all_prompts: list[str], num_iterations: int, train_prompt_sample_size: int = 512, validate_freq: int = 5):
        print(f"--- GDPO Training Started ---")
        self.best_metric_val = -float('inf')
        best_transduction_val = -float('inf')
        best_combined_specificity_transduction_val = -float('inf')
        
        for iteration in range(1, num_iterations+1):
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
            
            buffer_data, metrics, transduction_values = self.rollout(env, current_prompts)
            print(f"<- Collection Complete. Buffer Size: {len(buffer_data)}.")
            
            print("-> Optimizing...")
            avg_loss, opt_metrics = self.optimize(buffer_data)
            print(f"<- Optimization Complete. Loss: {avg_loss:.4f}")
            
            try:
                import swanlab
                log_data = {
                    "train/avg_weighted_reward": metrics['avg_reward'],
                    "train/avg_loss": avg_loss,
                }
                for k, v in opt_metrics.items():
                    log_data[f"train/{k}"] = v
                for k in self.reward_keys:
                    log_data[f"train/{k}"] = metrics[k]
                
                for k, v in metrics.items():
                    if k.startswith("mara/"):
                        log_data[k] = v
                        
                swanlab.log(log_data, step=iteration)
            except Exception as e:
                pass

            if iteration % validate_freq == 0:
                print(f"== Validating... ==")
                val_subset = random.choices(all_prompts, k=self.n_prompt_valid) if len(all_prompts) > self.n_prompt_valid else all_prompts
                val_metrics = self.validate(env, val_subset)
                current_val = val_metrics.get(self.metric_track, val_metrics.get("avg_reward", 0.0))
                
                print(f"== Validation [{self.metric_track}]: {current_val:.4f} ==")
                print(f"   -> htfr1_mean: {val_metrics.get('htfr1_mean', 0.0):.4f} | "
                      f"mtfr1_mean: {val_metrics.get('mtfr1_mean', 0.0):.4f} | "
                      f"transduction_mean: {val_metrics.get('transduction_mean', 0.0):.4f}")
                
                try:
                    import swanlab
                    swanlab.log({"validation/avg_weighted_reward": val_metrics.get("avg_reward", 0.0)}, step=iteration)
                except Exception:
                    pass

                if current_val > self.best_metric_val:
                    print(f"New Best Model! {self.metric_track} improved: {self.best_metric_val:.4f} -> {current_val:.4f}")
                    self.best_metric_val = current_val
                    save_path = self.save_dir / f"iter_{iteration}_{self.metric_track}_{current_val:.4f}.pth"
                    torch.save(self.actor.state_dict(), save_path)

                current_transduction = val_metrics.get("transduction_mean", 0.0)
                if current_transduction > best_transduction_val:
                    best_transduction_val = current_transduction
                    trans_save_path = self.save_dir / f"best_transduction_iter_{iteration}_transduction_mean_{current_transduction:.4f}.pth"
                    torch.save(self.actor.state_dict(), trans_save_path)
                    print(f"-> New Best Transduction (mean: {current_transduction:.4f})! Saved to {trans_save_path}")
                
                current_htfr1 = val_metrics.get("htfr1_specificity", 0.0)
                current_mtfr1 = val_metrics.get("mtfr1_specificity", 0.0)
                current_transduction_for_combined = val_metrics.get("transduction", val_metrics.get("transduction_mean", 0.0))
                current_combined_val = current_htfr1 + current_mtfr1 + current_transduction_for_combined
                
                if current_combined_val > best_combined_specificity_transduction_val:
                    best_combined_specificity_transduction_val = current_combined_val
                    combined_save_path = self.save_dir / f"best_combined_iter_{iteration}_sum_{current_combined_val:.4f}.pth"
                    torch.save(self.actor.state_dict(), combined_save_path)
                    print(f"-> New Best Combined (htfr1+mtfr1+transduction: {current_combined_val:.4f})! Saved to {combined_save_path}")
                
                try:
                    import swanlab
                    swanlab.log({
                        "validation/avg_weighted_reward": val_metrics.get("avg_reward", 0.0),
                        "validation/transduction_mean": val_metrics.get("transduction_mean", 0.0),
                        "validation/transduction_max": val_metrics.get("transduction_max", 0.0),
                        "validation/combined_specificity_transduction": current_combined_val,
                        "validation/htfr1_mean": val_metrics.get("htfr1_mean", 0.0),
                        "validation/mtfr1_mean": val_metrics.get("mtfr1_mean", 0.0),
                        
                        
                        
                    }, step=iteration)
                except Exception:
                    pass