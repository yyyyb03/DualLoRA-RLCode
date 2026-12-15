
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
#         kl_beta: float = 0.04,
#         n_rollout: int = 16,
#         device: Optional[str] = None,
#         grpo_epochs: int = 4,
#         mini_batch_size: int = 64,
#         rollout_batch_size: int = 2,
#         n_prompts_valid: int = 8,
#         metric_track: str = "fitness",
#         t_start: float = 2.0,
#         t_end: float = 1.5,
#         step_annealing: int = 300,
#         entropy_coef: float = 0.05,      # 熵正则化系数
#         target_kl: float = 0.05,         # 目标 KL 散度
#         adv_clip: float = 3.0            # Advantage 截断范围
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
         
#         self.entropy_coef = entropy_coef
#         self.target_kl = target_kl
#         self.adv_clip = adv_clip

#         self.save_dir = Path(save_dir)
#         self.save_dir.mkdir(parents=True, exist_ok=True)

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
#         all_buffer_data = []
#         total_weighted_rewards = 0.0
#         total_samples = 0
#         component_sums = {k: 0.0 for k in self.reward_keys}
        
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
                
#                 logits_new, _ = self.actor(input_ids=inputs_actor, attention_mask=None, use_cache=False)
#                 with torch.no_grad():
#                     logits_ref, _ = self.ref_model(input_ids=inputs_actor, attention_mask=None, use_cache=False) 
                
#                 non_pad_mask = (targets != self.tokenizer.pad_id)
#                 sequence_indices = torch.arange(L_total-1, device=self.device).unsqueeze(0).expand(B_batch, -1)
#                 non_prompt_mask = (sequence_indices >= (prompt_len_batch.unsqueeze(1) - 1))
#                 final_mask = non_pad_mask & non_prompt_mask
#                 total_valid_tokens = final_mask.float().sum().clamp(min=1e-8)
                
#                 log_probs_new_all = F.log_softmax(logits_new, dim=-1)
#                 log_probs_clamped = log_probs_new_all.clamp(min=-1e8, max=0)
#                 probs_new_all = torch.exp(log_probs_clamped)

#                 token_logp_new = log_probs_new_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                
#                 with torch.no_grad():
#                     log_probs_ref_all = F.log_softmax(logits_ref, dim=-1)
#                     token_logp_ref = log_probs_ref_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                
#                 masked_token_logp_new = token_logp_new * final_mask.float()
#                 seq_logp_new = masked_token_logp_new.sum(dim=1)
#                 seq_logp_old = old_log_probs.sum(dim=1)
                
#                 ratio = torch.exp(seq_logp_new - seq_logp_old).clamp(1e-8, 1e8)
#                 surr1 = ratio * advantages_batch
#                 surr2 = torch.clamp(ratio, 1.0-self.clip_epsilon, 1.0+self.clip_epsilon) * advantages_batch
#                 surrogate_loss = -torch.min(surr1, surr2).mean()

#                 log_ratio_kl = (token_logp_ref - token_logp_new).clamp(min=-50, max=50)
#                 token_kl = (torch.exp(log_ratio_kl) - log_ratio_kl - 1.0).clamp(min=0)
#                 mean_kl_divergence = (token_kl * final_mask.float()).sum() / total_valid_tokens
#                 kl_penalty = self.kl_beta * mean_kl_divergence
                
#                 probs_new_all = torch.exp(log_probs_new_all)
#                 entropy_per_token = -(probs_new_all * log_probs_clamped).sum(dim=-1)
#                 mean_entropy = (entropy_per_token * final_mask.float()).sum() / total_valid_tokens
                
#                 total_loss = surrogate_loss + kl_penalty - (self.entropy_coef * mean_entropy)
                
#                 self.optimizer.zero_grad()
#                 total_loss.backward()
#                 nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)

#                 for name, param in self.actor.named_parameters():
#                     if param.grad is not None:
#                         if torch.is_complex(param.grad):
#                             print(f"⚠️ Complex gradient in {name}, taking real part")
#                             param.grad = param.grad.real
#                         param.grad = torch.nan_to_num(
#                             param.grad, 
#                             nan=0.0, 
#                             posinf=1.0, 
#                             neginf=-1.0
#                         )
#                         grad_norm = param.grad.norm()
#                         if grad_norm > 10.0:
#                             print(f"⚠️ Large gradient norm in {name}: {grad_norm:.2f}")
                
#                 self.optimizer.step()
                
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
#     def validate(self, env: LlmProteinEnv, prompts: List[str]) -> Dict[str, float]:
#         self.actor.eval()
#         all_weighted_rewards = []
#         val_batch_size = self.rollout_batch_size 
#         component_sums = {k: 0.0 for k in self.reward_keys}
#         total_valid_seqs = 0
        
#         transduction_values = []   
#         htfr1_values = []  
#         mtfr1_values = []  

#         # 辅助函数：将任意张量、数组、标量或列表安全并递归地转换为纯 Python 浮点数列表
#         def _clean_float_list(vals) -> List[float]:
#             if vals is None:
#                 return []
#             if torch.is_tensor(vals):
#                 vals = vals.detach().cpu().tolist()
#             elif hasattr(vals, 'tolist'): # NumPy Array
#                 vals = vals.tolist()
            
#             if isinstance(vals, (list, tuple)):
#                 flat = []
#                 for x in vals:
#                     if torch.is_tensor(x):
#                         flat.append(float(x.item()))
#                     elif hasattr(x, 'item'):
#                         flat.append(float(x.item()))
#                     else:
#                         flat.append(float(x))
#                 return flat
#             try:
#                 return [float(vals)]
#             except (TypeError, ValueError):
#                 return []
        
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
            
#             if 'transduction' in rewards_dict:
#                 transduction_values.extend(_clean_float_list(rewards_dict['transduction']))
                
#             # 🌟 动态匹配：寻找 rewards_dict 中模糊关联 htfr1 / mtfr1 的所有可能键名
#             htfr1_key = None
#             for k in rewards_dict.keys():
#                 if k == 'htfr1' or k.startswith('htfr1_'):
#                     htfr1_key = k
#                     break
            
#             mtfr1_key = None
#             for k in rewards_dict.keys():
#                 if k == 'mtfr1' or k.startswith('mtfr1_'):
#                     mtfr1_key = k
#                     break
            
#             if htfr1_key is not None:
#                 htfr1_values.extend(_clean_float_list(rewards_dict[htfr1_key]))
#             if mtfr1_key is not None:
#                 mtfr1_values.extend(_clean_float_list(rewards_dict[mtfr1_key]))
            
#             for key, weight in self.reward_weights_map.items():
#                 # 🌟 修复：如果权重映射键包含 'htfr1' 或 'mtfr1' (比如 htfr1_specificity)，则动态匹配对应的实际键名
#                 actual_reward_key = key
#                 if 'htfr1' in key and htfr1_key is not None:
#                     actual_reward_key = htfr1_key
#                 elif 'mtfr1' in key and mtfr1_key is not None:
#                     actual_reward_key = mtfr1_key
                    
#                 if actual_reward_key in rewards_dict:
#                     clean_vals = _clean_float_list(rewards_dict[actual_reward_key])
#                     for idx, val in enumerate(clean_vals):
#                         if idx < len(batch_weighted_sums):
#                             batch_weighted_sums[idx] += val * weight
#                             component_sums[key] += val
                        
#             all_weighted_rewards.extend(batch_weighted_sums)

#         metrics = {"avg_reward": sum(all_weighted_rewards) / len(all_weighted_rewards) if all_weighted_rewards else 0.0}
#         for k in self.reward_keys:
#             metrics[k] = component_sums[k] / total_valid_seqs if total_valid_seqs > 0 else 0.0
        
#         if transduction_values:
#             metrics["transduction_mean"] = sum(transduction_values) / len(transduction_values)
#             metrics["transduction_max"] = max(transduction_values)
#         else:
#             metrics["transduction_mean"] = 0.0
#             metrics["transduction_max"] = 0.0
            
#         # 🌟 修复：统一计算并保存纯 Python 浮点数，且以全称冗余的方式写入 metrics 字典
#         if htfr1_values:
#             htfr1_mean_val = sum(htfr1_values) / len(htfr1_values)
#             htfr1_max_val = max(htfr1_values)
#         else:
#             htfr1_mean_val = metrics.get("htfr1", metrics.get("htfr1_specificity", 0.0))
#             htfr1_max_val = 0.0
            
#         if mtfr1_values:
#             mtfr1_mean_val = sum(mtfr1_values) / len(mtfr1_values)
#             mtfr1_max_val = max(mtfr1_values)
#         else:
#             mtfr1_mean_val = metrics.get("mtfr1", metrics.get("mtfr1_specificity", 0.0))
#             mtfr1_max_val = 0.0

#         # 为所有命名场景都映射正确的非零值
#         for key in ["htfr1", "htfr1_mean", "htfr1_specificity", "htfr1_specificity_mean", "htfr1_absolute", "htfr1_absolute_mean"]:
#             metrics[key] = htfr1_mean_val
#         metrics["htfr1_max"] = htfr1_max_val

#         for key in ["mtfr1", "mtfr1_mean", "mtfr1_specificity", "mtfr1_specificity_mean", "mtfr1_absolute", "mtfr1_absolute_mean"]:
#             metrics[key] = mtfr1_mean_val
#         metrics["mtfr1_max"] = mtfr1_max_val
        
#         return metrics

#     def train(self, env: LlmProteinEnv, all_prompts: list[str], num_iterations: int, train_prompt_sample_size: int = 512, validate_freq: int = 5):
#         print(f"--- GDPO Training Started ---")
#         self.best_metric_val = -float('inf')
#         best_transduction_val = -float('inf')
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
                        
#                 swanlab.log(log_data, step=iteration)
#             except Exception as e:
#                 pass

#             if iteration % validate_freq == 0:
#                 print(f"== Validating... ==")
#                 val_subset = random.choices(all_prompts, k=self.n_prompt_valid) if len(all_prompts) > self.n_prompt_valid else all_prompts
#                 val_metrics = self.validate(env, val_subset)
#                 current_val = val_metrics.get(self.metric_track, val_metrics.get("avg_reward", 0.0))
                
#                 print(f"== Validation [{self.metric_track}]: {current_val:.4f} ==")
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

#                 current_transduction = val_metrics.get("transduction_mean", 0.0)
#                 if current_transduction > best_transduction_val:
#                     best_transduction_val = current_transduction
#                     trans_save_path = self.save_dir / f"best_transduction_iter_{iteration}_transduction_mean_{current_transduction:.4f}.pth"
#                     torch.save(self.actor.state_dict(), trans_save_path)
#                     print(f"-> New Best Transduction (mean: {current_transduction:.4f})! Saved to {trans_save_path}")
                
#                 current_htfr1 = val_metrics.get("htfr1_specificity", 0.0)
#                 current_mtfr1 = val_metrics.get("mtfr1_specificity", 0.0)
#                 current_transduction_for_combined = val_metrics.get("transduction", val_metrics.get("transduction_mean", 0.0))
#                 current_combined_val = current_htfr1 + current_mtfr1 + current_transduction_for_combined
                
#                 if current_combined_val > best_combined_specificity_transduction_val:
#                     best_combined_specificity_transduction_val = current_combined_val
#                     combined_save_path = self.save_dir / f"best_combined_iter_{iteration}_sum_{current_combined_val:.4f}.pth"
#                     torch.save(self.actor.state_dict(), combined_save_path)
#                     print(f"-> New Best Combined (htfr1+mtfr1+transduction: {current_combined_val:.4f})! Saved to {combined_save_path}")
                
#                 try:
#                     import swanlab
#                     swanlab.log({
#                         "validation/avg_weighted_reward": val_metrics.get("avg_reward", 0.0),
#                         "validation/transduction_mean": val_metrics.get("transduction_mean", 0.0),
#                         "validation/transduction_max": val_metrics.get("transduction_max", 0.0),
#                         "validation/combined_specificity_transduction": current_combined_val,
#                         # 🌟 新增项：swanlab 在线记录绝对值均值
#                         "validation/htfr1_absolute_mean": val_metrics.get("htfr1_mean", 0.0),
#                         "validation/mtfr1_absolute_mean": val_metrics.get("mtfr1_mean", 0.0),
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


# =====================================================================
# 🌟 训练过程高分序列收集器 (仅保存 transduction 原始分 > 0.3 的序列)
# =====================================================================
class SequenceCollector:
    """
    在整个 RL 训练过程中持续收集高质量序列及其 DualLoRA 原始评分。
    - 内存中维护去重列表，按 transduction 降序排列
    - 定期 flush 到 CSV 文件（保存在 checkpoint 目录下）
    - 训练结束后可直接用于筛选验证，无需重新生成
    """
    def __init__(self, save_dir: Path, max_memory: int = 50000, min_transduction_threshold: float = 0.3):
        self.save_dir = Path(save_dir)
        self.max_memory = max_memory
        self.min_transduction_threshold = min_transduction_threshold
        self.buffer: List[Dict] = []
        self._seen_seqs: set = set()
        
        # 🌟 核心修改：提取文件夹名称作为 CSV 前缀
        self.exp_name = self.save_dir.name
        self.csv_path = self.save_dir / f"{self.exp_name}_collected_high_score_sequences.csv"
        
        self._total_collected = 0

    def collect(self, seqs: List[str], rewards_dict: Dict[str, List[float]],
                iteration: int, min_format_score: float = 1.0) -> int:
        """
        收集满足条件的序列。
        返回本次新收集的序列数量。
        """
        n = len(seqs)
        format_scores = rewards_dict.get('format_reward', [0.0] * n)
        # 优先获取 DualLoRA 原始输出 tfr1_brain_enr_absolute，兼容处理后的 transduction
        trans_scores = rewards_dict.get('tfr1_brain_enr_absolute', rewards_dict.get('transduction', [0.0] * n))
        
        new_count = 0

        for i in range(n):
            # 1. 格式必须合法
            if format_scores[i] < min_format_score:
                continue
                
            # 2. 获取 transduction 分数
            t_score = trans_scores[i] if i < len(trans_scores) else 0.0
            if torch.is_tensor(t_score):
                t_score = t_score.item()
                
            # 🌟 核心过滤：只保存 transduction 原始打分 > 0.3 的序列
            if float(t_score) <= self.min_transduction_threshold:
                continue

            seq = seqs[i].strip().upper()
            if not seq or seq in self._seen_seqs:
                continue

            record = {
                'sequence': seq,
                'iteration': iteration,
                'format_reward': float(format_scores[i]),
            }
            # 收集所有可用的评分指标（原始值 + 处理后值）
            collect_keys = [
                'transduction', 'htfr1_specificity', 'mtfr1_specificity',
                'de_liver', 'train_novelty_dist', 'diversity', 'inbatch_diversity',
                # 原始绝对值（DualLoRA 直接输出，未经 soft_clip）
                'htfr1_absolute', 'mtfr1_absolute', 'hufc_absolute',
                'tfr1_brain_enr_absolute', 'liver_enr_absolute',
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

        # 内存超限：按原始 transduction 降序，保留 top N
        if len(self.buffer) > self.max_memory:
            self.buffer.sort(
                key=lambda x: x.get('tfr1_brain_enr_absolute',
                                    x.get('transduction', 0.0)),
                reverse=True
            )
            removed = self.buffer[self.max_memory:]
            self.buffer = self.buffer[:self.max_memory]
            for r in removed:
                self._seen_seqs.discard(r['sequence'])

        self._total_collected += new_count
        return new_count

    def flush(self) -> int:
        """将内存中的序列合并写入 CSV 文件，返回总唯一序列数。"""
        if not self.buffer:
            return 0

        import pandas as pd
        df_new = pd.DataFrame(self.buffer)

        if self.csv_path.exists():
            try:
                df_existing = pd.read_csv(self.csv_path)
                df_combined = pd.concat([df_existing, df_new], ignore_index=True)
                df_combined = df_combined.drop_duplicates(
                    subset='sequence', keep='first'
                )
            except Exception:
                df_combined = df_new.drop_duplicates(
                    subset='sequence', keep='first'
                )
        else:
            df_combined = df_new.drop_duplicates(
                subset='sequence', keep='first'
            )

        # 按原始 transduction 降序排列
        sort_key = ('tfr1_brain_enr_absolute'
                    if 'tfr1_brain_enr_absolute' in df_combined.columns
                    else 'transduction')
        if sort_key in df_combined.columns:
            df_combined = df_combined.sort_values(sort_key, ascending=False)

        df_combined.to_csv(self.csv_path, index=False)
        total = len(df_combined)
        print(f"[📁 SequenceCollector] Flushed → {self.csv_path.name}")
        print(f"   Total unique seqs (trans>{self.min_transduction_threshold}): {total} | Session collected: {self._total_collected}")
        if sort_key in df_combined.columns and total > 0:
            top5 = df_combined[sort_key].head(5).tolist()
            print(f"   Top-5 {sort_key}: {[f'{v:.3f}' for v in top5]}")
        return total

    @property
    def total_collected(self) -> int:
        return self._total_collected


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
        kl_beta: float = 0.04,
        n_rollout: int = 16,
        device: Optional[str] = None,
        grpo_epochs: int = 4,
        mini_batch_size: int = 64,
        rollout_batch_size: int = 2,
        n_prompts_valid: int = 8,
        metric_track: str = "fitness",
        t_start: float = 2.0,
        t_end: float = 1.5,
        step_annealing: int = 300,
        entropy_coef: float = 0.05,
        target_kl: float = 0.05,
        adv_clip: float = 3.0,
        collector_max_memory: int = 50000,
        collector_min_transduction: float = 0.3, 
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

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.seq_collector = SequenceCollector(
            save_dir=self.save_dir,
            max_memory=collector_max_memory,
            min_transduction_threshold=collector_min_transduction
        )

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
        all_buffer_data = []
        total_weighted_rewards = 0.0
        total_samples = 0
        component_sums = {k: 0.0 for k in self.reward_keys}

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
    def validate(self, env: LlmProteinEnv, prompts: List[str],
                 iteration: int = 0) -> Dict[str, float]:
        self.actor.eval()
        all_weighted_rewards = []
        val_batch_size = self.rollout_batch_size
        component_sums = {k: 0.0 for k in self.reward_keys}
        total_valid_seqs = 0

        transduction_values = []
        htfr1_absolute_values = []
        mtfr1_absolute_values = []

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

            if hasattr(self, 'seq_collector') and self.seq_collector is not None:
                new_count = self.seq_collector.collect(
                    seqs, rewards_dict, iteration=iteration
                )
                if new_count > 0:
                    print(f"   [📁 Collected {new_count} new sequences (trans>{self.seq_collector.min_transduction_threshold}) "
                          f"(total unique: {len(self.seq_collector._seen_seqs)})]")

            current_batch_total = len(seqs)
            total_valid_seqs += current_batch_total
            batch_weighted_sums = [0.0] * current_batch_total

            if 'transduction' in rewards_dict:
                trans_vals = rewards_dict['transduction']
                transduction_values.extend(trans_vals)

            if 'htfr1_absolute' in rewards_dict:
                htfr1_absolute_values.extend(rewards_dict['htfr1_absolute'])
            if 'mtfr1_absolute' in rewards_dict:
                mtfr1_absolute_values.extend(rewards_dict['mtfr1_absolute'])

            for key, weight in self.reward_weights_map.items():
                if key in rewards_dict:
                    values = rewards_dict[key]
                    for idx, val in enumerate(values):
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

        if htfr1_absolute_values:
            metrics["htfr1_absolute_mean"] = sum(htfr1_absolute_values) / len(htfr1_absolute_values)
            metrics["htfr1_absolute_max"] = max(htfr1_absolute_values)
        else:
            metrics["htfr1_absolute_mean"] = 0.0
            metrics["htfr1_absolute_max"] = 0.0

        if mtfr1_absolute_values:
            metrics["mtfr1_absolute_mean"] = sum(mtfr1_absolute_values) / len(mtfr1_absolute_values)
            metrics["mtfr1_absolute_max"] = max(mtfr1_absolute_values)
        else:
            metrics["mtfr1_absolute_mean"] = 0.0
            metrics["mtfr1_absolute_max"] = 0.0

        return metrics

    def train(self, env: LlmProteinEnv, all_prompts: list[str], num_iterations: int,
              train_prompt_sample_size: int = 512, validate_freq: int = 5):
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
                swanlab.log(log_data, step=iteration)
            except Exception as e:
                pass

            if iteration % validate_freq == 0:
                print(f"== Validating... ==")
                val_subset = random.choices(all_prompts, k=self.n_prompt_valid) if len(all_prompts) > self.n_prompt_valid else all_prompts
                val_metrics = self.validate(env, val_subset, iteration=iteration)
                current_val = val_metrics.get(self.metric_track, val_metrics.get("avg_reward", 0.0))
                print(f"== Validation [{self.metric_track}]: {current_val:.4f} ==")

                print(f"   -> htfr1_abs_mean: {val_metrics.get('htfr1_absolute_mean', 0.0):.4f} | "
                      f"mtfr1_abs_mean: {val_metrics.get('mtfr1_absolute_mean', 0.0):.4f} | "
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

                if hasattr(self, 'seq_collector') and self.seq_collector is not None:
                    self.seq_collector.flush()

                try:
                    import swanlab
                    swanlab.log({
                        "validation/avg_weighted_reward": val_metrics.get("avg_reward", 0.0),
                        "validation/transduction_mean": val_metrics.get("transduction_mean", 0.0),
                        "validation/transduction_max": val_metrics.get("transduction_max", 0.0),
                        "validation/combined_specificity_transduction": current_combined_val,
                        "validation/htfr1_absolute_mean": val_metrics.get("htfr1_absolute_mean", 0.0),
                        "validation/mtfr1_absolute_mean": val_metrics.get("mtfr1_absolute_mean", 0.0),
                        "collector/total_unique_seqs": len(self.seq_collector._seen_seqs) if hasattr(self, 'seq_collector') else 0,
                    }, step=iteration)
                except Exception:
                    pass

        if hasattr(self, 'seq_collector') and self.seq_collector is not None:
            total = self.seq_collector.flush()
            print(f"\n{'='*60}")
            print(f"🏁 Training Complete. Total collected sequences (trans>{self.seq_collector.min_transduction_threshold}): {total}")
            print(f"📁 CSV saved to: {self.seq_collector.csv_path}")
            print(f"{'='*60}")