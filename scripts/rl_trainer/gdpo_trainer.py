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
# All tensors in the buffer should be on CPU.
BufferItem = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
BufferType = List[BufferItem]

class GDPOAgent:
    def __init__(
        self,
        actor_critic_model: GPTModel, 
        max_seq_len: int,
        tokenizer: AminoAcidTokenizer, 
        save_dir: str,
        # Mandatory for GDPO
        reward_weights: Dict[str, float], 
        lr: float = 1e-6,        
        clip_epsilon: float = 0.2,
        kl_beta: float = 0.04,   
        # Number of sequences generated per prompt (Group Size)
        n_rollout: int = 16,     
        device: Optional[str] = None,
        # Training epochs per collected buffer
        grpo_epochs: int = 4, 
        # Batch size for the optimization step   
        mini_batch_size: int = 64,
        # Micro-batch size for GPU inference (Prompts per batch)   
        rollout_batch_size: int = 2,
        n_prompts_valid: int = 8
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = actor_critic_model.to(self.device)
        self.optimizer = optim.Adam(self.actor.parameters(), lr)

        # Reference model is frozen and used for KL penalty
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

        self.best_avg_reward = -float('inf') 
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.n_prompt_valid: int = n_prompts_valid

        # GDPO Configuration: Pre-process weights
        if not reward_weights:
            raise ValueError("GDPO requires 'reward_weights' to be a non-empty dictionary.")
            
        self.reward_weights_map = reward_weights
        # Sort keys to ensure consistent column ordering in tensors
        self.reward_keys = self.reward_weights_map.keys()
        
        # Create a tensor for weights: Shape (Num_Rewards, )
        self.reward_weights_tensor = torch.tensor(
            [self.reward_weights_map[k] for k in self.reward_keys], 
            dtype=torch.float32, device=self.device
        )

    def log_metrics(
            self, total_loss: float, 
            surrogate_loss: float, mean_kl_divergence: float,
            entropy: float, perplexity: float):
        print(
            f"| Total Loss:{total_loss:.4f} "
            f"| Actor Loss:{surrogate_loss:.4f} | KL Div:{mean_kl_divergence:.4f} "
            f"| Entropy:{entropy:.4f} | Perplexity:{perplexity:.4f}"
        )
        
    def _batch_step_sampling(
            self, model: GPTModel, inputs: Dict[str, torch.Tensor], 
            cache: KVCache) -> Tuple[torch.Tensor, torch.Tensor, KVCache]:
        """
        Performs a single autoregressive step.
        """
        model.eval()
        inputs["input_ids"] = inputs["input_ids"].to(device=self.device)
        
        with torch.no_grad():
            logits, next_cache = model(**inputs, past_key_values=cache, use_cache=True) 
        
        # Take the logits of the last token: (B, Vocab)
        logits_t = logits[:, -1, :]
        dist = Categorical(logits=logits_t)
        
        # Sample next token
        actions = model._sample_next_token(logits_t, temperature=1.0, top_k=50).squeeze(dim=-1)
        
        # Calculate the log probability of the sampled actions
        log_probs = dist.log_prob(actions)
        
        return actions, log_probs, next_cache
    
    @torch.no_grad()
    def rollout(
            self, env: LlmProteinEnv, prompts: List[str]) -> Tuple[BufferType, Dict[str, float]]:
        """
        Collects data by running policies on prompts and applies GDPO.
        
        Returns:
            - buffer: The collected training data.
            - metrics: A dictionary containing 'avg_reward' (weighted total) 
                       and averages for each individual component (e.g., 'format', 'fitness').
        """
        all_buffer_data: BufferType = []
        
        # Accumulators
        total_weighted_rewards = 0.0
        total_samples = 0
        # Initialize accumulators for each reward component
        component_sums = {k: 0.0 for k in self.reward_keys}
        
        iterator = range(0, len(prompts), self.rollout_batch_size)
        
        for i in tqdm(iterator, desc="Rollout (GDPO)...", leave=False):
            batch_prompts_raw = prompts[i : i+self.rollout_batch_size]
            current_bs = len(batch_prompts_raw)
            
            # Expand prompts
            expanded_prompts = []
            for p in batch_prompts_raw:
                expanded_prompts.extend([p] * self.n_rollout)
            
            inputs = self.tokenizer.batch_encode(
                sequences=expanded_prompts, add_special_tokens=False, return_tensors="pt")
            
            initial_input_ids = inputs["input_ids"].to(self.device)
            initial_attn_mask = inputs["attention_mask"].to(self.device)
            
            B_total, L_prompt = initial_input_ids.shape
            prompt_lengths = torch.full((B_total, ), L_prompt, dtype=torch.long, device=self.device)
            
            current_ids = env.reset(initial_input_ids)
            done_scalar = False
            log_probs_list: List[torch.Tensor] = []
            
            # --- Generation Loop ---
            logits_prompt, cache = self.actor.forward(
                input_ids=initial_input_ids, attention_mask=initial_attn_mask, use_cache=True 
            )
            logits_t = logits_prompt[:, -1, :]
            dist = Categorical(logits=logits_t)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            log_probs_list.append(log_prob)
            
            current_ids, instant_reward, done_scalar, info = env.step(action)
            
            while not done_scalar and current_ids.size(1) < self.max_seq_len:
                step_input_ids = action.unsqueeze(1).to(self.device)
                action, log_prob, cache = self._batch_step_sampling(
                    model=self.actor, inputs={"input_ids": step_input_ids}, cache=cache)
                
                is_done_tensor = env.is_done
                log_prob = log_prob.masked_fill(is_done_tensor, 0.0)
                action = action.masked_fill(is_done_tensor, self.tokenizer.pad_id)
                log_probs_list.append(log_prob)
                current_ids, instant_reward, done_scalar, info = env.step(action)
            
            # --- Reward Parsing ---
            if not isinstance(instant_reward, dict):
                 raise TypeError(f"GDPO expects dict rewards, got {type(instant_reward)}")

            # Parse dict -> Tensor (B_total, Num_Rewards)
            reward_columns = []
            for key in self.reward_keys:
                if key not in instant_reward:
                    raise KeyError(f"Reward key '{key}' missing from environment return.")
                vals = instant_reward[key]
                col_tensor = torch.tensor(vals, dtype=torch.float32, device=self.device)
                reward_columns.append(col_tensor)
            
            rewards_per_func = torch.stack(reward_columns, dim=1)
            
            # --- GDPO Logic ---
            rewards_per_func_filter = torch.nan_to_num(rewards_per_func)
            all_reward_advantage = []
            
            for r_idx in range(len(self.reward_keys)):
                reward_i = rewards_per_func_filter[:, r_idx]
                reward_i_grouped = reward_i.view(current_bs, self.n_rollout)
                
                mean_grouped = reward_i_grouped.mean(dim=1, keepdim=True)
                std_grouped = reward_i_grouped.std(dim=1, keepdim=True)
                
                mean_expanded = mean_grouped.expand_as(reward_i_grouped)
                std_expanded = std_grouped.expand_as(reward_i_grouped)
                
                adv_i = (reward_i_grouped - mean_expanded) / (std_expanded + 1e-4)
                all_reward_advantage.append(adv_i.reshape(-1))

            combined_reward_advantage = torch.stack(all_reward_advantage, dim=1)
            
            pre_bn_advantages = (
                combined_reward_advantage * self.reward_weights_tensor.unsqueeze(0)
            ).nansum(dim=1)

            bn_advantages_mean = pre_bn_advantages.mean()
            bn_advantages_std = pre_bn_advantages.std()
            final_advantages = (pre_bn_advantages - bn_advantages_mean) / (bn_advantages_std + 1e-4)
            
            # --- Metrics Tracking ---
            # 1. Calculate Weighted Sum for total score
            weighted_raw_rewards = (
                rewards_per_func_filter * self.reward_weights_tensor.unsqueeze(0)
            ).sum(dim=1)
            total_weighted_rewards += weighted_raw_rewards.sum().item()
            
            # 2. Accumulate component raw scores
            for r_idx, key in enumerate(self.reward_keys):
                # rewards_per_func_filter[:, r_idx] is the column for this key
                component_sums[key] += rewards_per_func_filter[:, r_idx].sum().item()

            total_samples += B_total
            
            # Prepare Buffer
            all_log_probs_b_t = torch.stack(log_probs_list, dim=0).transpose(0, 1)
            final_ids_b_l = env._encode_state()
            
            cpu_final_ids = final_ids_b_l.cpu()
            cpu_log_probs = all_log_probs_b_t.cpu()
            cpu_advantages = final_advantages.cpu()
            cpu_prompt_lens = prompt_lengths.cpu()
            
            for idx in range(B_total):
                all_buffer_data.append((
                    cpu_final_ids[idx],
                    cpu_log_probs[idx],
                    cpu_advantages[idx],
                    cpu_prompt_lens[idx]
                ))
            
            del initial_input_ids, initial_attn_mask, cache, logits_prompt
            del current_ids, log_probs_list, final_ids_b_l, final_advantages

        # --- Compute Final Metrics ---
        metrics = {}
        if total_samples > 0:
            metrics["avg_reward"] = total_weighted_rewards / total_samples
            for key in self.reward_keys:
                metrics[key] = component_sums[key] / total_samples
        else:
            metrics["avg_reward"] = 0.0
            for key in self.reward_keys:
                metrics[key] = 0.0
                
        return all_buffer_data, metrics

    def optimize(self, buffer: BufferType) -> Tuple[float, Dict[str, float]]:
        """
        Performs optimization on the collected buffer.
        Returns:
            - avg_loss: average loss over all batches
            - metrics: dictionary containing additional training metrics
        """
        if not buffer:
            return 0.0, {}
            
        final_ids_list, old_log_probs_list, advantages_list, prompt_lens_list = zip(*buffer)
        
        input_ids_padded = pad_sequence(
            final_ids_list, batch_first=True, 
            padding_value=self.tokenizer.pad_id, padding_side='right')
        
        old_log_probs_padded = pad_sequence(
            old_log_probs_list, batch_first=True,
            padding_value=0.0, padding_side='right')
            
        advantages = torch.stack(advantages_list)
        prompt_lengths = torch.stack(prompt_lens_list)
        
        dataset = TensorDataset(
            input_ids_padded, old_log_probs_padded, advantages, prompt_lengths)
        dataloader = DataLoader(dataset, batch_size=self.mini_batch_size, shuffle=True)
        
        self.actor.train()
        
        # Lists to collect metrics over batches
        total_loss_list = []
        total_surrogate_loss_list = []
        total_kl_list = []
        total_entropy_list = []
        total_perplexity_list = []
        total_ratio_list = []
        total_clipped_ratio_count = 0
        total_valid_tokens_overall = 0
        
        for epoch in range(self.grpo_epochs):
            for batch in dataloader:
                input_ids, old_log_probs, advantages_batch, prompt_len_batch = [
                    t.to(self.device) for t in batch
                ]
                
                B_batch, L_total = input_ids.shape
                targets = input_ids[:, 1:].contiguous()
                inputs_actor = input_ids[:, :-1].contiguous()
                
                # Forward Pass: Current Model
                logits_new, _ = self.actor(
                    input_ids=inputs_actor, attention_mask=None, use_cache=False)
                
                # Forward Pass: Reference Model
                with torch.no_grad():
                    logits_ref, _ = self.ref_model(
                        input_ids=inputs_actor, attention_mask=None, use_cache=False)
                
                # Masking
                non_pad_mask = (targets != self.tokenizer.pad_id)
                sequence_indices = torch.arange(L_total-1, device=self.device).unsqueeze(0).expand(B_batch, -1)
                non_prompt_mask = (sequence_indices >= (prompt_len_batch.unsqueeze(1) - 1))
                final_mask = non_pad_mask & non_prompt_mask
                
                # Log Probs
                log_probs_new_all = F.log_softmax(logits_new, dim=-1)
                token_logp_new = log_probs_new_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                
                log_probs_ref_all = F.log_softmax(logits_ref, dim=-1)
                token_logp_ref = log_probs_ref_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                
                # Sum log probs for PPO ratio
                masked_token_logp_new = token_logp_new * final_mask.float()
                seq_logp_new = masked_token_logp_new.sum(dim=1)
                seq_logp_old = old_log_probs.sum(dim=1)
                
                ratio = torch.exp(seq_logp_new - seq_logp_old).clamp(1e-8, 1e8)
                
                # PPO Loss with GDPO Advantages
                surr1 = ratio * advantages_batch
                surr2 = torch.clamp(ratio, 1.0-self.clip_epsilon, 1.0+self.clip_epsilon) * advantages_batch
                surrogate_loss = -torch.min(surr1, surr2).mean()

                # KL Penalty
                log_ratio_kl = token_logp_ref - token_logp_new
                token_kl = (torch.exp(log_ratio_kl) - log_ratio_kl - 1.0)
                
                masked_kl = token_kl * final_mask.float()
                total_valid_tokens = final_mask.float().sum()
                mean_kl_divergence = masked_kl.sum() / total_valid_tokens.clamp(min=1e-8)
                
                kl_penalty = self.kl_beta * mean_kl_divergence
                
                total_loss = surrogate_loss + kl_penalty
                
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.optimizer.step()
                
                # Collect metrics
                total_loss_list.append(total_loss.item())
                total_surrogate_loss_list.append(surrogate_loss.item())
                total_kl_list.append(mean_kl_divergence.item())
                
                with torch.no_grad():
                    # Entropy and Perplexity
                    neg_log_lik = -masked_token_logp_new.sum() / total_valid_tokens.clamp(min=1e-8)
                    perplexity = torch.exp(neg_log_lik)
                    probs_new = torch.exp(log_probs_new_all)
                    entropy = -(probs_new * log_probs_new_all).sum(dim=-1)
                    mean_entropy = (entropy * final_mask.float()).sum() / total_valid_tokens.clamp(min=1e-8)
                    
                    total_entropy_list.append(mean_entropy.item())
                    total_perplexity_list.append(perplexity.item())
                    
                    # Ratio stats
                    mean_ratio = ratio.mean().item()
                    total_ratio_list.append(mean_ratio)
                    clipped = (ratio < 1.0 - self.clip_epsilon) | (ratio > 1.0 + self.clip_epsilon)
                    total_clipped_ratio_count += clipped.sum().item()
                    total_valid_tokens_overall += B_batch  # approximate count for clip fraction
                    
                    # Print metrics
                    self.log_metrics(
                        total_loss.detach(), surrogate_loss.detach(),
                        mean_kl_divergence.detach(), mean_entropy, perplexity
                    )
        
        # Compute averages
        n_batches = len(total_loss_list)
        avg_loss = sum(total_loss_list) / n_batches if n_batches else 0.0
        avg_surrogate = sum(total_surrogate_loss_list) / n_batches if n_batches else 0.0
        avg_kl = sum(total_kl_list) / n_batches if n_batches else 0.0
        avg_entropy = sum(total_entropy_list) / n_batches if n_batches else 0.0
        avg_perplexity = sum(total_perplexity_list) / n_batches if n_batches else 0.0
        avg_ratio = sum(total_ratio_list) / n_batches if n_batches else 0.0
        clip_fraction = total_clipped_ratio_count / total_valid_tokens_overall if total_valid_tokens_overall else 0.0
        
        metrics = {
            "avg_loss": avg_loss,
            "avg_surrogate_loss": avg_surrogate,
            "avg_kl_divergence": avg_kl,
            "avg_entropy": avg_entropy,
            "avg_perplexity": avg_perplexity,
            "avg_ratio": avg_ratio,
            "ratio_clip_fraction": clip_fraction,
        }
        
        return avg_loss, metrics

    @torch.no_grad()
    def validate(
        self, env: LlmProteinEnv, prompts: List[str]) -> float:
        """
        Validates the model using efficient generation.
        Handles Dict[str, List[float]] reward return for weighted scoring.
        """
        self.actor.eval()
        all_weighted_rewards = []
        val_batch_size = self.rollout_batch_size 
        
        for i in tqdm(range(0, len(prompts), val_batch_size), desc="Validation"):
            batch_prompts = prompts[i : i+val_batch_size]
            
            val_prompts_expanded = []
            for p in batch_prompts:
                val_prompts_expanded.extend([p] * self.n_rollout)

            inputs = self.tokenizer.batch_encode(
                sequences=val_prompts_expanded, add_special_tokens=False, return_tensors="pt")
            
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)
            
            output_ids = self.actor.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=self.max_seq_len,
                pad_token_id=self.tokenizer.pad_id,
                eos_token_id=self.tokenizer.pad_id,
                top_k=50,
                temperature=1.0
            )
            
            seqs: list[str] = self.tokenizer.batch_decode(
                sequences_ids=output_ids.tolist(), skip_special_tokens=True)
            
            # rewards_dict: Dict[str, List[float]]
            rewards_dict = env.reward_fn(seqs)
            
            # Compute weighted sum for each sequence in the batch
            # Total sequences in this batch
            current_batch_total = len(seqs)
            
            # Initialize sum with zeros
            batch_weighted_sums = [0.0] * current_batch_total
            
            for key, weight in self.reward_weights_map.items():
                if key in rewards_dict:
                    values = rewards_dict[key] # List[float]
                    for idx, val in enumerate(values):
                        batch_weighted_sums[idx] += val * weight
                        
            all_weighted_rewards.extend(batch_weighted_sums)

        avg_reward = sum(all_weighted_rewards) / len(all_weighted_rewards) if all_weighted_rewards else 0.0
        return avg_reward
    
    def train(
        self, env: LlmProteinEnv, all_prompts: list[str],
        num_iterations: int, 
        train_prompt_sample_size: int = 512,
        validate_freq: int = 5
    ):
        print(f"--- GDPO Training Started ---")
        print(f"Total Iterations: {num_iterations}")
        print(f"Sample Pool Size: {train_prompt_sample_size}")
        print(f"Rollout Micro-Batch: {self.rollout_batch_size}")
        print(f"Reward Weights: {self.reward_weights_map}")
        
        for iteration in range(1, num_iterations+1):
            print(f"\n======== Iteration {iteration}/{num_iterations} ========")
            
            # Sample Prompts
            current_prompts = list(all_prompts)
            if len(current_prompts) > train_prompt_sample_size:
                current_prompts = random.sample(current_prompts, train_prompt_sample_size)
            random.shuffle(current_prompts)
            
            print(f"-> Collecting data for {len(current_prompts)} prompts...")
            # Rollout with GDPO
            # 接收 metrics 字典
            buffer_data, metrics = self.rollout(env, current_prompts)
            
            # 格式化打印 metrics
            metric_str = f"Avg Weighted Reward: {metrics['avg_reward']:.4f}"
            detail_str = " | ".join([f"{k}: {metrics[k]:.4f}" for k in self.reward_keys])
            print(f"<- Collection Complete. Buffer Size: {len(buffer_data)}.")
            print(f"   {metric_str} | Details: [{detail_str}]")
            
            # Optimize
            print("-> Optimizing...")
            avg_loss, opt_metrics = self.optimize(buffer_data)
            print(f"<- Optimization Complete. Loss: {avg_loss:.4f}")
            
            # ========== 记录训练指标到 swanlab ==========
            try:
                import swanlab
                # 构造日志数据
                log_data = {
                    "train/avg_weighted_reward": metrics['avg_reward'],
                    "train/avg_loss": avg_loss,
                    "iteration": iteration,
                }
                # 添加优化指标
                for k, v in opt_metrics.items():
                    log_data[f"train/{k}"] = v
                # 添加奖励分量
                for k in self.reward_keys:
                    log_data[f"train/{k}"] = metrics[k]
                swanlab.log(log_data, step=iteration)
            except Exception as e:
                print(f"[swanlab] Failed to log training metrics: {e}")
            # ===========================================
            
            # Validation
            if iteration % validate_freq == 0:
                print(f"== Validating... ==")
                val_subset = random.choices(all_prompts, k=self.n_prompt_valid) if len(all_prompts) > self.n_prompt_valid else all_prompts
                val_reward = self.validate(env, val_subset)
                print(f"== Validation Weighted Reward: {val_reward:.4f} ==")
                
                # ========== 记录验证指标 ==========
                try:
                    import swanlab
                    swanlab.log({"validation/avg_weighted_reward": val_reward}, step=iteration)
                except Exception as e:
                    print(f"[swanlab] Failed to log validation metrics: {e}")
                # =======================================
                
                if val_reward > self.best_avg_reward:
                    print(f"New Best! {val_reward:.4f} > {self.best_avg_reward:.4f}")
                    self.best_avg_reward = val_reward
                    save_path = self.save_dir / f"iter_{iteration}_reward_{val_reward:.4f}.pth"
                    torch.save(self.actor.state_dict(), save_path)
                    
        print("--- Training Finished ---")