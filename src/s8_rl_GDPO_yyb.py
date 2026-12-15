import sys
import os
import json
import math
import torch
from pathlib import Path
from typing import List, Dict, Any
import swanlab

# ==================== 日志重定向 ====================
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
# ============================================================================

sys.path.append("/home/yyb/python_code/RLCode")
from DualLoRA_inference_code.inference import GaussianRankScaler
from GPTModel.tokenizer import AminoAcidTokenizer
from GPTModel.GPT_yyb import GPTConfig, GPTModel
from scripts.rl_trainer.gdpo_trainer_yyb1 import GDPOAgent, LlmProteinEnv
from src.s7_reward_func import AAVRewardEvaluator

exp_name: str = "mtfr1_1.25_diversity1_brain2_inbatch1_novel1" 
log_path: str = "tasks/design_AAV/result/exps"
exp_path: Path = Path(log_path).joinpath(exp_name)
exp_path.mkdir(parents=True, exist_ok=True)

log_file = exp_path / "log.txt"
tee = Tee(log_file, mode='w')
print(f"[{exp_name}] Logging to {log_file}")

initial_checkpoint_path: str = "./exps/SFT/final_aav_model/pytorch_model.bin" 
config_path: Path = Path(initial_checkpoint_path).parent.joinpath("model_config.json")
prompt_file_path: str = "./aav_prompts.json"
DEVICE: str = "cuda:0"

print(f"[{exp_name}] Initializing Experiment in: {exp_path}")

swanlab.init(
    project="AAV_RL_GDPO",
    experiment_name=exp_name,
    config={"exp_name": exp_name, "device": DEVICE},
    logdir=str(exp_path)
)

print("Loading Amino Acid Tokenizer...")
tokenizer_actor: AminoAcidTokenizer = AminoAcidTokenizer(vocab_path="./GPTModel/vocab.json")

print(f"Loading Actor config from: {config_path}")
with open(file=config_path, mode="r", encoding="utf-8") as file:
    config_dict: dict = json.load(file)

config: GPTConfig = GPTConfig.from_dict(config_dict)
with open(exp_path.joinpath("model_config.json"), 'w') as f: 
    json.dump(config_dict, f, indent=4)

def load_model(model_config: GPTConfig, checkpoint_path: str) -> GPTModel:
    model = GPTModel(model_config)
    checkpoint: dict = torch.load(f=checkpoint_path, map_location="cpu")
    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    if list(checkpoint.keys())[0].startswith("model."):
        new_state_dict = {key.replace("model.", "", 1): value for key, value in checkpoint.items()}
        checkpoint = new_state_dict
    model.load_state_dict(state_dict=checkpoint, strict=True) 
    return model

print("Initializing Actor Model (Base SFT)...")
actor_model: GPTModel = load_model(model_config=config, checkpoint_path=initial_checkpoint_path)

print("Loading AAV Reward Evaluator...")
aav_evaluator: AAVRewardEvaluator = AAVRewardEvaluator(
    checkpoint_dir="./DualLoRA_inference_code/model_checkpoints/Dual_LoRA_650M_hufc-batchemb32-decoupling2", 
    device=DEVICE,
    train_csv_path="./temp.csv"
)

def soft_clip_reward(r: float, max_abs: float = 3.0) -> float:
    return max_abs * math.tanh(r / max_abs)

def calculate_gdpo_reward(sequences: List[str]) -> Dict[str, List[float]]:
    # 获取所有生物学和距离评估的 Reward
    rewards: Dict[str, List[float]] = aav_evaluator(sequences)
    
    keys_to_scale = ['htfr1_specificity', 'mtfr1_specificity', 'de_liver', 'transduction']
    for key in keys_to_scale:
        if key in rewards:
            rewards[key] = [soft_clip_reward(s / 10.0, max_abs=2.5) for s in rewards[key]]
    
    # =================================================================
    # [✅ 修复点 1：加回 Diversity 奖励，并使用强力的 Batch-Level 惩罚机制]
    # =================================================================
    inbatch_diversity_rewards = []
    seen_in_batch = set()
    dup_count = 0
    
    for seq in sequences:
        if seq not in seen_in_batch:
            seen_in_batch.add(seq)
            inbatch_diversity_rewards.append(1.0)    # 首次出现，给奖励
        else:
            inbatch_diversity_rewards.append(-1.0)   # 重复出现，强力惩罚 (-1.0 而不是 0.0)
            dup_count += 1
            
    rewards['inbatch_diversity'] = inbatch_diversity_rewards
    seen_sequences = set()
    diversity_rewards = []
    for seq in sequences:
        if seq not in seen_sequences:
            seen_sequences.add(seq)
            diversity_rewards.append(1.0)
        else:
            diversity_rewards.append(0.0)
    rewards['diversity'] = diversity_rewards

    # =================================================================

    if rewards.get('format_reward') and any(rewards['format_reward']):
        valid_mask = [r == 1.0 for r in rewards['format_reward']]
        valid_count = sum(valid_mask)
        
        if valid_count > 0:
            stats = {}
            for key in ['wt_edit_dist', 'train_novelty_dist', 'htfr1_specificity', 'mtfr1_specificity', 'diversity', 'inbatch_diversity']:
                if key in rewards:
                    valid_vals = [rewards[key][i] for i in range(len(sequences)) if valid_mask[i]]
                    if valid_vals:
                        stats[f'{key}_mean'] = sum(valid_vals) / len(valid_vals)
                        stats[f'{key}_std'] = (sum((x - stats[f'{key}_mean'])**2 for x in valid_vals) / len(valid_vals)) ** 0.5
                        stats[f'{key}_min'] = min(valid_vals)
                        stats[f'{key}_max'] = max(valid_vals)
                        
            swanlab.log({
                "reward_stats/valid_seq_count": valid_count,
                "reward_stats/format_rate": valid_count / len(sequences),
                "reward_stats/batch_duplicates": dup_count,  # 记录重复数量，监控坍缩情况
                **{f"rewards/{k}": v for k, v in stats.items()}
            }, step=None)
            
            print(f"[Reward Stats] Valid: {valid_count}/{len(sequences)} | Dups: {dup_count} | "
                  f"novelty: {stats.get('train_novelty_dist_mean', 0):.3f} | "
                  f"diversity: {stats.get('diversity_mean', 0):.3f}")
    
    return rewards

# [✅ 修复点 2：下调 novelty 权重，加上 diversity 权重]
reward_weights_config: Dict[str, float] = {
    "format_reward": 1.0,
    "htfr1_specificity": 1.0,
    "mtfr1_specificity": 1.25,
    "de_liver": 1.0,
    "transduction": 2.0,
    # "wt_edit_dist": 0.0,
    "train_novelty_dist": 1,  # [降低] 从 1.5 降到 0.8，避免其主导奖励引发 Hacker 行为
    "inbatch_diversity": 1,           
    "diversity":1,# [新增] 加回 diversity，权重为 1.0
}

print("Initializing GDPO RL Environment...")
env: LlmProteinEnv = LlmProteinEnv(
    tokenizer=tokenizer_actor, 
    max_seq_len=64,
    reward_fn=calculate_gdpo_reward,
)

gdpo_config: Dict[str, Any] = {
    "actor_critic_model": actor_model,
    "max_seq_len": 64,
    "tokenizer": tokenizer_actor,
    "save_dir": str(exp_path),
    "reward_weights": reward_weights_config,
    "lr": 1e-6,              
    "clip_epsilon": 0.15,    
    "kl_beta": 0.05,         
    "n_rollout": 64,
    "device": DEVICE,
    "grpo_epochs": 1, 
    "mini_batch_size": 256,
    "rollout_batch_size": 1,
    "n_prompts_valid": 4,   
    # "top_p": 0.95,
}

swanlab.config.update({
    "reward_weights": reward_weights_config,
    "gdpo_config": gdpo_config,
    "num_iterations": 1536,
    "validate_freq": 5,
    "train_prompt_sample_size": 6,
})

print("Initializing GDPO Agent...")
agent: GDPOAgent = GDPOAgent(**gdpo_config)

print(f"Loading Prompts from: {prompt_file_path}")
with open(prompt_file_path, 'r', encoding="utf-8") as f:
    prompts_list: List[Dict[str, str]] = json.load(f)

print("Starting GDPO Training Loop...")
agent.train(
    env=env, 
    all_prompts=prompts_list,
    num_iterations=700,
    validate_freq=5,
    train_prompt_sample_size=6 
)

print("GDPO Training Completed Successfully!")
swanlab.finish()
tee.close()