import sys
import os
import json
import torch
from pathlib import Path
from typing import List, Dict, Any
import swanlab

# ==================== 日志重定向（修复原Tee类的stdout恢复逻辑） ====================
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
        # 恢复原始 stdout
        if hasattr(sys, 'stdout'):
            sys.stdout = self.stdout
# ============================================================================

sys.path.append("/home/yyb/python_code/RLCode")
from DualLoRA_inference_code.inference import GaussianRankScaler
from GPTModel.tokenizer import AminoAcidTokenizer
from RLCode.GPTModel.GPT_yyb import GPTConfig, GPTModel
from scripts.rl_trainer.gdpo_trainer import GDPOAgent, LlmProteinEnv
from src.s7_reward_func import AAVRewardEvaluator

exp_name: str = "GDPO_AAV_Design_Finetuning_run_mtfr1_1.15_diversity1.1_novelty_v1" 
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

print("Loading AAV Reward Evaluator (ESM2 & Dual LoRA + Edit Dist)...")
aav_evaluator: AAVRewardEvaluator = AAVRewardEvaluator(
    checkpoint_dir="./DualLoRA_inference_code/model_checkpoints/Dual_LoRA_650M_hufc-batchemb32-decoupling2", 
    device=DEVICE,
    train_csv_path="./temp.csv"
)

def calculate_gdpo_reward(sequences: List[str]) -> Dict[str, List[float]]:
    """包装奖励函数，添加日志统计"""
    rewards: Dict[str, List[float]] = aav_evaluator(sequences)
    
    # 缩放关键奖励至 [0, ~1.2] 区间
    keys_to_scale = ['htfr1_specificity', 'mtfr1_specificity', 'de_liver', 'transduction']
    for key in keys_to_scale:
        if key in rewards:
            # 缩放但不截断：负奖励保留，正奖励压缩到 [0, 1.2]
            rewards[key] = [s / 10.0 for s in rewards[key]]
    
    # 📊 添加奖励统计日志（仅当有有效序列时）
    if rewards.get('format_reward') and any(rewards['format_reward']):
        valid_mask = [r == 1.0 for r in rewards['format_reward']]
        valid_count = sum(valid_mask)
        
        if valid_count > 0:
            # 提取有效序列的奖励用于统计
            stats = {}
            for key in ['wt_edit_dist', 'train_novelty_dist', 'htfr1_specificity', 'mtfr1_specificity']:
                if key in rewards:
                    valid_vals = [rewards[key][i] for i in range(len(sequences)) if valid_mask[i]]
                    if valid_vals:
                        stats[f'{key}_mean'] = sum(valid_vals) / len(valid_vals)
                        stats[f'{key}_std'] = (sum((x - stats[f'{key}_mean'])**2 for x in valid_vals) / len(valid_vals)) ** 0.5
                        stats[f'{key}_min'] = min(valid_vals)
                        stats[f'{key}_max'] = max(valid_vals)
                        
            # 🚀 同步到 SwanLab（在线监控）
            swanlab.log({
                "reward_stats/valid_seq_count": valid_count,
                "reward_stats/format_rate": valid_count / len(sequences),
                **{f"rewards/{k}": v for k, v in stats.items()}
            }, step=None)  # step=None 让 SwanLab 自动计数
            
            # 📝 本地日志输出（控制台 + 文件）
            print(f"[Reward Stats] Valid: {valid_count}/{len(sequences)} | "
                  f"wt_edit: {stats.get('wt_edit_dist_mean', 0):.3f}±{stats.get('wt_edit_dist_std', 0):.3f} | "
                  f"novelty: {stats.get('train_novelty_dist_mean', 0):.3f}±{stats.get('train_novelty_dist_std', 0):.3f}")
    
    return rewards

# ✅ 修复：移除已废弃的 'diversity'，新增奖励权重显式声明
reward_weights_config: Dict[str, float] = {
    "format_reward": 1.0,
    "htfr1_specificity": 1.0,
    "mtfr1_specificity": 1.15,
    "de_liver": 1.0,
    "transduction": 1.0,
    "wt_edit_dist": 0.0,          # 鼓励远离WT。
    "train_novelty_dist": 1.5,    # 鼓励跳脱训练集（原 diversity 替代项）
    # "diversity": 0.5,           # ❌ 已移除，避免 KeyError
}


print("Initializing GDPO RL Environment...")
env: LlmProteinEnv = LlmProteinEnv(
    tokenizer=tokenizer_actor, 
    max_seq_len=64,
    reward_fn=calculate_gdpo_reward
)

gdpo_config: Dict[str, Any] = {
    "actor_critic_model": actor_model,
    "max_seq_len": 64,
    "tokenizer": tokenizer_actor,
    "save_dir": str(exp_path),
    "reward_weights": reward_weights_config,
    "lr": 2e-6,  
    "clip_epsilon": 0.2,  
    "kl_beta": 0.01,  
    "n_rollout": 64,
    "device": DEVICE,
    "grpo_epochs": 1, 
    "mini_batch_size": 256,
    "rollout_batch_size": 1,
    "n_prompts_valid": 4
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
    num_iterations=1536,
    validate_freq=5,
    train_prompt_sample_size=6
)

print("GDPO Training Completed Successfully!")
swanlab.finish()
tee.close()