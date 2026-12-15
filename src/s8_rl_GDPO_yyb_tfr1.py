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

# ✅ 修改点 1：导入 TFR1 的 Reward Evaluator
from src.s7_reward_func_tfr1 import AAVRewardEvaluator
from GPTModel.tokenizer import AminoAcidTokenizer
from GPTModel.GPT_yyb import GPTConfig, GPTModel
from scripts.rl_trainer.gdpo_trainer_yyb1 import GDPOAgent, LlmProteinEnv

# ================= 全局配置 =================
# ✅ 修改点 2：TFR1 的目标长度为 41 和 48
TARGET_LENGTHS = [48]#[41] 

# ✅ 修改点 3：实验名称与日志路径
BASE_EXP_NAME = "GDPO_TFR1_Re_SFT_htfr1_2.5_mtfr1_2.5_brain_5.5"  #"GDPO_TFR1_Re_SFT_htfr1_1_mtfr1_1_brain_3.5_retrain1400iters"
LOG_PATH = "tasks/design_AAV/result/exps"
DEVICE = "cuda:0"
NUM_ITERATIONS = 700#1400
VALIDATE_FREQ = 5
PROMPT_SAMPLE_SIZE = 6

# ⚠️ 注意：以下路径需要您根据实际 TFR1 SFT 模型的路径进行修改
initial_checkpoint_path: str = "/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/pytorch_model.bin"
config_path: str = "/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/model_config.json"
# RLCode/tasks/design_AAV/result/exps/AAV_SFT_HomoSplit-20260727_1105/final_sft_model/pytorch_model.bin
# ✅ 修改点 4：TFR1 的 Prompts 文件 (请确保该文件存在)
prompt_file_path: str = "/home/yyb/python_code/RLCode/aav_prompts_588tfr1.json"

# ✅ 修复：新增 _cached_tokenizer 独立缓存
_cached_model = None
_cached_config = None
_cached_tokenizer = None

def soft_clip_reward(r: float, max_abs: float = 2.5) -> float:
    return max_abs * math.tanh(r / max_abs)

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

def get_actor_model():
    """✅ 修复：独立缓存 model/config/tokenizer 三个对象"""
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
        
    # ✅ 修复：直接返回缓存的 tokenizer，而非从 config 访问
    return _cached_model, _cached_tokenizer, _cached_config

print("="*60)
print("🚀 Starting Sequential GDPO Training for Lengths: {}".format(TARGET_LENGTHS))
print("="*60)

def shape_specificity(val: float, cap: float = 0.2, penalty_factor: float = 2.0) -> float:
    """
    对特异性奖励进行非线性整形：
    - 若值为负数，施加 penalty_factor 倍的惩罚，迫使其保持正值；
    - 若值在 0 到 cap 之间，保持原样，提供向上的引导梯度；
    - 若值超过 cap (0.2)，则直接截断（Cap）为 cap，消除进一步推高特异性的奖励信号。
    """
    if val < 0:
        return val * penalty_factor
    return min(val, cap)

for TARGET_LEN in TARGET_LENGTHS:
    exp_name = f"{BASE_EXP_NAME}_len{TARGET_LEN}"
    exp_path = Path(LOG_PATH).joinpath(exp_name)
    exp_path.mkdir(parents=True, exist_ok=True)
    
    log_file = exp_path / "log.txt"
    tee = Tee(log_file, mode='w')
    print(f"\n📦 [{exp_name}] Logging to {log_file}")

    swanlab.init(
        project="AAV_RL_GDPO_TFR1", # ✅ 修改 SwanLab 项目名
        experiment_name=exp_name,
        config={"exp_name": exp_name, "device": DEVICE, "target_len": TARGET_LEN},
        logdir=str(exp_path)
    )

    # ✅ 修复：正确解包返回的三个对象
    actor_model, tokenizer_actor, config = get_actor_model()

    with open(exp_path.joinpath("model_config.json"), 'w') as f: 
        json.dump(config.__dict__ if hasattr(config, '__dict__') else vars(config), f, indent=4)

    # ✅ 修改点 5：指向 TFR1 的 DualLoRA Checkpoint 目录
    inference_ckpt_dir = str(Path(__file__).resolve().parent.parent / "DualLoRA_inference_code" / 
                              "model_checkpoints" / "DualLoRA_650M_hufc-batchemb32-decoupling2-nooligotmac-oy-len70")

    print(f"Loading AAV Reward Evaluator (Len={TARGET_LEN})...")
    aav_evaluator = AAVRewardEvaluator(
        checkpoint_dir=inference_ckpt_dir, 
        device=DEVICE,
        train_csv_path="/home/yyb/python_code/RLCode/src/588_aa_sequences_for_sft.csv", # ✅ 使用您指定的 SFT 训练集
        target_len=TARGET_LEN
    )

    def calculate_gdpo_reward(sequences: List[str]) -> Dict[str, List[float]]:
        rewards = aav_evaluator(sequences)
        
        # 1. 正常的常规缩放（使特异性、转导等指标落入合理区间）
        keys_to_scale = ['htfr1_specificity', 'mtfr1_specificity', 'de_liver', 'transduction']
        for key in keys_to_scale:
            if key in rewards:
                rewards[key] = [soft_clip_reward(s / 10.0, max_abs=2.5) for s in rewards[key]]
        
        # 2. 🌟 核心修改：对缩放后的特异性值施加 0.2 的硬上限约束 🌟
        for key in ['htfr1_specificity', 'mtfr1_specificity']:
            if key in rewards:
                rewards[key] = [shape_specificity(s, cap=10, penalty_factor=5.0) for s in rewards[key]]
        

         # 2. 🌟 核心修改：对缩放后的特异性值施加 0.2 的硬上限约束 🌟
        for key in ['transduction']:
            if key in rewards:
                rewards[key] = [shape_specificity(s, cap=10, penalty_factor=3.0) for s in rewards[key]]

        # 以下部分保持不变
        if rewards.get('format_reward') and any(rewards['format_reward']):
            valid_mask = [r == 1.0 for r in rewards['format_reward']]
            valid_count = sum(valid_mask)
            dup_count = sum(1 for r in rewards['inbatch_diversity'] if r < 0)
            
            if valid_count > 0:
                stats = {}
                for key in ['htfr1_specificity', 'mtfr1_specificity', 'de_liver', 'transduction', 'train_novelty_dist', 'diversity', 'inbatch_diversity']:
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
                     "reward_stats/batch_duplicates": dup_count,
                     **{f"rewards/{k}": v for k, v in stats.items()}
                }, step=None)
                
                print(f"[Reward Stats] Valid: {valid_count}/{len(sequences)} | Dups: {dup_count} | "
                      f"htfr1: {stats.get('htfr1_specificity_mean', 0):.3f}±{stats.get('htfr1_specificity_std', 0):.3f} | "
                      f"mtfr1: {stats.get('mtfr1_specificity_mean', 0):.3f}±{stats.get('mtfr1_specificity_std', 0):.3f} | "
                      f"transduction: {stats.get('transduction_mean', 0):.3f}±{stats.get('transduction_std', 0):.3f} | "
                      f"novelty: {stats.get('train_novelty_dist_mean', 0):.3f} | "
                      f"diversity: {stats.get('diversity_mean', 0):.3f}")
        
        return rewards

    # ✅ 修改点 8：Reward 权重配置 (加入了 mtfr1_specificity)
    reward_weights_config: Dict[str, float] = {
        "format_reward": 1.0,
        "htfr1_specificity": 2.5,
        "mtfr1_specificity": 2.5,
        "de_liver": 1.0,
        "transduction": 5.5,
        "train_novelty_dist": 1.0,
        "inbatch_diversity": 1.0,           
        "diversity": 1.0,
    }

    print(f"Initializing GDPO RL Environment (Len={TARGET_LEN})...")
    env = LlmProteinEnv(
        tokenizer=tokenizer_actor, 
        max_seq_len=TARGET_LEN + 16,  # ✅ 修复：给 prompt 和 special token 留出空间
        reward_fn=calculate_gdpo_reward,
    )

    gdpo_config: Dict[str, Any] = {
        "actor_critic_model": actor_model,
        "max_seq_len": TARGET_LEN + 16, # ✅ 修复：保持一致的缓冲空间
        "tokenizer": tokenizer_actor,
        "save_dir": str(exp_path),
        "reward_weights": reward_weights_config,
        "lr": 1e-6,              
        "clip_epsilon": 0.15,    
        "kl_beta": 0.05,         # 原始值：0.05
        "n_rollout": 64,
        "device": DEVICE,
        "grpo_epochs": 1, 
        "mini_batch_size": 256,
        "rollout_batch_size": 1,
        "n_prompts_valid": 4,   
    }

    swanlab.config.update({
        "reward_weights": reward_weights_config,
        "gdpo_config": gdpo_config,
        "num_iterations": NUM_ITERATIONS,
        "validate_freq": VALIDATE_FREQ,
        "train_prompt_sample_size": PROMPT_SAMPLE_SIZE,
        "target_seq_len": TARGET_LEN
    })

    print(f"Initializing GDPO Agent (Len={TARGET_LEN})...")
    agent = GDPOAgent(**gdpo_config)

    print(f"Loading Prompts from: {prompt_file_path}")
    with open(prompt_file_path, 'r', encoding="utf-8") as f:
        prompts_list: List[Dict[str, str]] = json.load(f)

    print(f"▶️ Starting GDPO Training (Len={TARGET_LEN}) for {NUM_ITERATIONS} iters...")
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
    torch.cuda.empty_cache()

print("="*60)
print("🏁 ALL LENGTHS TRAINED SUCCESSFULLY!")
print("="*60)