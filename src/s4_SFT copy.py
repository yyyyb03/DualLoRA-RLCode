import os
import math
import json
import logging
import sys
from datetime import datetime
from typing import Dict, List, Any

import torch
import torch.nn as nn
from transformers import Trainer, TrainingArguments, TrainerCallback
import pandas as pd
from pathlib import Path

# 1. 环境配置
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 自定义模型路径
sys.path.append("/home/yyb/python_code/RLCode")
from GPTModel.GPT_yyb import GPTModel, GPTConfig
from GPTModel.tokenizer import AminoAcidTokenizer

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# 2. 回调函数：计算困惑度 (Perplexity)
class PerplexityCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            # 处理训练 Loss
            if "loss" in logs:
                try:
                    ppl = math.exp(logs["loss"])
                    logs["train_perplexity"] = round(ppl, 2)
                except OverflowError:
                    logs["train_perplexity"] = float("inf")
            # 处理验证 Loss (eval_loss)
            if "eval_loss" in logs:
                try:
                    ppl = math.exp(logs["eval_loss"])
                    logs["val_perplexity"] = round(ppl, 2)
                except OverflowError:
                    logs["val_perplexity"] = float("inf")

# 3. 数据集与整理器
class AAVDataset(torch.utils.data.Dataset):
    """适配 AAV 序列的 Dataset"""
    def __init__(self, seqs: list[str], tokenizer, max_len):
        self.seqs = seqs
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.seqs)
    
    def __getitem__(self, idx):
        item = self.seqs[idx]
        tokenized = self.tokenizer.encode(item, add_special_tokens=True)
        if len(tokenized) > self.max_len:
            tokenized = tokenized[:self.max_len]
        return {"input_ids": tokenized}

class ProteinDataCollator:
    def __init__(self, tokenizer: AminoAcidTokenizer, max_len: int):
        self.pad_token_id = tokenizer.pad_id
        self.max_len = max_len

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch_input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features if f]
        padded_input_ids = torch.nn.utils.rnn.pad_sequence(
            batch_input_ids, batch_first=True, padding_value=self.pad_token_id
        )
        if padded_input_ids.size(1) > self.max_len:
            padded_input_ids = padded_input_ids[:, :self.max_len]

        attention_mask = (padded_input_ids != self.pad_token_id).bool()
        labels = padded_input_ids.clone()
        labels[labels == self.pad_token_id] = -100 

        return {
            "input_ids": padded_input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

# 4. 模型包装器
class GPTForCausalLMWrapper(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.model = GPTModel(config)
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        self.tie_weights()

    def tie_weights(self):
        self.model.lm_head.weight = self.model.transformer.wte.weight

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        logits, _ = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        loss = None
        if labels is not None:
            # Causal LM Shift
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = self.loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return {"loss": loss, "logits": logits}

if __name__ == "__main__":
    # --- 路径配置 ---
    TRAIN_CSV = "./alpl_train.csv"
    VAL_CSV = "./alpl_val.csv"
    
    VOCAB_PATH = "./GPTModel/vocab.json"
    CONFIG_PATH = "./GPT_800M/model_config.json"
    WEIGHTS_PATH = "./GPT_800M/pytorch_gpt_800M.bin"
    
    # 加载序列
    train_seqs = pd.read_csv(TRAIN_CSV)["AA_sequence"].dropna().to_list()
    val_seqs = pd.read_csv(VAL_CSV)["AA_sequence"].dropna().to_list()
    logger.info(f"Loaded {len(train_seqs)} train sequences and {len(val_seqs)} val sequences.")

    # --- 模型与 Tokenizer 初始化 ---
    with open(CONFIG_PATH, "r") as f:
        config_dict = json.load(f)
    config = GPTConfig(**config_dict)
    # 根据 AAV 序列长度适当调整，如果 AAV 较短可维持原样或缩小
    config.max_position_embeddings = 100
    tokenizer = AminoAcidTokenizer(VOCAB_PATH)

    model_wrapper = GPTForCausalLMWrapper(config)
    logger.info(f"Loading pre-trained weights from {WEIGHTS_PATH}...")
    pretrained_weights = torch.load(WEIGHTS_PATH, map_location="cpu")
    model_wrapper.model.load_state_dict(pretrained_weights)

    # --- 准备 Dataset ---
    train_dataset = AAVDataset(seqs=train_seqs, tokenizer=tokenizer, max_len=config.max_seq_len)
    val_dataset = AAVDataset(seqs=val_seqs, tokenizer=tokenizer, max_len=config.max_seq_len)
    collator = ProteinDataCollator(tokenizer, config.max_seq_len)

    # --- 实验目录设置 ---
    exp_name = f"AAV_Design_FT-{datetime.now().strftime('%Y%m%d_%H%M')}"
    output_dir = os.path.join("tasks/design_AAV/result/exps", exp_name)
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "model_config.json"), "w") as f:
        json.dump(config_dict, f, indent=4)

    # --- 训练参数 ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        # overwrite_output_dir=True,
        run_name=exp_name,
        per_device_train_batch_size=32,    # 根据显存调整
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=4,
        max_steps=800,  #200                  # 微调步数，根据 AAV 数据量可调
        learning_rate=5e-6,               # AAV 微调通常建议更小的 LR
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        tf32=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=40,                     # 每 40 步验证一次
        save_strategy="steps",
        save_steps=40,
        save_total_limit=3,
        report_to="none",                  # 如果不使用 wandb，设为 none
        dataloader_num_workers=4,
        load_best_model_at_end=True,       # 训练结束加载最优模型
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_safetensors=False,
    )

    # --- 初始化 Trainer ---
    trainer = Trainer(
        model=model_wrapper,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,          # 传入验证集
        data_collator=collator,
        callbacks=[PerplexityCallback]
    )

    # --- 开始训练 ---
    logger.info("Starting AAV fine-tuning on GPU 0...")
    trainer.train()
    
    # 保存结果
    final_path = os.path.join(output_dir, "final_ALPL_4epoch_aav_model")
    trainer.save_model(final_path)
    logger.info(f"Fine-tuning complete. Best model saved to {final_path}")