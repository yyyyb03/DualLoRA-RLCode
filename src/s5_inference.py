import torch
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple, Literal

import sys
# Add project root to system path
sys.path.append("/home/yyb/python_code/RLCode")

from GPTModel.GPT_yyb import GPTModel, GPTConfig
import pandas as pd
from pathlib import Path
import json
from tqdm import tqdm

from GPTModel.tokenizer import AminoAcidTokenizer


def generate_nonduplicated_seqs(
    checkpoint_path: Path, 
    device: str,
    output_path: Path,
    n_seqs: int,
    batch_size: int = 128,
    prompt: str = "<BOS>",
):
    import gc, time
    from collections import defaultdict
    from pathlib import Path
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm
    import json
    # 1. Prepare Paths and Configuration
    checkpoint_path = Path(checkpoint_path)
    exp_dir = checkpoint_path.parent
    config_path = exp_dir / "model_config.json"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")

    # Load configuration
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    config = GPTConfig.from_dict(cfg_dict)

    # 2. Initialize Tokenizer and Model
    # Assuming the vocab path is relative or fixed as per project structure
    tokenizer = AminoAcidTokenizer(vocab_path="GPTModel/vocab.json") 
    model = GPTModel(config)

    # 3. Load Model Weights with RoPE Buffer Handling
    print(f"Loading weights from {checkpoint_path}...")
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    
    # Check if 'model_state_dict' wrapper exists (common in trainer checkpoints)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    # Remove freqs_cis buffers to avoid shape mismatch with the new precomputed buffers
    keys_to_remove = [k for k in state_dict.keys() if "freqs_cis" in k]
    for k in keys_to_remove:
        del state_dict[k]
    
    state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}

    # Load with strict=False because we removed the buffers
    load_result = model.load_state_dict(state_dict, strict=False)

    # 打印缺失的 Key (模型中有，但权重文件中没有的层)
    if load_result.missing_keys:
        print("\n### Missing Keys (这些层将保持随机初始化):")
        for key in load_result.missing_keys:
            print(f"  - {key}")
    else:
        print("\n### No missing keys. 所有层都成功匹配！")

    # 打印多余的 Key (权重文件中有，但模型中不需要的层)
    if load_result.unexpected_keys:
        print("\n### Unexpected Keys (权重文件中多余的层，已被忽略):")
        for key in load_result.unexpected_keys:
            print(f"  - {key}")
    else:
        model.to(device)
        model.eval()

    # 4. Tokenize Prompt
    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    
    # 5. Generation Loop
    unique_sequences = [None] * n_seqs  # 预分配避免动态扩容
    unique_count = 0
    hash_to_seqs = defaultdict(set)  # hash -> set of sequences
    
    pbar = tqdm(total=n_seqs, desc="Generating Unique Sequences")
    iteration_count = 0
    
    while unique_count < n_seqs:
        iteration_count += 1
        current_batch = min(batch_size, n_seqs - unique_count + 10)
        
        input_ids = prompt_tensor.repeat(current_batch, 1)
        attention_mask = torch.ones_like(input_ids).bool()

        # ✅ 严格推理模式
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=64,
                pad_token_id=tokenizer.pad_id,
                eos_token_id=tokenizer.eos_id,
                temperature=1.0,
                top_k=50
            )

        # ✅ 立即转移+清理，避免梯度历史
        output_ids = output_ids.cpu()
        generated_list = output_ids.tolist()
        decoded_seqs = tokenizer.batch_decode(generated_list)

        # ✅ 两级哈希去重（核心优化）
        for seq in decoded_seqs:
            if unique_count >= n_seqs:
                break
            seq_hash = hash(seq)
            
            if seq_hash not in hash_to_seqs:
                # 新hash，大概率唯一
                hash_to_seqs[seq_hash].add(seq)
                unique_sequences[unique_count] = seq
                unique_count += 1
            else:
                # hash冲突，小范围精确比较
                if seq not in hash_to_seqs[seq_hash]:
                    hash_to_seqs[seq_hash].add(seq)
                    unique_sequences[unique_count] = seq
                    unique_count += 1
        
        pbar.update(unique_count - pbar.n)
        
        # ✅ 定期清理：防止Python对象累积
        if iteration_count % 50 == 0:
            # 显式删除临时大对象
            del output_ids, generated_list, decoded_seqs, input_ids, attention_mask
            # 强制GC
            gc.collect()
            # 清理CUDA缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # 可选：打印性能统计
            if iteration_count % 200 == 0:
                allocated = torch.cuda.memory_allocated(device) / 1024**3 if torch.cuda.is_available() else 0
                print(f"[iter_{iteration_count}] Unique: {unique_count}/{n_seqs}, "
                      f"GPU: {allocated:.2f}GB, Speed: {pbar.format_dict['rate']:.2f}it/s")

    pbar.close()
    
    # ✅ 截取最终结果
    final_seqs = unique_sequences[:unique_count]
    df = pd.DataFrame({"AASeq": final_seqs})
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✅ Successfully generated {len(df)} unique sequences.")
    print(f"📁 Results saved to: {output_path}")
    
    # ✅ 最终清理
    del model, tokenizer, unique_sequences, hash_to_seqs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# --- Execution Block ---
# Note: Variables like check_point_path and out_path should be defined based on your environment
if __name__ == "__main__":
    # Example paths provided in your snippet
    #/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/AAV_Design_FT-20260417_1342/final_ALPL_4epoch_aav_model/pytorch_model.bin
    cp_path = Path("tasks/design_AAV/result/exps/AAV_Design_FT-20260417_1342/final_ALPL_4epoch_aav_model/pytorch_model.bin")
    save_path = cp_path.parent.joinpath("SFT2_42_10240_seqs.csv")
    
    generate_nonduplicated_seqs(
        checkpoint_path=cp_path,
        device="cuda:0",
        output_path=save_path,
        n_seqs=10240,#10240
        batch_size=16,
        prompt="<BOS>"
    )