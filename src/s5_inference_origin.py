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
    prompt: str = "<BOS>SAQ",
):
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
    unique_sequences = set()
    pbar = tqdm(total=n_seqs, desc="Generating Unique Sequences")

    while len(unique_sequences) < n_seqs:
        # Calculate current batch size to avoid over-generating significantly
        current_batch = min(batch_size, n_seqs - len(unique_sequences) + 10) # small buffer

        # Repeat prompt for batch
        input_ids = prompt_tensor.repeat(current_batch, 1)
        attention_mask = torch.ones_like(input_ids).bool()

        # Generate using model method
        # max_length includes prompt length + new tokens
        with torch.no_grad():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=60, # Adjust max_new_tokens as needed
                pad_token_id=tokenizer.pad_id,
                eos_token_id=tokenizer.eos_id,
                temperature=1.0,
                top_k=50
            )

        # Decode and add to set for deduplication
        generated_list = output_ids.tolist()
        decoded_seqs = tokenizer.batch_decode(generated_list)

        for seq in decoded_seqs:
            if seq not in unique_sequences:
                unique_sequences.add(seq)
                if len(unique_sequences) >= n_seqs:
                    break
        
        pbar.update(len(unique_sequences) - pbar.n)

    pbar.close()

    # 6. Save Results
    # Convert set to list and ensure exact count
    final_seqs = list(unique_sequences)[:n_seqs]
    df = pd.DataFrame({"AASeq": final_seqs})
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Successfully generated {len(df)} unique sequences.")
    print(f"Results saved to: {output_path}")

# --- Execution Block ---
# Note: Variables like check_point_path and out_path should be defined based on your environment
if __name__ == "__main__":
    # Example paths provided in your snippet
    cp_path = Path("tasks/design_AAV/result/exps/GDPO_TFR1_Re_SFT_htfr1_1.5_mtfr1_1.5_brain_6.25_len48/best_transduction_iter_420_transduction_mean_0.4109.pth")
    # cp_path = Path("exps/SFT/final_aav_model/pytorch_model.bin")
    #/home/yyb/python_code/RLCode/tasks/design_AAV/result/exps/GDPO_TFR1_Re_SFT_htfr1_2_mtfr1_2_brain_11.75_len48/best_transduction_iter_665_transduction_mean_0.2548.pth
    save_path = cp_path.parent.joinpath("GDPO_TFR1_Re_SFT_htfr1_1.5_mtfr1_1.5_brain_6.25_len48_best_transduction_iter_420_transduction_mean_0.4109_temp.csv")
    # save_path = cp_path.parent.joinpath("gen_seqs_original_588.csv")
    generate_nonduplicated_seqs(
        checkpoint_path=cp_path,
        device="cuda:0",
        output_path=save_path,
        n_seqs=15360,#10240
        batch_size=128,
        prompt="<BOS>"
    )