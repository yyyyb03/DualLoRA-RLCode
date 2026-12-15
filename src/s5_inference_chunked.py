import torch
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple, Literal
import sys
import gc
import time
from pathlib import Path
import json
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

# Add project root to system path
sys.path.append("/home/yyb/python_code/RLCode")

from RLCode.GPTModel.GPT_yyb import GPTModel, GPTConfig
from GPTModel.tokenizer import AminoAcidTokenizer


def generate_chunk_unique_seqs(
    model,
    tokenizer,
    device: str,
    prompt_tensor: torch.Tensor,
    chunk_size: int,
    batch_size: int,
    max_length: int,
    temperature: float,
    top_k: int,
    chunk_id: int,
) -> List[str]:
    """
    生成一个chunk的唯一序列（独立去重，不依赖全局状态）
    """
    unique_seqs = []
    seen_hashes = set()  # 仅本chunk有效，内存可控
    
    pbar_local = tqdm(total=chunk_size, desc=f"Chunk {chunk_id}", leave=False)
    
    while len(unique_seqs) < chunk_size:
        current_batch = min(batch_size, chunk_size - len(unique_seqs) + 8)
        
        input_ids = prompt_tensor.repeat(current_batch, 1)
        attention_mask = torch.ones_like(input_ids).bool()
        
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=max_length,
                pad_token_id=tokenizer.pad_id,
                eos_token_id=tokenizer.eos_id,
                temperature=temperature,
                top_k=top_k
            )
        
        # 立即转移到CPU，断开计算图
        output_ids = output_ids.cpu()
        generated_list = output_ids.tolist()
        decoded_seqs = tokenizer.batch_decode(generated_list)
        
        # 本chunk内两级哈希去重
        for seq in decoded_seqs:
            if len(unique_seqs) >= chunk_size:
                break
            seq_hash = hash(seq)
            if seq_hash not in seen_hashes:
                seen_hashes.add(seq_hash)
                # 精确去重（hash冲突时）
                if seq not in unique_seqs:  # 小list线性搜索，chunk小所以快
                    unique_seqs.append(seq)
        
        pbar_local.update(len(unique_seqs) - pbar_local.n)
        
        # 清理本批临时对象
        del output_ids, generated_list, decoded_seqs, input_ids, attention_mask
    
    pbar_local.close()
    
    # 强制清理本chunk的所有临时对象
    del seen_hashes
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return unique_seqs


def generate_nonduplicated_seqs_chunked(
    checkpoint_path: Path, 
    device: str,
    output_path: Path,
    n_seqs: int,
    chunk_size: int = 512,  # ✅ 关键参数：每批生成数量
    batch_size: int = 8,
    prompt: str = "<BOS>",
    max_length: int = 2048,
    temperature: float = 1.0,
    top_k: int = 50,
    temp_dir: Optional[Path] = None,
):
    """
    ✅ 分批生成 + 磁盘合并去重，彻底解决速度恶化问题
    """
    # ========== 1. 准备路径和配置 ==========
    checkpoint_path = Path(checkpoint_path)
    exp_dir = checkpoint_path.parent
    config_path = exp_dir / "model_config.json"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    config = GPTConfig.from_dict(cfg_dict)
    
    # ========== 2. 初始化组件 ==========
    tokenizer = AminoAcidTokenizer(vocab_path="GPTModel/vocab.json")
    model = GPTModel(config)
    
    print(f"Loading weights from {checkpoint_path}...")
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    
    # 清理freqs_cis缓冲
    keys_to_remove = [k for k in state_dict.keys() if "freqs_cis" in k]
    for k in keys_to_remove:
        del state_dict[k]
    state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}
    
    load_result = model.load_state_dict(state_dict, strict=False)
    if load_result.missing_keys:
        print(f"⚠️ Missing keys: {load_result.missing_keys[:5]}...")  # 只显示前5个
    model.to(device)
    model.eval()
    
    # ========== 3. 准备Prompt ==========
    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    
    # ========== 4. 配置临时目录 ==========
    if temp_dir is None:
        temp_dir = output_path.parent / f"temp_chunks_{output_path.stem}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # ========== 5. Phase 1: 分批生成 ==========
    total_chunks = (n_seqs + chunk_size - 1) // chunk_size  # 向上取整
    chunk_files = []
    global_stats = {"total_generated": 0, "total_batches": 0, "chunk_times": []}
    
    print(f"🚀 Starting chunked generation: {total_chunks} chunks × {chunk_size} seqs")
    
    for chunk_id in range(total_chunks):
        chunk_start_time = time.time()
        
        # 计算本chunk实际需要的序列数（最后一个chunk可能不足）
        current_chunk_size = min(chunk_size, n_seqs - chunk_id * chunk_size)
        
        # 生成本chunk的唯一序列
        unique_seqs = generate_chunk_unique_seqs(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt_tensor=prompt_tensor,
            chunk_size=current_chunk_size,
            batch_size=batch_size,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            chunk_id=chunk_id,
        )
        
        # 保存本chunk结果到临时文件
        chunk_file = temp_dir / f"chunk_{chunk_id:04d}.csv"
        pd.DataFrame({"AASeq": unique_seqs}).to_csv(chunk_file, index=False)
        chunk_files.append(chunk_file)
        
        # 记录统计信息
        chunk_time = time.time() - chunk_start_time
        chunk_stats = {
            "chunk_id": chunk_id,
            "seqs_generated": len(unique_seqs),
            "time_sec": chunk_time,
            "speed_it_per_sec": len(unique_seqs) / chunk_time if chunk_time > 0 else 0
        }
        global_stats["total_generated"] += len(unique_seqs)
        global_stats["chunk_times"].append(chunk_stats)
        
        # 打印进度
        elapsed_total = sum(s["time_sec"] for s in global_stats["chunk_times"])
        avg_speed = global_stats["total_generated"] / elapsed_total if elapsed_total > 0 else 0
        print(f"✅ Chunk {chunk_id+1}/{total_chunks}: "
              f"{len(unique_seqs)} seqs in {chunk_time:.1f}s "
              f"({chunk_stats['speed_it_per_sec']:.2f} it/s) | "
              f"Total: {global_stats['total_generated']}/{n_seqs} | "
              f"Avg: {avg_speed:.2f} it/s")
        
        # ✅ 关键：每完成一个chunk，强制彻底清理
        del unique_seqs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    print(f"\n📦 Phase 1 complete: {len(chunk_files)} chunk files generated")
    
    # ========== 6. Phase 2: 合并去重 ==========
    print("🔗 Phase 2: Merging and final deduplication...")
    merge_start = time.time()
    
    # 批量读取所有chunk文件
    all_dfs = []
    for cf in chunk_files:
        df = pd.read_csv(cf)
        all_dfs.append(df)
    
    # 合并 + 全局去重 (pandas用C层实现，比Python set快10-50倍)
    combined_df = pd.concat(all_dfs, ignore_index=True)
    final_df = combined_df.drop_duplicates(subset=["AASeq"], keep="first").reset_index(drop=True)
    
    # 确保数量不超过目标
    if len(final_df) > n_seqs:
        final_df = final_df.head(n_seqs)
    
    merge_time = time.time() - merge_start
    print(f"✅ Merge complete: {len(combined_df)} → {len(final_df)} unique seqs "
          f"in {merge_time:.2f}s")
    
    # ========== 7. 保存最终结果 ==========
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False)
    
    # 保存统计报告
    stats_path = output_path.with_suffix(".stats.json")
    report = {
        "config": {
            "n_seqs_target": n_seqs,
            "chunk_size": chunk_size,
            "batch_size": batch_size,
            "checkpoint": str(checkpoint_path)
        },
        "results": {
            "total_unique_seqs": len(final_df),
            "total_chunks": len(chunk_files),
            "total_generation_time_sec": sum(s["time_sec"] for s in global_stats["chunk_times"]),
            "merge_time_sec": merge_time,
            "avg_speed_per_chunk_it_s": sum(s["speed_it_per_sec"] for s in global_stats["chunk_times"]) / len(global_stats["chunk_times"])
        },
        "chunk_details": global_stats["chunk_times"]
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # ========== 8. 清理临时文件 ==========
    print(f"🧹 Cleaning up {len(chunk_files)} temporary files...")
    for cf in chunk_files:
        cf.unlink(missing_ok=True)
    if temp_dir.exists() and not any(temp_dir.iterdir()):
        temp_dir.rmdir()
    
    # ========== 9. 最终清理 ==========
    del model, tokenizer, prompt_tensor, all_dfs, combined_df, final_df
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print(f"\n🎉 SUCCESS!")
    print(f"📊 Generated {len(final_df)} unique sequences")
    print(f"⏱️  Total time: {report['results']['total_generation_time_sec'] + merge_time:.1f}s")
    print(f"🚀 Avg speed: {report['results']['avg_speed_per_chunk_it_s']:.2f} seqs/sec")
    print(f"💾 Output: {output_path}")
    print(f"📈 Stats: {stats_path}")
    
    return final_df


# --- Execution Block ---
if __name__ == "__main__":
    cp_path = Path("tasks/design_AAV/result/exps/GDPO_AAV_Design_Finetuning_run_mtfr1_1.15_diversity1.1_novelty_v1/iter_190_reward_3.3050.pth")
    save_path = cp_path.parent.joinpath("run_mtfr1_1.15_diversity1.1_novelty_v1_iter_190_reward_3.3050_generated_sequences.csv")
    #RLCode/tasks/design_AAV/result/exps/GDPO_AAV_Design_Finetuning_run_mtfr1_1.15_diversity1.1_novelty_v1/iter_190_reward_3.3050.pth
    generate_nonduplicated_seqs_chunked(
        checkpoint_path=cp_path,
        device="cuda:0",
        output_path=save_path,
        n_seqs=2048,
        chunk_size=2048,      # ✅ 关键：每512条为一个独立生成单元
        batch_size=8,
        prompt="<BOS>",
        max_length=60,
        temperature=1.0,
        top_k=50,
    )