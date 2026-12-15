import os
import gc
import json
import torch
import psutil
import resource
import numpy as np
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple, Literal
from contextlib import contextmanager
from pathlib import Path

import sys
# Add project root to system path
sys.path.append("/home/yyb/python_code/RLCode")

import pandas as pd
from tqdm import tqdm

from GPTModel.GPT_yyb import GPTModel, GPTConfig
from GPTModel.tokenizer import AminoAcidTokenizer


# ============================================================================
# 1. Memory / VRAM Profiler
# ============================================================================

def _fmt_gb(bytes_val: int) -> str:
    return f"{bytes_val / (1024 ** 3):.3f} GB"


def _fmt_mb(bytes_val: int) -> str:
    return f"{bytes_val / (1024 ** 2):.2f} MB"


@contextmanager
def memory_profiler(device: str = "cuda:0", tag: str = "main"):
    """
    监控被包裹代码块的 CPU / GPU 内存峰值。
    - GPU: 使用 torch.cuda 原生统计（精确到 tensor 级）
    - CPU: 使用 psutil + resource（ru_maxrss 为生命周期峰值）
    """
    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")

    # -------- 起始状态 --------
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    proc = psutil.Process(os.getpid())
    cpu_rss_start = proc.memory_info().rss
    ru_start = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KB (Linux)

    print(f"\n{'=' * 68}")
    print(f"[MemoryProfiler] >>> START  ({tag})")
    print(f"{'=' * 68}")

    stats = {
        "tag": tag,
        "device": device,
        "use_cuda": use_cuda,
        "cpu_rss_start_bytes": cpu_rss_start,
    }

    try:
        yield stats
    finally:
        # -------- 结束状态 --------
        gc.collect()
        if use_cuda:
            torch.cuda.synchronize(device)

        cpu_rss_end = proc.memory_info().rss
        ru_end = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KB

        # Linux ru_maxrss 单位是 KB；macOS 是 bytes
        ru_peak_kb = ru_end if os.uname().sysname == "Linux" else ru_end // 1024
        ru_peak_bytes = ru_peak_kb * 1024

        stats.update({
            "cpu_rss_end_bytes": cpu_rss_end,
            "cpu_rss_delta_bytes": cpu_rss_end - cpu_rss_start,
            "cpu_rss_peak_bytes": ru_peak_bytes,
        })

        print(f"\n{'=' * 68}")
        print(f"[MemoryProfiler] <<< END    ({tag})")
        print(f"{'=' * 68}")

        # CPU
        print(f"\n[CPU Memory]")
        print(f"  RSS start : {_fmt_gb(cpu_rss_start)}")
        print(f"  RSS end   : {_fmt_gb(cpu_rss_end)}")
        print(f"  RSS delta : {_fmt_gb(cpu_rss_end - cpu_rss_start)}")
        print(f"  RSS peak  : {_fmt_gb(ru_peak_bytes)}  (lifetime peak)")

        # GPU
        if use_cuda:
            peak_alloc    = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
            cur_alloc     = torch.cuda.memory_allocated(device)
            cur_reserved  = torch.cuda.memory_reserved(device)
            props         = torch.cuda.get_device_properties(device)

            stats.update({
                "gpu_total_bytes": props.total_memory,
                "gpu_name": props.name,
                "gpu_current_allocated_bytes": cur_alloc,
                "gpu_peak_allocated_bytes": peak_alloc,
                "gpu_current_reserved_bytes": cur_reserved,
                "gpu_peak_reserved_bytes": peak_reserved,
                "gpu_reserved_alloc_gap_bytes": peak_reserved - peak_alloc,
                "recommended_min_vram_bytes": int(peak_alloc * 1.25),
            })

            print(f"\n[GPU Memory - {device} | {props.name}]")
            print(f"  Total VRAM          : {_fmt_gb(props.total_memory)}")
            print(f"  Current allocated   : {_fmt_gb(cur_alloc)}")
            print(f"  Peak  allocated     : {_fmt_gb(peak_alloc)}   ★ 决定是否会 OOM")
            print(f"  Current reserved    : {_fmt_gb(cur_reserved)}")
            print(f"  Peak  reserved      : {_fmt_gb(peak_reserved)}")
            print(f"  Reserved-Alloc gap  : {_fmt_gb(peak_reserved - peak_alloc)}  (碎片/缓存)")

            min_vram_gb = peak_alloc / (1024 ** 3) * 1.25
            print(f"\n  >>> 推荐最小显存配置: {min_vram_gb:.2f} GB (含 25% 安全余量)")


# ============================================================================
# 2. 原生成函数（保持不变）
# ============================================================================

def generate_nonduplicated_seqs(
    checkpoint_path: Path,
    device: str,
    output_path: Path,
    n_seqs: int,
    batch_size: int = 128,
    prompt: str = "<BOS>SAQ",
    model: Optional[GPTModel] = None,
    tokenizer: Optional[AminoAcidTokenizer] = None,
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

    # 2. Initialize Tokenizer and Model (or reuse provided ones)
    if tokenizer is None:
        tokenizer = AminoAcidTokenizer(vocab_path="GPTModel/vocab.json")
    if model is None:
        model = GPTModel(config)
        # 3. Load Model Weights with RoPE Buffer Handling
        print(f"Loading weights from {checkpoint_path}...")
        state_dict = torch.load(checkpoint_path, map_location="cpu")

        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

        keys_to_remove = [k for k in state_dict.keys() if "freqs_cis" in k]
        for k in keys_to_remove:
            del state_dict[k]

        state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}
        load_result = model.load_state_dict(state_dict, strict=False)

        if load_result.missing_keys:
            print("\n### Missing Keys (这些层将保持随机初始化):")
            for key in load_result.missing_keys:
                print(f"  - {key}")
        else:
            print("\n### No missing keys. 所有层都成功匹配！")

        if load_result.unexpected_keys:
            print("\n### Unexpected Keys (权重文件中多余的层，已被忽略):")
            for key in load_result.unexpected_keys:
                print(f"  - {key}")

    model.to(device)
    model.eval()

    # 4. Tokenize Prompt
    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    # 5. Generation Loop
    unique_sequences = set()
    pbar = tqdm(total=n_seqs, desc="Generating Unique Sequences")

    while len(unique_sequences) < n_seqs:
        current_batch = min(batch_size, n_seqs - len(unique_sequences) + 10)

        input_ids = prompt_tensor.repeat(current_batch, 1)
        attention_mask = torch.ones_like(input_ids).bool()

        with torch.no_grad():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=60,
                pad_token_id=tokenizer.pad_id,
                eos_token_id=tokenizer.eos_id,
                temperature=1.0,
                top_k=50,
            )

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
    final_seqs = list(unique_sequences)[:n_seqs]
    df = pd.DataFrame({"AASeq": final_seqs})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Successfully generated {len(df)} unique sequences.")
    print(f"Results saved to: {output_path}")

    return model, tokenizer


# ============================================================================
# 3. 新增：Memory Scaling 实验（用于推算最小配置）
# ============================================================================

def profile_memory_scaling(
    checkpoint_path: Path,
    device: str,
    batch_sizes: List[int] = [1, 4, 16, 32, 64, 128],
    max_length: int = 60,
    prompt: str = "<BOS>",
    save_report_path: Optional[Path] = None,
):
    """
    对不同 batch_size 做 profiling，拟合显存线性模型：
        Peak(B) = Model_overhead + α * B
    从而可以外推到任意 batch_size，给出最小硬件建议。
    """
    checkpoint_path = Path(checkpoint_path)
    exp_dir = checkpoint_path.parent
    config_path = exp_dir / "model_config.json"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    config = GPTConfig.from_dict(cfg_dict)

    tokenizer = AminoAcidTokenizer(vocab_path="GPTModel/vocab.json")
    model = GPTModel(config)

    print(f"Loading weights from {checkpoint_path}...")
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    keys_to_remove = [k for k in state_dict.keys() if "freqs_cis" in k]
    for k in keys_to_remove:
        del state_dict[k]
    state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    prompt_ids = tokenizer.encode(prompt)
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    records = []

    for bs in batch_sizes:
        print(f"\n>>> Profiling batch_size = {bs}")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with memory_profiler(device=device, tag=f"bs={bs}") as stats:
            input_ids = prompt_tensor.repeat(bs, 1)
            attention_mask = torch.ones_like(input_ids).bool()
            with torch.no_grad():
                _ = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=max_length,
                    pad_token_id=tokenizer.pad_id,
                    eos_token_id=tokenizer.eos_id,
                    temperature=1.0,
                    top_k=50,
                )

        records.append({
            "batch_size": bs,
            "gpu_peak_allocated_MB": stats["gpu_peak_allocated_bytes"] / (1024 ** 2),
            "gpu_peak_reserved_MB": stats["gpu_peak_reserved_bytes"] / (1024 ** 2),
            "cpu_rss_peak_MB": stats["cpu_rss_peak_bytes"] / (1024 ** 2),
        })

    # -------- 线性拟合 --------
    df = pd.DataFrame(records)
    bs_arr = df["batch_size"].values.astype(float)
    peak_arr = df["gpu_peak_allocated_MB"].values

    # Peak = a * B + b
    A = np.vstack([bs_arr, np.ones_like(bs_arr)]).T
    a, b = np.linalg.lstsq(A, peak_arr, rcond=None)[0]

    print("\n" + "=" * 68)
    print("[Scaling Analysis] GPU Peak Allocated (MB) = "
          f"{a:.3f} * batch_size + {b:.3f}")
    print("=" * 68)
    print("\nRaw profiling records:")
    print(df.to_string(index=False))

    # -------- 预测几个常见 batch_size --------
    print("\n[Prediction] 常见 batch_size 下的显存预测 (MB):")
    for pred_bs in [1, 8, 32, 64, 128, 256, 512]:
        pred_mb = a * pred_bs + b
        print(f"  batch_size={pred_bs:>4d}  ->  {pred_mb:8.2f} MB  "
              f"({pred_mb / 1024:.2f} GB)")

    # -------- 反推最小硬件 --------
    target_vram_gb = [4, 6, 8, 12, 16, 24]
    print("\n[Recommendation] 不同显存下可支持的最大 batch_size:")
    for vram in target_vram_gb:
        # 留 25% 余量给系统/驱动
        usable_mb = vram * 1024 * 0.75
        max_bs = int((usable_mb - b) / a) if a > 0 else 0
        max_bs = max(max_bs, 0)
        print(f"  {vram:>2d} GB VRAM  ->  max batch_size ≈ {max_bs}")

    # -------- 保存报告 --------
    report = {
        "scaling_records": records,
        "linear_model": {"slope_MB_per_bs": float(a), "intercept_MB": float(b)},
        "interpretation": (
            f"GPU Peak (MB) ≈ {a:.3f} * batch_size + {b:.3f}. "
            f"其中截距 {b:.1f} MB 为模型权重+固定 buffer 开销，"
            f"斜率 {a:.3f} MB/bs 为单样本 KV cache + 激活开销。"
        ),
    }
    if save_report_path is not None:
        save_report_path = Path(save_report_path)
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n[Report] Saved to: {save_report_path}")

    return report


# ============================================================================
# 4. Main
# ============================================================================

if __name__ == "__main__":
    # Example paths
    cp_path = Path(
        "tasks/design_AAV/result/exps/"
        "GDPO_TFR1_Re_SFT_htfr1_1.5_mtfr1_1.5_brain_6.25_len48/"
        "best_transduction_iter_420_transduction_mean_0.4109.pth"
    )
    save_path = cp_path.parent.joinpath(
        "GDPO_TFR1_Re_SFT_htfr1_1.5_mtfr1_1.5_brain_6.25_len48_"
        "best_transduction_iter_420_transduction_mean_0.4109_temp.csv"
    )

    device = "cuda:0"

    # ---------------- 模式 A: 仅做 memory scaling 分析 ----------------
    # 推荐先跑这个，得到最小硬件建议后再决定正式生成的 batch_size
    REPORT_PATH = cp_path.parent / "memory_scaling_report.json"
    profile_memory_scaling(
        checkpoint_path=cp_path,
        device=device,
        batch_sizes=[1, 4, 16, 32, 64, 128],
        max_length=60,
        prompt="<BOS>",
        save_report_path=REPORT_PATH,
    )

    # # ---------------- 模式 B: 正式生成 + 单次 profiling ----------------
    # with memory_profiler(device=device, tag="generate_AAV_seqs"):
    #     generate_nonduplicated_seqs(
    #         checkpoint_path=cp_path,
    #         device=device,
    #         output_path=save_path,
    #         n_seqs=15360,
    #         batch_size=128,   # 可根据 scaling 报告调整
    #         prompt="<BOS>",
    #     )