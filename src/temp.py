import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ==============================================================================
# 0. 配置路径与全局绘图风格
# ==============================================================================
LOG_V3_PATH = "/home/yyb/Downloads/logs/MultiTeacher_Trio_LoRA_len48_v3-2026-11-28_08_56_34.log"
LOG_PARETO_PATH = "/home/yyb/Downloads/logs/Online_Pareto_GDPO_len48-2026-12-1_14_35_19.txt"
OUT_DIR = Path("report_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "SimHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# ==============================================================================
# 1. 日志解析器
# ==============================================================================
def parse_v3_log(path: str):
    val_rows, opt_rows, stat_rows = [], [], []
    current_teacher = None
    current_iter = 0
    in_stats_block = False
    current_stat = {}

    re_teacher = re.compile(r"Training \[(\w+)\]")
    re_iter = re.compile(r"Iteration\s+(\d+)/\d+\s+\[Temp:\s+([\d.]+)\]")
    re_opt = re.compile(
        r"Loss:([-+]?\d+\.\d+)\s+\|\s+Surr:([-+]?\d+\.\d+)\s+\|\s+KL:([-+]?\d+\.\d+)\s+\(beta:([\d.]+)\)\s+\|\s+Ent:([-+]?\d+\.\d+)\s+\|\s+PPL:([\d.]+)"
    )
    re_val_head = re.compile(
        r"== Validation \[(\w+)\s+primary=([-+]?\d+\.\d+)\]\s+\|\s+combined=([-+]?\d+\.\d+)\s+\|\s+avg_reward=([-+]?\d+\.\d+)"
    )
    re_kv = re.compile(r"([a-zA-Z]+)_([-+]?\d+\.\d+)")
    re_stat_head = re.compile(r"Reward Stats.*Call #(\d+)\s+\|\s+Valid:\s+(\d+)/(\d+)\s+\|\s+Dups:\s+(\d+)")
    re_stat_line = re.compile(
        r"^\s*([a-zA-Z0-9_]+)\s*:\s*mean=\s*([-+]?\d+\.\d+)\s*±\s*([\d.]+)\s*\|\s*min=\s*([-+]?\d+\.\d+)\s+max=\s*([-+]?\d+\.\d+)\s*\|\s*neg_ratio=\s*([\d.]+)%"
    )

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i]
        m_t = re_teacher.search(line)
        if m_t:
            current_teacher = m_t.group(1)

        m_it = re_iter.search(line)
        if m_it:
            current_iter = int(m_it.group(1))

        m_opt = re_opt.search(line)
        if m_opt and current_teacher:
            opt_rows.append({
                "teacher": current_teacher,
                "iter": current_iter,
                "loss": float(m_opt.group(1)),
                "surr": float(m_opt.group(2)),
                "kl": float(m_opt.group(3)),
                "beta": float(m_opt.group(4)),
                "ent": float(m_opt.group(5)),
                "ppl": float(m_opt.group(6)),
            })

        m_vh = re_val_head.search(line)
        if m_vh:
            row = {
                "teacher": m_vh.group(1),
                "iter": current_iter,
                "primary": float(m_vh.group(2)),
                "combined": float(m_vh.group(3)),
                "avg_reward": float(m_vh.group(4)),
            }
            if i + 1 < len(lines) and "->" in lines[i + 1]:
                for k, v in re_kv.findall(lines[i + 1]):
                    row[k] = float(v)
            val_rows.append(row)

        m_sh = re_stat_head.search(line)
        if m_sh and current_teacher:
            in_stats_block = True
            current_stat = {
                "teacher": current_teacher,
                "iter": current_iter,
                "call": int(m_sh.group(1)),
                "valid": int(m_sh.group(2)),
                "total": int(m_sh.group(3)),
                "dups": int(m_sh.group(4)),
            }
            i += 1
            continue

        if in_stats_block:
            if line.strip().startswith("---"):
                stat_rows.append(current_stat)
                in_stats_block = False
            else:
                m_sl = re_stat_line.search(line)
                if m_sl:
                    key = m_sl.group(1)
                    current_stat[f"{key}_mean"] = float(m_sl.group(2))
                    current_stat[f"{key}_std"] = float(m_sl.group(3))
                    current_stat[f"{key}_min"] = float(m_sl.group(4))
                    current_stat[f"{key}_max"] = float(m_sl.group(5))
                    current_stat[f"{key}_neg"] = float(m_sl.group(6))
        i += 1

    return pd.DataFrame(val_rows), pd.DataFrame(opt_rows), pd.DataFrame(stat_rows)


def parse_pareto_log(path: str):
    val_rows, opt_rows, stat_rows = [], [], []
    current_iter = 30  # log starts with iter 30 validation before iter 31
    in_stats_block = False
    current_stat = {}

    re_iter = re.compile(r"Online Pareto Iteration\s+(\d+)/\d+\s+\[Temp:\s+([\d.]+)\]")
    re_opt = re.compile(
        r"Loss:([-+]?\d+\.\d+)\s+\|\s+Surr:([-+]?\d+\.\d+)\s+\|\s+KL:([-+]?\d+\.\d+)\s+\(beta:([\d.]+)\)\s+\|\s+Ent:([-+]?\d+\.\d+)\s+\|\s+PPL:([\d.]+)"
    )
    re_preset = re.compile(
        r"\[(\w+)\s*\]\s+N=(\d+)/(\d+)\s+\|\s+brain_norm=([-+]?\d+\.\d+)\s+\(abs=([-+]?\d+\.\d+)\)\s+\|\s+de_liver=([-+]?\d+\.\d+)\s+\|\s+htfr1=([-+]?\d+\.\d+)\s+\|\s+mtfr1=([-+]?\d+\.\d+)\s+\|\s+fitness=([-+]?\d+\.\d+)"
    )
    re_stat_head = re.compile(r"Reward Stats.*Call #(\d+)\s+\|\s+Valid:\s+(\d+)/(\d+)\s+\|\s+Dups:\s+(\d+)")
    re_stat_line = re.compile(
        r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+([a-zA-Z0-9_]+)\s*:\s*mean=\s*([-+]?\d+\.\d+)\s*±\s*([\d.]+)\s*\|\s*min=\s*([-+]?\d+\.\d+)\s+max=\s*([-+]?\d+\.\d+)\s*\|\s*neg_ratio=\s*([\d.]+)%"
    )

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m_it = re_iter.search(line)
            if m_it:
                current_iter = int(m_it.group(1))

            m_opt = re_opt.search(line)
            if m_opt:
                opt_rows.append({
                    "iter": current_iter,
                    "loss": float(m_opt.group(1)),
                    "surr": float(m_opt.group(2)),
                    "kl": float(m_opt.group(3)),
                    "beta": float(m_opt.group(4)),
                    "ent": float(m_opt.group(5)),
                    "ppl": float(m_opt.group(6)),
                })

            m_pr = re_preset.search(line)
            if m_pr:
                val_rows.append({
                    "iter": current_iter,
                    "preset": m_pr.group(1),
                    "valid_n": int(m_pr.group(2)),
                    "total_n": int(m_pr.group(3)),
                    "bnorm": float(m_pr.group(4)),
                    "babs": float(m_pr.group(5)),
                    "deliver": float(m_pr.group(6)),
                    "htfr1": float(m_pr.group(7)),
                    "mtfr1": float(m_pr.group(8)),
                    "fitness": float(m_pr.group(9)),
                })

            m_sh = re_stat_head.search(line)
            if m_sh:
                in_stats_block = True
                current_stat = {
                    "iter": current_iter,
                    "call": int(m_sh.group(1)),
                    "valid": int(m_sh.group(2)),
                    "total": int(m_sh.group(3)),
                    "dups": int(m_sh.group(4)),
                }
                continue

            if in_stats_block:
                if "----" in line:
                    stat_rows.append(current_stat)
                    in_stats_block = False
                else:
                    m_sl = re_stat_line.search(line)
                    if m_sl:
                        key = m_sl.group(1)
                        current_stat[f"{key}_mean"] = float(m_sl.group(2))
                        current_stat[f"{key}_std"] = float(m_sl.group(3))
                        current_stat[f"{key}_min"] = float(m_sl.group(4))
                        current_stat[f"{key}_max"] = float(m_sl.group(5))
                        current_stat[f"{key}_neg"] = float(m_sl.group(6))

    return pd.DataFrame(val_rows), pd.DataFrame(opt_rows), pd.DataFrame(stat_rows)


# ==============================================================================
# 2. 图 1：5 个单目标专家教师的动态轨迹与早停峰值
# ==============================================================================
def plot_fig1_multiteacher_dynamics(df_val_v3: pd.DataFrame):
    teachers = ["brain", "de_liver", "htfr1", "mtfr1", "fitness"]
    titles = {
        "brain": "Teacher 1: Brain Transduction (NormZ)\n[Co-lifts Fitness & hTfR1]",
        "de_liver": "Teacher 2: De-Liver Detargeting\n['Dead-Capsid' Collapse on Fitness/TfR1]",
        "htfr1": "Teacher 3: hTfR1 Specificity\n[Synergy w/ mTfR1, Hurts Brain]",
        "mtfr1": "Teacher 4: mTfR1 Specificity\n[Synergy w/ hTfR1, Hurts Brain]",
        "fitness": "Teacher 5: Packaging Fitness\n[Stabilizes Brain & Viability]",
    }
    metrics = [
        ("bnorm", "Brain NormZ", "#1f77b4", "-o"),
        ("deliver", "De-Liver", "#ff7f0e", "-s"),
        ("ht", "hTfR1 Spec", "#2ca02c", "-^"),
        ("mt", "mTfR1 Spec", "#9467bd", "-v"),
        ("fit", "Fitness", "#d62728", "-D"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for idx, t in enumerate(teachers):
        ax = axes[idx]
        sub = df_val_v3[df_val_v3["teacher"] == t].sort_values("iter")
        for col, label, color, style in metrics:
            if col in sub.columns and sub[col].notna().any():
                # Skip inactive de_liver=NaN in non-deliver teachers
                ax.plot(sub["iter"], sub[col], style, label=label, color=color, markersize=4, linewidth=1.8, alpha=0.9)

        # Mark peak primary
        best_row = sub.loc[sub["primary"].idxmax()]
        ax.axvline(best_row["iter"], color="black", linestyle=":", alpha=0.6, linewidth=1.3)
        ax.scatter([best_row["iter"]], [best_row["primary"]], s=140, facecolors="none",
                   edgecolors="gold", linewidths=2.5, zorder=10, label=f"Peak (Iter {int(best_row['iter'])})")
        ax.axhline(0, color="gray", linewidth=0.8, alpha=0.5)
        ax.set_title(titles[t], fontsize=11, fontweight="bold")
        ax.set_xlabel("RL Iteration")
        ax.set_ylabel("Validation Score")
        ax.legend(fontsize=7.5, loc="best", ncol=2)

    # Panel 6: Peak Summary Note
    ax_info = axes[5]
    ax_info.axis("off")
    summary_lines = ["Multi-Teacher Specialist Summary (v3)\n" + "=" * 38]
    for t in teachers:
        sub = df_val_v3[df_val_v3["teacher"] == t]
        br = sub.loc[sub["primary"].idxmax()]
        summary_lines.append(
            f"• {t:<8s} | Peak@Iter {int(br['iter']):>2d} | Primary={br['primary']:+.3f} | "
            f"Brain={br.get('bnorm', 0):+.2f} | Fit={br.get('fit', 0):+.2f}"
        )
    summary_lines.append("\nKey Takeaway:\nNo single specialist dominates all 5 objectives.\n"
                         "-> Motivates Strategy-Conditioned Pareto Distillation.")
    ax_info.text(0.05, 0.90, "\n".join(summary_lines), va="top", fontsize=10,
                 family="monospace", bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f9fc", edgecolor="#cbd5e1"))

    plt.suptitle("Multi-Teacher Specialist RL Training Dynamics (TriLoRA + LCB + Brain=NormZ)",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT_DIR / "fig1_multiteacher_dynamics.png")
    plt.close()


# ==============================================================================
# 3. 图 2：单教师 Trade-off 热力图（暴露“单教师盲区”）
# ==============================================================================
def plot_fig2_teacher_tradeoff_heatmap(df_val_v3: pd.DataFrame, df_stat_v3: pd.DataFrame):
    teachers = ["brain", "de_liver", "htfr1", "mtfr1", "fitness"]
    cols = ["bnorm", "deliver", "ht", "mt", "fit"]
    col_labels = ["Brain (NormZ)", "De-Liver", "hTfR1 Spec", "mTfR1 Spec", "Fitness"]

    mat = np.full((len(teachers) + 1, len(cols)), np.nan)
    # Row 0: SFT Baseline (Iter 1 stats from brain teacher)
    sft = df_stat_v3[(df_stat_v3["teacher"] == "brain") & (df_stat_v3["iter"] == 1)].iloc[0]
    mat[0, :] = [
        sft.get("transduction_mean", np.nan),
        np.nan,
        sft.get("htfr1_specificity_mean", np.nan),
        sft.get("mtfr1_specificity_mean", np.nan),
        sft.get("fitness_absolute_mean", np.nan),
    ]

    for i, t in enumerate(teachers):
        sub = df_val_v3[df_val_v3["teacher"] == t]
        br = sub.loc[sub["primary"].idxmax()]
        for j, c in enumerate(cols):
            mat[i + 1, j] = br.get(c, np.nan)

    # Column-wise standardized visual colors, annotated with exact values
    mat_disp = mat.copy()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    # Clip extreme for balanced colormap contrast
    im = ax.imshow(np.nan_to_num(mat_disp, nan=0.0), cmap="RdYlGn", vmin=-2.5, vmax=3.5, aspect="auto")

    row_labels = ["SFT Baseline (Iter 1)"] + [f"{t} Teacher (Peak)" for t in teachers]
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10.5, fontweight="bold")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10.5, fontweight="bold")
    ax.grid(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt = "N/A\n(inactive)" if np.isnan(val) else f"{val:+.3f}"
            color = "gray" if np.isnan(val) else ("white" if (val < -1.5 or val > 2.8) else "black")
            weight = "bold" if (i > 0 and ((i == 1 and j == 0) or (i == 2 and j == 1) or (i == 3 and j == 2) or (i == 4 and j == 3) or (i == 5 and j == 4))) else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=10, fontweight=weight)

    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Validation Score", fontsize=10)
    ax.set_title("Single-Teacher Trade-off Matrix: Optimizing One Objective Degrades Others",
                 fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig2_teacher_tradeoff_heatmap.png")
    plt.close()


# ==============================================================================
# 4. 图 3：Online Pareto GDPO —— 前沿演进与策略条件化优势（核心成果图）
# ==============================================================================
def plot_fig3_pareto_frontier(df_val_v3: pd.DataFrame, df_pareto: pd.DataFrame):
    presets = [
        "balanced_pareto", "all_high_strict", "extreme_brain",
        "brain_plus_deliver", "high_specificity_safe", "high_fitness_anchor"
    ]
    p_colors = {
        "balanced_pareto": "#1f77b4",
        "all_high_strict": "#2ca02c",
        "extreme_brain": "#d62728",
        "brain_plus_deliver": "#ff7f0e",
        "high_specificity_safe": "#9467bd",
        "high_fitness_anchor": "#8c564b",
    }

    # Extract peak specialists for overlay
    peaks = {}
    for t in ["brain", "de_liver", "htfr1", "mtfr1", "fitness"]:
        sub = df_val_v3[df_val_v3["teacher"] == t]
        peaks[t] = sub.loc[sub["primary"].idxmax()]

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig)

    # Panel A: Brain vs De-Liver Frontier
    ax1 = fig.add_subplot(gs[0, 0])
    for p in presets:
        sub = df_pareto[df_pareto["preset"] == p].sort_values("iter")
        if len(sub) == 0:
            continue
        ax1.plot(sub["deliver"], sub["bnorm"], color=p_colors[p], alpha=0.45, linewidth=1.5)
        last = sub[sub["iter"] == 140].iloc[0] if (sub["iter"] == 140).any() else sub.iloc[-1]
        ax1.scatter(last["deliver"], last["bnorm"], color=p_colors[p], s=110, edgecolors="black", zorder=5, label=f"{p}")
    # Overlay de_liver & brain specialists
    ax1.scatter(peaks["de_liver"]["deliver"], peaks["de_liver"]["bnorm"], marker="*", s=260, color="gold", edgecolors="black", zorder=6, label="Single Teacher (Peak)")
    ax1.annotate("de_liver Teacher\n(fitness=-1.66)", xy=(peaks["de_liver"]["deliver"], peaks["de_liver"]["bnorm"]),
                 xytext=(peaks["de_liver"]["deliver"] - 0.8, peaks["de_liver"]["bnorm"] + 0.12),
                 arrowprops=dict(arrowstyle="->", color="gray"), fontsize=8.5)
    ax1.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax1.axvline(0, color="gray", linestyle=":", linewidth=1)
    ax1.axhspan(0, 0.7, xmin=0.45, xmax=1.0, color="green", alpha=0.06)
    ax1.set_title("A. Brain Transduction vs. De-Liver Trade-off", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("De-Liver Score (Higher = Less Liver Trap)")
    ax1.set_ylabel("Brain NormZ Score")
    ax1.legend(fontsize=7.5, loc="lower left", ncol=2)

    # Panel B: hTfR1 Specificity vs Brain Transduction
    ax2 = fig.add_subplot(gs[0, 1])
    for p in presets:
        sub = df_pareto[df_pareto["preset"] == p].sort_values("iter")
        ax2.plot(sub["htfr1"], sub["bnorm"], color=p_colors[p], alpha=0.45, linewidth=1.5)
        last = sub[sub["iter"] == 140].iloc[0] if (sub["iter"] == 140).any() else sub.iloc[-1]
        ax2.scatter(last["htfr1"], last["bnorm"], color=p_colors[p], s=110, edgecolors="black", zorder=5)
    for t in ["brain", "htfr1", "mtfr1", "fitness"]:
        ax2.scatter(peaks[t]["ht"], peaks[t]["bnorm"], marker="*", s=260, color="gold", edgecolors="black", zorder=6)
        ax2.annotate(f"{t} Teacher", xy=(peaks[t]["ht"], peaks[t]["bnorm"]),
                     xytext=(peaks[t]["ht"] + 0.15, peaks[t]["bnorm"] + 0.05), fontsize=8.5)
    ax2.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax2.axvline(0, color="gray", linestyle=":", linewidth=1)
    ax2.set_title("B. hTfR1 Affinity vs. Brain Transduction\n(Student Breaks the 'Affinity Trap')", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("hTfR1 Specificity Score")
    ax2.set_ylabel("Brain NormZ Score")

    # Panel C: Fitness vs hTfR1 Specificity
    ax3 = fig.add_subplot(gs[1, 0])
    for p in presets:
        sub = df_pareto[df_pareto["preset"] == p].sort_values("iter")
        ax3.plot(sub["htfr1"], sub["fitness"], color=p_colors[p], alpha=0.45, linewidth=1.5)
        last = sub[sub["iter"] == 140].iloc[0] if (sub["iter"] == 140).any() else sub.iloc[-1]
        ax3.scatter(last["htfr1"], last["fitness"], color=p_colors[p], s=110, edgecolors="black", zorder=5)
    for t in ["brain", "htfr1", "mtfr1", "fitness"]:
        ax3.scatter(peaks[t]["ht"], peaks[t]["fit"], marker="*", s=260, color="gold", edgecolors="black", zorder=6)
        ax3.annotate(f"{t} Teacher", xy=(peaks[t]["ht"], peaks[t]["fit"]),
                     xytext=(peaks[t]["ht"] + 0.15, peaks[t]["fit"] - 0.25), fontsize=8.5)
    ax3.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.6, label="Fitness = 0 Boundary")
    ax3.set_title("C. Viability Protection: High Specificity Without Fitness Collapse", fontsize=11.5, fontweight="bold")
    ax3.set_xlabel("hTfR1 Specificity Score")
    ax3.set_ylabel("Packaging Fitness")
    ax3.legend(fontsize=8.5)

    # Panel D: Iter 140 All-6-Preset Profile Comparison (Grouped Bar)
    ax4 = fig.add_subplot(gs[1, 1])
    sub140 = df_pareto[df_pareto["iter"] == 140].set_index("preset").reindex(presets)
    x = np.arange(len(presets))
    w = 0.15
    bar_specs = [
        ("bnorm", "Brain NormZ", "#1f77b4"),
        ("deliver", "De-Liver", "#ff7f0e"),
        ("htfr1", "hTfR1 Spec", "#2ca02c"),
        ("mtfr1", "mTfR1 Spec", "#9467bd"),
        ("fitness", "Fitness", "#d62728"),
    ]
    for k, (col, lbl, clr) in enumerate(bar_specs):
        ax4.bar(x + (k - 2) * w, sub140[col].values, width=w, label=lbl, color=clr, alpha=0.88)
    ax4.axhline(0, color="black", linewidth=0.9)
    ax4.set_xticks(x)
    ax4.set_xticklabels([p.replace("_", "\n") for p in presets], fontsize=8.5, fontweight="bold")
    ax4.set_ylabel("Validation Score (Iter 140)")
    ax4.set_title("D. Explicit Policy Conditioning Across 6 Presets (Iter 140)\n(balanced_pareto & all_high_strict Achieve ALL-5-POSITIVE)", fontsize=11.5, fontweight="bold")
    ax4.legend(fontsize=8, ncol=3, loc="upper left")

    plt.suptitle("Online Pareto GDPO: Student Policy Dominates Single Teachers Across Objectives",
                 fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT_DIR / "fig3_online_pareto_frontier.png")
    plt.close()


# ==============================================================================
# 5. 图 4：稳定性、不确定性防御与 Hacking 审计（v3 vs Online Pareto）
# ==============================================================================
def plot_fig4_stability_and_safety(df_opt_p: pd.DataFrame, df_stat_p: pd.DataFrame, df_stat_v3: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # A. KL Divergence & Adaptive Beta
    ax = axes[0, 0]
    g_opt = df_opt_p.groupby("iter").mean(numeric_only=True)
    ax.plot(g_opt.index, g_opt["kl"], color="#1f77b4", linewidth=2, label="Mean KL Divergence")
    ax.set_xlabel("Online Pareto Iteration")
    ax.set_ylabel("KL Divergence", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(g_opt.index, g_opt["beta"], color="#ff7f0e", linestyle="--", linewidth=1.8, label="Adaptive KL Beta")
    ax_r.set_ylabel("KL Beta", color="#ff7f0e")
    ax_r.tick_params(axis="y", labelcolor="#ff7f0e")
    ax.set_title("A. KL Control & Adaptive Beta Stability", fontsize=11.5, fontweight="bold")

    # B. Entropy & Perplexity across iterations (showing preset oscillation)
    ax = axes[0, 1]
    ax.plot(g_opt.index, g_opt["ent"], color="#2ca02c", linewidth=1.8, label="Policy Entropy")
    ax.set_xlabel("Online Pareto Iteration")
    ax.set_ylabel("Entropy", color="#2ca02c")
    ax_r2 = ax.twinx()
    ax_r2.spines["top"].set_visible(False)
    ax_r2.plot(g_opt.index, g_opt["ppl"], color="#9467bd", linestyle="--", alpha=0.8, linewidth=1.6, label="Perplexity (PPL)")
    ax_r2.set_ylabel("PPL", color="#9467bd")
    ax.set_title("B. Policy Entropy & PPL (Preset-Driven Exploration)", fontsize=11.5, fontweight="bold")

    # C. Reward Hacking Defense: Fitness Gate Violation & Uncertainty Std
    ax = axes[1, 0]
    # Compare v3 initial fitness_gate vs Online Pareto fitness_gate
    v3_init = df_stat_v3[(df_stat_v3["teacher"] == "brain") & (df_stat_v3["iter"] == 1)].iloc[0]
    ax.axhline(v3_init["fitness_gate_mean"], color="red", linestyle=":", linewidth=1.8,
               label=f"SFT Init fitness_gate ({v3_init['fitness_gate_mean']:.2f}, {v3_init['fitness_gate_neg']:.1f}% viol)")
    ax.plot(df_stat_p["iter"], df_stat_p["fitness_gate_mean"], "-o", color="#d62728", linewidth=2,
            label="Online Pareto fitness_gate (mean)")
    ax.set_xlabel("Online Pareto Iteration")
    ax.set_ylabel("Fitness Gate Penalty (0 = Safe)")
    ax.set_title("C. Viability Gate: Lethal Sequence Violations -> ~0%", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")

    # D. Epistemic Uncertainty (tfr1_brain_enr_std) & Batch Duplicates Risk
    ax = axes[1, 1]
    ax.plot(df_stat_p["iter"], df_stat_p["tfr1_brain_enr_std_mean"], "-s", color="#17becf", linewidth=2,
            label="Brain Epistemic Std (LCB Monitor)")
    ax.set_xlabel("Online Pareto Iteration")
    ax.set_ylabel("Ensemble Std", color="#17becf")
    ax_r3 = ax.twinx()
    ax_r3.spines["top"].set_visible(False)
    dup_rate = df_stat_p["dups"] / df_stat_p["total"] * 100.0
    ax_r3.bar(df_stat_p["iter"], dup_rate, width=4.0, color="#e377c2", alpha=0.5, label="In-Batch Dup Rate (%)")
    ax_r3.set_ylabel("In-Batch Duplicate Rate (%)", color="#e377c2")
    ax.set_title("D. Uncertainty Control & Mode Collapse Warning (Call #141)", fontsize=11.5, fontweight="bold")

    plt.suptitle("RL Optimization Stability, Uncertainty Control & Collapse Audit",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUT_DIR / "fig4_rl_stability_and_safety.png")
    plt.close()


# ==============================================================================
# 6. 主入口
# ==============================================================================
if __name__ == "__main__":
    print("Parsing logs...")
    df_val_v3, df_opt_v3, df_stat_v3 = parse_v3_log(LOG_V3_PATH)
    df_val_p, df_opt_p, df_stat_p = parse_pareto_log(LOG_PARETO_PATH)

    print(f"v3 parsed: {len(df_val_v3)} val records, {len(df_stat_v3)} reward stats")
    print(f"Pareto parsed: {len(df_val_p)} preset val records, {len(df_opt_p)} opt steps, {len(df_stat_p)} stats")

    plot_fig1_multiteacher_dynamics(df_val_v3)
    plot_fig2_teacher_tradeoff_heatmap(df_val_v3, df_stat_v3)
    plot_fig3_pareto_frontier(df_val_v3, df_val_p)
    plot_fig4_stability_and_safety(df_opt_p, df_stat_p, df_stat_v3)
    print(f"✅ All 4 figures saved to: {OUT_DIR.resolve()}")