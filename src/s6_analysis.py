import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.preprocessing import OneHotEncoder
import logomaker
import os
from pathlib import Path

# 1. 路径与配置
BASE_DIR = "tasks/design_AAV/result/exps/AAV_Design_FT-20260318_1244"
GEN_FILE = f"tasks/design_AAV/result/exps/GDPO_AAV_Design_Finetuning_run1/generated_sequences.csv"
TRAIN_FILE = "tasks/design_AAV/result/train.csv"
ANALYSIS_DIR = f"tasks/design_AAV/result/exps/GDPO_AAV_Design_Finetuning_run1"

# 创建分析结果目录
os.makedirs(ANALYSIS_DIR, exist_ok=True)
sns.set_style("whitegrid")

# 标准氨基酸列表
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

# ---------------------------------------------------------
# 2. 数据读取与预处理
# ---------------------------------------------------------
print(">>> 正在读取数据...")
df_gen = pd.read_csv(GEN_FILE)
# 自动识别列名并统一
gen_col = 'AASeq' if 'AASeq' in df_gen.columns else df_gen.columns[0]
df_gen = df_gen[[gen_col]].dropna().rename(columns={gen_col: 'sequence'})
df_gen['source'] = 'FT_Generated'

df_train = pd.read_csv(TRAIN_FILE)
train_col = 'AA_sequence' if 'AA_sequence' in df_train.columns else df_train.columns[0]
df_train = df_train[[train_col]].dropna().rename(columns={train_col: 'sequence'})
df_train['source'] = 'Training_Set'

# 计算长度
df_gen['length'] = df_gen['sequence'].str.len()
df_train['length'] = df_train['sequence'].str.len()

# ---------------------------------------------------------
# 3. 统计占比与画饼图
# ---------------------------------------------------------
def plot_length_pie(df, title, filename):
    print(f">>> 正在绘制饼图: {title}")
    len_counts = df['length'].value_counts().to_dict()
    
    # 提取关键长度
    final_counts = {
        'Length 41': len_counts.get(41, 0),
        'Length 48': len_counts.get(48, 0)
    }
    others_count = sum(v for k, v in len_counts.items() if k not in [41, 48])
    if others_count > 0:
        final_counts['Others'] = others_count
        
    plt.figure(figsize=(8, 8))
    labels = [l for l in final_counts.keys() if final_counts[l] > 0]
    sizes = [final_counts[l] for l in labels]
    colors = sns.color_palette("pastel")[0:len(labels)]
    
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors,
            textprops={'fontsize': 12}, wedgeprops={'edgecolor': 'white', 'linewidth': 1})
    plt.title(f"Length Distribution: {title}", fontsize=15, pad=20)
    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_DIR}/{filename}.png", dpi=300)
    plt.close()

plot_length_pie(df_gen, "FT Generated", "pie_gen_lengths")
plot_length_pie(df_train, "Training Set", "pie_train_lengths")

# ---------------------------------------------------------
# 4. 辅助函数：编码与可视化
# ---------------------------------------------------------
def sequence_to_onehot(sequences, aa_list):
    """将序列转换为 One-hot 编码矩阵"""
    valid_seqs = [list(s) for s in sequences if all(c in aa_list for c in s)]
    if not valid_seqs: return None
    
    seq_matrix = np.array(valid_seqs)
    L = seq_matrix.shape[1]
    encoder = OneHotEncoder(categories=[aa_list] * L, sparse_output=False)
    return encoder.fit_transform(seq_matrix)

def plot_umap(df_combined, target_len, filename):
    """绘制 UMAP 散点图"""
    print(f">>> 正在针对长度 {target_len} 进行 UMAP 分析...")
    X = sequence_to_onehot(df_combined['sequence'].tolist(), AA_LIST)
    
    if X is None or X.shape[0] < 5:
        print(f"    跳过 UMAP: 样本量不足 ({X.shape[0] if X is not None else 0})")
        return

    # UMAP 降维
    n_neighbors = min(15, X.shape[0] - 1)
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1, random_state=42)
    embedding = reducer.fit_transform(X)
    
    plt.figure(figsize=(10, 8))
    df_plot = pd.DataFrame(embedding, columns=['UMAP1', 'UMAP2'])
    df_plot['Source'] = df_combined['source'].tolist()
    
    # 绘制背景（训练集）和前景（生成集）
    sns.scatterplot(data=df_plot[df_plot['Source'] == 'Training_Set'], 
                    x='UMAP1', y='UMAP2', label='Training Set', color='lightgrey', s=30, alpha=0.6)
    sns.scatterplot(data=df_plot[df_plot['Source'] == 'FT_Generated'], 
                    x='UMAP1', y='UMAP2', label='FT Generated', color='#D62728', s=40, alpha=0.8, marker='X')
    
    plt.title(f"UMAP Space Comparison (Length {target_len})", fontsize=14)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_DIR}/{filename}.png", dpi=300)
    plt.close()

def plot_combined_logo(df_train_sub, df_gen_sub, target_len, filename):
    """绘制对比 Logo"""
    print(f">>> 正在绘制对比 Logo (Len {target_len})...")
    
    def get_counts(seqs):
        matrix = np.array([list(s) for s in seqs])
        counts = pd.DataFrame(0, index=np.arange(matrix.shape[1]), columns=AA_LIST)
        for i in range(matrix.shape[1]):
            u, c = np.unique(matrix[:, i], return_counts=True)
            for char, count in zip(u, c):
                if char in AA_LIST: counts.loc[i, char] = count
        return counts

    train_c = get_counts(df_train_sub['sequence'])
    gen_c = get_counts(df_gen_sub['sequence'])

    # 布局设计：上下对比
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
    
    # 使用 'chemistry' 规避配色报错
    logomaker.Logo(train_c, ax=ax1, color_scheme='chemistry', font_name='Arial')
    ax1.set_title(f"Training Set (n={len(df_train_sub)})", fontsize=14, loc='left')
    
    logomaker.Logo(gen_c, ax=ax2, color_scheme='chemistry', font_name='Arial')
    ax2.set_title(f"FT Generated (n={len(df_gen_sub)})", fontsize=14, loc='left')
    ax2.set_xlabel("Amino Acid Position")
    
    for ax in [ax1, ax2]:
        ax.set_ylabel("Counts")
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_DIR}/{filename}.png", dpi=300)
    plt.close()

# ---------------------------------------------------------
# 5. 执行主循环
# ---------------------------------------------------------
for t_len in [41, 48]:
    sub_train = df_train[df_train['length'] == t_len]
    sub_gen = df_gen[df_gen['length'] == t_len]
    
    if len(sub_train) > 0 and len(sub_gen) > 0:
        plot_umap(pd.concat([sub_train, sub_gen]), t_len, f"umap_{t_len}")
        plot_combined_logo(sub_train, sub_gen, t_len, f"logo_{t_len}")
    else:
        print(f"!!! 长度 {t_len} 的数据不足，无法生成对比图。")

print(f"\n任务运行结束。请在以下目录查看结果：\n{ANALYSIS_DIR}")