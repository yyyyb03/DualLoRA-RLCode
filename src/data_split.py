import pandas as pd
import numpy as np
import os
import subprocess
from sklearn.feature_extraction.text import CountVectorizer
import umap
import matplotlib.pyplot as plt

# 1. 路径设置
input_files = [
    'tasks/design_AAV/data/padded_data/o2_invivo_filled.csv',
    'tasks/design_AAV/data/padded_data/o2_pulldown_log2vrpm_fc_deduplicated_filled.csv',
    'tasks/design_AAV/data/padded_data/o3_invivo_filled.csv',
    'tasks/design_AAV/data/padded_data/o3_pulldown_log2vrpm_fc_deduplicated_filled.csv',
    'tasks/design_AAV/data/padded_data/o4_invivo_filled.csv',
    'tasks/design_AAV/data/padded_data/o4_pulldown_log2vrpm_fc_deduplicated_filled.csv',
    'tasks/design_AAV/data/padded_data/o7_pulldown_log2vrpm_fc_deduplicated_filled.csv'
]
output_dir = 'tasks/design_AAV/result'
os.makedirs(output_dir, exist_ok=True)

# 2. 读取并合并数据
print("正在读取数据...")
all_sequences = []
for f in input_files:
    df = pd.read_csv(f)
    if 'AA_sequence' in df.columns:
        all_sequences.extend(df['AA_sequence'].dropna().unique().tolist())

unique_seqs = list(set(all_sequences))
print(f"原始唯一序列总数: {len(unique_seqs)}")

# 3. 准备 MMseqs2 聚类
fasta_path = os.path.join(output_dir, "all_seqs.fasta")
with open(fasta_path, "w") as f:
    for i, seq in enumerate(unique_seqs):
        f.write(f">seq_{i}\n{seq}\n")

# 调用 MMseqs2 (假设已安装并在环境变量中)
# easy-linclust 适合处理大量短序列
tmp_dir = os.path.join(output_dir, "tmp")
cluster_out = os.path.join(output_dir, "cluster_res")
cmd = f"mmseqs easy-linclust {fasta_path} {cluster_out} {tmp_dir} --min-seq-id 0.8 -c 0.8 --cov-mode 1"
subprocess.run(cmd, shell=True, check=True)

# 4. 划分数据集 (按 Cluster 划分以防泄露)
cluster_df = pd.read_csv(f"{cluster_out}_cluster.tsv", sep='\t', names=['representative', 'member'])
clusters = cluster_df.groupby('representative')['member'].apply(list).to_dict()
cluster_ids = list(clusters.keys())

np.random.seed(42)
np.random.shuffle(cluster_ids)
split_idx = int(len(cluster_ids) * 0.9)

train_clusters = cluster_ids[:split_idx]
val_clusters = cluster_ids[split_idx:]

def get_seqs_from_clusters(c_list, cluster_map, id_to_seq):
    seq_indices = []
    for c in c_list:
        seq_indices.extend(cluster_map[c])
    # 从 id 映射回原始序列
    return [id_to_seq[int(idx.split('_')[1])] for idx in seq_indices]

id_to_seq = {i: seq for i, seq in enumerate(unique_seqs)}
train_seqs = get_seqs_from_clusters(train_clusters, clusters, id_to_seq)
val_seqs = get_seqs_from_clusters(val_clusters, clusters, id_to_seq)

# 保存 CSV
pd.DataFrame({'AA_sequence': train_seqs}).to_csv(os.path.join(output_dir, 'train.csv'), index=False)
pd.DataFrame({'AA_sequence': val_seqs}).to_csv(os.path.join(output_dir, 'val.csv'), index=False)
print(f"数据集划分完成。训练集: {len(train_seqs)}, 验证集: {len(val_seqs)}")

# 5. UMAP 降维分析
print("开始 UMAP 降维分析...")
n_sample = 1000
train_sub = np.random.choice(train_seqs, min(n_sample, len(train_seqs)), replace=False)
val_sub = np.random.choice(val_seqs, min(n_sample, len(val_seqs)), replace=False)

combined_sub = list(train_sub) + list(val_sub)
labels = ['Train'] * len(train_sub) + ['Val'] * len(val_sub)

# 使用 3-mer 特征化序列
vectorizer = CountVectorizer(analyzer='char', ngram_range=(3, 3))
X = vectorizer.fit_transform(combined_sub).toarray()

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
embedding = reducer.fit_transform(X)

# 绘图
plt.figure(figsize=(10, 7))
for label in ['Train', 'Val']:
    idx = [i for i, l in enumerate(labels) if l == label]
    plt.scatter(embedding[idx, 0], embedding[idx, 1], label=label, s=10, alpha=0.6)

plt.legend()
plt.title("UMAP projection of AAV Sequences (Clustered Split)")
plt.savefig(os.path.join(output_dir, 'umap_validation.png'))
print(f"可视化结果已保存至 {output_dir}/umap_validation.png")