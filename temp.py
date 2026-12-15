import pandas as pd

# 定义前后缀
prefix = "NPVATESYGQVATNHQ"
suffix = "TGWVQNQGILPGMVWQDR"

# 文件路径（请根据实际情况调整，这里假设文件在当前工作目录）
input_file = "yyb_588-7nnk1_htfr1_mtfr1_fc_avi-pulldown_raw_rpm0.5+.csv"
output_file = "yyb_588-7nnk1_for_tfr1_sft.csv"

# 读取数据
df = pd.read_csv(input_file)

# 检查 AA_sequence 列是否存在
if 'AA_sequence' not in df.columns:
    raise ValueError("CSV文件中没有找到 'AA_sequence' 列")

# 添加前后缀
df['AA_sequence'] = prefix + df['AA_sequence'].astype(str) + suffix

# 只保留 AA_sequence 列
df = df[['AA_sequence']]

# 保存结果，不包含行索引
df.to_csv(output_file, index=False)

print(f"处理完成！共处理 {len(df)} 条序列，文件已保存为 {output_file}")