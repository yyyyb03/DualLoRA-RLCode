import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any

import sys
sys.path.append("/home/data2/public/guoweis/pretrain/agent/")

# Adjust the import path according to your project structure
try:
    from tasks.design_AAV.DualLoRA_inference_code.inference import AAVPredictor
    from tasks.design_AAV.DualLoRA_inference_code.inference import GaussianRankScaler
except ImportError:
    # Fallback to relative import if running from a specific directory
    from DualLoRA_inference_code.inference import AAVPredictor


def load_and_prepare_data(
    rl_path: str, 
    sft_path: str, 
    train_path: str
) -> pd.DataFrame:
    """
    Load sequences from RL, SFT, and Train datasets and format them into a unified DataFrame.
    """
    # 1. Load data
    df_rl: pd.DataFrame = pd.read_csv(rl_path)
    df_sft: pd.DataFrame = pd.read_csv(sft_path)
    df_train: pd.DataFrame = pd.read_csv(train_path)

    # 2. Extract sequences and drop missing values
    seqs_rl: List[str] = df_rl['AASeq'].dropna().astype(str).tolist()
    seqs_sft: List[str] = df_sft['AASeq'].dropna().astype(str).tolist()
    seqs_train: List[str] = df_train['AA_sequence'].dropna().astype(str).tolist()

    # 3. Create a structured list of dictionaries
    data_records: List[Dict[str, str]] = []
    
    for seq in seqs_train:
        data_records.append({"Source": "Train", "Sequence": seq})
    for seq in seqs_sft:
        data_records.append({"Source": "SFT", "Sequence": seq})
    for seq in seqs_rl:
        data_records.append({"Source": "RL", "Sequence": seq})

    return pd.DataFrame(data_records)


def predict_metrics(
    df: pd.DataFrame, 
    checkpoint_dir: str, 
    device: str = "cuda:0"
) -> pd.DataFrame:
    """
    Run the AAVPredictor on unique sequences to save compute, 
    then map the predictions back to the full dataset.
    """
    print("Loading AAVPredictor model...")
    predictor = AAVPredictor(checkpoint_dir=checkpoint_dir, device=device)
    
    # Extract unique sequences to avoid redundant predictions
    unique_seqs: List[str] = df['Sequence'].unique().tolist()
    print(f"Running inference on {len(unique_seqs)} unique sequences...")
    
    # Call the predictor
    preds_df: pd.DataFrame = predictor.predict(unique_seqs, sources=None)
    
    # Ensure the returned dataframe aligns with the unique_seqs list
    # Create a mapping dictionary for fast lookup
    metrics: List[str] = [
        'htfr1_absolute', 
        'mtfr1_absolute', 
        'hufc_absolute', 
        'liver_enr_absolute', 
        'tfr1_brain_enr_absolute',
        'fitness_absolute'
    ]
    
    pred_mapping: Dict[str, Dict[str, float]] = {}
    for idx, row in preds_df.iterrows():
        seq: str = unique_seqs[idx]
        pred_mapping[seq] = {metric: row[metric] for metric in metrics}
        
    # Map predictions back to the original full dataframe
    print("Mapping predictions back to the dataset...")
    for metric in metrics:
        df[metric] = df['Sequence'].map(lambda x: pred_mapping[x][metric])
        
    return df


def plot_and_save_metrics(df: pd.DataFrame, save_dir: str) -> None:
    """
    Generate boxplots with overlaid scatter points (jitter) for each metric
    using a blue color palette, and save them to the specified directory.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    metrics: List[str] = [
        'htfr1_absolute', 
        'mtfr1_absolute', 
        'hufc_absolute', 
        'liver_enr_absolute', 
        'tfr1_brain_enr_absolute'
    ]
    
    # Define order to show progression: Train -> SFT -> RL
    source_order: List[str] = ["Train", "SFT", "RL"]
    
    # Set seaborn style
    sns.set_theme(style="whitegrid")
    
    for metric in metrics:
        plt.figure(figsize=(8, 6))
        
        # 1. Boxplot (Blue palette, hide outliers to avoid duplication with stripplot)
        sns.boxplot(
            data=df, 
            x="Source", 
            y=metric, 
            order=source_order,
            palette="Blues", 
            showfliers=False,
            width=0.5
        )
        
        # 2. Stripplot (Scatter points with jitter, using a dark blue color)
        sns.stripplot(
            data=df, 
            x="Source", 
            y=metric, 
            order=source_order,
            color="#08306b", # Dark blue hex
            alpha=0.4,       # Transparency to handle density
            jitter=True, 
            size=4
        )
        
        # 3. Formatting
        plt.title(f"Distribution of {metric} across Models", fontsize=14, pad=15)
        plt.xlabel("Data Source", fontsize=12)
        plt.ylabel(metric, fontsize=12)
        plt.tight_layout()
        
        # 4. Save plot
        save_path: str = os.path.join(save_dir, f"{metric}_boxplot.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        
        print(f"Saved plot: {save_path}")


def main() -> None:
    # 1. Define paths
    rl_file: str = "tasks/design_AAV/result/exps/GDPO_AAV_Design_Finetuning_run1/generated_sequences.csv"
    sft_file: str = "tasks/design_AAV/result/exps/AAV_Design_FT-20260318_1244/final_aav_model/generated_sequences.csv"
    train_file: str = "tasks/design_AAV/result/train.csv"
    output_dir: str = "tasks/design_AAV/result"
    
    # NOTE: Please modify the checkpoint directory to your actual DualLoRA model path
    checkpoint_dir: str = "tasks/design_AAV/DualLoRA_inference_code/model_checkpoints/Dual_LoRA_650M_hufc-batchemb32-decoupling2"
    
    # 2. Execute pipeline
    print("Step 1: Loading data...")
    df_combined: pd.DataFrame = load_and_prepare_data(rl_file, sft_file, train_file)
    
    print("Step 2: Predicting metrics...")
    df_scored: pd.DataFrame = predict_metrics(df_combined, checkpoint_dir=checkpoint_dir, device="cuda:0")
    
    print("Step 3: Generating visualizations...")
    plot_and_save_metrics(df_scored, save_dir=output_dir)
    
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()