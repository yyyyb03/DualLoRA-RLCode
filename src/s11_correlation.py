import os
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Any

# Adjust the import path according to your project structure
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
    print("Loading data from CSV files...")
    df_rl: pd.DataFrame = pd.read_csv(rl_path)
    df_sft: pd.DataFrame = pd.read_csv(sft_path)
    df_train: pd.DataFrame = pd.read_csv(train_path)

    # Extract sequences and drop missing values
    seqs_rl: List[str] = df_rl['AASeq'].dropna().astype(str).tolist()
    seqs_sft: List[str] = df_sft['AASeq'].dropna().astype(str).tolist()
    seqs_train: List[str] = df_train['AA_sequence'].dropna().astype(str).tolist()

    # Create a structured list of dictionaries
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
    print("Initializing AAVPredictor...")
    predictor = AAVPredictor(checkpoint_dir=checkpoint_dir, device=device)
    
    # Extract unique sequences to avoid redundant predictions
    unique_seqs: List[str] = df['Sequence'].unique().tolist()
    print(f"Running inference on {len(unique_seqs)} unique sequences...")
    
    # Call the predictor
    preds_df: pd.DataFrame = predictor.predict(unique_seqs, sources=None)
    
    # We only need these three metrics for the scatter plots
    metrics: List[str] = ['htfr1_absolute', 'mtfr1_absolute', 'hufc_absolute']
    
    # Create a mapping dictionary for fast lookup
    pred_mapping: Dict[str, Dict[str, float]] = {}
    for idx, row in preds_df.iterrows():
        seq: str = unique_seqs[idx]
        pred_mapping[seq] = {metric: row[metric] for metric in metrics}
        
    # Map predictions back to the original full dataframe
    print("Mapping predictions back to the main dataset...")
    for metric in metrics:
        df[metric] = df['Sequence'].map(lambda x: pred_mapping[x][metric])
        
    return df


def plot_scatter_comparisons(df: pd.DataFrame, save_dir: str) -> None:
    """
    Generate and save scatter plots comparing hTfR1 and mTfR1 binding scores.
    Creates two plots: 
    1. Absolute values (hTfR1 vs mTfR1)
    2. Specificity/Fc values (hTfR1-Fc vs mTfR1-Fc, subtracting hufc_absolute)
    """
    print("Generating scatter plots...")
    os.makedirs(save_dir, exist_ok=True)

    # Calculate the Fc (Specificity) values by subtracting the unspecific noise (hufc_absolute)
    df['htfr1_fc'] = df['htfr1_absolute'] - df['hufc_absolute']
    df['mtfr1_fc'] = df['mtfr1_absolute'] - df['hufc_absolute']

    # Define highly distinct colors for each source.
    # Train: Light Grey (background)
    # SFT: Vibrant Blue (midground)
    # RL: Crimson Red (foreground, making the optimization highly visible)
    color_map: Dict[str, str] = {
        "Train": "#BDBDBD",  # Grey
        "SFT": "#2196F3",    # Blue
        "RL": "#D32F2F"      # Red
    }

    # Plotting order is critical: Plot Train first so it sits at the bottom,
    # preventing its massive point cloud from obscuring SFT and RL points.
    plot_order: List[str] = ["Train", "SFT", "RL"]

    # =====================================================================
    # Plot 1: hTfR1 vs mTfR1 Absolute Scatter Plot
    # =====================================================================
    plt.figure(figsize=(9, 8))
    
    for source in plot_order:
        subset_df = df[df['Source'] == source]
        plt.scatter(
            x=subset_df['htfr1_absolute'], 
            y=subset_df['mtfr1_absolute'],
            c=color_map[source],
            label=source,
            alpha=0.6,          # Semi-transparent to show point density
            s=25,               # Point size
            edgecolors='white', # Thin white edge for better distinction
            linewidths=0.3
        )

    plt.title("hTfR1 vs mTfR1 (Absolute Binding)", fontsize=16, pad=15)
    plt.xlabel("hTfR1 Absolute Score", fontsize=14)
    plt.ylabel("mTfR1 Absolute Score", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(title="Data Source", fontsize=12, title_fontsize=12, loc="upper left")
    
    abs_save_path: str = os.path.join(save_dir, "htfr1_mtfr1_scatter.png")
    plt.tight_layout()
    plt.savefig(abs_save_path, dpi=300)
    plt.close()
    print(f"Saved: {abs_save_path}")

    # =====================================================================
    # Plot 2: hTfR1-Fc vs mTfR1-Fc Specificity Plot
    # =====================================================================
    plt.figure(figsize=(9, 8))
    
    for source in plot_order:
        subset_df = df[df['Source'] == source]
        plt.scatter(
            x=subset_df['htfr1_fc'], 
            y=subset_df['mtfr1_fc'],
            c=color_map[source],
            label=source,
            alpha=0.6,
            s=25,
            edgecolors='white',
            linewidths=0.3
        )

    plt.title("hTfR1-Fc vs mTfR1-Fc (Specificity)", fontsize=16, pad=15)
    plt.xlabel("hTfR1-Fc (htfr1_absolute - hufc_absolute)", fontsize=14)
    plt.ylabel("mTfR1-Fc (mtfr1_absolute - hufc_absolute)", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(title="Data Source", fontsize=12, title_fontsize=12, loc="upper left")
    
    fc_save_path: str = os.path.join(save_dir, "htfr1_mtfr1_fc_single_point.png")
    plt.tight_layout()
    plt.savefig(fc_save_path, dpi=300)
    plt.close()
    print(f"Saved: {fc_save_path}")


def main() -> None:
    # 1. Define Paths
    rl_file: str = "tasks/design_AAV/result/exps/GDPO_AAV_Design_Finetuning_run1/generated_sequences.csv"
    sft_file: str = "tasks/design_AAV/result/exps/AAV_Design_FT-20260318_1244/final_aav_model/generated_sequences.csv"
    train_file: str = "tasks/design_AAV/result/train.csv"
    output_dir: str = "tasks/design_AAV/result"
    
    checkpoint_dir: str = "tasks/design_AAV/DualLoRA_inference_code/model_checkpoints/Dual_LoRA_650M_hufc-batchemb32-decoupling2"
    
    # 2. Execute Pipeline
    print("--- Starting Pipeline ---")
    
    # Step 1: Load data
    df_combined: pd.DataFrame = load_and_prepare_data(rl_file, sft_file, train_file)
    
    # Step 2: Predict scores
    df_scored: pd.DataFrame = predict_metrics(df_combined, checkpoint_dir=checkpoint_dir, device="cuda:0")
    
    # Step 3: Plot and Save
    plot_scatter_comparisons(df=df_scored, save_dir=output_dir)
    
    print("--- Pipeline Completed Successfully ---")


if __name__ == "__main__":
    main()