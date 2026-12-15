import os
import re
import matplotlib.pyplot as plt
from typing import List, Dict

def parse_and_plot_aav_logs():
    # 1. Path definitions
    log_file_path: str = "tasks/design_AAV/result/exps/GDPO_AAV_Design_Finetuning_run1/log.txt"
    output_dir: str = "tasks/design_AAV/result"
    os.makedirs(output_dir, exist_ok=True)

    # 2. Metric names to extract
    metrics: List[str] = [
        "Avg Weighted Reward", 
        "format_reward", 
        "htfr1_specificity", 
        "mtfr1_specificity", 
        "de_liver", 
        "transduction"
    ]
    
    # Initialize dictionary to store list of strings for each metric
    extracted_data: Dict[str, List[str]] = {m: [] for m in metrics}

    # 3. Regular Expression extraction
    # This pattern looks for the metric name followed by a colon and the numeric value
    # It captures positive/negative integers and floats
    if not os.path.exists(log_file_path):
        print(f"Error: Log file not found at {log_file_path}")
        return

    with open(log_file_path, "r") as f:
        for line in f:
            if "Avg Weighted Reward" in line:
                for metric in metrics:
                    # Regex pattern: find metric name, optional space, colon, optional space, then digits/dots/signs
                    pattern = rf"{metric}:\s*([\d\.-]+)"
                    match = re.search(pattern, line)
                    if match:
                        extracted_data[metric].append(match.group(1))

    # 4. Plotting
    # Use a blue color palette
    blue_colors: List[str] = ["#003366", "#004080", "#0059b3", "#0073e6", "#3399ff", "#80bfff"]
    
    for idx, metric in enumerate(metrics):
        str_values: List[str] = extracted_data[metric]
        if not str_values:
            print(f"Warning: No data found for metric '{metric}'")
            continue
            
        # Convert string values to float for plotting
        float_values: List[float] = [float(v) for v in str_values]
        steps: List[int] = list(range(len(float_values)))

        plt.figure(figsize=(10, 5))
        plt.plot(
            steps, 
            float_values, 
            color=blue_colors[idx % len(blue_colors)], 
            linewidth=2,
            label=metric
        )
        
        # Formatting
        plt.title(f"AAV Design Metric: {metric}", fontsize=14)
        plt.xlabel("Log Entry (Step)", fontsize=12)
        plt.ylabel("Value", fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()

        # Save the plot
        # Clean filename: replace spaces with underscores
        safe_name = metric.lower().replace(" ", "_")
        save_path = os.path.join(output_dir, f"{safe_name}_line_plot.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Generated plot: {save_path}")
        plt.close()

if __name__ == "__main__":
    parse_and_plot_aav_logs()