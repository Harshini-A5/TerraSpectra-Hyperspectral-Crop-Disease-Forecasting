
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Plot-based validation results
models = [
    "Logistic Regression",
    "PCA + Logistic Regression",
    "SVM",
    "Random Forest"
]

mean_fold_f1 = [0.6838, 0.7107, 0.6725, 0.6820]
overall_f1 = [0.6851, 0.6981, 0.6581, 0.6719]
accuracy = [0.6716, 0.6912, 0.6618, 0.6569]

# Create comparison chart
x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(x - width, mean_fold_f1, width, label="Mean Fold Macro F1")
ax.bar(x, overall_f1, width, label="Overall Macro F1")
ax.bar(x + width, accuracy, width, label="Accuracy")

ax.set_title(
    "Model Performance Comparison - Unseen Vineyard Plots",
    fontsize=14,
    fontweight="bold"
)
ax.set_ylabel("Score")
ax.set_xlabel("Machine Learning Models")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=15, ha="right")
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

output_path = FIGURE_DIR / "plot_based_model_comparison.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
#plt.show()
plt.close()
print(f"Model comparison graph saved to: {output_path}")
