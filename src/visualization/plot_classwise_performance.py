
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

classes = ["Other disease (non)", "Flavescence doree (oui)", "Healthy (sain)"]

model_scores = {
    "Logistic Regression": [0.62, 0.65, 0.78],
    "PCA + Logistic Regression": [0.66, 0.68, 0.75],
    "SVM": [0.59, 0.72, 0.67],
    "Random Forest": [0.61, 0.64, 0.77]
}

x = np.arange(len(classes))
width = 0.19

fig, ax = plt.subplots(figsize=(12, 6))

for i, (model, scores) in enumerate(model_scores.items()):
    ax.bar(
        x + (i - 1.5) * width,
        scores,
        width,
        label=model
    )

ax.set_title(
    "Class-wise F1-score Comparison",
    fontsize=14,
    fontweight="bold"
)
ax.set_ylabel("F1-score")
ax.set_xlabel("Grapevine Classes")
ax.set_xticks(x)
ax.set_xticklabels(classes)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

output_path = FIGURE_DIR / "classwise_f1_comparison.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"Class-wise graph saved to: {output_path}")
