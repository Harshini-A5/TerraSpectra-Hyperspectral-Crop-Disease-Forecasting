
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# PCA + Logistic Regression confusion matrix
matrix = np.array([
    [50, 19, 11],
    [19, 53, 8],
    [3, 3, 38]
])

class_names = [
    "Other disease (non)",
    "Flavescence doree (oui)",
    "Healthy (sain)"
]

fig, ax = plt.subplots(figsize=(9, 7))

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=True
)

ax.set_title(
    "Confusion Matrix - PCA + Logistic Regression",
    fontsize=14,
    fontweight="bold"
)

plt.xticks(rotation=15, ha="right")
plt.tight_layout()

output_path = FIGURE_DIR / "pca_logistic_confusion_matrix.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Confusion matrix saved to: {output_path}")

