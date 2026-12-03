
import csv
from pathlib import Path
from collections import Counter, defaultdict

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
REPORT_FILE = ROOT / "reports" / "pca_misclassification_analysis.txt"

FEATURES = [f"Var{i}" for i in range(9, 213)]


def load_dataset(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    X = [[float(row[col]) for col in FEATURES] for row in rows]
    y = [row["disease_label"] for row in rows]
    metadata = [
        {
            "sample_id": row["sample_id"],
            "variety": row["variety"],
            "plot": row["plot"],
        }
        for row in rows
    ]
    return X, y, metadata


print("Loading datasets...", flush=True)

X_train, y_train, _ = load_dataset(DATA_DIR / "train_dataset.csv")
X_test, y_test, metadata = load_dataset(DATA_DIR / "test_dataset.csv")

model = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95)),
    ("classifier", LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=42
    ))
])

print("Training PCA + Logistic Regression...", flush=True)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")

variety_total = Counter()
variety_errors = Counter()
plot_total = Counter()
plot_errors = Counter()
class_total = Counter()
class_errors = Counter()
errors = []

for actual, predicted, details in zip(y_test, predictions, metadata):
    variety = details["variety"]
    plot = details["plot"]

    variety_total[variety] += 1
    plot_total[plot] += 1
    class_total[actual] += 1

    if actual != predicted:
        variety_errors[variety] += 1
        plot_errors[plot] += 1
        class_errors[actual] += 1
        errors.append(
            (details["sample_id"], actual, predicted, variety, plot)
        )


def percentage(errors, total):
    return (errors / total * 100) if total else 0


lines = [
    "PCA MISCLASSIFICATION ANALYSIS",
    "=" * 45,
    f"Training samples: {len(X_train)}",
    f"Test samples: {len(X_test)}",
    f"Accuracy: {accuracy:.4f}",
    f"Macro F1-score: {macro_f1:.4f}",
    f"Incorrect predictions: {len(errors)}",
    "",
    "ERRORS BY ACTUAL CLASS",
    "-" * 45,
]

for label in ["non", "oui", "sain"]:
    total = class_total[label]
    count = class_errors[label]
    lines.append(
        f"{label}: {count}/{total} errors "
        f"({percentage(count, total):.2f}%)"
    )

lines.extend(["", "ERROR RATE BY GRAPE VARIETY", "-" * 45])

for variety in sorted(variety_total):
    total = variety_total[variety]
    count = variety_errors[variety]
    lines.append(
        f"{variety}: {count}/{total} "
        f"({percentage(count, total):.2f}%)"
    )

lines.extend(["", "ERROR RATE BY VINEYARD PLOT", "-" * 45])

for plot in sorted(plot_total):
    total = plot_total[plot]
    count = plot_errors[plot]
    lines.append(
        f"{plot}: {count}/{total} "
        f"({percentage(count, total):.2f}%)"
    )

lines.extend(["", "INCORRECTLY CLASSIFIED SAMPLES", "-" * 45])

for sample_id, actual, predicted, variety, plot in errors:
    lines.append(
        f"{sample_id} | Actual: {actual} | Predicted: {predicted} "
        f"| Variety: {variety} | Plot: {plot}"
    )

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines), flush=True)
print(f"\nReport saved: {REPORT_FILE}", flush=True)
