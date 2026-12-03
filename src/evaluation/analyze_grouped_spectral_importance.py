
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FEATURES = [f"Var{i}" for i in range(9, 213)]
GROUP_SIZE = 10
N_REPEATS = 20
RANDOM_STATE = 42


def load_dataset(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    X = [[float(row[col]) for col in FEATURES] for row in rows]
    y = [row["disease_label"] for row in rows]

    return X, y


print("Loading datasets...", flush=True)

X_train, y_train = load_dataset(DATA_DIR / "train_dataset.csv")
X_test, y_test = load_dataset(DATA_DIR / "test_dataset.csv")

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Spectral bands: {len(FEATURES)}")

model = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95)),
    ("classifier", LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ))
])

print("\nTraining PCA + Logistic Regression...", flush=True)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
baseline_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print(f"Baseline macro F1: {baseline_f1:.4f}")

groups = []

for start in range(0, len(FEATURES), GROUP_SIZE):
    end = min(start + GROUP_SIZE, len(FEATURES))
    groups.append(list(range(start, end)))

print(
    f"\nCalculating importance for {len(groups)} spectral groups...",
    flush=True
)

result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=N_REPEATS,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    max_samples=1.0
)

# The standard permutation function shuffles individual columns.
# Calculate group importance separately by shuffling all columns
# in each group using the same row permutation.

import numpy as np

X_test_array = np.asarray(X_test)
baseline_predictions = model.predict(X_test_array)
baseline_score = f1_score(
    y_test,
    baseline_predictions,
    average="macro"
)

rng = np.random.default_rng(RANDOM_STATE)
group_results = []

for group_number, indices in enumerate(groups, start=1):
    score_drops = []

    for repeat in range(N_REPEATS):
        shuffled_X = X_test_array.copy()
        row_order = rng.permutation(len(X_test_array))

        shuffled_X[:, indices] = X_test_array[row_order][:, indices]

        shuffled_predictions = model.predict(shuffled_X)
        shuffled_score = f1_score(
            y_test,
            shuffled_predictions,
            average="macro"
        )

        score_drops.append(baseline_score - shuffled_score)

    band_start = int(FEATURES[indices[0]].replace("Var", ""))
    band_end = int(FEATURES[indices[-1]].replace("Var", ""))

    group_results.append({
        "group": f"Var{band_start}-Var{band_end}",
        "importance_mean": float(np.mean(score_drops)),
        "importance_std": float(np.std(score_drops))
    })

group_results.sort(
    key=lambda item: item["importance_mean"],
    reverse=True
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

csv_path = REPORT_DIR / "grouped_spectral_importance.csv"
text_path = REPORT_DIR / "grouped_spectral_importance.txt"
figure_path = FIGURE_DIR / "grouped_spectral_importance.png"

with csv_path.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["group", "importance_mean", "importance_std"]
    )
    writer.writeheader()
    writer.writerows(group_results)

lines = [
    "GROUPED SPECTRAL FEATURE IMPORTANCE",
    "=" * 50,
    "Model: PCA + Logistic Regression",
    "Method: Grouped Permutation Importance",
    f"Training samples: {len(X_train)}",
    f"Test samples: {len(X_test)}",
    f"Spectral bands: {len(FEATURES)}",
    f"Group size: {GROUP_SIZE}",
    f"Permutation repeats: {N_REPEATS}",
    f"Baseline macro F1: {baseline_score:.4f}",
    "",
    "GROUP IMPORTANCE RESULTS",
    "-" * 50
]

for rank, item in enumerate(group_results, start=1):
    lines.append(
        f"{rank:2}. {item['group']} | "
        f"Importance: {item['importance_mean']:.6f} | "
        f"Std: {item['importance_std']:.6f}"
    )

lines.extend([
    "",
    "INTERPRETATION",
    "-" * 50,
    "Positive importance means shuffling the entire group",
    "reduced macro F1.",
    "Negative importance means shuffling the group improved",
    "macro F1 on this test set.",
    "These are model-dependent exploratory results."
])

text_path.write_text("\n".join(lines), encoding="utf-8")

plot_results = sorted(
    group_results,
    key=lambda item: item["importance_mean"]
)

plt.figure(figsize=(11, 8))
plt.barh(
    [item["group"] for item in plot_results],
    [item["importance_mean"] for item in plot_results],
    xerr=[item["importance_std"] for item in plot_results],
    capsize=3
)

plt.axvline(0, linewidth=1)
plt.xlabel("Decrease in macro F1 after group permutation")
plt.ylabel("Spectral band group")
plt.title("Grouped Spectral Permutation Importance")
plt.tight_layout()
plt.savefig(figure_path, dpi=300)
plt.close()

print("\nGROUPED SPECTRAL IMPORTANCE RESULTS")

for item in group_results:
    print(
        f"{item['group']}: "
        f"{item['importance_mean']:.6f}"
    )

print(f"\nCSV saved: {csv_path}")
print(f"Report saved: {text_path}")
print(f"Graph saved: {figure_path}")
print("\nGrouped spectral analysis completed.")
