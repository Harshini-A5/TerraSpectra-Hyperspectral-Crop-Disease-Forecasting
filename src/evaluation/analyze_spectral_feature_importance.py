
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FEATURE_COLUMNS = [f"Var{i}" for i in range(9, 213)]

RANDOM_STATE = 42
N_REPEATS = 10


def load_dataset(file_path):
    with file_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    X = [
        [float(row[column]) for column in FEATURE_COLUMNS]
        for row in rows
    ]

    y = [row["disease_label"] for row in rows]

    return X, y


print("Loading training and test datasets...", flush=True)

X_train, y_train = load_dataset(DATA_DIR / "train_dataset.csv")
X_test, y_test = load_dataset(DATA_DIR / "test_dataset.csv")

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Spectral features: {len(FEATURE_COLUMNS)}")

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

print(f"Baseline test macro F1: {baseline_f1:.4f}")

print(
    "\nCalculating permutation importance for 204 spectral bands...",
    flush=True
)

importance_result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=N_REPEATS,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

results = []

for index, feature in enumerate(FEATURE_COLUMNS):
    results.append({
        "spectral_band": feature,
        "importance_mean": float(
            importance_result.importances_mean[index]
        ),
        "importance_std": float(
            importance_result.importances_std[index]
        )
    })

results.sort(
    key=lambda item: item["importance_mean"],
    reverse=True
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

csv_file = REPORT_DIR / "spectral_feature_importance.csv"
text_file = REPORT_DIR / "spectral_feature_importance.txt"
figure_file = FIGURE_DIR / "top_spectral_features.png"

with csv_file.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "spectral_band",
            "importance_mean",
            "importance_std"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

lines = [
    "SPECTRAL FEATURE IMPORTANCE ANALYSIS",
    "=" * 50,
    "Method: Permutation Importance",
    "Model: PCA + Logistic Regression",
    f"Training samples: {len(X_train)}",
    f"Test samples: {len(X_test)}",
    f"Spectral bands analysed: {len(FEATURE_COLUMNS)}",
    f"Permutation repeats: {N_REPEATS}",
    f"Baseline test macro F1: {baseline_f1:.4f}",
    "",
    "TOP 20 IMPORTANT SPECTRAL BANDS",
    "-" * 50
]

for rank, item in enumerate(results[:20], start=1):
    lines.append(
        f"{rank:2}. {item['spectral_band']} | "
        f"Importance: {item['importance_mean']:.6f} | "
        f"Std: {item['importance_std']:.6f}"
    )

lines.extend([
    "",
    "INTERPRETATION",
    "-" * 50,
    "Higher positive importance means shuffling that band",
    "reduced the model's macro F1 score.",
    "Near-zero or negative importance indicates little",
    "measured contribution under this evaluation.",
    "",
    "Note: These are model-dependent permutation scores,",
    "not proof of biological or causal importance."
])

text_file.write_text("\n".join(lines), encoding="utf-8")

top_features = results[:15]

plt.figure(figsize=(10, 7))

plt.barh(
    [item["spectral_band"] for item in reversed(top_features)],
    [item["importance_mean"] for item in reversed(top_features)],
    xerr=[
        item["importance_std"] for item in reversed(top_features)
    ],
    capsize=3
)

plt.xlabel("Mean decrease in macro F1 after permutation")
plt.ylabel("Spectral band")
plt.title("Top 15 Spectral Bands - Permutation Importance")
plt.tight_layout()
plt.savefig(figure_file, dpi=300)
plt.close()

print("\nTOP 20 IMPORTANT SPECTRAL BANDS")

for rank, item in enumerate(results[:20], start=1):
    print(
        f"{rank:2}. {item['spectral_band']} | "
        f"Importance: {item['importance_mean']:.6f}"
    )

print(f"\nCSV report saved: {csv_file}")
print(f"Text report saved: {text_file}")
print(f"Graph saved: {figure_file}")

print("\nSpectral feature importance analysis completed.")
