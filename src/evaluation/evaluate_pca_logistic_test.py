
import csv
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_FILE = PROJECT_ROOT / "reports" / "pca_logistic_test_evaluation.txt"

FEATURE_COLUMNS = [f"Var{i}" for i in range(9, 213)]
TARGET_COLUMN = "disease_label"


def load_dataset(file_path):
    with file_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    X = [[float(row[column]) for column in FEATURE_COLUMNS] for row in rows]
    y = [row[TARGET_COLUMN] for row in rows]
    return X, y


print("Loading training and test datasets...", flush=True)

X_train, y_train = load_dataset(DATA_DIR / "train_dataset.csv")
X_test, y_test = load_dataset(DATA_DIR / "test_dataset.csv")

print(f"Training samples: {len(X_train)}", flush=True)
print(f"Test samples: {len(X_test)}", flush=True)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95)),
    ("classifier", LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=42
    ))
])

print("\nTraining PCA + Logistic Regression...", flush=True)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")
pca = model.named_steps["pca"]

report = classification_report(
    y_test,
    predictions,
    labels=["non", "oui", "sain"],
    target_names=[
        "Other disease (non)",
        "Flavescence doree (oui)",
        "Healthy (sain)"
    ],
    zero_division=0
)

matrix = confusion_matrix(
    y_test, predictions, labels=["non", "oui", "sain"]
)

results = f"""
PCA + LOGISTIC REGRESSION - HELD-OUT TEST EVALUATION
===================================================
Training samples: {len(X_train)}
Test samples: {len(X_test)}
PCA components retained: {pca.n_components_}
Explained variance retained: {sum(pca.explained_variance_ratio_):.4f}

Accuracy: {accuracy:.4f}
Macro F1-score: {macro_f1:.4f}

CLASSIFICATION REPORT
---------------------
{report}

CONFUSION MATRIX
----------------
Label order: non, oui, sain
{matrix}

The model was trained only on the training dataset.
The test dataset was kept separate for evaluation.
"""

print(results, flush=True)

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
REPORT_FILE.write_text(results, encoding="utf-8")

print(f"Evaluation report saved: {REPORT_FILE}", flush=True)
