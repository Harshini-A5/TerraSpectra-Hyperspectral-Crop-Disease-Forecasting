
import csv
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "grapevine_model_dataset.csv"
)

REPORT_FILE = PROJECT_ROOT / "reports" / "pca_tuning_results.txt"

FEATURE_COLUMNS = [f"Var{i}" for i in range(9, 213)]
TARGET_COLUMN = "disease_label"
GROUP_COLUMN = "plot"

CLASS_LABELS = ["non", "oui", "sain"]
C_VALUES = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


def load_dataset():
    with DATA_FILE.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    X = [
        [float(row[column]) for column in FEATURE_COLUMNS]
        for row in rows
    ]
    y = [row[TARGET_COLUMN] for row in rows]
    groups = [row[GROUP_COLUMN] for row in rows]

    return X, y, groups


def create_model(c_value):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95)),
        ("classifier", LogisticRegression(
            C=c_value,
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        ))
    ])


print("Loading dataset...")
X, y, groups = load_dataset()

logo = LeaveOneGroupOut()
results = []

print("\n========== PCA LOGISTIC REGRESSION TUNING ==========")

for c_value in C_VALUES:
    actual = []
    predicted = []
    fold_scores = []

    print(f"\nTesting C = {c_value}")

    for train_idx, test_idx in logo.split(X, y, groups):
        X_train = [X[i] for i in train_idx]
        X_test = [X[i] for i in test_idx]
        y_train = [y[i] for i in train_idx]
        y_test = [y[i] for i in test_idx]

        model = create_model(c_value)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        actual.extend(y_test)
        predicted.extend(predictions)

        fold_scores.append(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        )

    macro_f1 = f1_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    class_scores = f1_score(
        actual,
        predicted,
        labels=CLASS_LABELS,
        average=None,
        zero_division=0
    )

    results.append({
        "C": c_value,
        "macro_f1": macro_f1,
        "mean_fold_f1": sum(fold_scores) / len(fold_scores),
        "class_scores": class_scores,
        "actual": actual,
        "predicted": predicted
    })

    print(f"Mean fold macro F1: {sum(fold_scores)/len(fold_scores):.4f}")
    print(f"Overall macro F1: {macro_f1:.4f}")

    for label, score in zip(CLASS_LABELS, class_scores):
        print(f"{label} F1: {score:.4f}")


best = max(results, key=lambda item: item["macro_f1"])

print("\n========== BEST CONFIGURATION ==========")
print(f"Best C: {best['C']}")
print(f"Overall macro F1: {best['macro_f1']:.4f}")
print(f"Mean fold macro F1: {best['mean_fold_f1']:.4f}")

print("\nClass-wise report:")
print(classification_report(
    best["actual"],
    best["predicted"],
    labels=CLASS_LABELS,
    zero_division=0
))

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

with REPORT_FILE.open("w", encoding="utf-8") as file:
    file.write("TERRASPECTRA PCA LOGISTIC REGRESSION TUNING\n\n")

    for result in results:
        file.write(
            f"C={result['C']}, "
            f"Macro F1={result['macro_f1']:.4f}, "
            f"Mean Fold F1={result['mean_fold_f1']:.4f}\n"
        )

        for label, score in zip(CLASS_LABELS, result["class_scores"]):
            file.write(f"{label} F1={score:.4f}\n")

        file.write("\n")

    file.write(f"Best C: {best['C']}\n")
    file.write(f"Best macro F1: {best['macro_f1']:.4f}\n")

print(f"\nResults saved to: {REPORT_FILE}")
print("\nTuning experiment completed.")
