
import csv
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "grapevine_model_dataset.csv"
REPORT_FILE = ROOT / "reports" / "class_weight_tuning.txt"

FEATURES = [f"Var{i}" for i in range(9, 213)]
CLASSES = ["non", "oui", "sain"]

WEIGHT_OPTIONS = {
    "balanced": "balanced",
    "equal": None,
    "custom_1": {"non": 1.0, "oui": 1.0, "sain": 1.5},
    "custom_2": {"non": 1.1, "oui": 1.0, "sain": 1.5},
    "custom_3": {"non": 1.2, "oui": 1.0, "sain": 1.5},
}


def load_data():
    with DATA_FILE.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    X = [[float(row[col]) for col in FEATURES] for row in rows]
    y = [row["disease_label"] for row in rows]
    groups = [row["plot"] for row in rows]

    return X, y, groups


def create_model(weights):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95)),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=5000,
            class_weight=weights,
            random_state=42
        ))
    ])


X, y, groups = load_data()
logo = LeaveOneGroupOut()

results = []

print("========== CLASS WEIGHT EXPERIMENT ==========")

for name, weights in WEIGHT_OPTIONS.items():
    actual = []
    predicted = []
    fold_scores = []

    print(f"\nTesting: {name}")

    for train_idx, test_idx in logo.split(X, y, groups):
        X_train = [X[i] for i in train_idx]
        X_test = [X[i] for i in test_idx]
        y_train = [y[i] for i in train_idx]
        y_test = [y[i] for i in test_idx]

        model = create_model(weights)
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

    macro = f1_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    class_scores = f1_score(
        actual,
        predicted,
        labels=CLASSES,
        average=None,
        zero_division=0
    )

    mean_fold = sum(fold_scores) / len(fold_scores)

    results.append({
        "name": name,
        "macro": macro,
        "mean_fold": mean_fold,
        "class_scores": class_scores,
        "actual": actual,
        "predicted": predicted
    })

    print(f"Mean fold macro F1: {mean_fold:.4f}")
    print(f"Overall macro F1: {macro:.4f}")

    for label, score in zip(CLASSES, class_scores):
        print(f"{label} F1: {score:.4f}")


best = max(results, key=lambda item: item["macro"])

print("\n========== BEST CONFIGURATION ==========")
print(f"Configuration: {best['name']}")
print(f"Mean fold macro F1: {best['mean_fold']:.4f}")
print(f"Overall macro F1: {best['macro']:.4f}")

print("\nClassification report:")
print(classification_report(
    best["actual"],
    best["predicted"],
    labels=CLASSES,
    zero_division=0
))

with REPORT_FILE.open("w", encoding="utf-8") as file:
    for result in results:
        file.write(f"\nConfiguration: {result['name']}\n")
        file.write(f"Mean fold F1: {result['mean_fold']:.4f}\n")
        file.write(f"Overall macro F1: {result['macro']:.4f}\n")

        for label, score in zip(CLASSES, result["class_scores"]):
            file.write(f"{label} F1: {score:.4f}\n")

    file.write(f"\nBest configuration: {best['name']}\n")

print(f"\nReport saved: {REPORT_FILE}")
print("\nExperiment completed.")
