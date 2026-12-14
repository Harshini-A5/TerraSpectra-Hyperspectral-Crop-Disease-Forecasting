
import csv
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "grapevine_model_dataset.csv"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_FILE = REPORT_DIR / "nested_vs_balanced_comparison.txt"

FEATURE_COLUMNS = [f"Var{i}" for i in range(9, 213)]
TARGET_COLUMN = "disease_label"
GROUP_COLUMN = "plot"

CLASS_LABELS = ["non", "oui", "sain"]
RANDOM_STATE = 42

WEIGHT_OPTIONS = {
    "balanced": "balanced",
    "equal": None,
    "custom_1": {"non": 1.0, "oui": 1.0, "sain": 1.5},
    "custom_2": {"non": 1.1, "oui": 1.0, "sain": 1.5},
    "custom_3": {"non": 1.2, "oui": 1.0, "sain": 1.5},
}


def load_dataset():
    with DATA_FILE.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    X = [[float(row[column]) for column in FEATURE_COLUMNS] for row in rows]
    y = [row[TARGET_COLUMN] for row in rows]
    groups = [row[GROUP_COLUMN] for row in rows]

    return X, y, groups


def create_model(class_weight):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95)),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=5000,
            class_weight=class_weight,
            random_state=RANDOM_STATE
        ))
    ])


def select_weights(X, y, groups):
    logo = LeaveOneGroupOut()
    scores = {}

    for name, weights in WEIGHT_OPTIONS.items():
        fold_scores = []

        for train_idx, validation_idx in logo.split(X, y, groups):
            X_train = [X[i] for i in train_idx]
            y_train = [y[i] for i in train_idx]
            X_val = [X[i] for i in validation_idx]
            y_val = [y[i] for i in validation_idx]

            model = create_model(weights)
            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            fold_scores.append(f1_score(
                y_val,
                predictions,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0
            ))

        scores[name] = sum(fold_scores) / len(fold_scores)

    best_name = max(scores, key=scores.get)
    return best_name, scores


def main():
    X, y, groups = load_dataset()

    outer_logo = LeaveOneGroupOut()

    baseline_actual = []
    baseline_predicted = []

    tuned_actual = []
    tuned_predicted = []

    baseline_fold_scores = []
    tuned_fold_scores = []

    report = []

    print("========== NESTED MODEL VS FIXED BASELINE ==========")

    for fold, (train_idx, test_idx) in enumerate(
        outer_logo.split(X, y, groups), start=1
    ):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        groups_train = [groups[i] for i in train_idx]

        X_test = [X[i] for i in test_idx]
        y_test = [y[i] for i in test_idx]

        held_out_plot = groups[test_idx[0]]

        print(f"\nFold {fold}: {held_out_plot}")

        # Fixed balanced baseline
        baseline = create_model("balanced")
        baseline.fit(X_train, y_train)
        baseline_predictions = baseline.predict(X_test)

        # Select weights using only outer training plots
        best_name, inner_scores = select_weights(
            X_train, y_train, groups_train
        )

        tuned_model = create_model(WEIGHT_OPTIONS[best_name])
        tuned_model.fit(X_train, y_train)
        tuned_predictions = tuned_model.predict(X_test)

        baseline_f1 = f1_score(
            y_test, baseline_predictions,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0
        )

        tuned_f1 = f1_score(
            y_test, tuned_predictions,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0
        )

        baseline_fold_scores.append(baseline_f1)
        tuned_fold_scores.append(tuned_f1)

        baseline_actual.extend(y_test)
        baseline_predicted.extend(baseline_predictions)

        tuned_actual.extend(y_test)
        tuned_predicted.extend(tuned_predictions)

        difference = tuned_f1 - baseline_f1

        print(f"Selected weights: {best_name}")
        print(f"Baseline macro F1: {baseline_f1:.4f}")
        print(f"Tuned macro F1: {tuned_f1:.4f}")
        print(f"Difference: {difference:+.4f}")

        report.append(
            f"\nFold {fold}: {held_out_plot}\n"
            f"Selected weights: {best_name}\n"
            f"Inner validation scores: {inner_scores}\n"
            f"Baseline macro F1: {baseline_f1:.4f}\n"
            f"Tuned macro F1: {tuned_f1:.4f}\n"
            f"Difference: {difference:+.4f}\n"
        )

    baseline_mean = sum(baseline_fold_scores) / len(baseline_fold_scores)
    tuned_mean = sum(tuned_fold_scores) / len(tuned_fold_scores)

    baseline_overall = f1_score(
        baseline_actual, baseline_predicted,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    tuned_overall = f1_score(
        tuned_actual, tuned_predicted,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    baseline_accuracy = accuracy_score(
        baseline_actual, baseline_predicted
    )

    tuned_accuracy = accuracy_score(
        tuned_actual, tuned_predicted
    )

    print("\n========== FINAL COMPARISON ==========")
    print(f"Baseline mean fold macro F1: {baseline_mean:.4f}")
    print(f"Tuned mean fold macro F1: {tuned_mean:.4f}")
    print(f"Mean fold difference: {tuned_mean - baseline_mean:+.4f}")

    print(f"\nBaseline overall macro F1: {baseline_overall:.4f}")
    print(f"Tuned overall macro F1: {tuned_overall:.4f}")
    print(f"Overall macro F1 difference: {tuned_overall - baseline_overall:+.4f}")

    print(f"\nBaseline accuracy: {baseline_accuracy:.4f}")
    print(f"Tuned accuracy: {tuned_accuracy:.4f}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        file.write("TERRASPECTRA - NESTED TUNING COMPARISON\n")
        file.write("Fixed balanced baseline vs nested class-weight selection\n")
        file.writelines(report)

        file.write("\n========== FINAL COMPARISON ==========\n")
        file.write(f"Baseline fold scores: {baseline_fold_scores}\n")
        file.write(f"Tuned fold scores: {tuned_fold_scores}\n")
        file.write(f"Baseline mean fold macro F1: {baseline_mean:.4f}\n")
        file.write(f"Tuned mean fold macro F1: {tuned_mean:.4f}\n")
        file.write(f"Mean fold difference: {tuned_mean - baseline_mean:+.4f}\n")
        file.write(f"Baseline overall macro F1: {baseline_overall:.4f}\n")
        file.write(f"Tuned overall macro F1: {tuned_overall:.4f}\n")
        file.write(f"Baseline accuracy: {baseline_accuracy:.4f}\n")
        file.write(f"Tuned accuracy: {tuned_accuracy:.4f}\n")

    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()
