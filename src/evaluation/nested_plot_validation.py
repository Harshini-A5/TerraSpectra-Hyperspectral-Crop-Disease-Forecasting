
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
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "grapevine_model_dataset.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_FILE = REPORT_DIR / "nested_plot_validation.txt"

FEATURE_COLUMNS = [f"Var{i}" for i in range(9, 213)]
TARGET_COLUMN = "disease_label"
GROUP_COLUMN = "plot"

RANDOM_STATE = 42
CLASS_LABELS = ["non", "oui", "sain"]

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

    X = [
        [float(row[column]) for column in FEATURE_COLUMNS]
        for row in rows
    ]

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
    """Select weights using only the outer training plots."""

    inner_logo = LeaveOneGroupOut()
    scores = {}

    for option_name, weights in WEIGHT_OPTIONS.items():
        fold_scores = []

        for train_idx, validation_idx in inner_logo.split(
            X, y, groups
        ):
            X_train = [X[i] for i in train_idx]
            y_train = [y[i] for i in train_idx]

            X_validation = [X[i] for i in validation_idx]
            y_validation = [y[i] for i in validation_idx]

            model = create_model(weights)
            model.fit(X_train, y_train)

            predictions = model.predict(X_validation)

            score = f1_score(
                y_validation,
                predictions,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0
            )

            fold_scores.append(score)

        scores[option_name] = sum(fold_scores) / len(fold_scores)

    best_option = max(scores, key=scores.get)

    return best_option, scores


def main():
    print("Loading TerraSpectra dataset...")

    X, y, groups = load_dataset()

    unique_plots = sorted(set(groups))

    print(f"Total samples: {len(X)}")
    print(f"Spectral features: {len(FEATURE_COLUMNS)}")
    print(f"Vineyard plots: {len(unique_plots)}")

    outer_logo = LeaveOneGroupOut()

    actual_all = []
    predicted_all = []
    fold_scores = []
    report_lines = []

    print("\n========== NESTED LOPO VALIDATION ==========")

    for fold, (train_idx, test_idx) in enumerate(
        outer_logo.split(X, y, groups),
        start=1
    ):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        groups_train = [groups[i] for i in train_idx]

        X_test = [X[i] for i in test_idx]
        y_test = [y[i] for i in test_idx]

        held_out_plot = groups[test_idx[0]]

        print(f"\nOuter fold {fold}: {held_out_plot}")
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")

        best_option, tuning_scores = select_weights(
            X_train,
            y_train,
            groups_train
        )

        print("\nInner validation results:")

        for option, score in tuning_scores.items():
            print(f"{option}: {score:.4f}")

        print(f"Selected configuration: {best_option}")

        final_model = create_model(
            WEIGHT_OPTIONS[best_option]
        )

        final_model.fit(X_train, y_train)

        predictions = final_model.predict(X_test)

        outer_f1 = f1_score(
            y_test,
            predictions,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0
        )

        fold_scores.append(outer_f1)
        actual_all.extend(y_test)
        predicted_all.extend(predictions)

        print(f"Outer test macro F1: {outer_f1:.4f}")

        report_lines.append(
            f"\nOuter fold {fold}: {held_out_plot}\n"
        )
        report_lines.append(
            f"Selected weights: {best_option}\n"
        )
        report_lines.append(
            f"Inner scores: {tuning_scores}\n"
        )
        report_lines.append(
            f"Outer test macro F1: {outer_f1:.4f}\n"
        )

    overall_accuracy = accuracy_score(
        actual_all, predicted_all
    )

    overall_f1 = f1_score(
        actual_all,
        predicted_all,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    mean_outer_f1 = sum(fold_scores) / len(fold_scores)

    matrix = confusion_matrix(
        actual_all,
        predicted_all,
        labels=CLASS_LABELS
    )

    class_report = classification_report(
        actual_all,
        predicted_all,
        labels=CLASS_LABELS,
        target_names=[
            "Other disease (non)",
            "Flavescence doree (oui)",
            "Healthy (sain)"
        ],
        zero_division=0
    )

    print("\n========== FINAL NESTED VALIDATION ==========")
    print(f"Mean outer fold macro F1: {mean_outer_f1:.4f}")
    print(f"Overall macro F1: {overall_f1:.4f}")
    print(f"Overall accuracy: {overall_accuracy:.4f}")

    print("\nConfusion matrix:")
    print(matrix)

    print("\nClass-wise performance:")
    print(class_report)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        file.write("TERRASPECTRA - NESTED LOPO VALIDATION\n")
        file.write("Inner LOPO tuning, outer LOPO evaluation\n")
        file.writelines(report_lines)

        file.write("\n========== FINAL RESULTS ==========\n")
        file.write(f"Outer fold scores: {fold_scores}\n")
        file.write(f"Mean outer fold macro F1: {mean_outer_f1:.4f}\n")
        file.write(f"Overall macro F1: {overall_f1:.4f}\n")
        file.write(f"Overall accuracy: {overall_accuracy:.4f}\n")
        file.write(f"Confusion matrix:\n{matrix}\n")
        file.write(f"Class-wise performance:\n{class_report}\n")

    print(f"\nReport saved to: {REPORT_FILE}")
    print("\nNested validation completed successfully.")


if __name__ == "__main__":
    main()

