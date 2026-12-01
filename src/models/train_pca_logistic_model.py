
import csv
from pathlib import Path

import joblib
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "grapevine_model_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_FILE = MODEL_DIR / "pca_logistic_grapevine_classifier.joblib"

FEATURE_COLUMNS = [f"Var{i}" for i in range(9, 213)]
TARGET_COLUMN = "disease_label"
RANDOM_STATE = 42


def load_dataset():
    with DATA_FILE.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    X = [
        [float(row[column]) for column in FEATURE_COLUMNS]
        for row in rows
    ]

    y = [row[TARGET_COLUMN] for row in rows]

    return X, y


print("Loading processed grapevine dataset...")

X, y = load_dataset()

print(f"Total samples: {len(X)}")
print(f"Spectral features: {len(FEATURE_COLUMNS)}")
print(f"Classes: {sorted(set(y))}")

model = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95)),
    ("classifier", LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ))
])

print("\nTraining PCA + Logistic Regression model...")

model.fit(X, y)

pca = model.named_steps["pca"]

print(f"\nPCA components retained: {pca.n_components_}")
print(
    "Explained variance retained: "
    f"{sum(pca.explained_variance_ratio_):.4f}"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_FILE)

print(f"\nSaved PCA model: {MODEL_FILE}")

print("\nChecking saved model...")

loaded_model = joblib.load(MODEL_FILE)

predictions = loaded_model.predict(X[:5])

print(f"Test predictions on 5 sample records: {predictions}")
print(f"Expected classes: {loaded_model.classes_}")

print("\nPCA model training and loading validation completed.")
