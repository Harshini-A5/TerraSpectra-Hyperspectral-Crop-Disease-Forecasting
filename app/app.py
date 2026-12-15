
import csv
import io
import math
import os
from pathlib import Path

import joblib
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "pca_logistic_grapevine_classifier.joblib"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

model = joblib.load(MODEL_PATH)
FEATURE_COUNT = model.n_features_in_

CLASS_NAMES = {
    "non": "Other disease",
    "oui": "Flavescence dorée",
    "sain": "Healthy",
}


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        uploaded_file = request.files.get("spectral_file")

        if not uploaded_file or not uploaded_file.filename:
            error = "Please select a CSV file."
        elif not uploaded_file.filename.lower().endswith(".csv"):
            error = "Please upload a file with the .csv extension."
        else:
            try:
                content = uploaded_file.read().decode("utf-8-sig")
                reader = csv.reader(io.StringIO(content))

                header = next(reader, None)
                sample_row = next(reader, None)

                if not header or not sample_row:
                    raise ValueError(
                        "The CSV must contain a header and at least one sample row."
                    )

                if len(header) == FEATURE_COUNT:
                    spectral_values = sample_row
                elif len(header) == FEATURE_COUNT + 4:
                    spectral_values = sample_row[-FEATURE_COUNT:]
                else:
                    raise ValueError(
                        f"Expected {FEATURE_COUNT} spectral columns, "
                        f"or {FEATURE_COUNT + 4} columns including metadata. "
                        f"Found {len(header)} columns."
                    )

                if len(spectral_values) != FEATURE_COUNT:
                    raise ValueError(
                        f"The sample row must contain {FEATURE_COUNT} spectral values."
                    )

                values = [float(value) for value in spectral_values]

                if not all(math.isfinite(value) for value in values):
                    raise ValueError("Spectral values must be finite numbers.")

                probabilities = model.predict_proba([values])[0]
                predicted_class = str(model.predict([values])[0])

                probability_items = [
                    {
                        "name": CLASS_NAMES.get(str(class_code), str(class_code)),
                        "value": round(float(probability) * 100, 2),
                    }
                    for class_code, probability in zip(
                        model.classes_, probabilities
                    )
                ]

                prediction = {
                    "class_code": predicted_class,
                    "class_name": CLASS_NAMES.get(
                        predicted_class, predicted_class
                    ),
                    "confidence": round(float(max(probabilities)) * 100, 2),
                    "probabilities": probability_items,
                }

            except UnicodeDecodeError:
                error = (
                    "The CSV encoding could not be read. "
                    "Please save it as UTF-8 CSV."
                )
            except (ValueError, IndexError, StopIteration) as exc:
                error = str(exc)
            except Exception:
                error = "An unexpected error occurred while processing the CSV."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
        use_reloader=False,
        threaded=False,
    )
