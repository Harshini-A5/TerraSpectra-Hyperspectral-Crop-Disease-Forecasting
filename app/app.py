
import csv
import io
import math
import os
import sqlite3
from pathlib import Path
from functools import wraps
import base64
import json
import urllib.request
import urllib.error
from PIL import Image
import joblib
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash
)
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "pca_logistic_grapevine_classifier.joblib"
DATABASE = BASE_DIR / "terraspectra_users.db"

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-before-deployment")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

model = joblib.load(MODEL_PATH)
FEATURE_COUNT = model.n_features_in_

CLASS_NAMES = {
    "non": "Other disease",
    "oui": "Flavescence dorée",
    "sain": "Healthy",
}


def get_db():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_db() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                user_type TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


initialize_database()


def login_required(route_function):
    @wraps(route_function)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return route_function(*args, **kwargs)
    return wrapper

def analyze_grape_images(image_files):
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is missing.")

    image_parts = []

    for image_file in image_files:
        image_bytes = image_file.read()

        if not image_bytes:
            raise ValueError("An uploaded image is empty.")

        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.verify()
            image_format = image.format
        except Exception:
            raise ValueError("Please upload valid leaf photographs.")

        mime_types = {
            "JPEG": "image/jpeg",
            "PNG": "image/png",
            "WEBP": "image/webp"
        }

        if image_format not in mime_types:
            raise ValueError("Only JPG, PNG and WEBP images are supported.")

        image_parts.append({
            "inline_data": {
                "mime_type": mime_types[image_format],
                "data": base64.b64encode(image_bytes).decode("utf-8")
            }
        })

    prompt = """
    You are an agricultural visual inspection assistant
    specialising in grapevine leaf observations.

    Analyse all uploaded grapevine leaf photographs.

    Prepare a professional report with these sections:

    1. VISUAL OBSERVATIONS
    Describe visible colours, spots, lesions and discoloration.

    2. POSSIBLE ISSUES
    Discuss possible causes supported by visible evidence.
    Do not present possibilities as confirmed diagnoses.

    3. LEAF CONDITION
    Describe the apparent visual condition.

    4. PRECAUTIONARY MEASURES
    Give practical precautions for the grower.

    5. RECOMMENDED ACTION PLAN
    Suggest sensible next steps and when expert inspection
    or laboratory testing is appropriate.

    6. IMPORTANT NOTE
    Explain the limitations of image-based assessment.

    Do not invent disease predictions, accuracy percentages
    or confidence scores. If the image is unclear or does not
    show a grapevine leaf, explicitly mention that limitation.
    """

    payload = {
        "contents": [{
            "parts": image_parts + [{"text": prompt}]
        }]
    }

    api_url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-3.5-flash-lite:generateContent"
        f"?key={api_key}"
    )

    api_request = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(api_request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))

        candidates = result.get("candidates", [])

        if not candidates:
            raise ValueError("Gemini could not analyse these images.")

        parts = candidates[0].get("content", {}).get("parts", [])

        report = "\n".join(
            part["text"] for part in parts if "text" in part
        )

        if not report:
            raise ValueError("Gemini returned an empty analysis.")

        return report

    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")

        app.logger.error(
            "Gemini API HTTP %s response: %s",
            exc.code,
            error_body
        )

        raise ValueError(
            f"Gemini API error (HTTP {exc.code}): {error_body[:500]}"
        )

    except urllib.error.URLError:
        raise ValueError("Unable to connect to Gemini. Check your internet connection.")

@app.route("/analyze-personal", methods=["POST"])
@login_required
def analyze_personal():
    print("PERSONAL IMAGE ANALYSIS ROUTE REACHED")
    if session.get("user_type") != "personal":
        flash("This analysis is available for Personal users.", "error")
        return redirect(url_for("index"))

    image_files = request.files.getlist("leaf_images")

    image_files = [
        file for file in image_files
        if file and file.filename
    ]

    if not image_files:
        flash("Please upload at least one grapevine leaf photograph.", "error")
        return redirect(url_for("index"))

    if len(image_files) > 3:
        flash("Please upload a maximum of 3 photographs.", "error")
        return redirect(url_for("index"))

    try:
        report = analyze_grape_images(image_files)

        return render_template(
            "personal_result.html",
            report=report,
            image_count=len(image_files)
        )

    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))

    except Exception as exc:
        app.logger.exception("Personal image analysis failed")
        flash(f"Image analysis failed: {str(exc)}", "error")
        return redirect(url_for("index"))

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not all([full_name, username, email, password, confirm_password]):
            flash("Please complete all fields.", "error")
        elif password != confirm_password:
            flash("Passwords do not match.", "error")
        elif len(password) < 8:
            flash("Password must contain at least 8 characters.", "error")
        else:
            try:
                with get_db() as connection:
                    connection.execute("""
                        INSERT INTO users
                        (full_name, username, email, password_hash)
                        VALUES (?, ?, ?, ?)
                    """, (
                        full_name,
                        username,
                        email,
                        generate_password_hash(password)
                    ))
                flash("Account created. Please log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("Username or email already exists.", "error")

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        with get_db() as connection:
            user = connection.execute(
                "SELECT * FROM users WHERE username = ?",
                (username,)
            ).fetchone()

        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["full_name"] = user["full_name"]
            return redirect(url_for("profile_setup"))

        flash("Invalid username or password.", "error")

    return render_template("login.html")



@app.route("/profile-setup", methods=["GET", "POST"])
@login_required
def profile_setup():
    if request.method == "POST":
        user_type = request.form.get("user_type")

        allowed_types = ["personal", "large_farm"]

        if user_type not in allowed_types:
            flash("Please select a valid user type.", "error")
        else:
            with get_db() as connection:
                connection.execute(
                    "UPDATE users SET user_type = ? WHERE id = ?",
                    (user_type, session["user_id"])
                )

            session["user_type"] = user_type

            return redirect(url_for("index"))

    return render_template("profile_setup.html")

    


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/")
def welcome():
    return render_template("welcome.html")
@app.route("/dashboard", methods=["GET", "POST"])
@login_required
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
                error = "Please save your CSV file with UTF-8 encoding."
            except (ValueError, IndexError, StopIteration) as exc:
                error = str(exc)
            except Exception:
                error = "An unexpected error occurred while processing the CSV."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,    user_type=session.get("user_type")
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=True,
        use_reloader=False,
        threaded=False,
    )
