"""CSC 603 Assignment 3 - Customer Purchase Prediction (Flask backend).

Run:  python app.py   then open http://127.0.0.1:5000
"""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

FEATURES = ["Gender", "Age", "EstimatedSalary"]          # same order as in training
GENDER_CODE = {"Female": 0, "Male": 1}                   # same encoding as in training
MODEL_FILES = {
    "random_forest": ("Random Forest", "random_forest.pkl"),
    "decision_tree": ("Decision Tree", "decision_tree.pkl"),
    "neural_network": ("Neural Network", "neural_network.pkl"),
}

app = Flask(__name__)

# Load the saved scaler and the three saved models once, when the server starts.
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
models = {key: joblib.load(MODEL_DIR / fname) for key, (_, fname) in MODEL_FILES.items()}


def preprocess(gender, age, salary):
    """Apply exactly the preprocessing used during training: encode Gender, then scale."""
    row = pd.DataFrame([[GENDER_CODE[gender], age, salary]], columns=FEATURES)
    return pd.DataFrame(scaler.transform(row), columns=FEATURES)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", form={"gender": "Male", "age": "", "salary": "",
                                               "model": "random_forest"})


@app.route("/predict", methods=["POST"])
def predict():
    form = {
        "gender": request.form.get("gender", ""),
        "age": request.form.get("age", "").strip(),
        "salary": request.form.get("salary", "").strip(),
        "model": request.form.get("model", "random_forest"),
    }

    # Validate the inputs before using them.
    try:
        if form["gender"] not in GENDER_CODE:
            raise ValueError("Please choose a gender.")
        if form["model"] not in models:
            raise ValueError("Please choose a model.")
        age = float(form["age"])
        salary = float(form["salary"])
        if not 1 <= age <= 120:
            raise ValueError("Age must be between 1 and 120.")
        if salary < 0:
            raise ValueError("Estimated salary cannot be negative.")
    except ValueError as err:
        msg = str(err) if "could not convert" not in str(err) else "Age and salary must be numbers."
        return render_template("index.html", form=form, error=msg)

    model = models[form["model"]]
    x = preprocess(form["gender"], age, salary)
    label = int(model.predict(x)[0])
    probability = float(model.predict_proba(x)[0, 1])

    result = {
        "label": label,
        "text": "Will Purchase" if label == 1 else "Will Not Purchase",
        "model_name": MODEL_FILES[form["model"]][0],
        "probability": probability,
    }
    return render_template("index.html", form=form, result=result)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
