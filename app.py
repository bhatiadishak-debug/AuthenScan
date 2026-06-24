from flask import Flask, request, jsonify
from flask_cors import CORS
from src.features import extract_metadata_features, extract_text_features, combine_features
from src.model import load_model
import pandas as pd
import traceback

app = Flask(__name__)
CORS(app)

model, vectorizer = load_model()

REQUIRED_FIELDS = {
    "screen_name":           str,
    "followers_count":       (int, float),
    "friends_count":         (int, float),
    "statuses_count":        (int, float),
    "favourites_count":      (int, float),
}


def validate(data: dict):
    errors = []
    for field, expected_type in REQUIRED_FIELDS.items():
        if field not in data:
            errors.append(f"Missing required field: '{field}'")
        elif not isinstance(data[field], expected_type):
            errors.append(f"'{field}' must be a number")
    return errors


@app.get("/")
def index():
    return jsonify({
        "name": "AuthenScan API",
        "version": "1.0",
        "description": "ML-powered Twitter bot / fake account detector",
        "endpoints": {
            "POST /predict": "Predict if a profile is a bot or human",
            "GET  /health":  "Health check",
        },
    })


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.post("/predict")
def predict():
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415

    data = request.get_json()

    errors = validate(data)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 400

    try:
        df   = pd.DataFrame([data])
        meta = extract_metadata_features(df)
        text = df["text"] if "text" in df.columns else pd.Series([""])
        tfidf, _ = extract_text_features(text, vectorizer=vectorizer, fit=False)
        X = combine_features(meta, tfidf)

        prediction  = int(model.predict(X)[0])
        proba       = model.predict_proba(X)[0]
        confidence  = round(float(max(proba)) * 100, 2)
        label       = "bot" if prediction == 1 else "human"

        return jsonify({
            "prediction": label,
            "confidence": confidence,
            "scores": {
                "human": round(float(proba[0]) * 100, 2),
                "bot":   round(float(proba[1]) * 100, 2),
            },
            "input": {
                "screen_name":      data.get("screen_name"),
                "followers_count":  data.get("followers_count"),
                "friends_count":    data.get("friends_count"),
                "statuses_count":   data.get("statuses_count"),
                "favourites_count": data.get("favourites_count"),
            },
        })

    except Exception:
        return jsonify({"error": "Prediction failed", "details": traceback.format_exc()}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
