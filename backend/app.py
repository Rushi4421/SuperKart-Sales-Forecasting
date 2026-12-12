
from flask import Flask, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load trained Random Forest model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "superkart_model.joblib")
model = joblib.load(MODEL_PATH)

FEATURES = [
    "Product_Weight",
    "Product_Sugar_Content",
    "Product_Allocated_Area",
    "Product_MRP",
    "Store_Size",
    "Store_Location_City_Type",
    "Store_Type",
    "Product_Id_char",
    "Store_Age_Years",
    "Product_Type_Category"
]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/v1/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return jsonify({"error": "Provide valid JSON input"}), 400

    missing = [c for c in FEATURES if c not in payload]

    if missing:
        return jsonify({
            "error": "Missing required fields",
            "fields": missing
        }), 400

    try:
        frame = pd.DataFrame([payload])[FEATURES]
        value = float(model.predict(frame)[0])

        return jsonify({"predicted_sales": value})

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/v1/predictbatch", methods=["POST"])
def predict_batch():
    if "file" not in request.files:
        return jsonify({
            "error": "Upload a CSV using form field 'file'"
        }), 400

    try:
        frame = pd.read_csv(request.files["file"])

        missing = [c for c in FEATURES if c not in frame.columns]

        if missing:
            return jsonify({
                "error": "Missing required columns",
                "columns": missing
            }), 400

        values = model.predict(frame[FEATURES])

        return jsonify({
            "predictions": [float(x) for x in values]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))

