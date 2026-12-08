import math
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request

MODEL_VERSION = 'v1'
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'bike_price_v1.joblib')
FEATURES = ['age_years', 'km_driven', 'engine_cc', 'owner_count', 'brand_tier']
MAX_BATCH_SIZE = 100

model = joblib.load(MODEL_PATH)
app = Flask(__name__)


def validate_listing(record):
    """Validate a single listing dict and return (is_valid, error_message)."""
    if not isinstance(record, dict):
        return False, 'Each listing must be a JSON object.'

    missing = [field for field in FEATURES if field not in record]
    if missing:
        return False, f"Missing required field(s): {', '.join(missing)}"

    for field in FEATURES:
        val = record[field]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            return False, f"Field '{field}' must be a finite number."

    if not (0 <= record['age_years'] <= 30):
        return False, "Field 'age_years' must be between 0 and 30."

    if record['km_driven'] < 0:
        return False, "Field 'km_driven' cannot be negative."

    return True, ''


@app.route('/health', methods=['GET'])
def health():
    """Return service health status and loaded model version."""
    return jsonify({'status': 'ok', 'model_version': MODEL_VERSION}), 200


@app.route('/predict', methods=['POST'])
def predict():
    """Predict used two-wheeler price in INR for a single listing."""
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({'error': 'Request body must be valid JSON.'}), 400

    ok, err = validate_listing(data)
    if not ok:
        return jsonify({'error': err}), 400

    row_df = pd.DataFrame([{col: data[col] for col in FEATURES}], columns=FEATURES)
    pred_inr = int(round(float(model.predict(row_df)[0])))

    return jsonify({
        'predicted_price_inr': pred_inr,
        'model_version': MODEL_VERSION,
    }), 200


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Predict used two-wheeler prices in INR for up to 100 listings."""
    data = request.get_json(silent=True)
    if data is None or not isinstance(data, list):
        return jsonify({'error': 'Request body must be a JSON list of listings.'}), 400

    if len(data) == 0:
        return jsonify({'error': 'Batch list cannot be empty.'}), 400

    if len(data) > MAX_BATCH_SIZE:
        return jsonify({'error': f'Batch size exceeds maximum of {MAX_BATCH_SIZE} items.'}), 400

    for idx, record in enumerate(data):
        ok, err = validate_listing(record)
        if not ok:
            return jsonify({'error': f'Item at index {idx}: {err}'}), 400

    batch_df = pd.DataFrame(
        [{col: rec[col] for col in FEATURES} for rec in data],
        columns=FEATURES,
    )
    preds = [int(round(float(p))) for p in model.predict(batch_df)]

    return jsonify({
        'predictions': preds,
        'model_version': MODEL_VERSION,
    }), 200


if __name__ == '__main__':
    app.run(port=5000)
