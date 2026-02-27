"""
Flask app: load Wine model and scaler, serve predictions.
Expects my_model.keras and scaler.pkl in current working directory (/app in Docker).
"""
from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
import joblib

app = Flask(__name__, static_folder='statics')

model = tf.keras.models.load_model('my_model.keras')
scaler = joblib.load('scaler.pkl')

CLASS_LABELS = ['Wine A', 'Wine B', 'Wine C']
FEATURE_NAMES = [
    'alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium',
    'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins',
    'color_intensity', 'hue', 'od280_od315', 'proline',
]


@app.route('/')
def home():
    return "Welcome to the Wine Classifier API!"


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            data = request.form
            features = [float(data.get(name, 0)) for name in FEATURE_NAMES]
            X = np.array(features).reshape(1, -1)
            X_scaled = scaler.transform(X)
            pred = model.predict(X_scaled)
            predicted_class = CLASS_LABELS[np.argmax(pred)]
            return jsonify({"predicted_class": predicted_class})
        except Exception as e:
            return jsonify({"error": str(e)})
    elif request.method == 'GET':
        return render_template('predict.html')
    return "Unsupported HTTP method"


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5001)
