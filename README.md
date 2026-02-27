# MLOps Lab 3 – Docker & ML Model Serving

## Base Lab
Built on top of **Docker_Labs/Lab 2** by Professor:
[raminmohammadi/MLOps – Docker_Labs/Lab2](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Docker_Labs/Lab2)

---

## What I Changed

### Dataset & Model
Replaced the Iris dataset with the **Wine dataset** and built a deeper neural network to match:

| Area | Original (Lab2) | This Project (Lab2_My) |
|------|-----------------|------------------------|
| **Dataset** | Iris (4 features, 3 classes) | Wine (13 features, 3 classes) |
| **Model** | Keras Dense 4→8→3 | Keras Dense 13→16→8→3 |
| **Preprocessing** | StandardScaler in training only (not persisted) | StandardScaler fitted, saved with `joblib`, and reloaded at serving time |


---

## Project Structure

```
Lab2/
├── docker-compose.yml        # Two services: wine_trainer, wine_serving
├── dockerfile                # Multi-stage: train then serve
├── requirements.txt          # Python dependencies
├── README.md
└── src/
    ├── model_training.py     # Train Wine model, save model
    ├── main.py               # Flask app: load model + /predict
    └── templates/
        └── predict.html      # Form for 13 wine features
```

---

## Setup & Run

```bash
# 1. Enter the project folder
cd path/to/Lab2

# 2. Build and start both containers
docker compose up --build
```

Wait for:
```
wine_serving  |  * Running on http://127.0.0.1:5001
```

Then open in your browser:
- **http://localhost:5001** — welcome message
- **http://localhost:5001/predict** — 13-feature Wine prediction form

```bash
# 3. Stop and clean up
docker compose down
```