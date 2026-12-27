"""
FastAPI inference service.
Start locally: uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
if not MODEL_PATH.exists():
    raise RuntimeError(
        "model.pkl was not found. Run 'python train.py' before starting the API."
    )

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
class_names = bundle["class_names"]
feature_names = bundle["feature_names"]

app = FastAPI(
    title="Iris Classification API",
    description="A small ML model served through FastAPI and Docker.",
    version="1.0.0",
)

class PredictionRequest(BaseModel):
    # Values must be in this order: sepal length, sepal width,
    # petal length, petal width (centimetres).
    features: list[float] = Field(
        ..., min_length=4, max_length=4,
        examples=[[5.1, 3.5, 1.4, 0.2]]
    )

@app.get("/")
def home():
    return {"message": "Iris ML model API is running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        prediction = int(model.predict([request.features])[0])
        probabilities = model.predict_proba([request.features])[0]
        return {
            "predicted_class": class_names[prediction],
            "class_id": prediction,
            "probabilities": {
                class_names[i]: round(float(probabilities[i]), 4)
                for i in range(len(class_names))
            },
            "input_feature_order": feature_names,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
