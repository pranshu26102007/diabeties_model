from pathlib import Path
import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.preprocessing import PolynomialFeatures

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "mymodel2.pkl"))

app = FastAPI(
    title="Diabetes Prediction API",
    description="Prediction API for the supplied Logistic Regression model.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this to your frontend origin when deploying.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

class DiabetesInput(BaseModel):
    Pregnancies: int = Field(ge=0, le=20)
    Glucose: float = Field(ge=0, le=300)
    BloodPressure: float = Field(ge=0, le=200)
    SkinThickness: float = Field(ge=0, le=100)
    Insulin: float = Field(ge=0, le=1000)
    BMI: float = Field(ge=0, le=100)
    DiabetesPedigreeFunction: float = Field(ge=0, le=3)
    Age: int = Field(ge=1, le=120)

_model = None
_load_error = None

def load_model():
    global _model, _load_error
    if _model is None:
        try:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
            _model = joblib.load(MODEL_PATH)
            _load_error = None
        except Exception as exc:
            _load_error = str(exc)
            raise
    return _model

def transform_features(values, expected_features):
    """
    The supplied pickle expects 45 features, while the UI collects 8.
    A degree-2 PolynomialFeatures expansion (include_bias=True) produces
    45 columns from 8 inputs. This is a compatibility assumption only.
    Replace this transformation with the exact preprocessing used during
    training (including any scaler/encoder) for valid model predictions.
    """
    if expected_features == 8:
        return np.asarray(values, dtype=float).reshape(1, -1)
    if expected_features == 45:
        transformer = PolynomialFeatures(degree=2, include_bias=True)
        transformed = transformer.fit_transform(
            np.asarray(values, dtype=float).reshape(1, -1)
        )
        return transformed
    raise ValueError(
        f"Model expects {expected_features} features. "
        "This app supports 8 raw features or the documented 45-feature "
        "degree-2 polynomial expansion. Update preprocessing to match training."
    )

@app.get("/")
def root():
    return {
        "message": "Diabetes Prediction API is running",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
def health():
    try:
        model = load_model()
        return {
            "status": "ok",
            "model_loaded": True,
            "model_type": type(model).__name__,
            "expected_features": int(getattr(model, "n_features_in_", 0)),
            "feature_transformation": (
                "degree-2 polynomial expansion (assumption)"
                if getattr(model, "n_features_in_", 0) == 45
                else "none"
            )
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}")

@app.post("/predict")
def predict(data: DiabetesInput):
    try:
        model = load_model()
        values = [getattr(data, feature) for feature in FEATURES]
        expected = int(getattr(model, "n_features_in_", len(FEATURES)))
        x = transform_features(values, expected)
        prediction = int(model.predict(x)[0])

        probability = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(x)[0]
            classes = list(model.classes_)
            if 1 in classes:
                probability = float(probabilities[classes.index(1)])

        return {
            "prediction": prediction,
            "result": "Higher likelihood indicated" if prediction == 1 else "Lower likelihood indicated",
            "diabetes_probability": probability,
            "probability_percent": round(probability * 100, 2) if probability is not None else None,
            "model_type": type(model).__name__,
            "input_features": data.model_dump(),
            "notice": "This is a machine-learning estimate, not a medical diagnosis."
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
