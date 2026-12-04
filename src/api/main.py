
import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI
from src.api.schemas import CreditApplication


# --------------------------------------------------
# 1. Configuration MLflow
# --------------------------------------------------

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

MODEL_URI = "models:/m-5a721b58ec2c46009f4b0f2898b97732"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Le modèle sera chargé uniquement lorsqu'il sera nécessaire.
model = None


def get_model():
    global model

    if model is None:
        model = mlflow.sklearn.load_model(MODEL_URI)

    return model


# --------------------------------------------------
# 2. Initialisation FastAPI
# --------------------------------------------------

app = FastAPI(
    title="CreditRisk MLOps API",
    description="API de prédiction du risque de défaut de paiement.",
    version="1.0.0"
)


# --------------------------------------------------
# 3. Endpoint d'accueil
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Bienvenue sur CreditRisk MLOps API",
        "status": "running",
        "model": "Random Forest"
    }


# --------------------------------------------------
# 4. Vérification de santé
# --------------------------------------------------

@app.get("/health")
def health():
    try:
        get_model()

        return {
            "status": "healthy",
            "model_loaded": True
        }

    except Exception:
        return {
            "status": "degraded",
            "model_loaded": False
        }


# --------------------------------------------------
# 5. Prédiction du risque de crédit
# --------------------------------------------------

@app.post("/predict")
def predict_credit_risk(request: CreditApplication):

    current_model = get_model()

    application_data = request.model_dump()

    input_data = pd.DataFrame([application_data])

    prediction = int(current_model.predict(input_data)[0])

    probability = float(
        current_model.predict_proba(input_data)[0][1]
    )

    risk_label = "Bad Risk" if prediction == 1 else "Good Risk"

    return {
        "prediction": prediction,
        "risk_label": risk_label,
        "probability_bad_risk": round(probability, 4),
        "model": "Random Forest"
    }
