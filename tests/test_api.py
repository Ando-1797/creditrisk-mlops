
from fastapi.testclient import TestClient

from src.api.main import app


# Création d'un client de test FastAPI
client = TestClient(app)


# Données de test correspondant au dataset German Credit
VALID_APPLICATION = {
    "checking_account": "A11",
    "duration": 6,
    "credit_history": "A34",
    "purpose": "A43",
    "credit_amount": 1169,
    "savings": "A65",
    "employment": "A75",
    "installment_rate": 4,
    "personal_status": "A93",
    "other_debtors": "A101",
    "residence_since": 4,
    "property": "A121",
    "age": 67,
    "other_installment_plans": "A143",
    "housing": "A152",
    "existing_credits": 2,
    "job": "A173",
    "dependents": 1,
    "telephone": "A192",
    "foreign_worker": "A201"
}


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_predict_valid_application():
    response = client.post(
        "/predict",
        json=VALID_APPLICATION
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert result["risk_label"] in ["Good Risk", "Bad Risk"]
    assert 0 <= result["probability_bad_risk"] <= 1
    assert result["model"] == "Random Forest"


def test_predict_invalid_duration():
    invalid_application = VALID_APPLICATION.copy()
    invalid_application["duration"] = -6

    response = client.post(
        "/predict",
        json=invalid_application
    )

    assert response.status_code == 422
