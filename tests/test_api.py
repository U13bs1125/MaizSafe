from fastapi.testclient import TestClient
from ews.api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction():
    response = client.post("/predict", json={
        "region": "Kaduna",
        "crop": "maize",
        "soil_type": "loamy",
        "tillage": "notillage",
        "fertilizer_type": "commercial",
        "harvest_date": "2025-09-15",
        "sowing_date": "2025-05-15",
        "seed_preparation": "waterwash",
        "previous_crop_planted": "maize"
    })

    assert response.status_code == 200, response.text

    body = response.json()

    assert "aflatoxin" in body
    assert "recommendations" in body
    assert "drivers" in body
    assert 0 <= body["aflatoxin"]["probability"] <= 1