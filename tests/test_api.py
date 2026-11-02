
from fastapi.testclient import TestClient
from ews.api.main import app

client = TestClient(app)


# Shared test input
assessment_data = {
    "region": "Kaduna",
    "crop": "maize",
    "latitude": 10.5105,
    "longitude": 7.4165,
    "soil_type": "loamy",
    "tillage": "notillage",
    "fertilizer_type": "local/animaldung",
    "harvest_date": "2025-09-15",
    "sowing_date": "2025-05-15",
    "seed_preparation": "waterwash",
    "previous_crop_planted": "maize",
    "crop_stage": "maturity",
    "consent_to_store": False
}


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction():
    response = client.post(
        "/predict",
        json=assessment_data
    )

    assert response.status_code == 200, response.text

    body = response.json()

    assert "aflatoxin" in body
    assert "recommendations" in body
    assert "drivers" in body

    probability = body["aflatoxin"]["probability"]

    assert 0 <= probability <= 1


def test_llm_advisory():
    response = client.post(
        "/advisory",
        json={
            "assessment": assessment_data
        }
    )

    assert response.status_code == 200, response.text

    body = response.json()

    assert "explanation" in body
    assert isinstance(body["explanation"], str)
    assert len(body["explanation"].strip()) > 0

    assert "advisory_status" in body
