from fastapi.testclient import TestClient
from ews.api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_prediction():
    response = client.post("/predict", json={
        "region":"Kaduna",
        "crop":"maize",
        "temperature":30,
        "precipitation":80,
        "humidity":78,
        "soil_ph":6.0,
    })
    assert response.status_code == 200
    body = response.json()
    assert "aflatoxin" in body
    assert "recommendations" in body
    assert 0 <= body["aflatoxin"]["probability"] <= 1
