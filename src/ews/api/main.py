from pathlib import Path
from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
import json
from fastapi.responses import HTMLResponse
from ews.api.schemas import PredictionRequest, PredictionResponse

app = FastAPI(
    title="Mycotoxin Early Warning System API",
    description=(
        "Phase 1 local prototype. The current endpoint uses a transparent "
        "demonstration scorer; connect the MLflow-selected model later."
    ),
    version="0.1.0",
)

def classify_risk(probability: float) -> str:
    if probability < 0.30:
        return "LOW"
    if probability < 0.70:
        return "MODERATE"
    return "HIGH"


def demoprobability(request: PredictionRequest) -> float:
    print("1. Loading model...")

    # Resolve the project root
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    
    # Model artifacts
    model_path = (
        PROJECT_ROOT
        / "artifacts"
        / "models"
        / "Afla_xgboost.joblib"
    )
    
    feature_path = (
        PROJECT_ROOT
        / "artifacts"
        / "models"
        / "Afla_xgboost_features.json"
    )

    #model_path = Path(
    #    "C:/Users/mahdi005/MaizSafe/artifacts/models/Afla_xgboost.joblib"
    #)
    
    #feature_path = Path(
     #   "C:/Users/mahdi005/MaizSafe/artifacts/models/Afla_xgboost_features.json"
    #)

    model1 = joblib.load(model_path)
    print("2. Model loaded.")

    with open(feature_path, "r") as f:
        feature_columns = json.load(f)

    # Reconstruct the original raw training features.
    features = pd.DataFrame([{
        "Region": request.region,
        "Crop": request.crop,
        "Soil": request.soil_type,
        "Tillage": request.tillage,
        "Fertilizertype": request.fertilizer_type,
        "Harvestdate": request.harvest_date,
        "Seedpreparation": request.seed_preparation,
        "Sowingdate": request.sowing_date,
        "Previouscrop": request.previous_crop_planted
    }])

    # Apply the same feature engineering entry point.
    #features = build_features(features)

    # Match the feature selection used during training.
    feature_group = [
        "Region", "Crop", "Soil", "Tillage",
        "Fertilizertype", "Harvestdate",
        "Seedpreparation", "Sowingdate", "Previouscrop"
    ]

    features = features[feature_group]

    print("4. Applying encoding...")
    # Match the training encoding.
    features = pd.get_dummies(
        features,
        drop_first=True,
        dtype=int
    )

    print("5. Encoded columns:", features.columns.tolist())
    # Match the exact training feature names and order.
    features = features.reindex(
        columns=feature_columns,
        fill_value=0
    )
    print("6. Final model input shape:", features.shape)

    probabilities = model1.predict_proba(features)
    print("7. Prediction completed:", probabilities)

    return float(probabilities[0][1])


@app.get("/", response_class=HTMLResponse)
def home():
    html_path = Path(__file__).with_name("static") / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "mycotoxin-ews-api",
        "model_status": "ml_scorer",
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    probability = demoprobability(request)
    category = classify_risk(probability)

    if category == "HIGH":
        recommendations = [
            "Prioritize timely harvesting.",
            "Reduce the delay between harvest and drying.",
            "Ensure grain is adequately dried before storage.",
            "Increase inspection and monitoring of harvested grain.",
        ]
    elif category == "MODERATE":
        recommendations = [
            "Monitor crop and weather conditions closely.",
            "Plan timely harvesting and rapid drying.",
            "Inspect grain before storage.",
        ]
    else:
        recommendations = [
            "Continue standard crop and storage management.",
            "Maintain good drying and storage practices.",
        ]

    drivers = []
    #if request.temperature >= 27:
        #drivers.append("Elevated temperature indicator")
    #if request.humidity >= 70:
        #drivers.append("Elevated relative humidity")
    #if request.precipitation >= 50:
        #drivers.append("Elevated precipitation")
    #if request.soil_ph < 5.5:
        #drivers.append("Acidic soil-pH indicator")

    #if request.region == "kaduna" and request.sowing_date >= pd.Timestamp("01-05-25"):
        #drivers.append("Late planting")
        #recommendations.append("plant your crop early in this region as your peers")

    if request.region.lower() == "kaduna":
        sowing_date = pd.Timestamp(request.sowing_date)

        if sowing_date.month >= 5:
            drivers.append("Sowing occurred from May onward.")


    if request.tillage == "notillage":
        drivers.append("no tillage practied")
        recommendations.append("please do tillage shallow")

    if not drivers:
        drivers.append("No high-risk driver detected")

    return PredictionResponse(
        region=request.region,
        crop=request.crop,
        aflatoxin={
            "probability": round(probability, 4),
            "category": category,
        },
        recommendations=recommendations,
        drivers=drivers,
        model={
            "name": "demohmmm_scorer",
            "version": "phase-1",
            "scientific_model_connected": True,
        },
    )
