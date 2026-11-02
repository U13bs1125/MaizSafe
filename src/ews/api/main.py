from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json
import logging
import os

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from azure.identity import DefaultAzureCredential
from azure.identity import get_bearer_token_provider
from azure.storage.blob import BlobServiceClient
from openai import OpenAI

from ews.api.schemas import (
    PredictionRequest,
    PredictionResponse,
    AdvisoryRequest,
    AdvisoryResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("maizsafe")

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT / "artifacts" / "models" / "Afla_xgboost.joblib"
)

FEATURE_PATH = (
    PROJECT_ROOT / "artifacts" / "models" / "Afla_xgboost_features.json"
)

app = FastAPI(
    title="MaizSafe Mycotoxin Early Warning System API",
    description="MaizSafe prediction and advisory API.",
    version="0.2.0",
)


def classify_risk(probability: float) -> str:
    # Prototype thresholds: validate before production use.
    if probability < 0.30:
        return "LOW"
    if probability < 0.70:
        return "MODERATE"
    return "HIGH"


def predict_probability(request: PredictionRequest) -> float:

    if not MODEL_PATH.exists() or not FEATURE_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are unavailable."
        )

    model = joblib.load(MODEL_PATH)

    feature_columns = json.loads(
        FEATURE_PATH.read_text(encoding="utf-8")
    )

    raw = pd.DataFrame([{
        "Region": request.region,
        "Crop": request.crop,
        "Soil": request.soil_type,
        "Tillage": request.tillage,
        "Fertilizertype": request.fertilizer_type,
        "Harvestdate": request.harvest_date,
        "Seedpreparation": request.seed_preparation,
        "Sowingdate": request.sowing_date,
        "Previouscrop": request.previous_crop_planted,
    }])

    # Explicitly encode these columns.
    categorical_columns = list(raw.columns)

    encoded = pd.get_dummies(
        raw,
        columns=categorical_columns,
        drop_first=False,
        dtype=int,
    )

    logger.info("Input values: %s", raw.to_dict(orient="records"))
    logger.info("Encoded columns: %s", encoded.columns.tolist())

    model_input = encoded.reindex(
        columns=feature_columns,
        fill_value=0,
    )

    # Check that the encoded columns actually match the training features.
    matching_features = set(encoded.columns).intersection(
        set(feature_columns)
    )

    logger.info("Expected features: %s", feature_columns)
    logger.info("Generated features: %s", encoded.columns.tolist())
    logger.info("Matching features: %s", sorted(matching_features))
    logger.info("Number of expected features: %d", len(feature_columns))
    logger.info("Number of matching features: %d", len(matching_features))

    if not matching_features:
        raise HTTPException(
            status_code=422,
            detail=(
                "None of the submitted categories match the model's "
                "training features. Check category names, dates and "
                "the original training encoder."
            ),
        )

    probabilities = model.predict_proba(model_input)

    classes = list(model.classes_)

    if 1 not in classes:
        raise HTTPException(
            status_code=500,
            detail="Model class 1 was not found. Check target encoding."
        )

    positive_index = classes.index(1)

    return float(probabilities[0][positive_index])


def make_assessment(request: PredictionRequest) -> dict:

    probability = predict_probability(request)
    category = classify_risk(probability)

    if category == "HIGH":
        recommendations = [
            "Prioritise timely harvesting.",
            "Reduce the delay between harvest and drying.",
            "Ensure grain is adequately dried before storage.",
            "Increase inspection and monitoring of harvested grain.",
        ]

    elif category == "MODERATE":
        recommendations = [
            "Monitor crop and field conditions closely.",
            "Plan timely harvesting and rapid drying.",
            "Inspect grain before storage.",
        ]

    else:
        recommendations = [
            "Continue good crop and storage management.",
            "Maintain appropriate drying and storage practices.",
        ]

    # These are rule-based indicators, not SHAP explanations.
    drivers = []

    if request.region.lower() == "kaduna":
        try:
            sowing_date = pd.Timestamp(request.sowing_date)

            if sowing_date.month >= 5:
                drivers.append(
                    "Sowing occurred from May onward."
                )

        except (ValueError, TypeError):
            raise HTTPException(
                status_code=422,
                detail="Invalid sowing date."
            )

    if request.tillage.lower() == "notillage":
        drivers.append("No-tillage was reported.")
        recommendations.append(
            "Consider tillage practices that reduce aflatoxin risk."
        )

    if not drivers:
        drivers.append("No additional rule-based indicator identified.")

    return {
        "region": request.region,
        "crop": request.crop,
        "latitude": request.latitude,
        "longitude": request.longitude,
        "crop_stage": request.crop_stage,
        "aflatoxin": {
            "probability": round(probability, 4),
            "category": category,
        },
        "recommendations": recommendations,
        "drivers": drivers,
        "model": {
            "name": "Afla_xgboost",
            "version": "existing-artifact",
            "scientific_model_connected": True,
        },
        "location_enrichment_status": (
            "coordinates_received_weather_soil_not_yet_connected"
        ),
    }


def save_assessment_to_blob(record: dict) -> bool:

    account_url = os.getenv("AZURE_STORAGE_ACCOUNT_URL")

    container_name = os.getenv(
        "AZURE_STORAGE_CONTAINER",
        "maizsafestorecontainer"
    )

    if not account_url:
        logger.warning("Blob Storage is not configured.")
        return False

    try:
        credential = DefaultAzureCredential()

        service = BlobServiceClient(
            account_url=account_url,
            credential=credential,
        )

        container = service.get_container_client(container_name)

        blob_name = (
            f"assessments/{record['assessment_id']}.json"
        )

        blob = container.get_blob_client(blob_name)

        blob.upload_blob(
            json.dumps(record, ensure_ascii=False, default=str),
            overwrite=False,
            content_type="application/json",
        )

        return True

    except Exception:
        logger.exception("Blob Storage save failed.")
        return False


def generate_advisory(
    request: PredictionRequest,
    assessment: dict,
) -> str:

    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

    if not endpoint or not deployment:
        raise HTTPException(
            status_code=503,
            detail="Azure OpenAI advisory is not configured."
        )

    try:
        credential = DefaultAzureCredential()

        token_provider = get_bearer_token_provider(
            credential,
            "https://cognitiveservices.azure.com/.default",
        )

        client = OpenAI(
            base_url=f"{endpoint.rstrip('/')}/openai/v1/",
            api_key=token_provider,
        )

        context = {
            "farmer_inputs": request.model_dump(
                exclude={"consent_to_store"}
            ),
            "prediction_result": assessment,
        }

        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the MaizSafe agricultural risk advisory "
                        "assistant. Explain the supplied prediction in "
                        "clear, practical language. Consider the farmer's "
                        "crop stage, location and agronomic inputs. Do not "
                        "change the model probability or risk category. "
                        "Do not claim that predicted risk proves grain is "
                        "contaminated. Do not invent weather or soil "
                        "observations. Clearly distinguish model results "
                        "from general agricultural advice. Recommend "
                        "laboratory testing when confirmation is needed."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        context,
                        ensure_ascii=False,
                    ),
                },
            ],
            temperature=0.2,
        )

        return response.choices[0].message.content or (
            "No explanation was returned."
        )

    except Exception:
        logger.exception("Azure OpenAI request failed.")

        raise HTTPException(
            status_code=502,
            detail="The advisory service could not generate a response."
        )


@app.get("/", response_class=HTMLResponse)
def home():

    html_path = Path(__file__).with_name("static") / "index.html"

    return HTMLResponse(
        html_path.read_text(encoding="utf-8")
    )


@app.get("/advisory-page", response_class=HTMLResponse)
def advisory_page():

    html_path = (
        Path(__file__).with_name("static") / "advisory.html"
    )

    return HTMLResponse(
        html_path.read_text(encoding="utf-8")
    )


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "maizsafe-api",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    assessment = make_assessment(request)

    assessment_id = str(uuid4())

    saved = False

    if request.consent_to_store:

        record = {
            "assessment_id": assessment_id,
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "farmer_inputs": request.model_dump(),
            "prediction": assessment,
        }

        saved = save_assessment_to_blob(record)

    return PredictionResponse(
        assessment_id=assessment_id,
        saved=saved,
        **assessment,
    )


@app.post("/advisory", response_model=AdvisoryResponse)
def advisory(request: AdvisoryRequest):

    # Recalculate on the server. Do not trust a probability
    # submitted by the browser or another client.

    assessment = make_assessment(request.assessment)

    explanation = generate_advisory(
        request.assessment,
        assessment,
    )

    return AdvisoryResponse(
        explanation=explanation,
        advisory_status="generated",
    )