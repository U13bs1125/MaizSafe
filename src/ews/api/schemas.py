
    #region: str = Field(..., description="Region or location")
    #crop: str = Field("maize", description="Crop")
    #temperature: float = Field(..., description="Relevant temperature indicator")
    #precipitation: float = Field(..., ge=0, description="Rainfall/precipitation")
    #humidity: float = Field(..., ge=0, le=100, description="Relative humidity (%)")
    #soil_ph: float = Field(..., ge=0, le=14, description="Soil pH")

from pydantic import BaseModel, Field
from typing import Literal


class PredictionRequest(BaseModel):
    region: str
    crop: str = "maize"

    # Location permission or manually entered coordinates
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)

    # Current model inputs
    soil_type: str
    tillage: str
    fertilizer_type: str
    harvest_date: str
    sowing_date: str
    seed_preparation: str
    previous_crop_planted: str

    # Context for the LLM; not current model features
    crop_stage: Literal[
        "planting",
        "vegetative",
        "flowering",
        "maturity",
        "harvested",
        "unknown"
    ] = "unknown"

    # Store the record only when the farmer agrees
    consent_to_store: bool = False


class RiskPrediction(BaseModel):
    probability: float
    category: str


class PredictionResponse(BaseModel):
    assessment_id: str
    saved: bool
    region: str
    crop: str
    latitude: float
    longitude: float
    crop_stage: str
    aflatoxin: RiskPrediction
    recommendations: list[str]
    drivers: list[str]
    model: dict
    location_enrichment_status: str


class AdvisoryRequest(BaseModel):
    assessment: PredictionRequest


class AdvisoryResponse(BaseModel):
    explanation: str
    advisory_status: str