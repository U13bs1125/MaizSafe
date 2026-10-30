from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    #region: str = Field(..., description="Region or location")
    #crop: str = Field("maize", description="Crop")
    #temperature: float = Field(..., description="Relevant temperature indicator")
    #precipitation: float = Field(..., ge=0, description="Rainfall/precipitation")
    #humidity: float = Field(..., ge=0, le=100, description="Relative humidity (%)")
    #soil_ph: float = Field(..., ge=0, le=14, description="Soil pH")
    region: str
    crop: str = "maize"
    temperature: float | None = None
    humidity: float | None = None
    soil_type: str
    tillage: str
    fertilizer_type: str
    harvest_date: str
    sowing_date: str
    seed_preparation: str  # corrected spelling
    previous_crop_planted: str

class RiskPrediction(BaseModel):
    probability: float
    category: str

class PredictionResponse(BaseModel):
    region: str
    crop: str
    aflatoxin: RiskPrediction
    recommendations: list[str]
    drivers: list[str]
    model: dict
