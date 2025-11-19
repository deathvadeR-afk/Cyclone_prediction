from pydantic import BaseModel
from typing import List

class CyclonePoint(BaseModel):
    lat: float
    lon: float
    wind: float
    pressure: float

class PredictionRequest(BaseModel):
    sequence: List[CyclonePoint] # List of past points (e.g., 10)

class PredictionResponse(BaseModel):
    predicted_track: List[CyclonePoint] # Predicted future points
