from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .schemas import PredictionRequest, PredictionResponse
from .predict import predictor
from .weather_service import get_live_weather_data

app = FastAPI(title="Cyclone Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    try:
        predictor.load()
    except Exception as e:
        print(f"Warning: {e}")

@app.post("/predict", response_model=PredictionResponse)
async def predict_track(request: PredictionRequest):
    try:
        predictions = predictor.predict(request.sequence)
        return PredictionResponse(predicted_track=predictions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/live-weather")
async def get_live_weather(lat: float, lon: float):
    data = get_live_weather_data(lat, lon)
    if not data:
        raise HTTPException(status_code=504, detail="Failed to fetch live weather data")
    return data


@app.get("/")
async def root():
    return {"message": "Cyclone Prediction API is running"}
