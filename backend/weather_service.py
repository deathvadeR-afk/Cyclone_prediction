import requests
import os
from dotenv import load_dotenv

load_dotenv()

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
BASE_URL = "https://api.openweathermap.org/data/2.5/weather"


def get_live_weather_data(lat: float, lon: float):
    """
    Fetches current weather data for a specific coordinate.
    """
    params = {
        "lat": lat,
        "lon": lon,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric" # Use metric for temp, wind is usually m/s
    }
    
    try:
        response = requests.get(BASE_URL, params=params)
        response.raise_for_status()
        data = response.json()
        
        # Extract relevant fields
        # Wind speed in OpenWeatherMap is m/s. Convert to knots? 1 m/s = 1.94384 knots
        wind_speed_ms = data.get("wind", {}).get("speed", 0)
        wind_speed_kts = wind_speed_ms * 1.94384
        
        pressure = data.get("main", {}).get("pressure", 0)
        
        return {
            "wind": round(wind_speed_kts, 2),
            "pressure": pressure,
            "temp": data.get("main", {}).get("temp"),
            "description": data.get("weather", [{}])[0].get("description", "Unknown")
        }
    except Exception as e:
        print(f"Error fetching live weather: {e}")
        return None
