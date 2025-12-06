# agent/tools.py

from __future__ import annotations

import json
import math
import pathlib
from typing import List, Dict, Any, Optional

from pydantic import BaseModel, Field

try:
    import requests
except ImportError:
    requests = None  # optional; only needed if you use the weather tool

from langchain_core.tools import tool

# --------- Data models --------- #


class Attraction(BaseModel):
    """Represents a single attraction in a city."""
    name: str
    lat: float
    lon: float
    area: str = Field(..., description="Rough area label within the city (e.g., 'East', 'Downtown').")
    tags: List[str] = Field(default_factory=list, description="Tags like 'temple', 'food', 'museum'.")
    duration_hours: float = Field(
        default=2.0,
        description="Typical time spent at this place in hours.",
    )
    typical_time: str = Field(
        default="any",
        description="Recommended time of day: 'morning', 'afternoon', 'evening', or 'any'.",
    )


class WeatherDay(BaseModel):
    """Daily weather summary for itinerary planning."""
    date: str
    min_temp_c: float
    max_temp_c: float
    rain_probability: Optional[float] = None


# --------- Paths & city config --------- #

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# Map city name (lowercase) to attractions JSON file
CITY_ATTRACTION_FILES: Dict[str, pathlib.Path] = {
    "kyoto": DATA_DIR / "attractions_kyoto.json",
    # "paris": DATA_DIR / "attractions_paris.json",
    # add more here...
}

# Optional: approximate coordinates for weather API calls
CITY_COORDS = {
    "kyoto": {"lat": 35.0116, "lon": 135.7681},
    # "paris": {"lat": 48.8566, "lon": 2.3522},
}


# --------- Utility functions --------- #


def load_attractions_from_file(city: str) -> List[Attraction]:
    """
    Load attractions for a city from the corresponding JSON file.

    The JSON should be a list of dictionaries that match the Attraction schema.
    """
    city_key = city.lower()
    if city_key not in CITY_ATTRACTION_FILES:
        raise ValueError(f"No attractions file configured for city '{city}'.")

    json_path = CITY_ATTRACTION_FILES[city_key]
    if not json_path.exists():
        raise FileNotFoundError(f"Attractions file not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    return [Attraction(**item) for item in raw]


def filter_attractions_by_interest(
    attractions: List[Attraction],
    interests: Optional[List[str]] = None,
) -> List[Attraction]:
    """
    Filter attractions by user interests (tags).

    If interests is None or empty, returns the original list.
    """
    if not interests:
        return attractions

    interests_lower = {i.lower() for i in interests}
    filtered = [
        a
        for a in attractions
        if interests_lower.intersection({t.lower() for t in a.tags})
    ]
    return filtered or attractions  # if nothing matches, fall back to all


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute distance between two lat/lon pairs in kilometers."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def get_city_coords(city: str) -> Optional[Dict[str, float]]:
    """Return approximate coordinates of a city if configured."""
    return CITY_COORDS.get(city.lower())


def fetch_weather_from_open_meteo(
    city: str, start_date: str, num_days: int
) -> List[WeatherDay]:
    """
    Fetch simple daily weather forecast using the Open-Meteo API.

    This is optional; if requests is not installed or city has no coords,
    an empty list is returned.
    """
    if requests is None:
        # requests not installed; user can install or ignore weather
        return []

    coords = get_city_coords(city)
    if coords is None:
        return []

    lat, lon = coords["lat"], coords["lon"]

    # Open-Meteo docs: https://open-meteo.com/en/docs
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
        f"&start_date={start_date}&end_date={start_date}"
    )

    # For simplicity, we request only the first day; you can extend this to a range
    # by computing an end_date based on num_days.
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    daily = data.get("daily", {})
    dates = daily.get("time", [])
    tmax = daily.get("temperature_2m_max", [])
    tmin = daily.get("temperature_2m_min", [])
    rain = daily.get("precipitation_probability_max", [])

    out: List[WeatherDay] = []
    for i in range(len(dates)):
        out.append(
            WeatherDay(
                date=dates[i],
                min_temp_c=tmin[i],
                max_temp_c=tmax[i],
                rain_probability=rain[i] if i < len(rain) else None,
            )
        )

    return out


# --------- LangChain tools --------- #


@tool("load_city_attractions")
def load_city_attractions_tool(city: str) -> str:
    """
    Load attractions for a city and return them as a JSON string.

    - city: Name of the city, e.g. "Kyoto" or "kyoto".

    The JSON will be a list of attractions with fields:
    name, lat, lon, area, tags, duration_hours, typical_time.
    """
    attractions = load_attractions_from_file(city)
    return json.dumps([a.model_dump() for a in attractions], ensure_ascii=False)


@tool("load_city_attractions_by_interest")
def load_city_attractions_by_interest_tool(city: str, interests: str) -> str:
    """
    Load attractions for a city and filter them by comma-separated interests.

    - city: e.g. "Kyoto"
    - interests: comma-separated list like "temple, food, nightlife"

    Returns JSON list of filtered attractions.
    """
    attractions = load_attractions_from_file(city)
    interest_list = [i.strip() for i in interests.split(",") if i.strip()]
    filtered = filter_attractions_by_interest(attractions, interest_list)
    return json.dumps([a.model_dump() for a in filtered], ensure_ascii=False)


@tool("get_simple_weather_forecast")
def get_simple_weather_forecast_tool(city: str, start_date: str, num_days: int = 1) -> str:
    """
    Fetch a basic daily weather forecast for a city using Open-Meteo
    and return it as a JSON list of objects with:
    date, min_temp_c, max_temp_c, rain_probability.

    - city: e.g. "Kyoto"
    - start_date: ISO date (YYYY-MM-DD)
    - num_days: number of days; currently used only for the first day
      in this starter implementation (you can extend it).
    """
    weather = fetch_weather_from_open_meteo(city, start_date, num_days)
    return json.dumps([w.model_dump() for w in weather], ensure_ascii=False)


def get_all_tools() -> List[Any]:
    """
    Convenience helper to get the list of tools to register with your agent.
    """
    return [
        load_city_attractions_tool,
        load_city_attractions_by_interest_tool,
        get_simple_weather_forecast_tool,
    ]
