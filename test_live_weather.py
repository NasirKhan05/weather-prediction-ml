
import requests
import pandas as pd

url = "https://api.open-meteo.com/v1/forecast"

params = {
    "latitude": 33.63796,
    "longitude": 73.0273,
    "daily": [
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_max"
    ],
    "past_days": 7,
    "forecast_days": 1,
    "timezone": "Asia/Karachi"
}

response = requests.get(url, params=params, timeout=30)

print("Status Code:", response.status_code)

response.raise_for_status()

data = response.json()

df = pd.DataFrame(data["daily"])

print("\nRecent Weather Data:")
print(df.to_string(index=False))

print("\nDataset Shape:", df.shape)

print("\nLive weather data fetched successfully!")
