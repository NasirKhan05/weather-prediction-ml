
import requests
import pandas as pd
import joblib

# 1. Load saved model
saved_data = joblib.load("weather_prediction_model.pkl")

model = saved_data["model"]
features = saved_data["features"]

# 2. Islamabad coordinates
latitude = 33.63796
longitude = 73.0273

# 3. Open-Meteo Historical API
url = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": latitude,
    "longitude": longitude,
    "start_date": "2026-12-07",
    "end_date": "2026-12-14",
    "daily": [
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_max"
    ],
    "timezone": "Asia/Karachi"
}

# 4. Fetch weather data
response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

data = response.json()

# 5. Convert API response into DataFrame
df = pd.DataFrame(data["daily"])

df["time"] = pd.to_datetime(df["time"])

# 6. Check weather records
print("Fetched Weather Data:")
print(df.tail())

if len(df) < 8:
    raise ValueError("At least 8 daily records are required.")

# 7. Prepare latest weather features
latest = df.iloc[-1]

input_data = {
    "temperature_2m_mean": latest["temperature_2m_mean"],
    "temperature_lag_1": df.iloc[-2]["temperature_2m_mean"],
    "temperature_lag_3": df.iloc[-4]["temperature_2m_mean"],
    "temperature_lag_7": df.iloc[-8]["temperature_2m_mean"],
    "relative_humidity_2m_mean": latest["relative_humidity_2m_mean"],
    "humidity_lag_1": df.iloc[-2]["relative_humidity_2m_mean"],
    "wind_speed_10m_max": latest["wind_speed_10m_max"],
    "wind_speed_lag_1": df.iloc[-2]["wind_speed_10m_max"],
    "precipitation_sum": latest["precipitation_sum"],
    "precipitation_lag_1": df.iloc[-2]["precipitation_sum"],
    "month": latest["time"].month,
    "day_of_year": latest["time"].dayofyear
}

# 8. Create input DataFrame
input_df = pd.DataFrame([input_data])[features]

# 9. Predict next day's temperature
prediction = model.predict(input_df)[0]

prediction_date = latest["time"] + pd.Timedelta(days=1)

# 10. Display result
print("\nLIVE WEATHER PREDICTION")
print("----------------------------")

print("Latest Weather Date:", latest["time"].date())
print("Prediction Date:", prediction_date.date())

print(
    "Today's Average Temperature:",
    latest["temperature_2m_mean"],
    "°C"
)

print(
    "Predicted Next Day Temperature:",
    round(prediction, 2),
    "°C"
)

print("----------------------------")
