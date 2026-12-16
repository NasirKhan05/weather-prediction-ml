
import requests
import pandas as pd
import joblib
import os

# ---------------------------------
# 1. FETCH LIVE WEATHER DATA
# ---------------------------------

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
    "past_days": 8,
    "forecast_days": 1,
    "timezone": "Asia/Karachi"
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

data = response.json()
df = pd.DataFrame(data["daily"])

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

# ---------------------------------
# 2. SELECT LATEST COMPLETED DAY
# ---------------------------------

# Use the previous local calendar day.
today = pd.Timestamp.now(tz="Asia/Karachi").date()
latest_completed_date = pd.Timestamp(today) - pd.Timedelta(days=1)

prediction_date = latest_completed_date + pd.Timedelta(days=1)

df = df[df["time"].dt.date <= latest_completed_date.date()]
df = df.tail(8).reset_index(drop=True)

if len(df) < 8:
    raise ValueError("Not enough completed weather records.")

latest = df.iloc[-1]
previous = df.iloc[:-1]

# ---------------------------------
# 3. CREATE MODEL FEATURES
# ---------------------------------

features = {
    "temperature_2m_mean": latest["temperature_2m_mean"],
    "temperature_lag_1": previous.iloc[-1]["temperature_2m_mean"],
    "temperature_lag_3": previous.iloc[-3]["temperature_2m_mean"],
    "temperature_lag_7": previous.iloc[-7]["temperature_2m_mean"],

    "relative_humidity_2m_mean": latest["relative_humidity_2m_mean"],
    "humidity_lag_1": previous.iloc[-1]["relative_humidity_2m_mean"],

    "wind_speed_10m_max": latest["wind_speed_10m_max"],
    "wind_speed_lag_1": previous.iloc[-1]["wind_speed_10m_max"],

    "precipitation_sum": latest["precipitation_sum"],
    "precipitation_lag_1": previous.iloc[-1]["precipitation_sum"],

    "month": latest["time"].month,
    "day_of_year": latest["time"].dayofyear
}

feature_columns = [
    "temperature_2m_mean",
    "temperature_lag_1",
    "temperature_lag_3",
    "temperature_lag_7",
    "relative_humidity_2m_mean",
    "humidity_lag_1",
    "wind_speed_10m_max",
    "wind_speed_lag_1",
    "precipitation_sum",
    "precipitation_lag_1",
    "month",
    "day_of_year"
]

input_data = pd.DataFrame([features], columns=feature_columns)

# ---------------------------------
# 4. LOAD TRAINED MODEL
# ---------------------------------

# LOAD TRAINED MODEL
model_data = joblib.load("weather_prediction_model.pkl")

# Extract actual ML model
model = model_data["model"]

# Extract training feature names
saved_features = model_data["features"]

print("\nMODEL LOADED SUCCESSFULLY")
print("Model:", type(model).__name__)
print("Features:", saved_features)
# ---------------------------------
# 5. MAKE PREDICTION
# ---------------------------------

prediction = model.predict(input_data)[0]


# ----------------------------------
# SAVE PREDICTION HISTORY
# ----------------------------------

history_file = "prediction_history.csv"

# Create new prediction record
new_record = pd.DataFrame({
    "prediction_date": [str(prediction_date)],
    "predicted_temperature": [round(float(prediction), 2)],
    "actual_temperature": [None],
    "absolute_error": [None],
    "status": ["Pending"]
})

# Load existing history
if os.path.exists(history_file):

    history = pd.read_csv(history_file)

else:

    history = pd.DataFrame(columns=[
        "prediction_date",
        "predicted_temperature",
        "actual_temperature",
        "absolute_error",
        "status"
    ])

# Prevent duplicate prediction dates
if prediction_date.strftime("%Y-%m-%d") not in history["prediction_date"].astype(str).values:

    history = pd.concat(
        [history, new_record],
        ignore_index=True
    )

    history.to_csv(history_file, index=False)

    print("\nPrediction saved to history!")

else:

    print("\nPrediction for this date already exists!")


prediction_date = latest["time"] + pd.Timedelta(days=1)

# ---------------------------------
# 6. DISPLAY RESULTS
# ---------------------------------

print("\nLIVE WEATHER PREDICTION")
print("=" * 40)

print("Latest Completed Weather Date:",
      latest["time"].date())

print("Prediction Date:", prediction_date.date())

print("Today's Average Temperature:",
      latest["temperature_2m_mean"], "°C")

print("-" * 40)

print("Predicted Average Temperature:",
      round(prediction, 2), "°C")

print("=" * 40)

print("\nModel Input Features:")
print(input_data.to_string(index=False))
