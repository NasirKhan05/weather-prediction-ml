
import pandas as pd
import joblib

# 1. Load saved model
saved_data = joblib.load("weather_prediction_model.pkl")

model = saved_data["model"]
features = saved_data["features"]

# 2. Load cleaned historical dataset
df = pd.read_csv("cleaned_weather_dataset.csv")

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

# 3. Get the latest available weather record
latest = df.iloc[-1]

# 4. Create prediction features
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

# 5. Convert input into DataFrame
input_df = pd.DataFrame([input_data])[features]

# 6. Predict next day's temperature
prediction = model.predict(input_df)[0]

# 7. Display prediction
prediction_date = latest["time"] + pd.Timedelta(days=1)

print("\nWEATHER PREDICTION")
print("----------------------------")
print("Latest Weather Date:", latest["time"].date())
print("Prediction Date:", prediction_date.date())
print("Today's Average Temperature:",
      latest["temperature_2m_mean"], "°C")

print("Predicted Next Day Temperature:",
      round(prediction, 2), "°C")

print("----------------------------")
