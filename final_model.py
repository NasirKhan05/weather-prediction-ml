
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression

# Load feature-engineered dataset
df = pd.read_csv("feature_engineered_weather.csv")

features = [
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

X = df[features]
y = df["target_next_day_temp"]

# Train on all available historical examples
final_model = LinearRegression()
final_model.fit(X, y)

# Save model and feature names
joblib.dump(
    {
        "model": final_model,
        "features": features
    },
    "weather_prediction_model.pkl"
)

print("Final model trained successfully!")
print("Training records:", len(X))
print("Model saved successfully!")
