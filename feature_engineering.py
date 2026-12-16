
import pandas as pd

# 1. Load cleaned dataset
df = pd.read_csv("cleaned_weather_dataset.csv")

# 2. Convert date into datetime
df["time"] = pd.to_datetime(df["time"])

# 3. Sort data chronologically
df = df.sort_values("time").reset_index(drop=True)

# 4. Create previous temperature features
df["temperature_lag_1"] = df["temperature_2m_mean"].shift(1)
df["temperature_lag_3"] = df["temperature_2m_mean"].shift(3)
df["temperature_lag_7"] = df["temperature_2m_mean"].shift(7)

# 5. Create previous weather features
df["humidity_lag_1"] = df["relative_humidity_2m_mean"].shift(1)
df["wind_speed_lag_1"] = df["wind_speed_10m_max"].shift(1)
df["precipitation_lag_1"] = df["precipitation_sum"].shift(1)

# 6. Extract date features
df["month"] = df["time"].dt.month
df["day_of_year"] = df["time"].dt.dayofyear

# 7. Create target: next day's average temperature
df["target_next_day_temp"] = df["temperature_2m_mean"].shift(-1)

# 8. Remove rows containing missing values
df = df.dropna().reset_index(drop=True)

# 9. Select input features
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

# 10. Create X and y
X = df[features]
y = df["target_next_day_temp"]

print("\nMODEL FEATURE NAMES:")
print(X.columns.tolist())

# 11. Display results
print("Original Dataset Shape:", pd.read_csv("cleaned_weather_dataset.csv").shape)
print("Feature Dataset Shape:", df.shape)

print("\nInput Features (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

print("\nMissing Values:")
print(df[features + ["target_next_day_temp"]].isnull().sum())

# 12. Save feature-engineered dataset
df.to_csv("feature_engineered_weather.csv", index=False)

print("\nFeature-engineered dataset saved successfully!")
