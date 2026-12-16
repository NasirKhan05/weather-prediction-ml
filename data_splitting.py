
import pandas as pd

# 1. Load feature-engineered dataset
df = pd.read_csv("feature_engineered_weather.csv")

# 2. Define input features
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

# 3. Define X and y
X = df[features]
y = df["target_next_day_temp"]

# 4. Calculate split index
split_index = int(len(df) * 0.80)

# 5. Split chronologically (no shuffle)
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 6. Display results
print("Total Records:", len(df))

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

print("\nTraining Date Range:")
print(df["time"].iloc[0], "to", df["time"].iloc[split_index - 1])

print("\nTesting Date Range:")
print(df["time"].iloc[split_index], "to", df["time"].iloc[-1])

print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nData splitting completed successfully!")
