
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

# Load dataset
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

# Use only the first 80% for cross-validation
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

# Create time series cross-validator
tscv = TimeSeriesSplit(n_splits=5)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}

# Evaluate models
for name, model in models.items():

    scores = []

    print(f"\n{name}")

    for fold, (train_index, val_index) in enumerate(
        tscv.split(X_train), start=1
    ):

        X_fold_train = X_train.iloc[train_index]
        X_fold_val = X_train.iloc[val_index]

        y_fold_train = y_train.iloc[train_index]
        y_fold_val = y_train.iloc[val_index]

        model.fit(X_fold_train, y_fold_train)

        predictions = model.predict(X_fold_val)

        mae = mean_absolute_error(
            y_fold_val,
            predictions
        )

        scores.append(mae)

        print(f"Fold {fold} MAE: {mae:.2f} °C")

    print("Average MAE:", round(sum(scores) / len(scores), 2), "°C")

print("\nCross-validation completed!")
