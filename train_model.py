
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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

# 3. Create X and y
X = df[features]
y = df["target_next_day_temp"]

# 4. Chronological train/test split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 5. Create Linear Regression model
model = LinearRegression()

# 6. Train model
model.fit(X_train, y_train)

print("Model training completed successfully!")

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

# 9. Display evaluation results
print("\nModel Evaluation Results")

print("MAE:", round(mae, 2), "°C")
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2), "°C")
print("R2 Score:", round(r2, 4))

# 10. Compare actual and predicted values
results = pd.DataFrame({
    "Actual Temperature": y_test.values,
    "Predicted Temperature": y_pred
})

print("\nActual vs Predicted:")
print(results.head(10))

# 11. Save predictions
results.to_csv("prediction_results.csv", index=False)

print("\nPredictions saved successfully!")



# 12. Baseline comparison
# Predict tomorrow using today's temperature

baseline_predictions = X_test["temperature_2m_mean"]

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = mean_squared_error(
    y_test,
    baseline_predictions
) ** 0.5

print("\nBaseline Model Results")
print("Baseline MAE:", round(baseline_mae, 2), "°C")
print("Baseline RMSE:", round(baseline_rmse, 2), "°C")

print("\nModel Comparison")

print("Linear Regression MAE:", round(mae, 2), "°C")
print("Baseline MAE:", round(baseline_mae, 2), "°C")

if mae < baseline_mae:
    print("\nLinear Regression performs better than baseline!")
else:
    print("\nBaseline performs better or equally well.")
