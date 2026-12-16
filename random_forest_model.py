
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("feature_engineered_weather.csv")

# 2. Select input features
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

# 3. Chronological split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 4. Train Linear Regression
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

# 5. Train Random Forest
random_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

random_model.fit(X_train, y_train)

random_predictions = random_model.predict(X_test)

# 6. Evaluation function
def evaluate_model(name, actual, predictions):

    mae = mean_absolute_error(actual, predictions)
    mse = mean_squared_error(actual, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(actual, predictions)

    print(f"\n{name}")
    print("MAE:", round(mae, 2), "°C")
    print("MSE:", round(mse, 2))
    print("RMSE:", round(rmse, 2), "°C")
    print("R2 Score:", round(r2, 4))

    return mae

# 7. Compare both models
linear_mae = evaluate_model(
    "Linear Regression Results",
    y_test,
    linear_predictions
)

random_mae = evaluate_model(
    "Random Forest Results",
    y_test,
    random_predictions
)

# 8. Identify better model using MAE
print("\nModel Comparison")

if random_mae < linear_mae:
    print("Random Forest performs better!")
else:
    print("Linear Regression performs better or equally well!")

# 9. Save Random Forest predictions
results = pd.DataFrame({
    "Actual Temperature": y_test.values,
    "Random Forest Prediction": random_predictions
})

results.to_csv("random_forest_predictions.csv", index=False)

print("\nRandom Forest predictions saved successfully!")
