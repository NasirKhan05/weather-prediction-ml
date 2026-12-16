
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
import numpy as np

# Load prediction history
df = pd.read_csv("prediction_history.csv")

# Select completed predictions
completed = df[df["status"] == "Completed"].copy()

if completed.empty:
    print("No completed predictions available.")

else:
    actual = completed["actual_temperature"]
    predicted = completed["predicted_temperature"]

    # Calculate metrics
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)

    print("\nWEATHER MODEL PERFORMANCE")
    print("=" * 45)

    print("Total Completed Predictions:", len(completed))

    print(f"MAE:  {mae:.4f} °C")
    print(f"MSE:  {mse:.4f} °C²")
    print(f"RMSE: {rmse:.4f} °C")

    print("\nIndividual Prediction Errors")
    print("=" * 45)

    print(completed[
        ["prediction_date",
         "actual_temperature",
         "predicted_temperature",
         "absolute_error"]
    ].to_string(index=False))
