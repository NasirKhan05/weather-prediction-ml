
import pandas as pd
import os

file_name = "prediction_history.csv"

# Define CSV structure
columns = [
    "prediction_date",
    "predicted_temperature",
    "actual_temperature",
    "absolute_error",
    "status"
]

# Create initial history with our first completed prediction
if not os.path.exists(file_name):

    initial_data = {
        "prediction_date": ["2026-12-15"],
        "predicted_temperature": [9.74],
        "actual_temperature": [9.80],
        "absolute_error": [0.06],
        "status": ["Completed"]
    }

    df = pd.DataFrame(initial_data, columns=columns)

    df.to_csv(file_name, index=False)

    print("Prediction history created successfully!")

else:
    df = pd.read_csv(file_name)
    print("Prediction history already exists. No records overwritten.")

print("\nPREDICTION HISTORY")
print("=" * 60)
print(df.to_string(index=False))

print("\nTotal Records:", len(df))
print("\nFile:", file_name)
