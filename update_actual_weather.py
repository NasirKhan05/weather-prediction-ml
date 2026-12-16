
import requests
import pandas as pd

HISTORY_FILE = "prediction_history.csv"

# Load prediction history
history = pd.read_csv(HISTORY_FILE)

# Find pending predictions
pending = history[history["status"] == "Pending"]

if pending.empty:
    print("No pending predictions found.")

else:
    for index, row in pending.iterrows():

        prediction_date = str(row["prediction_date"])

        print(f"\nChecking actual weather for {prediction_date}")

        url = "https://archive-api.open-meteo.com/v1/archive"

        params = {
            "latitude": 33.63796,
            "longitude": 73.0273,
            "start_date": prediction_date,
            "end_date": prediction_date,
            "daily": "temperature_2m_mean",
            "timezone": "Asia/Karachi"
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()

            data = response.json()

            actual = data["daily"]["temperature_2m_mean"][0]

            if actual is None:
                print("Actual temperature not available yet.")
                continue

            predicted = float(row["predicted_temperature"])

            error = actual - predicted
            absolute_error = abs(error)

            # Update history
            history.loc[index, "actual_temperature"] = actual
            history.loc[index, "absolute_error"] = round(
                absolute_error, 2
            )
            history.loc[index, "status"] = "Completed"

            print(f"Predicted: {predicted} °C")
            print(f"Actual: {actual} °C")
            print(f"Absolute Error: {absolute_error:.2f} °C")

        except Exception as e:
            print("Unable to update:", e)

    # Save updated history
    history.to_csv(HISTORY_FILE, index=False)

    print("\nPrediction history updated successfully!")
