
import requests
import pandas as pd

# Islamabad coordinates
latitude = 33.63796
longitude = 73.0273

# Our model's prediction for December 15, 2026
predicted_temperature = 9.74

# Historical weather API
url = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": latitude,
    "longitude": longitude,
    "start_date": "2026-12-15",
    "end_date": "2026-12-15",
    "daily": "temperature_2m_mean",
    "timezone": "Asia/Karachi"
}

response = requests.get(url, params=params)

if response.status_code == 200:

    data = response.json()

    actual_temperature = data["daily"]["temperature_2m_mean"][0]
    date = data["daily"]["time"][0]

    # Calculate prediction error
    error = actual_temperature - predicted_temperature
    absolute_error = abs(error)

    # Create comparison table
    results = pd.DataFrame({
        "date": [date],
        "actual_temperature": [actual_temperature],
        "predicted_temperature": [predicted_temperature],
        "error": [error],
        "absolute_error": [absolute_error]
    })

    # Save results
    results.to_csv("actual_vs_predicted.csv", index=False)

    print("\nACTUAL VS PREDICTED COMPARISON")
    print("=" * 50)
    print(results.to_string(index=False))

    print("\nPREDICTION PERFORMANCE")
    print("=" * 50)
    print(f"Actual Temperature:    {actual_temperature} °C")
    print(f"Predicted Temperature: {predicted_temperature} °C")
    print(f"Absolute Error:        {absolute_error:.2f} °C")

    print("\nResults saved to actual_vs_predicted.csv")

else:
    print("API Error:", response.status_code)
