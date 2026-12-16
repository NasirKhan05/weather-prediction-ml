
import requests
import pandas as pd

# 1. API URL
url = "https://archive-api.open-meteo.com/v1/archive"

# 2. API parameters
params = {
    "latitude": 33.63796,
    "longitude": 73.0273,

    "start_date": "2020-01-01",
    "end_date": "2025-12-31",

    "daily": [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "rain_sum",
        "wind_speed_10m_max",
        "wind_direction_10m_dominant",
        "weather_code"
    ],

    "timezone": "Asia/Karachi"
}

# 3. Send API request
response = requests.get(url, params=params, timeout=60)

# 4. Check response
if response.status_code == 200:

    print("API Connection Successful!")

    # 5. Convert JSON response
    data = response.json()

    # 6. Extract daily weather data
    weather_data = data["daily"]

    # 7. Convert into DataFrame
    df = pd.DataFrame(weather_data)

    # 8. Display first 10 records
    print("\nWeather Dataset:")
    print(df.head(10))

    # 9. Dataset information
    print("\nDataset Shape:")
    print(df.shape)

    print("\nDataset Columns:")
    print(df.columns.tolist())

    # 10. Save CSV file
    df.to_csv("weather_dataset.csv", index=False)

    print("\nDataset saved successfully!")

else:
    print("API Error:", response.status_code)
    print(response.text)
