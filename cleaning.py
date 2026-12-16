
import pandas as pd

# 1. Load original dataset
df = pd.read_csv("weather_dataset.csv")

print("Original Dataset Shape:", df.shape)

# 2. Convert time into datetime
df["time"] = pd.to_datetime(df["time"])

# 3. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# 5. Validate temperature
invalid_temp = (
    (df["temperature_2m_min"] > df["temperature_2m_mean"]) |
    (df["temperature_2m_mean"] > df["temperature_2m_max"])
)

print("\nInvalid Temperature Records:", invalid_temp.sum())

# 6. Validate humidity
invalid_humidity = (
    (df["relative_humidity_2m_mean"] < 0) |
    (df["relative_humidity_2m_mean"] > 100)
)

print("Invalid Humidity Records:", invalid_humidity.sum())

# 7. Validate rainfall
invalid_rainfall = (
    (df["rain_sum"] < 0) |
    (df["precipitation_sum"] < 0)
)

print("Invalid Rainfall Records:", invalid_rainfall.sum())

# 8. Validate wind speed
invalid_wind = df["wind_speed_10m_max"] < 0

print("Invalid Wind Records:", invalid_wind.sum())

# 9. Check wind direction
invalid_direction = (
    (df["wind_direction_10m_dominant"] < 0) |
    (df["wind_direction_10m_dominant"] > 360)
)

print("Invalid Wind Directions:", invalid_direction.sum())

# 10. Save cleaned dataset
df.to_csv("cleaned_weather_dataset.csv", index=False)

print("\nCleaned Dataset Shape:", df.shape)
print("Cleaned dataset saved successfully!")
print("\nUpdated Data Types:")
print(df.dtypes)
