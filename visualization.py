
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("cleaned_weather_dataset.csv")

# Convert date
df["time"] = pd.to_datetime(df["time"])

# Set chart style
sns.set_theme(style="whitegrid")

# Plot temperature
plt.figure(figsize=(14, 6))

sns.lineplot(
    data=df,
    x="time",
    y="temperature_2m_mean"
)

plt.title("Islamabad Average Temperature (2020-2025)")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()


# 2. Monthly Average Temperature
df["month"] = df["time"].dt.month

monthly_temp = df.groupby("month")["temperature_2m_mean"].mean()

plt.figure(figsize=(10, 5))
sns.lineplot(x=monthly_temp.index, y=monthly_temp.values, marker="o")

plt.title("Average Monthly Temperature")
plt.xlabel("Month")
plt.ylabel("Temperature (°C)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.show()


# 3. Rainfall Distribution
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x="precipitation_sum", bins=30, kde=True)

plt.title("Rainfall Distribution")
plt.xlabel("Daily Precipitation (mm)")
plt.ylabel("Number of Days")
plt.tight_layout()
plt.show()


# 4. Temperature Distribution
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x="temperature_2m_mean", bins=30, kde=True)

plt.title("Temperature Distribution")
plt.xlabel("Average Temperature (°C)")
plt.ylabel("Number of Days")
plt.tight_layout()
plt.show()


# 5. Correlation Heatmap
plt.figure(figsize=(12, 7))

correlation = df.select_dtypes(include="number").corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Weather Features Correlation")
plt.tight_layout()
plt.show()