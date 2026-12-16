
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load prediction results
df = pd.read_csv("prediction_results.csv")

# Style
sns.set_theme(style="whitegrid")

# Plot actual and predicted temperatures
plt.figure(figsize=(14, 6))

plt.plot(
    df.index[:150],
    df["Actual Temperature"][:150],
    label="Actual Temperature"
)

plt.plot(
    df.index[:150],
    df["Predicted Temperature"][:150],
    label="Predicted Temperature"
)

plt.title("Actual vs Predicted Temperature")
plt.xlabel("Testing Record")
plt.ylabel("Temperature (°C)")
plt.legend()

plt.tight_layout()
plt.show()


# Actual vs predicted scatter plot
plt.figure(figsize=(7, 7))

sns.scatterplot(
    x="Actual Temperature",
    y="Predicted Temperature",
    data=df
)

plt.title("Actual vs Predicted Scatter Plot")
plt.xlabel("Actual Temperature (°C)")
plt.ylabel("Predicted Temperature (°C)")

plt.tight_layout()
plt.show()
