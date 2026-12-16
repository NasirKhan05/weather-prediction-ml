
import pandas as pd
import matplotlib.pyplot as plt

# Load comparison results
df = pd.read_csv("actual_vs_predicted.csv")

# Convert date to datetime
df["date"] = pd.to_datetime(df["date"])

# Create graph
plt.figure(figsize=(10, 6))

plt.plot(
    df["date"],
    df["actual_temperature"],
    marker="o",
    linewidth=2,
    label="Actual Temperature"
)

plt.plot(
    df["date"],
    df["predicted_temperature"],
    marker="o",
    linewidth=2,
    linestyle="--",
    label="Predicted Temperature"
)

plt.title("Actual vs Predicted Temperature")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)

plt.show()

print("Comparison graph saved successfully!")
