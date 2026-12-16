
import pandas as pd
import matplotlib.pyplot as plt

# Load prediction history
df = pd.read_csv("prediction_history.csv")

# Keep completed predictions only
df = df[df["status"] == "Completed"].copy()

if df.empty:
    print("No completed predictions available.")

else:
    df["prediction_date"] = pd.to_datetime(
        df["prediction_date"]
    )

    df = df.sort_values("prediction_date")

    # Graph 1: Actual vs Predicted
    plt.figure(figsize=(12, 6))

    plt.plot(
        df["prediction_date"],
        df["actual_temperature"],
        marker="o",
        label="Actual Temperature"
    )

    plt.plot(
        df["prediction_date"],
        df["predicted_temperature"],
        marker="o",
        linestyle="--",
        label="Predicted Temperature"
    )

    plt.title("Historical Actual vs Predicted Temperature")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "historical_actual_vs_predicted.png",
        dpi=300
    )

    plt.show()

    # Graph 2: Absolute Prediction Error
    plt.figure(figsize=(12, 5))

    plt.plot(
        df["prediction_date"],
        df["absolute_error"],
        marker="o",
        label="Absolute Error"
    )

    plt.title("Historical Prediction Error")
    plt.xlabel("Date")
    plt.ylabel("Absolute Error (°C)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "historical_prediction_error.png",
        dpi=300
    )

    plt.show()

    print("Historical graphs saved successfully!")
