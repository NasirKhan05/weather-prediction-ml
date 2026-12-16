
import streamlit as st
import pandas as pd
import os

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Weather Prediction Dashboard",
    page_icon="🌤️",
    layout="wide"
)

# ---------------------------------
# CUSTOM STYLING
# ---------------------------------

st.markdown("""
<style>
.main {
    background-color: #0E1117;
}
h1, h2, h3 {
    color: #00D4FF;
}
[data-testid="stMetric"] {
    background-color: #1B263B;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# TITLE
# ---------------------------------

st.title("🌤️ Weather Prediction Dashboard")
st.caption("Machine Learning Based Weather Forecasting System")
st.divider()

# ---------------------------------
# LOAD DATA
# ---------------------------------

HISTORY_FILE = "prediction_history.csv"

if not os.path.exists(HISTORY_FILE):
    st.error("prediction_history.csv not found!")
    st.stop()

history = pd.read_csv(HISTORY_FILE)

required_columns = [
    "prediction_date",
    "predicted_temperature",
    "actual_temperature",
    "absolute_error",
    "status"
]

if not all(column in history.columns for column in required_columns):
    st.error("Prediction history CSV has an unexpected format.")
    st.stop()

history["prediction_date"] = pd.to_datetime(
    history["prediction_date"], errors="coerce"
)

for column in [
    "predicted_temperature",
    "actual_temperature",
    "absolute_error"
]:
    history[column] = pd.to_numeric(history[column], errors="coerce")

completed = history[
    (history["status"] == "Completed") &
    history["actual_temperature"].notna() &
    history["predicted_temperature"].notna()
].copy()

pending = history[history["status"] == "Pending"]

# ---------------------------------
# OVERVIEW METRICS
# ---------------------------------

st.subheader("📊 Dashboard Overview")

col1, col2, col3, col4 = st.columns(4)

total_predictions = len(history)
completed_count = len(completed)
pending_count = len(pending)

if completed_count > 0:
    mae = completed["absolute_error"].mean()
    mse = (completed["absolute_error"] ** 2).mean()
    rmse = mse ** 0.5
else:
    mae = mse = rmse = None

col1.metric("Total Predictions", total_predictions)
col2.metric("Completed Predictions", completed_count)
col3.metric("Pending Predictions", pending_count)

if mae is not None:
    col4.metric("MAE", f"{mae:.2f} °C")
else:
    col4.metric("MAE", "N/A")

st.divider()

# ---------------------------------
# LATEST PREDICTION
# ---------------------------------

st.subheader("🌡️ Latest Prediction")

if not history.empty:
    latest = history.sort_values(
        "prediction_date"
    ).iloc[-1]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Prediction Date",
        str(latest["prediction_date"].date())
        if pd.notna(latest["prediction_date"]) else "N/A"
    )

    c2.metric(
        "Predicted Temperature",
        f"{latest['predicted_temperature']:.2f} °C"
        if pd.notna(latest["predicted_temperature"]) else "N/A"
    )

    c3.metric(
        "Status",
        str(latest["status"])
    )
else:
    st.info("No predictions available yet.")

st.divider()

# ---------------------------------
# MODEL PERFORMANCE
# ---------------------------------

st.subheader("🎯 Model Performance")

if completed_count > 0:

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{mae:.4f} °C")
    c2.metric("MSE", f"{mse:.4f} °C²")
    c3.metric("RMSE", f"{rmse:.4f} °C")

    st.caption(
        "Metrics are calculated from completed prediction records. "
        "A small sample may not represent long-term performance."
    )

else:
    st.info("Performance metrics will appear after predictions are completed.")

st.divider()

# ---------------------------------
# ACTUAL VS PREDICTED CHART
# ---------------------------------

st.subheader("📈 Actual vs Predicted Temperature")

if completed_count > 0:

    chart_data = completed.set_index("prediction_date")[
        ["actual_temperature", "predicted_temperature"]
    ]

    st.line_chart(chart_data)

else:
    st.info("No completed predictions available for this chart.")

st.divider()

# ---------------------------------
# PREDICTION ERROR CHART
# ---------------------------------

st.subheader("📉 Prediction Error History")

if completed_count > 0:

    error_data = completed.set_index("prediction_date")[
        ["absolute_error"]
    ]

    st.bar_chart(error_data)

else:
    st.info("Prediction error chart will appear after completed records.")

st.divider()

# ---------------------------------
# PREDICTION HISTORY TABLE
# ---------------------------------

st.subheader("📋 Prediction History")

display_data = history.sort_values(
    "prediction_date", ascending=False
).copy()

display_data["prediction_date"] = (
    display_data["prediction_date"].dt.strftime("%Y-%m-%d")
)

st.dataframe(
    display_data,
    width="stretch",
    hide_index=True
)

# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Weather Prediction System | Python | Pandas | Scikit-learn | Streamlit"
)
