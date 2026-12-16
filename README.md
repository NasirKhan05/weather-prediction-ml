# Weather Prediction ML

A Machine Learning project that predicts the next day's average temperature in Islamabad, Pakistan, using historical weather data and supervised learning techniques.

## Project Overview

Weather Prediction ML is a data science and machine learning project designed to collect, analyze, process, and predict weather conditions using historical weather information.

The project uses a Linear Regression model to predict average daily temperature based on previous weather observations and engineered features.

It also includes a Streamlit dashboard for visualizing predictions, monitoring model performance, and reviewing prediction history.

## Key Features

- Historical weather data collection using the Open-Meteo API.
- Data cleaning and exploratory data analysis (EDA).
- Feature engineering using historical temperature and weather variables.
- Training and evaluation of multiple machine learning models.
- Next-day average temperature prediction.
- Live weather data integration.
- Automated daily prediction pipeline.
- Actual versus predicted temperature comparison.
- Model performance metrics and visualizations.
- Interactive Streamlit dashboard.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Model Storage | Joblib / Pickle |
| Weather Data | Open-Meteo API |
| Dashboard | Streamlit |
| Development Environment | VS Code |

## Dataset Information

The project uses historical weather data collected from the Open-Meteo Archive API.

- **Location:** Islamabad, Pakistan
- **Historical Period:** January 2020 – December 2025
- **Total Records:** 2,192
- **Original Features:** 10

Weather variables include:

- Average temperature
- Maximum temperature
- Minimum temperature
- Relative humidity
- Precipitation
- Rainfall
- Maximum wind speed
- Dominant wind direction
- Weather code

**Note:** Open-Meteo historical archive values are based on weather models and reanalysis datasets. They should not automatically be treated as direct ground-station observations.

## Machine Learning Workflow

The project follows these stages:

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Data Cleaning and Preprocessing
4. Feature Engineering
5. Training and Testing Split
6. Model Training
7. Model Evaluation
8. Final Model Selection
9. Model Saving
10. Live Prediction
11. Performance Monitoring
12. Dashboard Development

## Feature Engineering

The project uses 12 input features:

- Average temperature
- Temperature lag 1 day
- Temperature lag 3 days
- Temperature lag 7 days
- Average relative humidity
- Humidity lag 1 day
- Maximum wind speed
- Wind speed lag 1 day
- Precipitation
- Precipitation lag 1 day
- Month
- Day of year

The target variable is the next day's average temperature.

## Model Performance

Three approaches were evaluated:

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Linear Regression | 0.87 | 1.19 | 0.9716 |
| Random Forest | 0.93 | 1.23 | 0.9696 |

Linear Regression performed better on the chronological test dataset and was selected as the final model.

A persistence baseline was also evaluated, with an MAE of 0.90°C.

**Important:** These are historical test-set results. They do not guarantee the same accuracy for future predictions.

## Streamlit Dashboard

The project includes an interactive dashboard that displays:

- Latest temperature prediction
- Model performance metrics
- Actual versus predicted temperatures
- Prediction error visualization
- Prediction history

### Dashboard Screenshots

Add your dashboard screenshots here after capturing them.

**Dashboard Overview**

`![Dashboard Overview](screenshots/dashboard_overview.png)`

**Actual vs Predicted Temperature**

`![Actual vs Predicted](screenshots/actual_vs_predicted.png)`

**Prediction History**

`![Prediction History](screenshots/prediction_history.png)`

## Project Structure

```text
Weather-Prediction/
│
├── app.py
├── main.py
├── analysis.py
│
├── weather_dataset.csv
├── cleaned_weather_dataset.csv
├── feature_engineered_weather.csv
│
├── cleaning.py
├── feature_engineering.py
├── data_splitting.py
├── train_model.py
├── final_model.py
├── random_forest_model.py
├── cross_validation.py
│
├── weather_prediction_model.pkl
├── predict_weather.py
├── live_prediction.py
├── live_weather_prediction.py
├── test_live_weather.py
│
├── daily_pipeline.py
├── update_actual_weather.py
├── setup_prediction_history.py
├── performance_metrics.py
│
├── prediction_history.csv
├── prediction_results.csv
├── actual_vs_predicted.csv
├── random_forest_predictions.csv
│
├── visualization.py
├── model_visualization.py
├── actual_vs_predicted.py
├── comparison_visualization.py
├── performance_visualization.py
│
├── actual_vs_predicted.png
├── historical_actual_vs_predicted.png
├── historical_prediction_error.png
│
├── .gitignore
└── README.md
```

The project is organized into data processing, model development, prediction, automation, visualization, and dashboard components.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/NasirKhan05/weather-prediction-ml.git
```

### 2. Navigate to the project directory

```bash
cd weather-prediction-ml
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn requests streamlit joblib
```

### 6. Run the Streamlit dashboard

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser, usually at:

`http://localhost:8501`

**Note:** The dashboard and prediction scripts require the project's generated dataset and model files. Run the relevant data preparation and model training scripts if those files are not included in the repository.

## Automated Prediction Pipeline

The project includes a daily pipeline that performs the following operations:

1. Updates completed weather data.
2. Generates a temperature prediction.
3. Updates prediction history.
4. Calculates performance metrics.
5. Generates performance visualizations.

Run the pipeline using:

```bash
python daily_pipeline.py
```

Daily execution can be configured through Windows Task Scheduler.

## Future Improvements

- Add more machine learning algorithms.
- Explore advanced time-series forecasting models.
- Incorporate additional weather variables.
- Improve long-term prediction evaluation.
- Deploy the dashboard online.
- Add interactive location selection.
- Expand predictions to multiple cities.

## Author

**Software Engineering Graduate | Machine Learning & AI Enthusiast**

GitHub: [NasirKhan05](https://github.com/NasirKhan05)

## Data Source

[Open-Meteo Weather API](https://open-meteo.com/)

---

*Developed as a practical Machine Learning and Data Science project.*