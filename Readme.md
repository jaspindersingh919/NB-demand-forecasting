![Python](https://img.shields.io/badge/Python-3.10-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-green)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Time%20Series-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

⚡ NB Electricity Demand Forecasting
📌 Project Overview

This project builds a time-series electricity demand forecasting system for New Brunswick, using historical hourly demand data from September to December 2025.

The goal is to predict next-day hourly electricity demand using temporal patterns and historical demand behavior. Such forecasts are critical for power grid planning, reliability, and import/export decisions.

🎯 Objectives

Combine multiple monthly electricity datasets into a single time series

Engineer time-based and historical (lag) features

Train a baseline machine learning forecasting model

Evaluate model accuracy using quantitative metrics

Visualize forecast performance and error behavior

📂 Project Structure
nb-demand-forecasting/
│
├── data/
│   ├── nb_power_sep_2025.csv
│   ├── nb_power_oct_2025.csv
│   ├── nb_power_nov_2025.csv
│   ├── nb_power_dec_2025.csv
│   └── nb_power_cleaned.csv
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   └── evaluate.py
│
├── output/
│   ├── forecast_vs_actual.png
│   ├── daily_average_error.png
│   ├── actual_vs_predicted.png
│   └── metrics.txt
│
└── README.md

📊 Dataset Description

The dataset contains hourly electricity data for New Brunswick, including:

NB_DEMAND: Total system electricity demand (MW)

NB_LOAD: Load supplied internally

Interprovincial power exchanges (Quebec, Nova Scotia, PEI)

Timestamped hourly records

Four months of data were used to capture seasonal and daily demand patterns.

🛠️ Feature Engineering

To make the data suitable for forecasting, the following features were created:

Time-Based Features

hour_of_day → captures daily usage cycles

day_of_week → captures weekday vs weekend behavior

Lag Features

lag_1: Electricity demand from the previous hour

lag_24: Electricity demand from the same hour on the previous day

Lag features are critical in time-series forecasting because electricity demand strongly depends on recent historical values.

🤖 Model

A Linear Regression model was used as a baseline forecasting approach.

Why Linear Regression?

Simple and interpretable

Common baseline in forecasting tasks

Helps identify how much predictive power exists in engineered features

Train/Test Strategy

Training data: September–November 2025

Testing data: December 2025

This time-based split prevents data leakage and reflects real-world forecasting scenarios.

📈 Evaluation Metrics

Model performance was evaluated using:

MAE (Mean Absolute Error): Average prediction error in MW

RMSE (Root Mean Squared Error): Penalizes larger errors more heavily

Results

MAE: ~70 MW

RMSE: ~88 MW

Given an average system demand of ~2200 MW, this corresponds to an error of approximately 3–4%, which is reasonable for a baseline model.

📉 Visual Results
1️⃣ Actual vs Predicted Demand

The forecast closely follows actual hourly demand patterns, successfully capturing:

Daily peaks and troughs

Overall demand trends

Seasonal variation

Some smoothing is visible, which is expected for a linear model.

2️⃣ Average Daily Forecast Error

Daily error analysis shows:

Most days fall between 50–90 MW

A few days exhibit higher error, likely due to abnormal demand conditions such as weather or behavioral changes

This analysis helps identify when and why the model struggles.

🔍 Key Insights

Historical demand is a strong predictor of future demand

Lag features significantly improve forecasting accuracy

The model performs best during normal demand patterns

Sudden spikes or drops are harder to predict without external data (e.g., weather)

🚀 Future Improvements

Potential enhancements include:

Adding weather variables (temperature, precipitation)

Using rolling averages or additional lag features

Trying more advanced models (Random Forest, XGBoost, ARIMA)

Building an interactive dashboard for real-time forecasting

🧠 Skills Demonstrated

Time-series data preprocessing

Feature engineering

Machine learning model development

Model evaluation and visualization

Python, pandas, scikit-learn, matplotlib

GitHub project organization

📌 Conclusion

This project demonstrates a practical, end-to-end electricity demand forecasting pipeline, similar to systems used by real-world power utilities. It highlights strong analytical thinking, technical execution, and an understanding of energy system behavior.
