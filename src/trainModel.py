import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# -----------------------------
# LOAD CLEAN DATA
# -----------------------------
DATA_FILE = "C:/Users/jaspi/Desktop/NB demand forecasting/data/nb_power_cleaned.csv"
df = pd.read_csv(DATA_FILE)

print("Cleaned data loaded!")
print(df.head())

# -----------------------------
# FEATURE SELECTION
# -----------------------------
FEATURES = [
    "hour_of_day",
    "day_of_week",
    "lag_1",
    "lag_24"
]

TARGET = "NB_DEMAND"

X = df[FEATURES]
y = df[TARGET]

# -----------------------------
# TRAIN / TEST SPLIT (TIME-AWARE)
# -----------------------------
# Train: Sep → Nov
# Test: December
df["HOUR"] = pd.to_datetime(df["HOUR"])

train_df = df[df["HOUR"] < "2025-12-01"]
test_df  = df[df["HOUR"] >= "2025-12-01"]

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# -----------------------------
# TRAIN MODEL
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

print("Model training complete!")

# -----------------------------
# MAKE PREDICTIONS
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# EVALUATE MODEL
# -----------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nMODEL PERFORMANCE")
print(f"MAE  (Mean Absolute Error): {mae:.2f}")
print(f"RMSE (Root Mean Squared Error): {rmse:.2f}")

# -----------------------------
# SAVE METRICS
# -----------------------------
with open("C:/Users/jaspi/Desktop/NB demand forecasting/output/metrics.txt", "w") as f:
    f.write("NB Electricity Demand Forecasting Model\n")
    f.write("--------------------------------------\n")
    f.write(f"MAE  : {mae:.2f}\n")
    f.write(f"RMSE : {rmse:.2f}\n")

print("Metrics saved to output/metrics.txt")

# -----------------------------
# PLOT FORECAST VS ACTUAL
# -----------------------------
plt.figure()
plt.plot(y_test.values, label="Actual Demand")
plt.plot(y_pred, label="Predicted Demand")
plt.title("NB Electricity Demand: Actual vs Forecast (December 2025)")
plt.xlabel("Hour")
plt.ylabel("MW")
plt.legend()
plt.tight_layout()

plt.savefig("C:/Users/jaspi/Desktop/NB demand forecasting/output/forecast_vs_actual.png")
plt.show()

print("Forecast plot saved!")