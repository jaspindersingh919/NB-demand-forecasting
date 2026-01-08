import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression

# -----------------------------
# LOAD CLEAN DATA
# -----------------------------
DATA_FILE = "C:/Users/jaspi/Desktop/NB demand forecasting/data/nb_power_cleaned.csv"
df = pd.read_csv(DATA_FILE)

df["HOUR"] = pd.to_datetime(df["HOUR"])

# -----------------------------
# FEATURES & TARGET
# -----------------------------
FEATURES = [
    "hour_of_day",
    "day_of_week",
    "lag_1",
    "lag_24"
]

TARGET = "NB_DEMAND"

# -----------------------------
# TRAIN / TEST SPLIT (TIME-BASED)
# -----------------------------
train_df = df[df["HOUR"] < "2025-12-01"]
test_df  = df[df["HOUR"] >= "2025-12-01"]

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

# -----------------------------
# TRAIN MODEL (REPEATABLE)
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -----------------------------
# ERROR METRICS
# -----------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("MODEL EVALUATION")
print(f"MAE  : {mae:.2f} MW")
print(f"RMSE : {rmse:.2f} MW")

# -----------------------------
# DAILY ERROR ANALYSIS
# -----------------------------
results = test_df.copy()
results["predicted"] = y_pred
results["error"] = results["predicted"] - results["NB_DEMAND"]
results["abs_error"] = results["error"].abs()
results["date"] = results["HOUR"].dt.date

daily_error = results.groupby("date")["abs_error"].mean()

print("\nTop 5 days with highest average error:")
print(daily_error.sort_values(ascending=False).head())

# -----------------------------
# PLOT 1: DAILY AVERAGE ERROR
# -----------------------------
plt.figure()
daily_error.plot()
plt.title("Average Daily Forecast Error (December 2025)")
plt.xlabel("Date")
plt.ylabel("Mean Absolute Error (MW)")
plt.tight_layout()
plt.savefig("C:/Users/jaspi/Desktop/NB demand forecasting/output/daily_average_error.png")
plt.show()

# -----------------------------
# PLOT 2: SCATTER (ACTUAL vs PREDICTED)
# -----------------------------
plt.figure()
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()])
plt.title("Actual vs Predicted Electricity Demand")
plt.xlabel("Actual Demand (MW)")
plt.ylabel("Predicted Demand (MW)")
plt.tight_layout()
plt.savefig("C:/Users/jaspi/Desktop/NB demand forecasting/output/actual_vs_predicted.png")
plt.show()

print("\nEvaluation plots saved to output/")