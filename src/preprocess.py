import pandas as pd
import os

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = "C:/Users/jaspi/Desktop/NB demand forecasting/data"
OUTPUT_FILE = "C:/Users/jaspi/Desktop/NB demand forecasting/data/nb_power_cleaned.csv"

CSV_FILES = [
    "nb_power_sep_2025.csv",
    "nb_power_oct_2025.csv",
    "nb_power_nov_2025.csv",
    "nb_power_dec_2025.csv"
]

# -----------------------------
# LOAD AND COMBINE DATA
# -----------------------------
dataframes = []

for file in CSV_FILES:
    file_path = os.path.join(DATA_DIR, file)
    df = pd.read_csv(file_path)
    dataframes.append(df)

# Combine all months into one DataFrame
df = pd.concat(dataframes, ignore_index=True)

print("Data loaded and combined successfully!")
print(df.head())

# -----------------------------
# TIME PARSING
# -----------------------------
df["HOUR"] = pd.to_datetime(df["HOUR"])

# Sort by time (CRITICAL for forecasting)
df = df.sort_values("HOUR").reset_index(drop=True)

# Create time-based features
df["hour_of_day"] = df["HOUR"].dt.hour
df["day_of_week"] = df["HOUR"].dt.dayofweek  # Monday = 0
df["day_of_week_name"] = df["HOUR"].dt.day_name()

print("\nTime features created!")
print(df[["HOUR", "hour_of_day", "day_of_week_name"]].head())

# -----------------------------
# FEATURE ENGINEERING (LAGS)
# -----------------------------
# Lag features based on NB_DEMAND
df["lag_1"] = df["NB_DEMAND"].shift(1)     # previous hour
df["lag_24"] = df["NB_DEMAND"].shift(24)   # same hour previous day

print("\nLag features created!")
print(df[["NB_DEMAND", "lag_1", "lag_24"]].head(30))

# -----------------------------
# CLEAN DATA
# -----------------------------
# Remove rows with missing values caused by lagging
df_clean = df.dropna().reset_index(drop=True)

print("\nData cleaned!")
print(f"Original rows: {len(df)}")
print(f"Clean rows: {len(df_clean)}")

# -----------------------------
# SAVE CLEAN DATA
# -----------------------------
df_clean.to_csv(OUTPUT_FILE, index=False)

print(f"\nCleaned dataset saved to {OUTPUT_FILE}")