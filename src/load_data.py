import pandas as pd

# Path to dataset
DATA_PATH = "../data/FD001/train_FD001.txt"

# Column names as per NASA C-MAPSS documentation
columns = [
    "engine_id", "cycle",
    "op_setting_1", "op_setting_2", "op_setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5",
    "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10",
    "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21"
]

# Load the dataset (space-separated, no header in file)
df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None)
df.columns = columns

# Remove extra empty column (caused by double spaces)
df = df.dropna(axis=1)

# Basic sanity checks
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nNumber of unique engines:", df["engine_id"].nunique())

# -------------------------------
# STEP 4: RUL (Remaining Useful Life) Calculation
# -------------------------------

# Get the maximum cycle for each engine
max_cycles = df.groupby("engine_id")["cycle"].max()

# Map max cycle to each row
df["max_cycle"] = df["engine_id"].map(max_cycles)

# Calculate RUL
df["RUL"] = df["max_cycle"] - df["cycle"]

# Drop helper column
df.drop("max_cycle", axis=1, inplace=True)

# Check RUL values
print("\nRUL statistics:")
print(df["RUL"].describe())

print("\nSample rows with RUL:")
print(df[["engine_id", "cycle", "RUL"]].head(10))

# -------------------------------
# STEP 5: Preprocessing
# -------------------------------

from sklearn.preprocessing import MinMaxScaler

# Columns to drop
drop_cols = ["engine_id", "cycle"]

# Feature columns (sensor data)
feature_cols = [col for col in df.columns if col.startswith("sensor")]

# Target column
target_col = "RUL"

# Separate features and target
X = df[feature_cols]
y = df[target_col]

# Normalize features (0 to 1)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

print("\nFeature matrix shape:", X_scaled.shape)
print("Target vector shape:", y.shape)

# -------------------------------
# STEP 6: Train Random Forest Model
# -------------------------------

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
import numpy as np

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Initialize Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train model
rf_model.fit(X_train, y_train)

# Predict on test set
y_pred = rf_model.predict(X_test)

# Evaluate using RMSE
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("\nRandom Forest RMSE:", round(rmse, 2))

# Save model
joblib.dump(rf_model, "../models/rf_rul_model.pkl")
joblib.dump(scaler, "../models/scaler.pkl")

print("Model and scaler saved successfully.")

# -------------------------------
# STEP 7: Health Status & Alerts
# -------------------------------

def get_health_status(rul):
    if rul > 50:
        return "Healthy"
    elif rul > 20:
        return "Warning"
    else:
        return "Critical"


# Test alert logic on a few predictions
sample_rul = y_pred[:10]

print("\nSample Health Status Predictions:")
for i, rul in enumerate(sample_rul):
    status = get_health_status(rul)
    print(f"Predicted RUL: {round(rul,1)} → Status: {status}")

# -------------------------------
# STEP 8: Live Prediction Simulation
# -------------------------------

# Load saved model and scaler
rf_model = joblib.load("../models/rf_rul_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

# Simulate "live" data:
# Take the latest cycle of one engine (e.g., engine 1)
engine_id = 1
latest_data = df[df["engine_id"] == engine_id].iloc[-1]

# Extract sensor values
live_sensor_data = latest_data[feature_cols].values.reshape(1, -1)

# Scale live data
live_sensor_data_scaled = scaler.transform(live_sensor_data)

# Predict RUL
predicted_rul = rf_model.predict(live_sensor_data_scaled)[0]

# Determine health status
health_status = get_health_status(predicted_rul)

print("\n--- LIVE PREDICTION ---")
print(f"Engine ID: {engine_id}")
print(f"Predicted RUL: {round(predicted_rul, 2)} cycles")
print(f"Health Status: {health_status}")
