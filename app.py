import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

DATA_PATH = "Data/FD001/train_FD001.txt"

columns = ["engine_id", "cycle"] + \
          ["op_setting_1", "op_setting_2", "op_setting_3"] + \
          [f"sensor_{i}" for i in range(1, 22)]

df = pd.read_csv(DATA_PATH, sep=" ", header=None)
df.drop(columns=[26, 27], inplace=True)
df.columns = columns

model = joblib.load("models/rf_rul_model.pkl")
scaler = joblib.load("models/scaler.pkl")

feature_cols = [col for col in df.columns if col.startswith("sensor_")]

st.title("🔧 Predictive Maintenance Dashboard")
st.subheader("NASA Turbofan Engine RUL Prediction")

engine_id = st.selectbox(
    "Select Engine ID",
    sorted(df["engine_id"].unique())
)

engine_data = df[df["engine_id"] == engine_id]
latest_row = engine_data.iloc[-1]

X_live = latest_row[feature_cols].values.reshape(1, -1)
X_live_scaled = scaler.transform(X_live)

predicted_rul = model.predict(X_live_scaled)[0]

if predicted_rul > 40:
    status = "Healthy 🟢"
elif predicted_rul > 15:
    status = "Warning 🟠"
else:
    status = "Critical 🔴"

st.metric("Predicted RUL (cycles)", round(predicted_rul, 2))
st.metric("Health Status", status)

st.subheader("Sensor Trend")

sensor_choice = st.selectbox("Select Sensor", feature_cols)

fig, ax = plt.subplots()
ax.plot(engine_data["cycle"], engine_data[sensor_choice])
ax.set_xlabel("Cycle")
ax.set_ylabel(sensor_choice)
ax.set_title(f"{sensor_choice} vs Cycle")

st.pyplot(fig)
