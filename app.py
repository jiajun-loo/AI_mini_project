import math
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn


# Step 1: Define matching 1-hidden-layer ANN architecture (4 -> 16 -> 1)
class SolarBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


# Step 2: Load trained weights (.pth) and scalers (.pkl) once into memory
@st.cache_resource
def load_trained_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "solar_ann_model.pth")
    scaler_path = os.path.join(base_dir, "models", "solar_scalers.pkl")

    brain = SolarBrain()
    saved_weights = torch.load(model_path, map_location="cpu", weights_only=True)
    brain.load_state_dict(saved_weights)
    brain.eval()

    saved_scalers = joblib.load(scaler_path)
    return brain, saved_scalers["x_scaler"], saved_scalers["y_scaler"]


# Step 3: Run forward-pass prediction for a single hour
def predict_one_hour(model, x_scaler, y_scaler, irrad, amb_t, mod_t, hour):
    if irrad <= 0.0:
        return 0.0

    raw_inputs = np.array([[float(irrad), float(amb_t), float(mod_t), float(hour)]], dtype=np.float32)
    scaled_inputs = x_scaler.transform(raw_inputs)
    input_tensor = torch.tensor(scaled_inputs, dtype=torch.float32)

    with torch.no_grad():
        scaled_output = model(input_tensor).numpy()

    raw_kw = float(y_scaler.inverse_transform(scaled_output).item())
    return max(0.0, raw_kw)


# Step 4: Sidebar sliders & main dashboard forecast
st.set_page_config(page_title="SolarBrain PV Dashboard", layout="wide")
model, x_scaler, y_scaler = load_trained_artifacts()

st.sidebar.header("Weather & Time Inputs")
irradiation = st.sidebar.slider("Solar Irradiation (kW/m²)", 0.00, 1.25, 0.75, 0.01)
ambient_temp = st.sidebar.slider("Ambient Temperature (°C)", 18.0, 42.0, 30.0, 0.5)
module_temp = st.sidebar.slider("Module Temperature (°C)", 18.0, 70.0, 48.0, 0.5)
hour_of_day = st.sidebar.slider("Hour of Day (0 - 23)", 0, 23, 13, 1)

predicted_kw = predict_one_hour(
    model, x_scaler, y_scaler, irradiation, ambient_temp, module_temp, hour_of_day
)

st.title("SolarBrain — Solar PV Power Forecasting Dashboard")
st.metric("Predicted Plant AC Power", f"{predicted_kw:,.1f} kW")

# Step 5: Plot 24-hour ANN forecast curve highlighting the selected hour
hours_list = list()
curve_kw_list = list()
peak_irrad = max(irradiation, 0.75)

for h in range(24):
    if 6 <= h <= 18:
        sun_factor = math.sin(math.pi * (h - 6) / 12.0)
        sim_irrad = peak_irrad * sun_factor
        sim_amb = ambient_temp - 4.0 + (5.0 * sun_factor)
        sim_mod = sim_amb + (25.0 * sim_irrad)
    else:
        sim_irrad, sim_amb, sim_mod = 0.0, ambient_temp - 4.0, ambient_temp - 4.0

    if h == hour_of_day:
        sim_irrad, sim_amb, sim_mod = irradiation, ambient_temp, module_temp

    hours_list.append(h)
    curve_kw_list.append(predict_one_hour(model, x_scaler, y_scaler, sim_irrad, sim_amb, sim_mod, h))

fig, ax = plt.subplots(figsize=(8.5, 3.5))
ax.plot(hours_list, curve_kw_list, color="#0f766e", linewidth=2.4, label="24h ANN Forecast")
ax.scatter((hour_of_day,), (predicted_kw,), color="#d97706", s=90, zorder=5, label="Selected Hour")
ax.set_xlabel("Hour of Day (00:00 to 23:00)")
ax.set_ylabel("Predicted AC Power (kW)")
ax.set_xticks(range(0, 24, 3))
ax.grid(True, alpha=0.25)
ax.legend()
plt.tight_layout()
st.pyplot(fig)
