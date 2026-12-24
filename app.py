import math
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

# ==============================================================================
# STEP 1: DEFINE THE EXACT 1-HIDDEN-LAYER ANN ARCHITECTURE (4 -> 16 -> 1)
# ==============================================================================
INPUT_SIZE = 4
HIDDEN_SIZE = 16
OUTPUT_SIZE = 1
PLANT_RATED_KW = 29000.0


class SolarBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)
        )

    def forward(self, x):
        output = self.network(x)
        return output


# ==============================================================================
# STEP 2: LOAD TRAINED WEIGHTS (.pth) AND SCALERS (.pkl) FROM models/
# ==============================================================================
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
    loaded_x_scaler = saved_scalers["x_scaler"]
    loaded_y_scaler = saved_scalers["y_scaler"]

    return brain, loaded_x_scaler, loaded_y_scaler


# ==============================================================================
# STEP 3: READABLE STEP-BY-STEP PREDICTION FUNCTION FOR ONE HOUR
# ==============================================================================
def predict_one_hour(model, x_scaler, y_scaler, irrad, amb_t, mod_t, hour):
    if irrad <= 0.0:
        return 0.0

    raw_inputs = np.array(
        [[float(irrad), float(amb_t), float(mod_t), float(hour)]],
        dtype=np.float32
    )
    scaled_inputs = x_scaler.transform(raw_inputs)
    input_tensor = torch.tensor(scaled_inputs, dtype=torch.float32)

    with torch.no_grad():
        scaled_output_tensor = model(input_tensor)

    scaled_output_array = scaled_output_tensor.numpy()
    unscaled_output_array = y_scaler.inverse_transform(scaled_output_array)
    raw_kw = float(unscaled_output_array.item())

    if raw_kw < 0.0:
        return 0.0
    return raw_kw


# ==============================================================================
# STEP 4: CONFIGURE WIDE WEB DASHBOARD & SIDEBAR WEATHER CONTROLS
# ==============================================================================
st.set_page_config(page_title="SolarBrain PV Dashboard", layout="wide")

model, x_scaler, y_scaler = load_trained_artifacts()

st.sidebar.title("Weather & Time Controls")
st.sidebar.caption("Adjust inputs to run live PyTorch ANN inference.")

preset = st.sidebar.selectbox(
    "Quick Weather Preset",
    ("Custom Sliders", "Sunny Midday Peak", "Partly Cloudy Morning", "Hot Afternoon", "Nighttime Standby")
)

default_irrad, default_amb, default_mod, default_hr = 0.75, 30.0, 48.0, 13
if preset == "Sunny Midday Peak":
    default_irrad, default_amb, default_mod, default_hr = 0.92, 32.0, 54.0, 13
elif preset == "Partly Cloudy Morning":
    default_irrad, default_amb, default_mod, default_hr = 0.42, 27.0, 36.0, 9
elif preset == "Hot Afternoon":
    default_irrad, default_amb, default_mod, default_hr = 0.68, 36.0, 58.0, 15
elif preset == "Nighttime Standby":
    default_irrad, default_amb, default_mod, default_hr = 0.00, 24.0, 23.0, 22

irradiation = st.sidebar.slider("Solar Irradiation (kW/m²)", 0.00, 1.25, default_irrad, 0.01)
ambient_temp = st.sidebar.slider("Ambient Temperature (°C)", 18.0, 42.0, default_amb, 0.5)
module_temp = st.sidebar.slider("Module Temperature (°C)", 18.0, 70.0, default_mod, 0.5)
hour_of_day = st.sidebar.slider("Hour of Day (0 - 23)", 0, 23, default_hr, 1)

# ==============================================================================
# STEP 5: COMPUTE LIVE FORECAST & TOP KPI METRIC CARDS
# ==============================================================================
predicted_kw = predict_one_hour(
    model, x_scaler, y_scaler, irradiation, ambient_temp, module_temp, hour_of_day
)
capacity_pct = (predicted_kw / PLANT_RATED_KW) * 100.0

if irradiation == 0.0:
    plant_status = "Nighttime Standby (0 kW)"
elif capacity_pct >= 60.0:
    plant_status = "Peak Daylight Generation"
else:
    plant_status = "Moderate / Cloudy Output"

st.title("SolarBrain — Solar PV Power Forecasting Dashboard")
st.caption("1-Hidden-Layer PyTorch ANN (4 -> 16 -> 1 | 97 Parameters) • Kaggle Plant 1")

kpi_col_a, kpi_col_b, kpi_col_c = st.columns(3)
kpi_col_a.metric("Predicted AC Power", f"{predicted_kw:,.1f} kW")
kpi_col_b.metric("Plant Capacity Utilization", f"{capacity_pct:.1f} %")
kpi_col_c.metric("Operating Status", plant_status)

st.divider()

# ==============================================================================
# STEP 6: BUILD 24-HOUR FORECAST CURVE & INPUT SUMMARY PANEL
# ==============================================================================
chart_col, info_col = st.columns((1.6, 1.0))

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
        sim_irrad = 0.0
        sim_amb = ambient_temp - 4.0
        sim_mod = sim_amb

    if h == hour_of_day:
        sim_irrad, sim_amb, sim_mod = irradiation, ambient_temp, module_temp

    h_kw = predict_one_hour(model, x_scaler, y_scaler, sim_irrad, sim_amb, sim_mod, h)
    hours_list.append(h)
    curve_kw_list.append(h_kw)

with chart_col:
    st.subheader("Simulated 24-Hour Plant Power Curve")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(hours_list, curve_kw_list, color="#0f766e", linewidth=2.4, label="24h ANN Forecast")
    ax.fill_between(hours_list, curve_kw_list, color="#0f766e", alpha=0.12)
    ax.scatter([hour_of_day], [predicted_kw], color="#d97706", s=90, zorder=5, label="Selected Hour")
    ax.set_xlabel("Hour of Day (00:00 to 23:00)")
    ax.set_ylabel("Predicted AC Power (kW)")
    ax.set_xticks(range(0, 24, 3))
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)

with info_col:
    st.subheader("Current Input Snapshot")
    summary_df = pd.DataFrame({
        "Input Feature": ["Solar Irradiation", "Ambient Temp", "Module Temp", "Hour of Day"],
        "Current Value": [f"{irradiation:.2f} kW/m²", f"{ambient_temp:.1f} °C", f"{module_temp:.1f} °C", f"{hour_of_day:02d}:00"]
    })
    st.table(summary_df)

# ==============================================================================
# STEP 7: OPTIONAL UNSEEN CSV BATCH TESTER (FOR LIVE LECTURER DEMO)
# ==============================================================================
with st.expander("Batch Test on Uploaded CSV (Optional Live Demo Check)"):
    st.write("Upload a CSV with columns: `IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `HOUR` (and optional `AC_POWER`).")
    uploaded_csv = st.file_uploader("Choose CSV file", type="csv")
    if uploaded_csv is not None:
        batch_df = pd.read_csv(uploaded_csv)
        req_cols = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "HOUR"]
        if all(c in batch_df.columns for c in req_cols):
            preds = list()
            for _, row in batch_df.iterrows():
                p_val = predict_one_hour(
                    model, x_scaler, y_scaler,
                    row["IRRADIATION"], row["AMBIENT_TEMPERATURE"],
                    row["MODULE_TEMPERATURE"], row["HOUR"]
                )
                preds.append(round(p_val, 1))
            batch_df["PREDICTED_AC_POWER_KW"] = preds
            st.dataframe(batch_df.head(20), use_container_width=True)
        else:
            st.error("Missing one or more required columns in uploaded CSV.")
