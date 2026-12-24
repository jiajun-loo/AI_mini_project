import os
import joblib
import numpy as np
import streamlit as st
import torch
import torch.nn as nn

# ==============================================================================
# STEP 1: DEFINE THE EXACT SAME 1-HIDDEN-LAYER ANN ARCHITECTURE (4 -> 16 -> 1)
# ==============================================================================
INPUT_SIZE = 4
HIDDEN_SIZE = 16
OUTPUT_SIZE = 1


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
# STEP 2: FIND AND LOAD THE TRAINED MODEL (.pth) AND SCALERS (.pkl)
# ==============================================================================
def find_file_path(filename):
    path_in_models = os.path.join("models", filename)
    if os.path.exists(path_in_models):
        return path_in_models

    if os.path.exists(filename):
        return filename

    return None


@st.cache_resource
def load_trained_artifacts(model_path, scaler_path):
    brain = SolarBrain()
    saved_weights = torch.load(model_path, map_location="cpu")
    brain.load_state_dict(saved_weights)
    brain.eval()

    saved_scalers = joblib.load(scaler_path)
    loaded_x_scaler = saved_scalers["x_scaler"]
    loaded_y_scaler = saved_scalers["y_scaler"]

    return brain, loaded_x_scaler, loaded_y_scaler


# ==============================================================================
# STEP 3: BUILD THE SIMPLE, READABLE STREAMLIT WEB PAGE
# ==============================================================================
st.set_page_config(page_title="SolarBrain V1 Forecaster", layout="centered")

st.title("SolarBrain V1 — Solar PV Power Forecaster")
st.write("Simple 1-Hidden-Layer PyTorch ANN (4 Inputs -> 16 ReLU Neurons -> 1 Output)")

model_file_path = find_file_path("solar_ann_model.pth")
scaler_file_path = find_file_path("solar_scalers.pkl")

if model_file_path is None or scaler_file_path is None:
    st.warning(
        "Trained files not found yet! Please copy 'solar_ann_model.pth' and "
        "'solar_scalers.pkl' from Google Colab (or run 'python train_model.py') "
        "into the 'models/' folder."
    )
    st.stop()

model, x_scaler, y_scaler = load_trained_artifacts(model_file_path, scaler_file_path)

st.subheader("1. Enter Weather & Time Inputs")

irradiation = st.slider(
    label="Solar Irradiation (kW/m²)",
    min_value=0.00,
    max_value=1.25,
    value=0.75,
    step=0.01
)

ambient_temp = st.slider(
    label="Ambient Air Temperature (°C)",
    min_value=18.0,
    max_value=42.0,
    value=30.0,
    step=0.5
)

module_temp = st.slider(
    label="Solar Panel Module Temperature (°C)",
    min_value=18.0,
    max_value=70.0,
    value=48.0,
    step=0.5
)

hour_of_day = st.slider(
    label="Hour of Day (0 to 23)",
    min_value=0,
    max_value=23,
    value=13,
    step=1
)

# ==============================================================================
# STEP 4: RUN FORWARD-PASS PREDICTION STEP BY STEP
# ==============================================================================
if irradiation == 0.0:
    # Physical rule: zero sunlight produces zero solar power
    predicted_kw = 0.0
else:
    # 4A. Arrange the 4 user inputs into a 2D table of shape (1 row, 4 columns)
    hour_float = float(hour_of_day)
    raw_inputs = np.array(
        [[irradiation, ambient_temp, module_temp, hour_float]],
        dtype=np.float32
    )

    # 4B. Standardize inputs using the exact mean and std from training
    scaled_inputs = x_scaler.transform(raw_inputs)

    # 4C. Convert NumPy array to a PyTorch float32 tensor
    input_tensor = torch.tensor(scaled_inputs, dtype=torch.float32)

    # 4D. Run the neural network forward pass with gradient tracking turned off
    with torch.no_grad():
        scaled_output_tensor = model(input_tensor)

    # 4E. Convert PyTorch output tensor back to a NumPy array
    scaled_output_array = scaled_output_tensor.numpy()

    # 4F. Reverse standardization to get real AC Power in kilowatts (kW)
    unscaled_output_array = y_scaler.inverse_transform(scaled_output_array)
    raw_kw = float(unscaled_output_array.item())

    # 4G. Clamp any tiny negative prediction noise to 0.0 kW
    if raw_kw < 0.0:
        predicted_kw = 0.0
    else:
        predicted_kw = raw_kw

# ==============================================================================
# STEP 5: DISPLAY THE FINAL FORECAST CLEARLY
# ==============================================================================
st.divider()
st.subheader("2. Model Forecast Output")
st.metric(label="Predicted Plant AC Power", value=f"{predicted_kw:,.1f} kW")
