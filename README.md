# SolarBrain — Solar PV Power Forecasting System

Minimalist **1-Hidden-Layer PyTorch ANN (`4 -> 16 -> 1`, 97 parameters)** for Solar Photovoltaic (PV) AC Power Forecasting, built for **SMJE3203 Artificial Intelligence**.

---

## Repository Structure

```text
├── models/
│   ├── solar_ann_model.pth   # Trained PyTorch state_dict weights
│   └── solar_scalers.pkl     # Fitted StandardScaler objects (x_scaler & y_scaler)
├── train_model.py            # Leak-free 70/15/15 training & evaluation script
├── app.py                    # Simple, readable Streamlit web dashboard
└── requirements.txt          # Minimal Python dependencies
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Model (or Copy `.pth` and `.pkl` from Google Colab into `models/`)
```bash
python train_model.py
```

### 3. Launch Web Dashboard
```bash
streamlit run app.py
```
