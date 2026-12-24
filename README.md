# VOLTCAST | Solar PV Power Forecaster

**Team Members:** Boey Zhong Han | Kok Kar Leong | Loo Jia Jun  
**Course:** SMJE 3203 Artificial Intelligence (MJIIT, UTM · Sem I 2026/2027)

Minimalist **1-Hidden-Layer PyTorch ANN (`4 -> 16 -> 1`, 97 parameters)** for Solar Photovoltaic (PV) AC Power Generation Forecasting on Kaggle Plant 1 telemetry.

---

## UI & Architecture Freeze Policy

> **IMPORTANT — TAB 1 DASHBOARD IS FROZEN (`LOCKED`):**  
> The **Tab 1 Solar PV Power Forecaster Dashboard** (top header banner, left solar telemetry illustration, KPI cards, diurnal physics sliders, 24-hour generation curve, and academic footer) is **finalized and frozen**.  
> - **DO NOT** modify Tab 1 layout, typography, colors, spacing, or forecasting controls.  
> - **ALL** new UI or assistant features must be developed strictly inside **Tab 2 (`AI Assistant` / `#vc-ai-blank-tab`)** or offline training scripts (`train_model.py`).

---

## Repository Structure

```text
├── models/
│   ├── solar_ann_model.pth   # Trained PyTorch state_dict weights (4 -> 16 -> 1)
│   └── solar_scalers.pkl     # Fitted StandardScaler objects (x_scaler & y_scaler)
├── train_model.py            # Chronological 70/15/15 PyTorch ANN training script
├── app.py                    # VoltCast Streamlit application (Tab 1 Frozen + Tab 2 AI Assistant)
└── requirements.txt          # Python dependencies
```

---

## Quick Start

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
