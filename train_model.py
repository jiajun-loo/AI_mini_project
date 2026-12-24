import io
import os
import joblib
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from contextlib import redirect_stdout, redirect_stderr

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------------------------
# STEP 1: SILENT DOWNLOAD, CLEAN & MERGE KAGGLE PLANT 1 DATA
# ------------------------------------------------------------------------------
with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
    data_dir = kagglehub.dataset_download("anikannal/solar-power-generation-data")

gen_df = pd.read_csv(os.path.join(data_dir, "Plant_1_Generation_Data.csv"))
weather_df = pd.read_csv(os.path.join(data_dir, "Plant_1_Weather_Sensor_Data.csv"))

gen_df["DATE_TIME"] = pd.to_datetime(gen_df["DATE_TIME"], dayfirst=True)
weather_df["DATE_TIME"] = pd.to_datetime(weather_df["DATE_TIME"], dayfirst=False)

plant_gen = gen_df.groupby("DATE_TIME", as_index=False)["AC_POWER"].sum()

df = pd.merge(
    weather_df[["DATE_TIME", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]],
    plant_gen,
    on="DATE_TIME",
    how="inner"
)
df = df.sort_values("DATE_TIME")
df = df.dropna().reset_index(drop=True)

df["HOUR"] = df["DATE_TIME"].dt.hour

FEATURE_COLS = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "HOUR"]
TARGET_COL = "AC_POWER"

# ------------------------------------------------------------------------------
# STEP 2: CHRONOLOGICAL SPLIT (70/15/15) & LEAK-FREE SCALING
# ------------------------------------------------------------------------------
X_raw = df[FEATURE_COLS].values
y_raw = df[[TARGET_COL]].values

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train_raw, y_train_raw = X_raw[:train_end], y_raw[:train_end]
X_val_raw,   y_val_raw   = X_raw[train_end:val_end], y_raw[train_end:val_end]
X_test_raw,  y_test_raw  = X_raw[val_end:], y_raw[val_end:]

x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train = x_scaler.fit_transform(X_train_raw)
X_val   = x_scaler.transform(X_val_raw)
X_test  = x_scaler.transform(X_test_raw)

y_train = y_scaler.fit_transform(y_train_raw)
y_val   = y_scaler.transform(y_val_raw)

train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32)
)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

X_val_t  = torch.tensor(X_val, dtype=torch.float32).to(device)
y_val_t  = torch.tensor(y_val, dtype=torch.float32).to(device)
X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)

# ------------------------------------------------------------------------------
# STEP 3: BUILD 1-HIDDEN-LAYER SOLAR BRAIN (4 -> 16 -> 1)
# ------------------------------------------------------------------------------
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
        return self.network(x)


model = SolarBrain().to(device)
total_params = sum(p.numel() for p in model.parameters())

# ------------------------------------------------------------------------------
# STEP 4: TRAIN WITH CLEAN MILESTONE TABLE
# ------------------------------------------------------------------------------
LINE = "-" * 68
DBLE = "=" * 68

print(DBLE)
print("  SOLAR PV POWER FORECASTING  |  1-HIDDEN-LAYER PYTORCH ANN")
print(DBLE)
print(f"  Device         : {str(device).upper()}")
print(f"  Architecture   : {INPUT_SIZE} -> {HIDDEN_SIZE} (ReLU) -> {OUTPUT_SIZE}  ({total_params} parameters)")
print(f"  Dataset Split  : {n:,} rows  (Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,})")
print(DBLE)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 100
MILESTONES = (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
train_losses, val_losses = list(), list()

print("\n1. TRAINING CONVERGENCE MILESTONES")
print(LINE)
print(f"| {'Epoch':<11} | {'Train MSE':>14} | {'Val MSE':>14} | {'Val MAE (kW)':>16} |")
print(LINE)

for epoch in range(EPOCHS):
    model.train()
    batch_losses = list()

    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())

    epoch_train_loss = float(np.mean(batch_losses))

    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val_t)
        epoch_val_loss = criterion(val_outputs, y_val_t).item()
        val_unscaled = y_scaler.inverse_transform(val_outputs.cpu().numpy())
        val_pred_kw = np.clip(val_unscaled, 0, None)
        val_mae_kw = mean_absolute_error(y_val_raw, val_pred_kw)

    train_losses.append(epoch_train_loss)
    val_losses.append(epoch_val_loss)

    ep_num = epoch + 1
    if ep_num in MILESTONES:
        ep_label = f"{ep_num:02d} / {EPOCHS}"
        print(f"| {ep_label:<11} | {epoch_train_loss:>14.4f} | {epoch_val_loss:>14.4f} | {val_mae_kw:>16,.1f} |")

print(LINE)

# ------------------------------------------------------------------------------
# STEP 5: UNSEEN TEST SET BENCHMARK & 24-HOUR SAMPLE TABLE
# ------------------------------------------------------------------------------
model.eval()
with torch.no_grad():
    pred_scaled = model(X_test_t).cpu().numpy()

test_irrad = df["IRRADIATION"].iloc[val_end:].values.reshape(-1, 1)
pred_kw = np.clip(y_scaler.inverse_transform(pred_scaled), 0, None)
pred_kw = np.where(test_irrad == 0.0, 0.0, pred_kw)

baseline = LinearRegression().fit(X_train, y_train_raw)
base_kw = np.clip(baseline.predict(X_test), 0, None)
base_kw = np.where(test_irrad == 0.0, 0.0, base_kw)

base_mae  = mean_absolute_error(y_test_raw, base_kw)
base_rmse = root_mean_squared_error(y_test_raw, base_kw)
base_r2   = r2_score(y_test_raw, base_kw)

ann_mae   = mean_absolute_error(y_test_raw, pred_kw)
ann_rmse  = root_mean_squared_error(y_test_raw, pred_kw)
ann_r2    = r2_score(y_test_raw, pred_kw)

mae_pct   = ((ann_mae - base_mae) / base_mae) * 100.0
rmse_pct  = ((ann_rmse - base_rmse) / base_rmse) * 100.0
r2_diff   = ann_r2 - base_r2

print("\n2. UNSEEN TEST SET BENCHMARK (ANN vs. LINEAR BASELINE)")
print(LINE)
print(f"| {'Model':<21} | {'MAE (kW)':>12} | {'RMSE (kW)':>12} | {'R2 Score':>10} |")
print(LINE)
print(f"| {'Linear Baseline':<21} | {base_mae:>12,.1f} | {base_rmse:>12,.1f} | {base_r2:>10.4f} |")
print(f"| {'SolarBrain ANN':<21} | {ann_mae:>12,.1f} | {ann_rmse:>12,.1f} | {ann_r2:>10.4f} |")
print(LINE)
print(f"| {'ANN Improvement':<21} | {mae_pct:>11.1f}% | {rmse_pct:>11.1f}% | {r2_diff:>+10.4f} |")
print(LINE)

test_times = df["DATE_TIME"].iloc[val_end:].reset_index(drop=True)
irrad_flat = test_irrad.ravel()
pred_flat  = pred_kw.ravel()
actual_flat = y_test_raw.ravel()

print("\n3. 24-HOUR UNSEEN FORECAST CHECK (EVERY 3 HOURS)")
print(LINE)
print(f"| {'Timestamp':<16} | {'Irrad':>6} | {'Actual (kW)':>11} | {'Pred (kW)':>11} | {'Err (kW)':>8} |")
print(LINE)
steps_24h = 96
for idx in range(0, steps_24h, 12):
    t_str = test_times.iloc[idx].strftime("%Y-%m-%d %H:%M")
    irr   = irrad_flat[idx]
    act   = actual_flat[idx]
    prd   = pred_flat[idx]
    err   = abs(prd - act)
    print(f"| {t_str:<16} | {irr:>6.2f} | {act:>11,.1f} | {prd:>11,.1f} | {err:>8,.1f} |")
print(LINE)

# ------------------------------------------------------------------------------
# STEP 6: SAVE ARTIFACTS INTO models/ & PLOT CHARTS
# ------------------------------------------------------------------------------
os.makedirs("models", exist_ok=True)
model_save_path = os.path.join("models", "solar_ann_model.pth")
scaler_save_path = os.path.join("models", "solar_scalers.pkl")

torch.save(model.state_dict(), model_save_path)
joblib.dump({"x_scaler": x_scaler, "y_scaler": y_scaler}, scaler_save_path)
print(f"  Saved Artifacts: {model_save_path}  |  {scaler_save_path}")
print(DBLE + "\n")

fig, (ax_loss, ax_pred) = plt.subplots(1, 2, figsize=(11, 3.6))

ax_loss.plot(range(1, EPOCHS + 1), train_losses, label="Train MSE", linewidth=2)
ax_loss.plot(range(1, EPOCHS + 1), val_losses, label="Val MSE", linewidth=2)
ax_loss.set_title("1. Training vs. Validation Convergence")
ax_loss.set_xlabel("Epoch")
ax_loss.set_ylabel("Scaled MSE Loss")
ax_loss.grid(True, alpha=0.25)
ax_loss.legend()

ax_pred.plot(range(steps_24h), actual_flat[:steps_24h], label="Actual kW", linewidth=2)
ax_pred.plot(range(steps_24h), pred_flat[:steps_24h], label="ANN Forecast kW", linestyle="--", linewidth=2)
ax_pred.set_title("2. First Unseen 24-Hour Cycle (15-Min Steps)")
ax_pred.set_xlabel("15-Minute Step (0 to 96 = 24 Hours)")
ax_pred.set_ylabel("Plant AC Power (kW)")
ax_pred.grid(True, alpha=0.25)
ax_pred.legend()

plt.tight_layout()
plt.show()
