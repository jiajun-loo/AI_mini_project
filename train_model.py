import os
import joblib
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Step 1: Download, clean, and merge Kaggle Plant 1 data
data_dir = kagglehub.dataset_download("anikannal/solar-power-generation-data")
gen_df = pd.read_csv(os.path.join(data_dir, "Plant_1_Generation_Data.csv"))
weather_df = pd.read_csv(os.path.join(data_dir, "Plant_1_Weather_Sensor_Data.csv"))

gen_df["DATE_TIME"] = pd.to_datetime(gen_df["DATE_TIME"], dayfirst=True)
weather_df["DATE_TIME"] = pd.to_datetime(weather_df["DATE_TIME"], dayfirst=False)

plant_gen = gen_df.groupby("DATE_TIME", as_index=False)["AC_POWER"].sum()
weather_cols = ["DATE_TIME", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]

df = pd.merge(weather_df[weather_cols], plant_gen, on="DATE_TIME", how="inner")
df = df.sort_values("DATE_TIME").dropna().reset_index(drop=True)
df["HOUR"] = df["DATE_TIME"].dt.hour

FEATURE_COLS = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "HOUR"]
TARGET_COL = "AC_POWER"

# Step 2: Chronological 70/15/15 split and leak-free StandardScaler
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
y_test  = y_scaler.transform(y_test_raw)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)

X_val_t  = torch.tensor(X_val, dtype=torch.float32).to(device)
y_val_t  = torch.tensor(y_val, dtype=torch.float32).to(device)
X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
y_test_t = torch.tensor(y_test, dtype=torch.float32).to(device)

# Step 3: Define 1-hidden-layer ANN (4 -> 16 -> 1)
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


model = SolarBrain().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Step 4: Train for 100 epochs and print MSE convergence
EPOCHS = 100
MILESTONES = (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
train_losses = list()
val_losses = list()

for epoch in range(EPOCHS):
    model.train()
    batch_losses = list()

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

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

    train_losses.append(epoch_train_loss)
    val_losses.append(epoch_val_loss)

    ep_num = epoch + 1
    if ep_num in MILESTONES:
        print(f"Epoch {ep_num:03d}/{EPOCHS} | Train MSE: {epoch_train_loss:.4f} | Val MSE: {epoch_val_loss:.4f}")

# Step 5: Evaluate final accuracy on unseen test set
model.eval()
with torch.no_grad():
    test_outputs = model(X_test_t)
    test_mse = criterion(test_outputs, y_test_t).item()
    pred_scaled = test_outputs.cpu().numpy()

unscaled_pred = y_scaler.inverse_transform(pred_scaled)
clipped_pred = np.clip(unscaled_pred, 0.0, None)
test_irrad = df["IRRADIATION"].iloc[val_end:].values.reshape(-1, 1)
pred_kw = np.where(test_irrad == 0.0, 0.0, clipped_pred)

test_mae = mean_absolute_error(y_test_raw, pred_kw)
test_r2 = r2_score(y_test_raw, pred_kw)

print(f"\nUnseen Test Results -> MSE: {test_mse:.4f} | MAE: {test_mae:,.1f} kW | R2: {test_r2:.4f}")

# Step 6: Save trained weights & scalers, then plot MSE convergence
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), os.path.join("models", "solar_ann_model.pth"))
joblib.dump({"x_scaler": x_scaler, "y_scaler": y_scaler}, os.path.join("models", "solar_scalers.pkl"))

plt.figure(figsize=(6.5, 3.6))
plt.plot(range(1, EPOCHS + 1), train_losses, label="Train MSE")
plt.plot(range(1, EPOCHS + 1), val_losses, label="Val MSE")
plt.title("Training vs. Validation MSE Convergence")
plt.xlabel("Epoch")
plt.ylabel("Scaled MSE Loss")
plt.grid(True, alpha=0.25)
plt.legend()
plt.tight_layout()
plt.show()
