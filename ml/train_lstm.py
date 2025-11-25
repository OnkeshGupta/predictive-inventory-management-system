"""
Train an LSTM model for demand forecasting.
Assumes data in ml/sample_data.csv with columns: sku,date,units_sold
Saves model to ../backend/model/model.h5 and scaler to ../backend/model/scaler.pkl
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "sample_data.csv")
SAVE_DIR = os.path.join(ROOT, "..", "backend", "model")
os.makedirs(SAVE_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
# For simplicity train on aggregated SKU-level time series (possible improvement: per-SKU models)
# Choose a SKU with enough data (or aggregate)
skus = df["sku"].unique()
sku = skus[0]  # pick first for demo
df_sku = df[df["sku"] == sku].set_index("date").resample("D").sum().fillna(0)
series = df_sku["units_sold"].values.reshape(-1,1)

scaler = MinMaxScaler(feature_range=(0,1))
series_scaled = scaler.fit_transform(series)

WINDOW = 30
X = []
y = []
for i in range(WINDOW, len(series_scaled)):
    X.append(series_scaled[i-WINDOW:i])
    y.append(series_scaled[i])
X = np.array(X)  # shape (n, window, 1)
y = np.array(y)

# split
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

model = Sequential()
model.add(LSTM(64, input_shape=(WINDOW, 1), return_sequences=False))
model.add(Dense(1))
model.compile(optimizer="adam", loss="mse")
es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
ckpt = ModelCheckpoint(os.path.join(SAVE_DIR, "model.h5"), save_best_only=True, monitor="val_loss")
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=32, callbacks=[es, ckpt])

# Save scaler
joblib.dump(scaler, os.path.join(SAVE_DIR, "scaler.pkl"))

print("Training complete. Model and scaler saved to", SAVE_DIR)