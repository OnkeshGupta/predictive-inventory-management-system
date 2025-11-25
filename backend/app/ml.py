import os
import numpy as np
import pandas as pd
import joblib
from typing import List
from .db import SessionLocal
from .models import Product, Inventory
from tensorflow.keras.models import load_model as k_load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MODEL_PATH = os.getenv("MODEL_PATH", "/app/model/model.h5")
SCALER_PATH = os.getenv("MODEL_PATH", "/app/model/scaler.pkl")

def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return k_load_model(MODEL_PATH)
        except Exception:
            return None
    return None

def prepare_series_for_sku(sku: str, window=30):
    session = SessionLocal()
    try:
        product = session.query(Product).filter_by(sku=sku).first()
        if not product:
            return None
        invs = session.query(Inventory).filter_by(product_id=product.id).order_by(Inventory.date).all()
        if not invs:
            return None
        df = pd.DataFrame([{"date": i.date, "units_sold": i.units_sold} for i in invs])
        df = df.set_index("date").resample("D").sum().fillna(0)
        series = df["units_sold"].values
        return series
    finally:
        session.close()

def predict_product_demand(sku: str, days: int=14):
    model = load_model()
    if model is None:
        raise RuntimeError("Model not available")
    series = prepare_series_for_sku(sku)
    if series is None:
        return []
    # naive sliding-window prep - same preprocessing as training needed
    window = model.input_shape[1]  # e.g., 30
    # take last window
    last_window = series[-window:]
    # expand dims and predict iteratively (autoregressive)
    preds = []
    arr = last_window.astype(float).reshape(1, window, 1)
    for _ in range(days):
        p = model.predict(arr, verbose=0)[0,0]
        preds.append(float(p))
        # append and slide
        arr = np.append(arr[:,1:,:], [[[p]]], axis=1)
    return preds

def retrain_background():
    # simple background retrain entrypoint used by /retrain
    import subprocess
    # assumes train script in /app/train/train_lstm.py inside container
    try:
        subprocess.run(["python", "/app/train/train_lstm.py"], check=True)
    except Exception as e:
        print("Retrain failed:", e)