"""
Helpers for the app: load the saved pipeline and turn the values a user types
in into a prediction, using the same features as in training (car_age, brand).
"""

import joblib
import numpy as np
import pandas as pd

from .preprocessing import CURRENT_YEAR


def load_model(path: str):
    return joblib.load(path)


def build_single_row(
    year: int,
    km_driven: float,
    fuel: str,
    seller_type: str,
    transmission: str,
    owner: str,
    mileage: float,
    engine: float,
    max_power: float,
    torque_nm: float,
    seats: float,
    brand: str,
) -> pd.DataFrame:
    """Build a one-row DataFrame with the columns the saved pipeline expects."""
    row = {
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "torque_nm": torque_nm,
        "seats": seats,
        "car_age": CURRENT_YEAR - year,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "brand": brand,
    }
    return pd.DataFrame([row])


def predict_price(model, row_df: pd.DataFrame) -> float:
    pred = model.predict(row_df)[0]
    return float(max(pred, 0))
