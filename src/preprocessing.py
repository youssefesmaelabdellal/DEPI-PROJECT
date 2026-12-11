"""
Cleaning and feature engineering for the car price project.

Two rules I followed:
- Anything that only looks at one row at a time (parsing units, pulling out
  the brand) happens in clean_and_engineer(), before the train/test split.
- Anything that learns from the data (imputing, scaling, one-hot encoding)
  lives in the sklearn pipeline below, so it's only fit on the training data.
"""

import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_NUMERIC_UNIT_COLS = ["mileage", "engine", "max_power"]
TARGET = "selling_price"

CURRENT_YEAR = 2024  # the data was scraped around 2020-2021; a fixed year keeps car_age the same every run


def _extract_number(value):
    """Get the first number out of a string like '23.4 kmpl', '1248 CC' or '74 bhp'."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return float(match.group()) if match else np.nan


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw data and build the new features. It works row by row and
    doesn't learn anything from the data, so it's safe to run before splitting.
    """
    df = df.copy()

    # remove duplicate rows
    df = df.drop_duplicates()

    # drop rows with no price
    df = df.dropna(subset=[TARGET])

    # turn strings like '23.4 kmpl' into numbers
    for col in RAW_NUMERIC_UNIT_COLS:
        df[col] = df[col].apply(_extract_number)

    # mileage uses two units (kmpl for petrol/diesel, km/kg for CNG/LPG). I keep
    # the number as it is. This adds a little noise for the few CNG/LPG cars.

    # torque is the messiest column ("190Nm@ 2000rpm", "12.7@ 2,700(kgm@ rpm)").
    # I take the first number, and if the string says kgm I convert it to Nm
    # (1 kgm = 9.80665 Nm) so the values are roughly comparable.
    def parse_torque(value):
        if pd.isna(value):
            return np.nan
        s = str(value).lower()
        m = re.search(r"[-+]?\d*\.?\d+", s)
        if not m:
            return np.nan
        num = float(m.group())
        if "kgm" in s:
            num *= 9.80665
        return num

    df["torque_nm"] = df["torque"].apply(parse_torque)
    df = df.drop(columns=["torque"])

    # new features
    df["car_age"] = CURRENT_YEAR - df["year"]
    df["brand"] = df["name"].str.split().str[0].str.title()

    # group brands with fewer than 10 listings into "Other" so one-hot encoding
    # doesn't create columns the model can barely learn from
    brand_counts = df["brand"].value_counts()
    rare_brands = brand_counts[brand_counts < 10].index
    df["brand"] = df["brand"].where(~df["brand"].isin(rare_brands), "Other")

    df = df.drop(columns=["name", "year"])

    # keep owner as a category, just making sure the labels are consistent
    df["owner"] = df["owner"].replace({
        "Test Drive Car": "Test Drive Car",
        "First Owner": "First Owner",
        "Second Owner": "Second Owner",
        "Third Owner": "Third Owner",
        "Fourth & Above Owner": "Fourth & Above Owner",
    })

    return df


NUMERIC_FEATURES = ["km_driven", "mileage", "engine", "max_power", "torque_nm", "seats", "car_age"]
CATEGORICAL_FEATURES = ["fuel", "seller_type", "transmission", "owner", "brand"]


def build_preprocessor() -> ColumnTransformer:
    """
    Build the preprocessing step (it only gets fit on training data when the
    pipeline is fit).
    Numeric columns: fill gaps with the median, then standard-scale.
    Categorical columns: fill gaps with the most common value, then one-hot
    encode. Categories not seen in training are ignored instead of raising an error.
    """
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    """Feature names after the ColumnTransformer has been fit."""
    num_names = NUMERIC_FEATURES
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    return num_names + cat_names
