"""
The models I compare, the cross-validation loop, and the tuning search spaces.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate, RandomizedSearchCV
from xgboost import XGBRegressor

RANDOM_STATE = 42


def get_candidate_models() -> dict:
    """
    The 8 models I compare:

    - LinearRegression / Ridge / Lasso: quick, easy-to-read baselines. Ridge
      and Lasso add regularisation, which helps because one-hot encoding
      'brand' makes a wide matrix with some correlated columns.
    - DecisionTreeRegressor: handles non-linear patterns and is a baseline for
      the ensembles. It's cheap to fit on ~6.5k rows.
    - RandomForest / GradientBoosting / XGBoost: used-car prices are very
      non-linear (depreciation curves, brand and age interacting), and tree
      ensembles usually beat linear models on this kind of tabular data.
    - SVR: a non-linear kernel baseline. It's still fast enough at ~6.5k rows.

    Left out: KNN (it didn't help in early tests with so many one-hot columns)
    and deep learning (too much for ~8k rows of tabular data).
    """
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso Regression": Lasso(alpha=0.01, random_state=RANDOM_STATE, max_iter=10000),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, verbosity=0),
        "SVR (RBF)": SVR(kernel="rbf", C=10, epsilon=0.1),
    }


def cross_validate_models(models: dict, preprocessor, X, y, cv=5) -> pd.DataFrame:
    """Run 5-fold CV for every model with the same preprocessing. All models see
    the same folds and features, and the preprocessor is refit on each training
    fold, so the comparison is fair and nothing leaks."""
    rows = []
    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        scores = cross_validate(
            pipe, X, y, cv=cv,
            scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"),
            n_jobs=-1,
        )
        rows.append({
            "Model": name,
            "CV R2 (mean)": scores["test_r2"].mean(),
            "CV R2 (std)": scores["test_r2"].std(),
            "CV RMSE (mean)": -scores["test_neg_root_mean_squared_error"].mean(),
            "CV MAE (mean)": -scores["test_neg_mean_absolute_error"].mean(),
        })
    return pd.DataFrame(rows).sort_values("CV R2 (mean)", ascending=False).reset_index(drop=True)


def get_param_distributions() -> dict:
    """Search spaces for RandomizedSearchCV, keyed by the same names as
    get_candidate_models(). I only tune the strongest models to save time."""
    return {
        "Random Forest": {
            "model__n_estimators": [150, 250, 350],
            "model__max_depth": [None, 10, 16, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2"],
        },
        "Gradient Boosting": {
            "model__n_estimators": [100, 150, 200],
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.8, 1.0],
        },
        "XGBoost": {
            "model__n_estimators": [150, 250, 350],
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_depth": [3, 4, 5, 6],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.7, 1.0],
        },
    }


def tune_model(model_name, model, preprocessor, X_train, y_train, n_iter=30, cv=5):
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    param_dist = get_param_distributions()[model_name]
    search = RandomizedSearchCV(
        pipe, param_distributions=param_dist, n_iter=n_iter, cv=cv,
        scoring="r2", random_state=RANDOM_STATE, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    return search
