# Copyright (c) 2026 Lakshay Jain. Evaluation use only. See LICENSE.
"""Train the freight-rate model and report honest, time-based validation.

Why a time split: the validation set and the December chart are the FUTURE
relative to the Jan-Oct training window, so we judge the model the same way --
train on the earlier months, validate on the latest held-out months. A random
split would flatter the model by leaking future market conditions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import CATEGORICAL, FEATURES, TARGET, prepare


def _make_model() -> HistGradientBoostingRegressor:
    # HGB handles NaN and categoricals natively and is strong on tabular data.
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=700,
        max_leaf_nodes=63,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        categorical_features=CATEGORICAL,
        random_state=42,
    )


def _metrics(y_true, y_pred) -> dict:
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(np.mean(np.abs(err / y_true)) * 100),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
    }


def fit_log_target(frame: pd.DataFrame) -> HistGradientBoostingRegressor:
    """Fit on log(posted_rate) so predictions stay positive and errors scale."""
    df = prepare(frame)
    df = df[df[TARGET] > 0]
    model = _make_model()
    model.fit(df[FEATURES], np.log(df[TARGET].to_numpy()))
    return model


def predict_rate(model, frame: pd.DataFrame) -> np.ndarray:
    df = prepare(frame)
    return np.exp(model.predict(df[FEATURES]))


def time_validation(train_csv: str, holdout_months=(9, 10)) -> dict:
    """Train on the early months, score the latest held-out months."""
    raw = pd.read_csv(train_csv, parse_dates=["date"])
    month = raw["date"].dt.month
    train = raw[~month.isin(holdout_months)]
    test = raw[month.isin(holdout_months)]
    model = fit_log_target(train)
    y_true = test[TARGET].to_numpy()
    y_pred = predict_rate(model, test)
    m = _metrics(y_true, y_pred)
    m["holdout_months"] = list(holdout_months)
    m["n_train"], m["n_holdout"] = len(train), len(test)
    return m
