# Copyright (c) 2026 Lakshay Jain. Evaluation use only. See LICENSE.
"""Data cleaning and feature engineering, shared by training and prediction so
the two can never drift apart.

Notes from the data:
  * `posted_rate` is driven mostly by `distance` (corr ~0.91); we model
    log(posted_rate) so errors are proportional and rates stay positive.
  * `weight` has impossible negatives and some blanks; `market_index` has blanks.
    Negatives are treated as sign errors (abs), implausible/zero -> NaN, and the
    gradient-boosted model consumes NaN natively.
  * `date` carries clear seasonality (market_index peaks in spring, dips in
    early autumn), encoded with day-of-year sine/cosine so December extrapolates
    smoothly rather than as an unseen category.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "posted_rate"
CATEGORICAL = ["pickup", "delivery", "equipment"]
NUMERIC = [
    "distance", "weight", "market_index", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "log_distance", "doy_sin", "doy_cos", "month", "gc_distance",
]
FEATURES = CATEGORICAL + NUMERIC


def _great_circle(lat1, lon1, lat2, lon2):
    r = 3958.7613
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # Weight: impossible negatives are sign errors; zero/absurd -> missing.
    w = pd.to_numeric(df.get("weight"), errors="coerce").abs()
    w = w.where((w >= 1000) & (w <= 48000))
    df["weight"] = w
    for col in ["distance", "market_index", "quote_signal",
                "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL:
        if col in df:
            df[col] = df[col].astype("category")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_distance"] = np.log1p(df["distance"])
    doy = df["date"].dt.day_of_year.astype(float)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["month"] = df["date"].dt.month.astype(float)
    if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(df.columns):
        df["gc_distance"] = _great_circle(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
    else:
        df["gc_distance"] = np.nan
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    return add_features(clean(df))
