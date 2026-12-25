# Copyright (c) 2026 Lakshay Jain. Evaluation use only. See LICENSE.
"""Produce the two deliverable files:

  * validation_predictions.csv  -- load_id, predicted_rate for all 12k loads.
  * data/december-chart-inputs.csv -- predicted_rate filled for the fixed
    Lexington -> Fort Wayne lane on each December day.

The December rows arrive with only pickup/delivery/distance/equipment/weight/
date -- no market_index, quote_signal or coordinates -- so we reconstruct them:
coordinates from the training file, and market_index / quote_signal from a
seasonal (harmonic) forecast fitted on the Jan-Oct daily means and extrapolated
into December. This lets the fixed-lane December curve move with the expected
market rather than being flat.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import TARGET
from .model import fit_log_target, predict_rate, time_validation

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN = DATA / "train-test.csv"
VALID = DATA / "validation.csv"
DEC = DATA / "december-chart-inputs.csv"
TEMPLATE = DATA / "validation-predictions-template.csv"


def _harmonic_forecast(dates: pd.Series, values: pd.Series, target_dates: pd.Series) -> np.ndarray:
    """Fit value ~ linear trend + 1st/2nd seasonal harmonics on day-of-year, then
    predict for target_dates. Used to extrapolate market_index into December."""
    def design(d):
        doy = d.dt.day_of_year.astype(float).to_numpy()
        t = (d - pd.Timestamp("2025-01-01")).dt.days.astype(float).to_numpy()
        w = 2 * np.pi / 365.25
        return np.column_stack([
            np.ones_like(t), t,
            np.sin(w * doy), np.cos(w * doy),
            np.sin(2 * w * doy), np.cos(2 * w * doy),
        ])
    X = design(dates)
    beta, *_ = np.linalg.lstsq(X, values.to_numpy(), rcond=None)
    return design(target_dates) @ beta


def _reconstruct_december(train: pd.DataFrame) -> pd.DataFrame:
    dec = pd.read_csv(DEC)
    dec["date"] = pd.to_datetime(dec["date"])
    # Coordinates for the fixed lane, read from the training file.
    lex = train[train["pickup"] == "Lexington"][["pickup_lat", "pickup_lon"]].dropna().iloc[0]
    ftw = train[train["delivery"] == "Fort Wayne"][["delivery_lat", "delivery_lon"]].dropna().iloc[0]
    dec["pickup_lat"], dec["pickup_lon"] = lex["pickup_lat"], lex["pickup_lon"]
    dec["delivery_lat"], dec["delivery_lon"] = ftw["delivery_lat"], ftw["delivery_lon"]
    # Seasonal forecast of the market drivers into December.
    tr = train.dropna(subset=["market_index"])
    daily_mi = tr.groupby(tr["date"].dt.normalize())["market_index"].mean()
    dec["market_index"] = _harmonic_forecast(
        pd.Series(daily_mi.index), pd.Series(daily_mi.values), dec["date"]
    )
    daily_qs = train.groupby(train["date"].dt.normalize())["quote_signal"].mean()
    dec["quote_signal"] = _harmonic_forecast(
        pd.Series(daily_qs.index), pd.Series(daily_qs.values), dec["date"]
    )
    return dec


def main() -> None:
    train = pd.read_csv(TRAIN, parse_dates=["date"])

    # 1) Honest time-based validation, saved for the report.
    metrics = time_validation(str(TRAIN))
    (ROOT / "scorer_results").mkdir(exist_ok=True)
    (ROOT / "scorer_results" / "validation_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Time-based validation (train Jan-Aug, score Sep-Oct):")
    for k in ("MAE", "RMSE", "MAPE_%", "R2"):
        print(f"  {k:7} {metrics[k]:.3f}")

    # 2) Final model on ALL training data.
    model = fit_log_target(train)

    # 3) Validation predictions.
    valid = pd.read_csv(VALID, parse_dates=["date"])
    preds = predict_rate(model, valid)
    out = pd.DataFrame({"load_id": valid["load_id"], "predicted_rate": np.round(preds, 2)})
    template = pd.read_csv(TEMPLATE)
    out = template[["load_id"]].merge(out, on="load_id", how="left")
    assert out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"Wrote validation_predictions.csv ({len(out):,} rows)")

    # 4) December fixed-lane chart inputs.
    dec_full = _reconstruct_december(train)
    dec_pred = predict_rate(model, dec_full)
    dec_out = pd.read_csv(DEC)
    dec_out["predicted_rate"] = np.round(dec_pred, 2)
    dec_out.to_csv(DEC, index=False)
    print(f"Filled December predictions ({len(dec_out)} days), "
          f"range ${dec_out['predicted_rate'].min():.0f}-${dec_out['predicted_rate'].max():.0f}")


if __name__ == "__main__":
    main()
