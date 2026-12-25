# Freight Rate Prediction — Spotter ML assessment

Predicts `posted_rate` for freight loads, produces `validation_predictions.csv`
for the 12,000 validation loads, and forecasts the fixed Lexington→Fort Wayne
lane across December 2025.

> © 2026 Lakshay Jain. Evaluation only — see `LICENSE`.

## Result (honest, time-based validation)

Trained on **Jan–Aug**, scored on held-out **Sep–Oct** (the validation set and
December are the future, so validation mimics that):

| MAE | RMSE | MAPE | R² |
|---|---|---|---|
| $137.81 | $643.55 | 5.94% | 0.822 |

## Approach (short)

- Model **log(posted_rate)** with `HistGradientBoostingRegressor` — native NaN +
  categorical handling, strong on tabular data, positive proportional errors.
- Features: distance (+log), equipment, pickup/delivery, weight, lat–lon +
  great-circle distance, `market_index`, `quote_signal`, day-of-year sin/cos.
- Clean: negative weights → abs (sign errors), out-of-range → missing; blanks
  pass straight to the model.
- **December** ships without the market columns, so coordinates come from the
  training file and `market_index`/`quote_signal` from a seasonal harmonic
  forecast extrapolated into December. Distance dominates and the market signal
  is globally weak, so the December curve is sensibly stable (~$830–835).

Full reasoning, metrics, importances and the chart are in `report.pdf`.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place the provided data files in data/ (train-test.csv, validation.csv,
# validation-predictions-template.csv, december-chart-inputs.csv)
python -m src.predict        # writes validation_predictions.csv + fills December
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december-chart-inputs.csv
# -> scorer_results/candidate_december.png
```

## Layout

| path | role |
|---|---|
| `src/features.py` | cleaning + feature engineering (shared) |
| `src/model.py` | model + time-based validation |
| `src/predict.py` | writes the two deliverable files |
| `score.py` | the provided scorer (format check + December chart) |
| `report.pdf` | validation, split, importances, December chart |
