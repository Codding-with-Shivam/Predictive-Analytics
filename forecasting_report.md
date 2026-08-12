# Predictive Analytics Report — Sales Forecasting

**Data:** 3 years of daily sales history (1,096 days), with realistic
imperfections injected deliberately: 21 missing days and 10 outlier
days (spikes and drops), so the cleaning step reflects real-world data.

**Method:** cleaned the raw series, engineered calendar + lag features,
then compared three models on a 60-day holdout period the models never
saw during training:

## Model Comparison (60-day holdout)

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Seasonal Naive (baseline) | 123.64 | 221.11 | 7.19% |
| **Linear Regression** | **71.06** | **97.59** | **4.08%** |
| Random Forest | 140.22 | 216.16 | 8.00% |

**Linear Regression won**, cutting error nearly in half versus the
seasonal-naive baseline (predicting "same value as 7 days ago"). Random
Forest actually underperformed the naive baseline here — with daily data
this size and this feature set, the underlying pattern (trend + weekly
cycle + holiday bump) is close to linear once you include the right
calendar dummies, so a simpler model generalized better. This is a
useful reminder: **more complex models aren't automatically better** —
always compare against a simple baseline before trusting a fancier one.

## Cleaning Summary

- **21 missing days** were filled using time-based interpolation, which
  respects the surrounding trend rather than just carrying the last
  value forward.
- **10 outlier days** (6 unexplained spikes, 4 unexplained drops) were
  detected using a rolling robust z-score (comparing each day to the
  local 15-day median) and capped to the local median. In a real dataset,
  investigate these before capping — a spike might be a legitimate
  promo day worth keeping, not noise to remove.

## Forecast

The chosen model (Linear Regression) was refit on the full cleaned
history and used to forecast the next 30 days, with an 80% interval
based on the holdout residual spread (±1.28 standard deviations).
Forecasted values for early January 2026 range roughly $1,080–$1,660/day,
reflecting the continued upward trend plus the tail end of the holiday
season effect. See `forecast_next_30_days.csv` for the full 30-day table.

**Caveat worth stating plainly:** this forecast assumes the future
behaves like the past — same trend, same seasonality. It will not
anticipate a new event (a competitor launch, a pricing change, a
supply disruption) that has no precedent in the historical data. Treat
the 80% interval as a floor for uncertainty, not a ceiling.

## Files in this deliverable

- `01_generate_data.py` — synthetic data generator (swap for your own historical CSV/Excel load)
- `02_forecast.py` — full pipeline: cleaning → feature engineering → model comparison → evaluation → forecasting
- `sales_history_raw.csv` — the raw (uncleaned) input data
- `model_evaluation.csv` — the comparison table above, as data
- `forecast_next_30_days.csv` — the 30-day forecast with 80% interval bounds
- `plot_1_cleaning.png` — raw vs. cleaned series
- `plot_2_actual_vs_predicted.png` — holdout accuracy check, all 3 models overlaid
- `plot_3_forecast.png` — recent history + 30-day forecast with uncertainty band

## Using this with your own data

Replace `01_generate_data.py`'s output with your real historical data —
a CSV with a date column and a numeric value column (rename to `date`
and `value`, or adjust the column names at the top of `02_forecast.py`).
Everything downstream (cleaning, feature engineering, model comparison,
forecasting) runs unchanged. If your data has a different seasonal cycle
(e.g. hourly with daily seasonality, or monthly with yearly seasonality
only), adjust the lag values (`lag_7`, `lag_14`) and the holiday/seasonal
flags to match your actual cycle length.
