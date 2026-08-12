"""
Predictive analytics pipeline for time-series forecasting.

1. Load raw daily sales history
2. Clean: fill missing days, detect + cap outliers
3. Engineer features: calendar features, lags, rolling stats
4. Compare three models on a held-out test period:
     - Seasonal-naive baseline (same weekday, prior week)
     - Linear Regression (interpretable, linear trend + seasonality)
     - Random Forest Regression (captures nonlinearity)
5. Evaluate with MAE / RMSE / MAPE
6. Forecast the next 30 days with the best model + a residual-based
   uncertainty band
7. Save plots + a metrics table + a forecast CSV
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

INK = "#1C2B3A"
GOLD = "#C89B3C"
POSITIVE = "#2F6F5E"
NEGATIVE = "#AE4B3C"
LINE = "#DCD7C9"

# ------------------------------------------------------------------
# 1. Load
# ------------------------------------------------------------------
raw = pd.read_csv("sales_history_raw.csv", parse_dates=["date"])
raw = raw.set_index("date").sort_index()

# ------------------------------------------------------------------
# 2. Clean
# ------------------------------------------------------------------
full_range = pd.date_range(raw.index.min(), raw.index.max(), freq="D")
df = raw.reindex(full_range)
df.index.name = "date"
n_missing_before = df["value"].isna().sum()

# Fill missing days with time-based interpolation (respects the trend
# between known points better than a flat forward-fill)
df["value_clean"] = df["value"].interpolate(method="time")

# Outlier detection: compare each point to a rolling median of its
# surrounding 15 days; flag anything more than 3x the local median
# distance away (robust to the trend/seasonality itself)
rolling_med = df["value_clean"].rolling(15, center=True, min_periods=5).median()
rolling_mad = (df["value_clean"] - rolling_med).abs().rolling(15, center=True, min_periods=5).median()
z_robust = (df["value_clean"] - rolling_med).abs() / (rolling_mad + 1e-6)
outlier_mask = z_robust > 6

n_outliers = outlier_mask.sum()
df.loc[outlier_mask, "value_clean"] = rolling_med[outlier_mask]

print(f"Cleaning: filled {n_missing_before} missing days, capped {n_outliers} outliers")

# Plot raw vs cleaned
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(df.index, df["value"], color=NEGATIVE, alpha=0.5, linewidth=1, label="Raw (missing/outliers)")
ax.plot(df.index, df["value_clean"], color=INK, linewidth=1, label="Cleaned")
ax.set_title("Raw vs. Cleaned Daily Sales")
ax.legend(frameon=False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plot_1_cleaning.png", dpi=150)
plt.close()

series = df["value_clean"].rename("value").to_frame()

# ------------------------------------------------------------------
# 3. Feature engineering
# ------------------------------------------------------------------
series["day_index"] = np.arange(len(series))
series["day_of_week"] = series.index.dayofweek
series["month"] = series.index.month
series["is_holiday_season"] = ((series.index.month == 11) & (series.index.day >= 20) | (series.index.month == 12)).astype(int)
series["lag_7"] = series["value"].shift(7)
series["lag_14"] = series["value"].shift(14)
series["rolling_mean_7"] = series["value"].shift(1).rolling(7).mean()
series["rolling_mean_30"] = series["value"].shift(1).rolling(30).mean()

model_df = series.dropna().copy()

dow_dummies = pd.get_dummies(model_df["day_of_week"], prefix="dow", drop_first=True)
month_dummies = pd.get_dummies(model_df["month"], prefix="m", drop_first=True)

feature_cols_numeric = ["day_index", "is_holiday_season", "lag_7", "lag_14", "rolling_mean_7", "rolling_mean_30"]
X = pd.concat([model_df[feature_cols_numeric], dow_dummies, month_dummies], axis=1)
y = model_df["value"]

# ------------------------------------------------------------------
# 4. Train/test split -- last 60 days held out (no shuffling: it's a
#    time series, so the test set must come after the training set)
# ------------------------------------------------------------------
TEST_DAYS = 60
X_train, X_test = X.iloc[:-TEST_DAYS], X.iloc[-TEST_DAYS:]
y_train, y_test = y.iloc[:-TEST_DAYS], y.iloc[-TEST_DAYS:]
test_dates = model_df.index[-TEST_DAYS:]

# Seasonal-naive baseline: predict this day's value = value from 7 days earlier
baseline_pred = model_df["lag_7"].iloc[-TEST_DAYS:]

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)


def evaluate(name, actual, pred):
    mae = mean_absolute_error(actual, pred)
    rmse = mean_squared_error(actual, pred) ** 0.5
    mape = (np.abs((actual - pred) / actual)).mean() * 100
    return {"model": name, "MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE (%)": round(mape, 2)}


results = pd.DataFrame([
    evaluate("Seasonal Naive (baseline)", y_test.values, baseline_pred.values),
    evaluate("Linear Regression", y_test.values, lr_pred),
    evaluate("Random Forest", y_test.values, rf_pred),
])
results.to_csv("model_evaluation.csv", index=False)
print("\nModel evaluation on 60-day holdout:\n", results.to_string(index=False))

best_model_name = results.loc[results["RMSE"].idxmin(), "model"]
print(f"\nBest model by RMSE: {best_model_name}")

# Plot actual vs predicted for the test window
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(test_dates, y_test.values, color=INK, linewidth=2, label="Actual")
ax.plot(test_dates, baseline_pred.values, color="#8C8C8C", linewidth=1.2, linestyle="--", label="Seasonal Naive")
ax.plot(test_dates, lr_pred, color=GOLD, linewidth=1.5, label="Linear Regression")
ax.plot(test_dates, rf_pred, color=POSITIVE, linewidth=1.5, label="Random Forest")
ax.set_title(f"Actual vs. Predicted — Last {TEST_DAYS} Days (Holdout)")
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plot_2_actual_vs_predicted.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# 5. Refit best model type on ALL available data, then forecast forward
#    recursively (each new day's lag features depend on prior predictions)
# ------------------------------------------------------------------
FORECAST_DAYS = 30
final_model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1) \
    if "Random Forest" in best_model_name else LinearRegression()
final_model.fit(X, y)

residuals = y_test.values - (rf_pred if "Random Forest" in best_model_name else lr_pred)
resid_std = residuals.std()

history = series["value"].copy()
last_date = history.index.max()
future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=FORECAST_DAYS, freq="D")

extended = history.copy()
forecast_values = []

for d in future_dates:
    day_index_val = (d - series.index.min()).days
    dow = d.dayofweek
    month = d.month
    is_holiday = int((month == 11 and d.day >= 20) or month == 12)
    lag_7 = extended.loc[d - pd.Timedelta(days=7)]
    lag_14 = extended.loc[d - pd.Timedelta(days=14)]
    roll7 = extended.loc[d - pd.Timedelta(days=7):d - pd.Timedelta(days=1)].tail(7).mean()
    roll30 = extended.loc[d - pd.Timedelta(days=30):d - pd.Timedelta(days=1)].tail(30).mean()

    row = {"day_index": day_index_val, "is_holiday_season": is_holiday,
           "lag_7": lag_7, "lag_14": lag_14, "rolling_mean_7": roll7, "rolling_mean_30": roll30}
    for col in dow_dummies.columns:
        row[col] = 1 if col == f"dow_{dow}" else 0
    for col in month_dummies.columns:
        row[col] = 1 if col == f"m_{month}" else 0
    row_df = pd.DataFrame([row])[X.columns]

    pred = final_model.predict(row_df)[0]
    forecast_values.append(pred)
    extended.loc[d] = pred

forecast_df = pd.DataFrame({
    "date": future_dates,
    "forecast": np.round(forecast_values, 2),
    "lower_80": np.round(np.array(forecast_values) - 1.28 * resid_std, 2),
    "upper_80": np.round(np.array(forecast_values) + 1.28 * resid_std, 2),
})
forecast_df.to_csv("forecast_next_30_days.csv", index=False)
print(f"\nForecast written for {FORECAST_DAYS} days beyond {last_date.date()} using {best_model_name}")
print(forecast_df.head())

# Plot full history + forecast
fig, ax = plt.subplots(figsize=(12, 4.5))
recent = series["value"].iloc[-180:]
ax.plot(recent.index, recent.values, color=INK, linewidth=1.3, label="History (last 180 days)")
ax.plot(forecast_df["date"], forecast_df["forecast"], color=GOLD, linewidth=2, label=f"Forecast ({best_model_name})")
ax.fill_between(forecast_df["date"], forecast_df["lower_80"], forecast_df["upper_80"], color=GOLD, alpha=0.2, label="80% interval")
ax.axvline(last_date, color=LINE, linestyle="--", linewidth=1)
ax.set_title(f"{FORECAST_DAYS}-Day Forecast")
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plot_3_forecast.png", dpi=150)
plt.close()

print("\nDone. Outputs: model_evaluation.csv, forecast_next_30_days.csv, plot_1..3.png")
