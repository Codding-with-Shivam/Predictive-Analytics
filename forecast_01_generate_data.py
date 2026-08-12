"""
Generates a synthetic daily sales history (3 years) with a long-term trend,
weekly seasonality, yearly seasonality, random noise, a handful of missing
days, and a few outlier spikes/drops -- so the cleaning step in
02_forecast.py has real work to do.

Replace this step with your own data load (pd.read_csv) when you have
real historical data. Downstream code just expects a "date" and a
"value" column (rename yours or adjust the column names below).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

start = pd.Timestamp("2023-01-01")
end = pd.Timestamp("2025-12-31")
dates = pd.date_range(start, end, freq="D")
n = len(dates)

day_index = np.arange(n)
trend = 800 + day_index * 0.45  # gradual long-term growth

weekday = dates.dayofweek.values  # 0=Mon ... 6=Sun
weekly_pattern = np.array([0.9, 0.92, 0.95, 1.0, 1.15, 1.35, 1.25])  # weekend lift
weekly_factor = weekly_pattern[weekday]

day_of_year = dates.dayofyear.values
yearly_wave = 1 + 0.18 * np.sin((day_of_year / 365.25) * 2 * np.pi - np.pi / 2)  # summer/winter cycle
holiday_boost = np.where(
    (dates.month == 11) & (dates.day >= 20), 1.5,
    np.where(dates.month == 12, 1.6, 1.0),
)

noise = rng.normal(0, 35, n)

value = trend * weekly_factor * yearly_wave * holiday_boost + noise
value = np.clip(value, 100, None)

df = pd.DataFrame({"date": dates, "value": value.round(2)})

# ---- Inject missing days (~2%) ----
missing_idx = rng.choice(n, size=int(n * 0.02), replace=False)
df.loc[missing_idx, "value"] = np.nan

# ---- Inject a few outliers: promo spikes and an outage/drop ----
spike_idx = rng.choice(n, size=6, replace=False)
df.loc[spike_idx, "value"] = df.loc[spike_idx, "value"] * rng.uniform(2.2, 3.0, size=6)

drop_idx = rng.choice([i for i in range(n) if i not in set(spike_idx)], size=4, replace=False)
df.loc[drop_idx, "value"] = df.loc[drop_idx, "value"] * rng.uniform(0.05, 0.2, size=4)

df.to_csv("sales_history_raw.csv", index=False)
print(f"Wrote sales_history_raw.csv with {len(df)} rows "
      f"({df['value'].isna().sum()} missing, spikes at {len(spike_idx)} days, drops at {len(drop_idx)} days)")
print(df.head())
