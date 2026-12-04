"""
Multivariate Time Series Forecasting with Historical Backtesting
Using ETTh1 Dataset (Electricity Transformer Temperature)
Model: Linear Regression
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sktime.forecasting.compose import DirectReductionForecaster
from sktime.forecasting.model_evaluation import evaluate
from sktime.split import ExpandingWindowSplitter
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from sktime.transformations.series.date import DateTimeFeatures
from sktime.performance_metrics.forecasting import mean_absolute_error, mean_squared_error

np.random.seed(42)


def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, square_root=True)


def print_metrics(title, actual, predicted):
    print(f"\n{title}")
    print("-" * 60)
    for component in actual.columns:
        mae_score = mean_absolute_error(actual[component], predicted[component])
        rmse_score = rmse(actual[component], predicted[component])
        print(f"{component:6s}: MAE={mae_score:7.3f} | RMSE={rmse_score:7.3f}")


print("Loading ETTh1 Dataset...")

url = "https://raw.githubusercontent.com/unit8co/darts/master/datasets/ETTh1.csv"
series = pd.read_csv(url, parse_dates=["date"], index_col="date").asfreq("h")

print(f"Dataset shape: {series.shape}")
print(f"Time range: {series.index[0]} to {series.index[-1]}")
print(f"Frequency: {series.index.freqstr}")
print(f"\nComponents (Variables):")
for i, comp in enumerate(series.columns, 1):
    print(f"  {i}. {comp}")

# Create temporal features as covariates (exogenous X), known in advance for any hour
covariates = DateTimeFeatures(
    ts_freq="H",
    manual_selection=["hour_of_day", "day_of_week", "month_of_year"],
    keep_original_columns=False,
).fit_transform(series).astype(float)

# Scale covariates
scaler_cov = TabularToSeriesAdaptor(MinMaxScaler())
covariates_scaled = scaler_cov.fit_transform(covariates)

# Split: 70% train, 15% validation, 15% test
train_size = int(len(series) * 0.70)
val_size = int(len(series) * 0.15)

train = series[:train_size]
val = series[train_size:train_size + val_size]
test = series[train_size + val_size:]

# Scale the data (fit on train only, to avoid leaking future information)
scaler = TabularToSeriesAdaptor(MinMaxScaler())
scaler.fit(train)
series_scaled = scaler.transform(series)

# Direct strategy: one linear regression per step ahead (1..12 hours) and per variable.
# Features: the past 24 hours (1 day) of the variable + the calendar covariates at the predicted hour
horizon = 12  # Predict 12 hours ahead
model = DirectReductionForecaster(LinearRegression(), window_length=24, X_treatment="concurrent")

# Fit the 7 per-variable models in parallel
model.set_config(**{"backend:parallel": "joblib",
                    "backend:parallel:params": {"n_jobs": -1, "backend": "loky"}})

# Historical Backtesting

backtest_start = train_size

print(f"\nBacktest configuration:")
print(f"  Start point: {series.index[backtest_start]}")
print(f"  Forecast horizon: {horizon} hours")
print(f"  Stride: {horizon} hours (continuous coverage)")

# Rolling origin: a 12-hour forecast every 12 hours over validation and test
cv = ExpandingWindowSplitter(
    initial_window=backtest_start,
    step_length=horizon,  # Same as forecast horizon for continuous coverage
    fh=np.arange(1, horizon + 1),
)

# "no-update_params": fit once on the training window, then only feed new data (no retraining)
print("\nRunning backtest (this may take a few minutes)...")
results = evaluate(
    forecaster=model,
    y=series_scaled,
    X=covariates_scaled,
    cv=cv,
    strategy="no-update_params",
    return_data=True,
)

# Concatenate all forecast blocks and go back to the original scale
backtest_all = scaler.inverse_transform(pd.concat(results["y_pred"].tolist()))

# Validation and test errors, over all horizons 1..12 hours
val_pred = backtest_all.loc[backtest_all.index.intersection(val.index)]
test_pred = backtest_all.loc[backtest_all.index.intersection(test.index)]
print_metrics("Validation Metrics (by component):", val.loc[val_pred.index], val_pred)
print_metrics("Test Metrics (by component):", test.loc[test_pred.index], test_pred)

# Backtest metrics on the 12-hour-ahead forecasts only (last point of each block)
backtest_last = scaler.inverse_transform(pd.concat([p.iloc[[-1]] for p in results["y_pred"]]))
print_metrics("Backtest Metrics, 12 hours ahead (by component):",
              series.loc[backtest_last.index], backtest_last)
