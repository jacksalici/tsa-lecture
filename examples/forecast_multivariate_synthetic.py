"""
Multivariate Time Series Forecasting with Historical Backtesting
Using sktime library and Linear Regression model
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.compose import RecursiveReductionForecaster
from sktime.forecasting.model_evaluation import evaluate
from sktime.split import ExpandingWindowSplitter
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from sktime.transformations.series.date import DateTimeFeatures
from sktime.performance_metrics.forecasting import (
    mean_absolute_percentage_error, mean_absolute_error
)

np.random.seed(42)


# sktime returns MAPE as a fraction: scale to percent
def mape(y_true, y_pred):
    return 100 * mean_absolute_percentage_error(y_true, y_pred)


# Generate Synthetic Multivariate Time Series
print("Generating synthetic multivariate time series...")

dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
n = len(dates)
t = np.arange(n)

# Variable 1: Sales with weekly seasonality and trend
sales = 100 + 0.05 * t + 20 * np.sin(2 * np.pi * t / 7) + np.random.normal(0, 5, n)

# Variable 2: Marketing spend (influences sales)
marketing = 50 + 0.03 * t + 10 * np.sin(2 * np.pi * t / 7 + 1) + np.random.normal(0, 3, n)

# Variable 3: Website visits
visits = 500 + 0.2 * t + 100 * np.sin(2 * np.pi * t / 7 + 0.5) + np.random.normal(0, 20, n)

# A multivariate series in sktime is a DataFrame: one column per variable
series = pd.DataFrame({
    'sales': sales,
    'marketing': marketing,
    'visits': visits
}, index=dates)

print(f"Series shape: {series.shape}")
print(f"Components: {list(series.columns)}")

# Day of week and month as covariates (exogenous X), known in advance for any date
covariates = DateTimeFeatures(
    ts_freq="D", manual_selection=["day_of_week", "month_of_year"], keep_original_columns=False
).fit_transform(series).astype(float)

# Scale covariates
scaler_cov = TabularToSeriesAdaptor(MinMaxScaler())
covariates_scaled = scaler_cov.fit_transform(covariates)

# Train/Test Split
print("\nSplitting data...")

# Use last 90 days for testing
train, test = series[:-90], series[-90:]
print(f"Train length: {len(train)}, Test length: {len(test)}")

# Scale the data (fit on train only, to avoid leaking test information)
scaler = TabularToSeriesAdaptor(MinMaxScaler())
train_scaled = scaler.fit_transform(train)
test_scaled = scaler.transform(test)
series_scaled = scaler.transform(series)

print("\nTraining Linear Regression model...")

# One linear regression per variable on its past 14 days + the calendar covariates at the
# predicted day; longer horizons are reached recursively, feeding predictions back as lags
model = RecursiveReductionForecaster(LinearRegression(), window_length=14)

# Train the model
model.fit(y=train_scaled, X=covariates_scaled.loc[train.index])

print("Model training complete!")

# Make Predictions over the whole test period
fh = ForecastingHorizon(test.index, is_relative=False)
forecast = model.predict(fh=fh, X=covariates_scaled)

# Inverse transform to original scale
forecast_original = scaler.inverse_transform(forecast)

# Calculate metrics for each component
print("\nForecast Metrics:")
for component in series.columns:
    mape_score = mape(test[component], forecast_original[component])
    mae_score = mean_absolute_error(test[component], forecast_original[component])
    print(f"  {component}: MAPE = {mape_score:.2f}%, MAE = {mae_score:.2f}")

# Historical Backtesting
print("\nHistorical backtesting...")

# Backtest parameters: first cutoff at 70% of the data, then 7-day-ahead forecasts every 7 days
cv = ExpandingWindowSplitter(
    initial_window=int(0.7 * n),
    step_length=7,
    fh=np.arange(1, 8),
)

# "no-update_params": fit once on the first window, then only feed new data (no retraining)
results = evaluate(
    forecaster=RecursiveReductionForecaster(LinearRegression(), window_length=14),
    y=series_scaled,
    X=covariates_scaled,
    cv=cv,
    strategy="no-update_params",
    return_data=True,
)

# Concatenate all backtests (one 7-day block per fold)
backtest_concat = pd.concat(results["y_pred"].tolist())
backtest_original = scaler.inverse_transform(backtest_concat)

# Calculate backtest metrics
print("\nBacktest Metrics:")
actual_subset = series.loc[backtest_original.index]
for component in series.columns:
    mape_score = mape(actual_subset[component], backtest_original[component])
    mae_score = mean_absolute_error(actual_subset[component], backtest_original[component])
    print(f"  {component}: MAPE = {mape_score:.2f}%, MAE = {mae_score:.2f}")


fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle('Multivariate Time Series Forecasting with Linear Regression',
             fontsize=16, fontweight='bold')

# Plot each component
for idx, component in enumerate(series.columns):
    # Left column: Forecast vs Actual
    ax1 = axes[idx, 0]
    train[component].plot(ax=ax1, label='Train', linewidth=1.5)
    test[component].plot(ax=ax1, label='Test (Actual)', linewidth=2, color='blue')
    forecast_original[component].plot(ax=ax1, label='Forecast', linewidth=2,
                                      color='red', linestyle='--')
    ax1.set_title(f'{component.capitalize()} - Forecast vs Actual')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    # Right column: Historical Backtest
    ax2 = axes[idx, 1]
    series[component].plot(ax=ax2, label='Actual', linewidth=1.5, alpha=0.7)
    backtest_original[component].plot(ax=ax2, label='Backtest', linewidth=2,
                                      color='green', linestyle='--')
    ax2.set_title(f'{component.capitalize()} - Historical Backtest')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=train.index[-1], color='gray', linestyle=':',
                linewidth=2, label='Train/Test Split')

plt.tight_layout()
plt.show()
