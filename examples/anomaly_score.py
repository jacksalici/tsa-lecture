"""
Example of computing anomaly scores using the error between actual and forecasted values
from a forecasting model.
This demonstrates a forecasting-based anomaly detector built on an sktime forecaster,
with two different scorers on the forecast errors and a quantile detector.
"""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.linear_model import Ridge
from sktime.forecasting.compose import make_reduction
from sktime.split import ExpandingWindowSplitter
from sktime.performance_metrics.forecasting import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt


def norm_score(errors: pd.Series) -> pd.Series:
    """L2 norm of the error at each step: |e_t| for a univariate series."""
    return errors.abs()


def wasserstein_score(errors: pd.Series, window: int) -> pd.Series:
    """Wasserstein distance between each window of errors and the overall error distribution."""
    # A window whose errors are distributed unlike the rest is anomalous as a whole
    values = [wasserstein_distance(errors.values[i - window:i], errors.values)
              for i in range(window, len(errors) + 1)]
    # Each score is assigned to the last time step of its window
    return pd.Series(values, index=errors.index[window - 1:])


def quantile_detector(score: pd.Series, high_quantile: float = 0.95) -> pd.Series:
    """Flag scores above the given quantile of the score itself."""
    return score > score.quantile(high_quantile)


if __name__ == "__main__":

    # Load dataset (10-minute weather records) and extract target variable
    url = "https://raw.githubusercontent.com/unit8co/darts/master/datasets/weather.csv"
    df = pd.read_csv(url, nrows=100)
    df.index = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
    target = df["p (mbar)"].asfreq("10min")

    # Configure and train model: Ridge regression on the last 12 lags
    lags = 12
    model = make_reduction(Ridge(alpha=1.0), window_length=lags, strategy="recursive")
    model.fit(target)

    # One-step-ahead forecasts with fixed parameters, from the first point with a full window of lags
    cv = ExpandingWindowSplitter(initial_window=lags, step_length=1, fh=1)
    forecast = model.update_predict(target, cv=cv, update_params=False)

    # Forecast errors are the raw material of every scorer
    errors = target.loc[forecast.index] - forecast

    # Two scorers: pointwise error magnitude, and distribution shift over a sliding window
    half_day = 24
    anomaly_scores = {
        "NormScorer": norm_score(errors),
        "WassersteinScorer": wasserstein_score(errors, window=half_day),
    }

    print("Anomaly detection completed.")

    target_aligned = target.loc[forecast.index]
    mae = mean_absolute_error(target_aligned, forecast)
    rmse = mean_squared_error(target_aligned, forecast, square_root=True)
    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}")

    # Visualize results (matplotlib only: pandas' period-based axis would misplace the scatter markers)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # Plot 1: Original series and forecast
    axes[0].plot(target, label="Target")
    axes[0].plot(forecast, label="Forecast")
    axes[0].legend()
    axes[0].set_title("Target vs Forecast")

    # Plot 2-3: Anomaly scores and detections
    for ax, (name, score) in zip(axes[1:], anomaly_scores.items()):
        ax.plot(score, label=name)

        # Add detector on each score
        anomaly_pred = quantile_detector(score, high_quantile=0.95)
        ax.scatter(score.index[anomaly_pred], score[anomaly_pred],
                   label="Detected", color="red", alpha=0.7, zorder=5)
        ax.legend()
        ax.set_title(f"Anomaly Score: {name}")

    plt.tight_layout()
    plt.show()
