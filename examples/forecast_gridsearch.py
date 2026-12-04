"""
Example: Use sktime's `ForecastingGridSearchCV` for simple (non-deep) models.

This demonstrates grid-search hyperparameter tuning with a single train/validation
split for `ExponentialSmoothing` and `ARIMA` on the `AirPassengers` dataset.
"""

import itertools
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sktime.datasets import load_airline
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.exp_smoothing import ExponentialSmoothing
from sktime.forecasting.arima import StatsModelsARIMA
from sktime.forecasting.theta import ThetaForecaster
from sktime.forecasting.model_selection import ForecastingGridSearchCV
from sktime.split import SingleWindowSplitter, temporal_train_test_split
from sktime.performance_metrics.forecasting import (
    MeanAbsolutePercentageError, mean_absolute_percentage_error
)


def train_val_split(series: pd.Series, frac: float = 0.8):
    n = len(series)
    if n < 4:
        raise ValueError("Series too short to split")
    return temporal_train_test_split(series, train_size=int(n * frac))


def make_search(forecaster, param_grid, n_train: int, n_val: int):
    # A single split: fit on the first n_train points, score on the next n_val
    cv = SingleWindowSplitter(fh=np.arange(1, n_val + 1), window_length=n_train)
    return ForecastingGridSearchCV(
        forecaster=forecaster,
        param_grid=param_grid,
        cv=cv,
        scoring=MeanAbsolutePercentageError(),
        error_score=np.nan,  # invalid combinations are skipped instead of crashing
    )


def main():
    warnings.filterwarnings("ignore")

    # Load example dataset
    series = load_airline()
    train, val = train_val_split(series, frac=0.8)
    print(f"Training length: {len(train)}, Validation length: {len(val)}")

    # The splitter cuts train/val out of the full series, so the search sees train + val
    train_val = pd.concat([train, val])

    print("\nGrid-search ExponentialSmoothing (using ForecastingGridSearchCV)")

    params_es = {
        "trend": ["add", "mul", None],
        "seasonal": ["add", "mul", None],
        "sp": [None, 12],
    }

    search_es = make_search(ExponentialSmoothing(), params_es, len(train), len(val))
    search_es.fit(train_val)

    # sktime returns MAPE as a fraction: scale to percent
    best_es_score = 100 * search_es.best_score_
    print(f"Best ExponentialSmoothing MAPE={best_es_score:.3f}, params={search_es.best_params_}")

    print("\nGrid-search ARIMA (using ForecastingGridSearchCV)")
    # (p, d, q) orders are passed as tuples
    params_arima = {"order": list(itertools.product(range(3), range(2), range(3)))}

    search_arima = make_search(StatsModelsARIMA(), params_arima, len(train), len(val))
    search_arima.fit(train_val)

    best_arima_score = 100 * search_arima.best_score_
    print(f"Best ARIMA MAPE={best_arima_score:.3f}, params={search_arima.best_params_}")

    print("\nBaseline: Theta")
    # Seasonal Theta: the series is deseasonalized (multiplicative, period 12) before fitting
    theta = ThetaForecaster(sp=12)
    theta.fit(train)
    pred = theta.predict(ForecastingHorizon(val.index, is_relative=False))
    print(f"Theta MAPE={100 * mean_absolute_percentage_error(val, pred):.3f}")


if __name__ == "__main__":
    main()
