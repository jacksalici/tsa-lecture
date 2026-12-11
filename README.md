# Time Series Analysis Lectures

> The repository contains some slides and materials related to **time series analysis**

The code in this repository is mainly based on the [`sktime`](https://www.sktime.net/) library, a Python library with a unified, `scikit-learn`-like interface for time series forecasting, transformation and detection.

The list of the methods implemented in `sktime` can be found in the [official documentation](https://www.sktime.net/en/stable/api_reference/forecasting.html) for forecasting and [here](https://www.sktime.net/en/stable/api_reference/detection.html) for anomaly detection.

To better understand multivariate time series and exogenous variables (covariates) in `sktime`, please refer to [this tutorial](https://www.sktime.net/en/stable/examples/01_forecasting.html) in the documentation or to the examples provided in the `examples/` folder of this repository.

## Setup

The environment is managed with [`uv`](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version` (3.12).

```bash
uv venv                               # create .venv with Python 3.12
uv pip install -r requirements.txt    # install the dependencies
```

Then run the examples with `uv run --no-project python examples/<script>.py`, or open the notebooks with the `.venv` kernel (e.g. selecting `.venv/bin/python` in VS Code).

On Colab no setup is needed: the first cell of each notebook installs the dependencies.

## Main Handbook Contents

The [`handbook.ipynb`](/handbook.ipynb) notebook contains several example of time series analysis lectures, including:

- Overview
- Setup & Data Preparation
- Dataset Decomposition
- Forecasting Methods
- Anomaly Detection Methods

👉 [*Open the notebook on **Colab***.](https://colab.research.google.com/github/jacksalici/tsa-lectures/blob/main/handbook.ipynb)

## More Advanced Examples

- [`examples/fuel_prices/fuel_prices.ipynb`](/examples/fuel_prices/fuel_prices.ipynb): Case study on 22 years of weekly Italian fuel prices: seasonality tests, anomalies in recent years and the random-walk baseline. 👉 [*Open on **Colab***](https://colab.research.google.com/github/jacksalici/tsa-lectures/blob/main/examples/fuel_prices/fuel_prices.ipynb).
- [`examples/forecast_gridsearch.py`](/examples/forecast_gridsearch.py): Example of performing grid-search hyperparameter tuning for forecasting models using the `sktime` library. More about hyperparameter tuning can be found in the [official documentation](https://www.sktime.net/en/stable/api_reference/auto_generated/sktime.forecasting.model_selection.ForecastingGridSearchCV.html).
- [`examples/anomaly_score.py`](/examples/anomaly_score.py): Example of computing anomaly scores using the error between actual and forecasted values from a forecasting model. More about anomaly detection can be found in the [official documentation](https://www.sktime.net/en/stable/api_reference/detection.html).
- [`examples/forecast_multivariate_synthetic.py`](/examples/forecast_multivariate_synthetic.py): Multivariate time series forecasting example using a synthetic dataset with historical backtesting.
- [`examples/forecast_multivariate_etth.py`](/examples/forecast_multivariate_etth.py): Multivariate time series forecasting example using the ETTh1 dataset (Electricity Transformer Temperature) with historical backtesting.

## Datasets

- [`examples/fuel_prices/data/it_fuel_weekly.csv`](/examples/fuel_prices/data/it_fuel_weekly.csv): weekly Italian pump prices, taxes included, in EUR/L (January 2005 – December 2026, 1145 weeks), from the [EU Weekly Oil Bulletin](https://energy.ec.europa.eu/data-and-analysis/weekly-oil-bulletin_en).
  - `petrol` (Euro-super 95), `diesel`: price at the pump.
  - `interpolated`: `True` for the 50 holiday weeks with no bulletin, filled by linear interpolation in time.
  - Rebuild the snapshot with `uv run --no-project python examples/fuel_prices/data/build_it_fuel.py`.

## Slides

The slides for the course of "Internet of Things" are in the `slides/` folder as Beamer source ([`slides/tsa4iot.tex`](/slides/tsa4iot.tex)), using the [Pulito](https://github.com/jacksalici/PulitoBeamerTheme) Beamer theme, pinned as a git submodule in `slides/pulito`. The coding part of the slides is based on [`sktime`](https://www.sktime.net).

Clone with the submodule (or run `git submodule update --init` in an existing clone), then build the PDF with LuaLaTeX (needs the `beamer`, `tcolorbox`, `inter`, `inconsolata` and `twemojis` packages):

```bash
git clone --recurse-submodules https://github.com/jacksalici/tsa-lectures.git
cd tsa-lectures/slides && latexmk tsa4iot.tex
```

Update the theme with `git submodule update --remote slides/pulito`.

## Miscellaneous 

- [`misc/ma.ipynb`](/misc/ma.ipynb):  Interactive plots of **Moving Average** Smoothing effect on a random time series ([*open on **Colab***](https://colab.research.google.com/github/jacksalici/tsa-lectures/blob/main/misc/ma.ipynb))
- [`misc/ema.ipynb`](/misc/ema.ipynb): Interactive plots of **Exponential Moving Average** on an impulse signal ([*open on **Colab***](https://colab.research.google.com/github/jacksalici/tsa-lectures/blob/main/misc/ema.ipynb))
