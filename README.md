# Time Series Analysis Lectures

> The repository contains some slides and materials related to **time series analysis**

The code in this repository is mainly based on the [`darts`](https://unit8co.github.io/darts/) library, a Python library for easy manipulation and forecasting of time series.

[![Darts Logo](https://unit8co.github.io/darts/_images/darts-logo-light.png)](https://unit8co.github.io/darts/index.html)

The list of the method implemented in the `darts` library can be found in the [official documentation](hhttps://unit8co.github.io/darts/#forecasting-models) for forecasting and [here](https://unit8co.github.io/darts/generated_api/darts.ad.html) for anomaly detection.

To better understand the idea of multivariate time series in Darts and covariates, please refer to [this example](https://unit8co.github.io/darts/examples/01-multi-time-series-and-covariates.html) in the documentation or to the examples provided in the `examples/` folder of this repository.

## Main Handbook Contents

The [`handbook.ipynb`](/handbook.ipynb) notebook contains several example of time series analysis lectures, including:

- Overview
- Setup & Data Preparation
- Dataset Decomposition
- Forecasting Methods
- Anomaly Detection Methods

👉 [*Open the notebook on **Colab***.](https://colab.research.google.com/github/jacksalici/tsa-lectures/blob/main/handbook.ipynb)

## More Advanced Examples

- [`examples/forecast_gridsearch.py`](/examples/forecast_gridsearch.py): Example of performing grid-search hyperparameter tuning for forecasting models using the `darts` library. More about hyperparameter tuning can be found in the [official documentation](https://unit8co.github.io/darts/examples/17-hyperparameter-optimization.html).
- [`examples/anomaly_score.py`](/examples/anomaly_score.py): Example of computing anomaly scores using the error between actual and forecasted values from a forecasting model. More about anomaly detection can be found in the [official documentation](https://unit8co.github.io/darts/examples/22-anomaly-detection-examples.html).
- [`examples/forecast_multivariate_synthetic.py`](/examples/forecast_multivariate_synthetic.py): Multivariate time series forecasting example using a synthetic dataset with historical backtesting.
- [`examples/forecast_multivariate_etth.py`](/examples/forecast_multivariate_etth.py): Multivariate time series forecasting example using the ETTh1 dataset (Electricity Transformer Temperature) with historical backtesting.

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
