# Week05 — Neural Networks for E-Commerce Sales Forecasting

## Overview

This repository implements a time-aware tabular regression workflow to forecast short-horizon e-commerce daily sales using an MLP (sklearn.neural_network.MLPRegressor). The dataset is synthetic but realistic for training/testing the pipeline.

## Repository layout

README.md
requirements.txt
.gitignore
src/
data_load.py
features.py
model_mlp.py
evaluate.py
main.py
data/
raw/ (auto-created)
processed/ (auto-created)
figures/

## Setup

1. Create and activate a virtual environment (example):
   python -m venv .venv
   source .venv/bin/activate # (Linux/macOS)
   .venv\Scripts\activate # (Windows PowerShell)

2. Install requirements:
   pip install -r requirements.txt

## Run

From repo root:
python src/main.py

This will:

- generate a synthetic daily sales CSV in `data/raw/synthetic_sales.csv`
- compute time-based features and lags
- train baselines and an MLP pipeline (time-series CV)
- evaluate on test set and save figures in `figures/`
- save model artifacts (joblib) to `data/processed/`

## Decisions & notes

- Forecast target: next-day sales (horizon = 1 day).
- Temporal split: 70% train, 15% validation (via TimeSeriesSplit inside training), 15% test (chronological).
- Leakage controls: all feature transforms fit only on training data using sklearn Pipeline & ColumnTransformer.
- Baselines: naive t-1 and t-7 predictions; Ridge regression as simple baseline.
- Model: sklearn MLPRegressor with early stopping and TimeSeriesSplit grid search.

## Files description

See inline docstrings in `src/*.py`.

## Reproducibility

Random seed set for determinism. The synthetic generator includes weekly seasonality, trend, promotions, and holiday spikes.

## References

- scikit-learn: Pedregosa et al., _Journal of Machine Learning Research_, 2011.
