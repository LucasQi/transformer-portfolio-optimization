"""Shared data checks, long-only baseline and daily backtest accounting."""
import csv

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def read_returns(path):
    """Read a wide CSV of daily decimal total returns and a daily risk-free rate."""
    with open(path, newline="", encoding="utf-8-sig") as source:
        names = next(csv.reader(source), [])
    if len(names) != len(set(names)) or not {"date", "rf"}.issubset(names):
        raise ValueError("Use unique headers including date and rf.")
    frame = pd.read_csv(path, index_col="date")
    frame.index = pd.to_datetime(frame.index, format="%Y-%m-%d", errors="raise")
    if frame.index.hasnans or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Dates must be present, unique and ascending.")
    frame = frame.apply(pd.to_numeric, errors="raise").astype(float)
    if frame.empty or not np.isfinite(frame).all().all() or (frame < -1).any().any():
        raise ValueError("Provide complete finite decimal returns, all at least -1.")
    rf = frame.pop("rf")
    if len(frame.columns) < 2:
        raise ValueError("Provide returns for at least two assets.")
    return frame, rf


def split_targets(dates, window, validation_start, test_start):
    valid = pd.Timestamp(validation_start)
    test = pd.Timestamp(test_start)
    eligible = np.arange(window + 1, len(dates))
    days = dates[eligible]
    # The session before each new split is its first execution close.
    # End model fitting and checkpoint selection before that close.
    train_targets = eligible[days < valid][:-1]
    valid_targets = eligible[(days >= valid) & (days < test)][:-1]
    parts = (train_targets, valid_targets, eligible[days >= test])
    if window < 1 or any(len(part) < 2 for part in parts):
        raise ValueError("Each chronological split needs at least two target dates after warm-up.")
    return parts


def minimum_variance(training):
    cov = training.cov().to_numpy()
    count = len(cov)
    equal = np.full(count, 1 / count)
    scale = np.diag(cov).mean()
    if scale > 0:
        cov = cov / scale
    solution = minimize(
        lambda w: w @ cov @ w, equal, jac=lambda w: 2 * cov @ w, method="SLSQP",
        bounds=[(0, 1)] * count,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not solution.success:
        raise ValueError(f"Minimum-variance fit failed: {solution.message}")
    weights = np.clip(solution.x, 0, 1)
    return pd.Series(weights / weights.sum(), index=training.columns)


def fixed_weights(allocation, dates):
    return pd.DataFrame(np.tile(allocation.to_numpy(), (len(dates), 1)), index=dates, columns=allocation.index)


def backtest_returns(assets, weights):
    """Both frames describe exactly the same target sessions and asset universe."""
    if not assets.index.equals(weights.index) or set(assets.columns) != set(weights.columns):
        raise ValueError("Weights must match the return dates and assets.")
    if not np.isfinite(weights).all().all() or (weights < 0).any().any() or not np.allclose(weights.sum(axis=1), 1):
        raise ValueError("Daily weights must be finite, nonnegative and sum to one.")
    return (assets * weights[assets.columns]).sum(axis=1, skipna=False)


def monthly_returns(daily):
    return (1 + daily).resample("ME").prod() - 1


def performance(daily, rf):
    if not daily.index.equals(rf.index):
        raise ValueError("Risk-free rates and returns must have matching dates.")
    excess = daily - rf
    volatility = excess.std(ddof=1)
    wealth = (1 + daily).cumprod()
    drawdown = wealth / wealth.cummax().clip(lower=1) - 1
    return {
        "Annualized Sharpe": np.sqrt(252) * excess.mean() / volatility if volatility > 0 else np.nan,
        "Cumulative return": wealth.iloc[-1] - 1,
        "Max drawdown": drawdown.min(),
        "Ending wealth": wealth.iloc[-1],
    }
