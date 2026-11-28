"""Fit and evaluate three long-only allocations on the same held-out sessions."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd
import torch

from portfolio import backtest_returns, fixed_weights, minimum_variance, monthly_returns, performance, read_returns, split_targets
from transformer import fit_transformer, predict_weights

WINDOW = 252
VALIDATION_START = "2022-01-01"
TEST_START = "2023-01-01"


def compare(assets, rf, validation_start=VALIDATION_START, test_start=TEST_START, window=WINDOW,
            epochs=12, seed=42, objective="sharpe"):
    torch.set_num_threads(1)
    train, valid, test = split_targets(assets.index, window, validation_start, test_start)
    training = assets.iloc[:train[-1] + 1]
    held_out = assets.iloc[test]
    baseline = minimum_variance(training)
    equal = pd.Series(1 / assets.shape[1], index=assets.columns)
    model, history = fit_transformer(assets, rf, train, valid, window=window, epochs=epochs, seed=seed, objective=objective)
    allocations = {
        "Transformer": predict_weights(model, assets, test, window=window),
        "Minimum variance": fixed_weights(baseline, held_out.index),
        "Equal weight": fixed_weights(equal, held_out.index),
    }
    daily = pd.DataFrame({name: backtest_returns(held_out, weights) for name, weights in allocations.items()})
    summary = pd.DataFrame({name: performance(daily[name], rf.iloc[test]) for name in daily}).T
    return allocations, daily, summary, history


def wealth_chart(daily, previous_date, path):
    growth = (1 + daily).cumprod()
    initial = pd.DataFrame(1., index=[previous_date], columns=growth.columns)
    growth = pd.concat([initial, growth])
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        for name, color, style in zip(growth, ["#2b59a2", "#ad591c", "#316d59"], ["-", "-", "--"]):
            ax.plot(growth.index, growth[name], label=name, color=color, linestyle=style, linewidth=1.8)
        ax.set_title("Growth of $1 during the held-out period", loc="left", fontsize=16, pad=14)
        ax.yaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="upper left", frameon=False)
        fig.savefig(path, dpi=150)
        plt.close(fig)


def save_results(directory, assets, rf, allocations, daily, summary, history):
    directory.mkdir(parents=True, exist_ok=True)
    summary.to_csv(directory / "summary.csv", index_label="strategy")
    daily.assign(rf=rf.loc[daily.index]).to_csv(directory / "daily.csv", index_label="date")
    history.to_csv(directory / "validation.csv")
    monthly = monthly_returns(daily)
    monthly.to_csv(directory / "monthly.csv", index_label="month_end")
    with pd.ExcelWriter(directory / "backtest.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index_label="strategy")
        monthly.to_excel(writer, sheet_name="Monthly returns", index_label="month_end")
        for name, weights in allocations.items():
            weights.to_excel(writer, sheet_name=name + " weights", index_label="date")
            weights.to_csv(directory / (name.lower().replace(" ", "_") + "_weights.csv"), index_label="date")
    previous = assets.index[assets.index.get_loc(daily.index[0]) - 1]
    wealth_chart(daily, previous, directory / "wealth.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/industries.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--validation-start", default=VALIDATION_START)
    parser.add_argument("--test-start", default=TEST_START)
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--objective", choices=["sharpe", "cvar"], default="sharpe")
    args = parser.parse_args()
    assets, rf = read_returns(args.data)
    allocations, daily, summary, history = compare(
        assets, rf, args.validation_start, args.test_start, args.window, args.epochs, args.seed, args.objective
    )
    save_results(args.output, assets, rf, allocations, daily, summary, history)
    print(f"{len(daily)} sessions | {daily.index[0].date()} to {daily.index[-1].date()} | "
          f"selected epoch {history.validation_sharpe.idxmax()}")
    print(summary.round(4).to_string())
    print(f"Results: {args.output.resolve()}")
