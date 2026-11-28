# Transformer-based portfolio optimization

Can a Transformer use the past year of returns to choose better portfolio weights than a simple rule? This project compares cross-asset attention, minimum variance, and equal weighting on the same ten U.S. industry portfolios. It grew out of a five-person graduate project for AMS 560 at Stony Brook University.

## What happened on unseen dates?

From January 3, 2023 through December 31, 2024, $1 grew to **$1.423 with the Transformer**, **$1.430 with equal weighting**, and **$1.239 with minimum variance**. The Transformer held each industry between 8.4% and 11.5% across the test period, close to the equal-weight allocation of 10%. Equal weighting had a slight edge in both return and Sharpe. Minimum variance had the smallest drawdown.

| Strategy | Cumulative return | Annualized excess Sharpe | Maximum drawdown |
| --- | ---: | ---: | ---: |
| Transformer | 42.31% | 1.083 | −10.79% |
| Minimum variance | 23.93% | 0.610 | −10.02% |
| Equal weight | 43.00% | 1.102 | −10.69% |

![Growth of one dollar across 502 held-out sessions. The Transformer and equal-weight curves nearly overlap, and minimum variance finishes lower.](docs/images/public-backtest.png)

These are gross returns from one two-year holdout. For each day's return, the model uses data through two sessions earlier. The simulation rebalances at the intervening close. Trading costs, slippage and execution delays are excluded. [Full-precision summary](docs/public-summary.csv)

## Reproduce the results

Use Python 3.11 and a CPU. From this repository's root, run the following commands. On Windows, activate the environment with `.venv\Scripts\activate`.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py
python run_backtest.py
```

The preparation step downloads two files from the December 2024 Kenneth R. French Data Library archive. It verifies their SHA-256 checksums, reads the **value-weighted daily** industry returns and daily risk-free rate, and converts percentages to decimals. The prepared panel has 1,510 trading sessions from 2019 through 2024. Both downloads are cached under `data/archive/`. [Frozen data release](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html) · [Industry portfolio definitions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_ind_port.html)

The terminal shows the selected epoch and test results. In `results/`, open `wealth.png` for the chart or `backtest.xlsx` for the summary, monthly returns, and dated holdings for each strategy. For a numerical audit, `daily.csv` contains strategy returns and the risk-free rate, `*_weights.csv` records the allocations, and `validation.csv` reports each epoch's validation Sharpe. A new run replaces outputs in that directory. Use `--output` to save a different experiment.

To step through the calculations, start `python -m notebook`, then open the [minimum-variance notebook](notebooks/01_baseline_min_variance.ipynb) or the [Transformer notebook](notebooks/02_transformer_portfolio.ipynb). Both use the same functions as the command-line run. The second notebook also displays the attention paid to each industry on the first test date. Run `python -m unittest discover -s tests -v` for the regression checks.

## How the comparison works

| Stage | Dates | What the code does |
| --- | --- | --- |
| Fit | 2019–2021 | Use 252 sessions per input window. Fit on 503 target dates through December 30, 2021. Estimate covariance from all returns through that date. |
| Select | 2022 | Choose the epoch with the highest Sharpe over 250 validation sessions ending December 29. The public run selected epoch 1 of 12. |
| Test | 2023–2024 | Freeze model parameters. For each target day t, use 252 returns through t−2, rebalance at the close of t−1, and earn the close-to-close return ending on t. |

The last trading day before each new split is reserved for its first execution. This keeps the final fitting and validation observations available before the first trade they inform.

- **Transformer.** Each industry is one token with a 252-return history. Two encoder layers (width 32, two attention heads each) share information across assets. A shared allocation head and softmax produce weights. Training uses seed 42, chronological mini-batches, excess-return Sharpe, and penalties for changes in target weights and concentration. The encoder stays frozen for the first two epochs of the default run. Since validation selected epoch 1, the published checkpoint uses a trained allocation head over the seeded encoder. `--objective cvar` selects an alternative downside-risk training objective.
- **Minimum variance.** The optimizer minimizes estimated portfolio variance with nonnegative weights summing to one. It holds those target weights fixed throughout evaluation. Equal weighting rebalances to 10% per industry.
- **Accounting.** Each day's portfolio return is the weighted sum of that day's asset returns. The monthly series compounds those daily returns. Annualized excess Sharpe is the daily mean of portfolio return minus the daily risk-free rate, divided by the sample standard deviation of those excess returns and multiplied by √252. Drawdown includes the initial $1 as a possible peak.

## Use other returns

For a complete daily panel, run `python run_backtest.py --data data/my_returns.csv --output results/custom`. Supply a unique ascending ISO `date`, daily decimal `rf`, and one decimal total-return column per asset. With a different history, use `--validation-start`, `--test-start`, and `--window` to define the chronological splits. Each split needs at least two target sessions after accounting for warm-up and the execution gaps.

With authorized WRDS access, install `python -m pip install wrds==3.4.0` and run `python prepare_data.py --permnos 10107 14593` (example identifiers). This path requests CRSP daily stock returns from `crsp.dsf_v2` and aligns them to the 2019–2024 risk-free calendar. Run `python run_backtest.py --data data/wrds.csv --output results/wrds` to evaluate that panel. Select the universe using information available at the intended start date. The loader flags missing histories. A changing constituent universe or delisting strategy requires an explicit holdings and cash policy. Raw licensed data stays local.

## Original course project

The team developed the stock-level models in Google Colab and presented its results in Power BI. The public industry experiment above uses different assets, dates, and evaluation rules. The original baseline and Transformer notebooks used different Sharpe conventions, and the Transformer spreadsheet applied the final allocation to earlier dates. Those historical dashboard figures should be read in that context. [Original course notebooks](https://github.com/LucasQi/transformer-portfolio-optimization/tree/43d6fcc41071f64b4eb40ed8d76aee92a4a00059/notebooks)

<details>
<summary>View the team's original Power BI dashboard</summary>

![Original course dashboard showing stock holdings and the team's historical portfolio comparison](docs/images/dashboard-overview.png)

</details>

**Fei Qi** configured the Colab T4 environment, assisted with the advanced Transformer encoder, conducted background research, and contributed to code review, project meetings, report structure, the final report, and the presentation. Other team members contributed the minimum-variance baseline, encoder development and training, the encoder-decoder baseline, the Power BI dashboard, presentation design, and final reporting.

