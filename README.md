## Disclaimer

This project was developed for academic and educational purposes only. The models, results, and portfolio allocations presented here do not constitute financial or investment advice.





## Transformer-Based Portfolio Optimization

A portfolio optimization project comparing an encoder-only transformer model with a classical minimum-variance baseline using historical U.S. equity-return data.

This project was completed as a collaborative graduate course project for **AMS 560 at Stony Brook University**. 
It investigates whether transformer-based self-attention can learn dynamic cross-asset relationships that improve portfolio construction relative to traditional covariance-based optimization.

## Project Overview

Classical minimum-variance portfolio optimization relies on estimated covariance matrices to model relationships among assets.
While mathematically established, covariance-based approaches can be sensitive to estimation noise and may not capture nonlinear or time-varying relationships.

This project explores an alternative approach using an **encoder-only transformer** to learn cross-asset relationships directly from historical return data.

The project workflow includes:

- Historical equity-return data preparation
- Classical minimum-variance portfolio optimization
- Transformer-based asset relationship modeling
- Portfolio allocation
- Risk-adjusted performance evaluation
- Power BI visualization

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Data preparation, modeling, and evaluation |
| PyTorch | Transformer implementation and training |
| Google Colab | Collaborative model development |
| NVIDIA T4 GPU | Accelerated transformer training |
| WRDS / CRSP | Historical equity-return data |
| pandas / NumPy | Data processing and numerical analysis |
| Matplotlib | Model and portfolio visualization |
| Power BI | Portfolio comparison dashboard |

## Dataset

The project uses historical equity-return data obtained through **Wharton Research Data Services (WRDS)**, primarily from the **CRSP database**.

The investment universe consists of long-term Russell 1000 constituents over approximately 2019–2024.

Raw WRDS/CRSP data is **not included** in this repository because of licensing restrictions.

Users who wish to reproduce the data-retrieval workflow must have their own authorized WRDS access.

## Methodology

### 1. Minimum-Variance Baseline

The baseline model follows a classical minimum-variance portfolio optimization approach.

The workflow includes:

1. Retrieve historical asset returns
2. Calculate return and excess-return series
3. Estimate the covariance matrix
4. Solve the minimum-variance optimization problem
5. Generate portfolio weights
6. Evaluate portfolio performance

The final project evaluation reported a baseline Sharpe ratio of approximately **0.189**.

### 2. Transformer-Based Portfolio Model

The transformer model uses an encoder-only architecture designed to learn relationships among financial assets.

Key components include:

- Continuous return-vector input projection
- Multi-head self-attention
- Feed-forward encoder blocks
- Residual connections and normalization
- Attention-derived asset similarity relationships
- Portfolio allocation based on learned cross-asset structure

The model replaces reliance on only static covariance relationships with learned, potentially nonlinear and time-varying dependencies among assets.

## Reported Results

The final project report and dashboard reported the following portfolio-performance comparison:

| Metric | Minimum-Variance Baseline | Transformer Model |
| --- | ---: | ---: |
| Sharpe Ratio | 0.189 | **0.530** |
| Cumulative Return | ~94% | **~122%** |
| Final Portfolio Value from $1 | ~$1.94 | **~$2.22** |

The final report describes the transformer model as producing stronger risk-adjusted performance and smoother allocation behavior than the classical baseline.

> **Note:** These values are the metrics reported in the team's final project evaluation. Model results may vary depending on preprocessing, training configuration, evaluation period, and random initialization.

## Performance Dashboard

The project team developed a Power BI dashboard to compare allocation behavior and portfolio performance.

![Portfolio Optimization Dashboard](docs/images/dashboard-overview.png)

The dashboard visualizes:

- Cumulative portfolio returns
- Baseline portfolio holdings
- Transformer portfolio holdings
- Asset-level allocation weights
- Sharpe-ratio comparison

## Repository Structure

```text
transformer-portfolio-optimization/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_baseline_min_variance.ipynb
│   └── 02_transformer_portfolio.ipynb
│
└── docs/
    └── images/
        └── dashboard-overview.png
```

## Collaboration and Contributions

This project was completed collaboratively by a five-person team as part of AMS 560 at Stony Brook University.

My Contributions — Fei Qi

My contributions included:

Configuring the Google Colab T4 GPU environment
Assisting with implementation of the advanced transformer encoder
Conducting background research on transformer-based portfolio optimization
Supporting report structure and project documentation
Participating in code review and project-status meetings
Contributing to the final written report and presentation

The project's final report specifically documents my role in configuring the T4 GPU and assisting with the advanced transformer encoder implementation.

## Team Contributions

Other team members contributed to major components including:

Classical minimum-variance baseline implementation
Advanced transformer encoder development and training
Encoder-decoder transformer baseline development
Power BI dashboard development
Presentation design and final project reporting

The notebooks in this repository are cleaned versions of the collaborative project deliverables. This repository preserves the team-based nature of the original work while highlighting my documented contributions.

## Limitations

Several limitations should be considered when interpreting the results:

Financial return data has a low signal-to-noise ratio
Historical relationships may break during market regime shifts and extreme events
Transformer performance is sensitive to hyperparameters, training configuration, and preprocessing choices
Transformer training requires substantially more computational resources than the classical baseline
Some learned attention patterns are difficult to interpret economically
Historical backtest performance does not guarantee future portfolio performance
Future Work

## Potential extensions of this project include:

Implementing strict walk-forward and forward-only evaluation
Incorporating realistic execution assumptions
Comparing attention-based relationships with robust covariance and shrinkage methods
Integrating traditional financial factor models with transformer-based representations
Performing more extensive hyperparameter and robustness analysis
Expanding out-of-sample evaluation across additional market regimes
Improving performance monitoring and reporting through the Power BI dashboard
Disclaimer

This project was developed for academic and educational purposes only. The models, results, and portfolio allocations presented here do not constitute financial or investment advice.




