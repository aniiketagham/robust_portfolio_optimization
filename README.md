# Robust Portfolio Optimization (LASSO / Ridge)

Implementation of robust portfolio optimization using LASSO (L1) and Ridge (L2) regularization
to handle noisy covariance matrices and ill-conditioned data.

## Features
- Markowitz baseline optimizer
- Ridge & LASSO regularization
- Rolling window backtesting with Ledoit-Wolf covariance shrinkage
- Performance visualization and NAV tracking

## Usage
```bash
pip install -r requirements.txt
python -m src.main
```
