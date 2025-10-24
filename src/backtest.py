import pandas as pd
from sklearn.covariance import LedoitWolf
from src.optimizer import markowitz_opt, ridge_opt, lasso_opt

TRADING_DAYS = 252

def backtest_rolling(prices, tickers, method='ridge', alpha=0.1, short_allowed=False,
                     train_years=3, test_years=1):
    """
    Rolling window backtest for portfolio optimization.
    Fully robust: handles missing data and adjusts window sizes automatically.
    Returns cumulative NAVs.
    """
    # -----------------------------
    # Step 1: Prepare price data
    # -----------------------------
    prices = prices.copy()
    prices = prices[tickers].ffill().bfill()  # fill missing data
    prices = prices.dropna(axis=1, how='all')  # drop tickers with all NaNs

    # -----------------------------
    # Step 2: Compute window sizes
    # -----------------------------
    train_days = max(int(train_years * TRADING_DAYS), 2)
    test_days = max(int(test_years * TRADING_DAYS), 1)

    if len(prices) < train_days + test_days:
        raise ValueError(f"Not enough price data ({len(prices)} rows) for "
                         f"{train_days} train + {test_days} test days.")

    # -----------------------------
    # Step 3: Rolling backtest
    # -----------------------------
    results = []
    idx = 0
    while idx + train_days + test_days <= len(prices):
        train_slice = prices.iloc[idx:idx+train_days]
        test_slice = prices.iloc[idx+train_days:idx+train_days+test_days]
        idx += test_days

        # Compute daily returns
        ret_train = train_slice.pct_change().dropna(how='all')
        ret_train = ret_train.ffill().bfill()

        if ret_train.shape[0] < 2:
            print(f"Skipping window starting at {train_slice.index[0]} - insufficient data")
            continue
        else:
            print(f"Using window starting at {train_slice.index[0]} - {ret_train.shape[0]} rows")

        # Expected returns and covariance
        mu = ret_train.mean() * TRADING_DAYS
        Sigma = pd.DataFrame(LedoitWolf().fit(ret_train).covariance_,
                             index=ret_train.columns, columns=ret_train.columns) * TRADING_DAYS

        # Portfolio optimization
        if method == 'markowitz':
            w = markowitz_opt(mu, Sigma, short_allowed=short_allowed)
        elif method == 'ridge':
            w = ridge_opt(mu, Sigma, alpha=alpha, short_allowed=short_allowed)
        elif method == 'lasso':
            w = lasso_opt(mu, Sigma, alpha=alpha, short_allowed=short_allowed)
        else:
            raise ValueError("Unknown method")

        w = w.reindex(test_slice.columns).fillna(0)

        # Portfolio NAV
        port_nav = (test_slice.pct_change().fillna(0) @ w + 1).cumprod()
        results.append(port_nav)

    if not results:
        raise ValueError("No valid rolling windows found. Check your price data.")

    # Concatenate all windows
    return pd.concat(results)
