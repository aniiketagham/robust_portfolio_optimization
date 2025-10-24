import pandas as pd
from src.data_loader import fetch_price_data
from src.backtest import backtest_rolling
from src.visualization import plot_navs

if __name__ == "__main__":
    tickers = ['AAPL','MSFT','GOOGL','AMZN','META','NVDA','JPM','UNH','XOM','PG']
    prices = fetch_price_data(tickers, '2016-01-01', '2024-12-31')

    # Use smaller rolling window for safety
    nav_mark = backtest_rolling(prices, tickers, method='markowitz', train_years=1, test_years=0.5)
    nav_ridge = backtest_rolling(prices, tickers, method='ridge', alpha=0.5, train_years=1, test_years=0.5)
    nav_lasso = backtest_rolling(prices, tickers, method='lasso', alpha=0.05, train_years=1, test_years=0.5)

    navs = pd.DataFrame({'Markowitz': nav_mark, 'Ridge': nav_ridge, 'LASSO': nav_lasso})
    plot_navs(navs)

    print("Backtest complete. Results saved under /results.")
