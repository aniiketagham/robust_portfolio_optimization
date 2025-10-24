import pandas as pd
import yfinance as yf
from pathlib import Path

def fetch_price_data(tickers, start_date, end_date, cache_dir="data"):
    Path(cache_dir).mkdir(exist_ok=True)
    fname = Path(cache_dir) / f"prices_{start_date}_{end_date}.csv"

    # Try loading cached CSV
    if fname.exists():
        print(f"Loading cached data from {fname}")
        data = pd.read_csv(fname, index_col=0, parse_dates=True)
        missing = [t for t in tickers if t not in data.columns]
        if not missing:
            return data[tickers]
        else:
            print(f"Cached CSV missing {missing}, re-downloading...")

    # Download each ticker individually to ensure nothing is missing
    all_data = pd.DataFrame()
    for ticker in tickers:
        print(f"Downloading {ticker}...")
        df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)
        if df.empty:
            print(f"Warning: {ticker} returned no data")
            continue
        if 'Adj Close' in df.columns:
            all_data[ticker] = df['Adj Close']
        else:
            all_data[ticker] = df['Close']

    # Check missing tickers
    missing_after = [t for t in tickers if t not in all_data.columns]
    if missing_after:
        raise ValueError(f"Tickers missing from downloaded data: {missing_after}")

    # Save CSV for caching
    all_data.to_csv(fname)
    return all_data
