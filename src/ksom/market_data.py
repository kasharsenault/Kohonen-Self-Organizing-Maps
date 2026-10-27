from datetime import date

import numpy as np

from .datasets import minmax_scale


def load_market_data(tickers, start, end):
    if isinstance(tickers, str):
        tickers = tickers.replace(",", " ").split()
    tickers = list(tickers)
    if not tickers or any(not isinstance(ticker, str) or not ticker.strip()
                          for ticker in tickers):
        raise ValueError("Provide at least one ticker")
    tickers = list(dict.fromkeys(ticker.strip().upper() for ticker in tickers))
    if date.fromisoformat(start) >= date.fromisoformat(end):
        raise ValueError("start must be before end (YYYY-MM-DD)")

    import yfinance as yf

    prices = yf.download(
        tickers, start=start, end=end, interval="1d", auto_adjust=True,
        group_by="column", multi_level_index=True, progress=False,
        threads=False,
    )
    if prices is None or prices.empty or "Close" not in prices.columns:
        raise ValueError("No closing prices returned")

    close = prices["Close"].reindex(columns=tickers).sort_index()
    close = close.loc[~close.index.duplicated(keep="last")]
    missing = close.columns[close.isna().all()].tolist()
    if missing:
        raise ValueError(f"No closing prices for: {', '.join(missing)}")

    close = close.where(np.isfinite(close) & (close > 0))
    # Do not fill missing prices or calculate returns across missing days.
    returns = close.pct_change(fill_method=None)
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(returns) < 2:
        raise ValueError("Need at least two complete daily returns for scaling")

    # Rows are dates; columns follow the requested ticker order.
    raw = returns.to_numpy(dtype=float)
    return {
        "data": minmax_scale(raw),
        "returns": raw,
        "dates": returns.index.strftime("%Y-%m-%d").to_numpy(dtype=str),
        "tickers": np.asarray(tickers, dtype=str),
        "start": np.asarray(start),
        "end": np.asarray(end),
    }
