import argparse
from pathlib import Path
from datetime import date
from io import StringIO
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data"
SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Feature name -> (group, yfinance info key)
FEATURES = {
    "pe_trailing":     ("valuation",     "trailingPE"),
    "pb_ratio":        ("valuation",     "priceToBook"),
    "ev_ebitda":       ("valuation",     "enterpriseToEbitda"),
    "roe":             ("profitability", "returnOnEquity"),
    "profit_margin":   ("profitability", "profitMargins"),
    "revenue_growth":  ("growth",        "revenueGrowth"),
    "earnings_growth": ("growth",        "earningsGrowth"),
    "debt_to_equity":  ("leverage",      "debtToEquity"),
    "beta":            ("risk",          "beta"),
}

METADATA_KEYS = {"name": "shortName", "sector": "sector", "industry": "industry", "currency": "currency"}

CLIP_QUANTILES = (0.01, 0.99)
MAX_MISSING_FRACTION = 0.5   # drop a feature if more than half the companies lack it
PAUSE_SECONDS = 0.2          # be polite to Yahoo; avoids rate limiting


def get_sp500_tickers() -> list[str]:
    """Current S&P 500 constituents from Wikipedia, in yfinance format."""
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(SP500_WIKI_URL, headers=headers, timeout=30)
    response.raise_for_status()
    df = pd.read_html(StringIO(response.text), flavor="lxml")[0]
    # Wikipedia writes BRK.B; yfinance needs BRK-B
    tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
    return sorted(set(tickers))


def fetch_company_info(tickers: list[str]):
    """One row per company. Returns the table and a list of failed tickers."""
    rows, failed = [], []
    for i, ticker in enumerate(tickers, start=1):
        try:
            info = yf.Ticker(ticker).info
        except Exception as err:
            failed.append({"company_id": ticker, "reason": str(err)})
            continue

        if not info or info.get("quoteType") is None:
            failed.append({"company_id": ticker, "reason": "no info returned"})
            continue

        row = {"company_id": ticker}
        for name, (_, key) in FEATURES.items():
            row[name] = info.get(key)
        for name, key in METADATA_KEYS.items():
            row[name] = info.get(key)
        rows.append(row)

        if i % 50 == 0:
            print(f"Fetched {i}/{len(tickers)}")
        time.sleep(PAUSE_SECONDS)

    return pd.DataFrame(rows), pd.DataFrame(failed, columns=["company_id", "reason"])


def check_duplicates(df: pd.DataFrame) -> None:
    dupes = df[df["company_id"].duplicated(keep=False)]
    if not dupes.empty:
        raise ValueError(f"Duplicate company IDs: {dupes['company_id'].tolist()}")


def build_feature_table(raw: pd.DataFrame, observation_date: str):
    """Return X, metadata, feature names, scaler, and data dates.

    X and metadata share the same row order.
    """
    if raw.empty:
        raise ValueError("No company data was fetched")
    check_duplicates(raw)
    raw = raw.reset_index(drop=True)

    feature_names = list(FEATURES.keys())
    X_raw = raw[feature_names].astype(float).replace([np.inf, -np.inf], np.nan)

    # Drop features that are too sparse to use
    missing_fraction = X_raw.isna().mean()
    too_sparse = missing_fraction[missing_fraction > MAX_MISSING_FRACTION].index.tolist()
    if too_sparse:
        print(f"Dropping features missing for >{MAX_MISSING_FRACTION:.0%} of companies: {too_sparse}")
        X_raw = X_raw.drop(columns=too_sparse)
        feature_names = [f for f in feature_names if f not in too_sparse]
    if not feature_names:
        raise ValueError("No features have enough data to scale")

    # Report every remaining gap for the data dictionary
    gaps = X_raw.isna()
    print(f"Companies with at least one missing value: {int(gaps.any(axis=1).sum())}")
    print(f"Total missing cells: {int(gaps.values.sum())}")

    # Median imputation, computed across all companies
    X_raw = X_raw.fillna(X_raw.median())

    # Clip outliers to the 1st and 99th percentile of each feature
    lower = X_raw.quantile(CLIP_QUANTILES[0])
    upper = X_raw.quantile(CLIP_QUANTILES[1])
    X_clipped = X_raw.clip(lower=lower, upper=upper, axis=1)

    scaler = StandardScaler()
    X = scaler.fit_transform(X_clipped.values)

    metadata = raw[["company_id", "name", "sector", "industry", "currency"]].copy()
    metadata["observation_date"] = observation_date
    metadata["imputed_features"] = gaps.apply(
        lambda r: ",".join(r.index[r]), axis=1
    )

    return X, metadata, feature_names, scaler, {"observation_date": observation_date}


def save_outputs(X, metadata, feature_names, failed, output=OUTPUT_DIR):
    """Save the scaled features and metadata in the same ticker order."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    features = pd.DataFrame(X, columns=feature_names)
    features.insert(0, "company_id", metadata["company_id"].to_numpy())
    features.to_csv(output / "sp500_X_scaled.csv", index=False)
    metadata.to_csv(output / "sp500_metadata.csv", index=False)
    failed.to_csv(output / "sp500_failed.csv", index=False)


def main(observation_date: str | None = None, output=OUTPUT_DIR):
    observation_date = observation_date or date.today().isoformat()

    tickers = get_sp500_tickers()
    print(f"S&P 500 constituents found: {len(tickers)}")

    raw, failed = fetch_company_info(tickers)
    print(f"Companies fetched: {len(raw)}, failed: {len(failed)}")

    X, metadata, feature_names, scaler, data_dates = build_feature_table(raw, observation_date)

    save_outputs(X, metadata, feature_names, failed, output)
    print(f"Saved to: {Path(output).resolve()}")

    counts = (
        metadata["imputed_features"]
        .dropna()
        .str.split(",")
        .explode()
        .replace("", np.nan)
        .value_counts()
    )
    print("Imputed count per feature:")
    print(counts)

    print("X shape:", X.shape)
    print("Features:", feature_names)
    return X, metadata, feature_names, scaler, data_dates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch and scale S&P 500 company data.")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    main(output=args.output)
