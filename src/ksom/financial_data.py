from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DICT_PATH = PROJECT_ROOT / "docs" / "data_dictionary.md"

# Companies in the main table (one row per company)
COMPANY_TICKERS = ["T", "BNS"]

# ETFs kept in a separate reference table, not in X
ETF_TICKERS = ["VOO", "SPY", "VDY"]

# Feature name -> (group, yfinance info key)
FEATURES = {
    "pe_trailing":        ("valuation",     "trailingPE"),
    "pb_ratio":           ("valuation",     "priceToBook"),
    "ev_ebitda":          ("valuation",     "enterpriseToEbitda"),
    "roe":                ("profitability", "returnOnEquity"),
    "profit_margin":      ("profitability", "profitMargins"),
    "revenue_growth":     ("growth",        "revenueGrowth"),
    "earnings_growth":    ("growth",        "earningsGrowth"),
    "debt_to_equity":     ("leverage",      "debtToEquity"),
    "beta":               ("risk",          "beta"),
}

METADATA_KEYS = {
    "sector": "sector",
    "industry": "industry",
    "currency": "currency",
}

# Outlier handling: clip each feature to these quantiles
CLIP_QUANTILES = (0.01, 0.99)


def fetch_company_info(tickers: list[str]) -> pd.DataFrame:
    """Pull the yfinance info dict for each ticker, one row per company."""
    rows = []
    for ticker in tickers:
        info = yf.Ticker(ticker).info
        row = {"company_id": ticker, "name": info.get("shortName")}
        for name, (_, key) in FEATURES.items():
            row[name] = info.get(key)
        for name, key in METADATA_KEYS.items():
            row[name] = info.get(key)
        rows.append(row)
    return pd.DataFrame(rows)


def check_duplicates(df: pd.DataFrame) -> None:
    dupes = df[df["company_id"].duplicated(keep=False)]
    if not dupes.empty:
        raise ValueError(f"Duplicate company IDs: {dupes['company_id'].tolist()}")


def build_feature_table(raw: pd.DataFrame, observation_date: str):
    """Return X, company metadata, feature names, scaler, and data dates.

    X is one row per company, scaled. Metadata and X stay row-aligned.
    """
    check_duplicates(raw)

    feature_names = list(FEATURES.keys())
    X_raw = raw[feature_names].astype(float)

    # Replace infinities (e.g., from negative denominators) with NaN
    X_raw = X_raw.replace([np.inf, -np.inf], np.nan)

    # Missing values: drop any feature missing for every company, then
    # report which company/feature pairs are still missing.
    all_missing = X_raw.columns[X_raw.isna().all()].tolist()
    if all_missing:
        print(f"Dropping features missing for all companies: {all_missing}")
        X_raw = X_raw.drop(columns=all_missing)
        feature_names = [f for f in feature_names if f not in all_missing]

    missing_report = X_raw.isna()
    if missing_report.values.any():
        print("Missing values (company, feature):")
        for cid, row in missing_report.iterrows():
            for feat in row[row].index:
                print(f"  {raw.loc[cid, 'company_id']}: {feat}")

    # Impute remaining NaNs with the column median (documented choice)
    X_raw = X_raw.fillna(X_raw.median())

    # Outliers: clip to the 1st and 99th percentile of each feature
    lower = X_raw.quantile(CLIP_QUANTILES[0])
    upper = X_raw.quantile(CLIP_QUANTILES[1])
    X_clipped = X_raw.clip(lower=lower, upper=upper, axis=1)

    # Scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X_clipped.values)

    metadata = raw[["company_id", "name", "sector", "industry", "currency"]].copy()
    metadata["observation_date"] = observation_date

    return X, metadata, feature_names, scaler, {"observation_date": observation_date}


def main(observation_date: str | None = None):
    observation_date = observation_date or date.today().isoformat()
    raw = fetch_company_info(COMPANY_TICKERS)
    X, metadata, feature_names, scaler, data_dates = build_feature_table(raw, observation_date)

    print("X shape:", X.shape)
    print("Features:", feature_names)
    print(metadata)
    return X, metadata, feature_names, scaler, data_dates


if __name__ == "__main__":
    main()