 # Data dictionary: T13 financial feature table

## Source and universe
- Source: Yahoo Finance via yfinance (`yf.Ticker(...).info`). The script gets the S&P 500 ticker list from Wikipedia and converts dots in ticker symbols to dashes for Yahoo Finance.
- The saved snapshot contains 503 unique tickers and nine scaled features. Each row represents a ticker, so a company with multiple share classes can appear more than once.
- The observation date in the saved metadata is 2026-11-15. This is a snapshot label. The underlying ratios can refer to different reporting periods.

## Features
| Feature | Group | yfinance field | Definition | Unit | Data date | Missing-value rule | Outlier rule | Scaling |
|---|---|---|---|---|---|---|---|---|
| pe_trailing | valuation | trailingPE | Price divided by trailing 12-month EPS | ratio | observation date | median imputation if missing | clip to 1st/99th percentile | StandardScaler |
| pb_ratio | valuation | priceToBook | Price divided by book value per share | ratio | observation date | median imputation if missing | clip to 1st/99th percentile | StandardScaler |
| ev_ebitda | valuation | enterpriseToEbitda | Enterprise value divided by EBITDA | ratio | observation date | median imputation if missing | clip to 1st/99th percentile | StandardScaler |
| roe | profitability | returnOnEquity | Net income divided by shareholder equity | fraction | observation date | median imputation if missing | clip to 1st/99th percentile | StandardScaler |
| profit_margin | profitability | profitMargins | Net income divided by revenue | fraction | observation date | median imputation if missing | clip to 1st/99th percentile | StandardScaler |
| revenue_growth | growth | revenueGrowth | Year-over-year revenue growth | fraction | observation date | median imputation if missing | clip to 1st/99th percentile | StandardScaler |
| earnings_growth | growth | earningsGrowth | Year-over-year earnings growth | fraction | observation date | median imputation if missing | clip to 1st/99th percentile | StandardScaler |
| debt_to_equity | leverage | debtToEquity | Total debt divided by shareholder equity (Yahoo reports this as a percentage) | percent | observation date | median imputation if missing | clip to 1st/99th percentile | StandardScaler |
| beta | risk | beta | Sensitivity of the stock's returns to the market | ratio | observation date | median imputation if missing | clip to 1st/99th percentile | StandardScaler |

## Metadata (not features)
- company_id: ticker symbol, used as the row key. Unique per row.
- name: company short name from yfinance.
- sector, industry, currency: kept for interpretation, not used in X.
- observation_date: the date attached to every row.
- imputed_features: comma-separated names of features filled for that ticker.

## Missing values, outliers, and scaling
- In the saved snapshot, 119 tickers have at least one imputed feature (190 cells total). Debt-to-equity has the most gaps (55), followed by earnings growth (38) and ROE (35).
- Features missing for more than half the fetched tickers are dropped. All nine features are present in the saved snapshot.
- Median imputation fills remaining gaps. Infinite values are treated as missing.
- Outliers: each feature is clipped to its 1st and 99th percentile after imputation.
- Scaling: StandardScaler, fit on the feature table, subtracts the mean and divides by the standard deviation.

## Limitations
- yfinance fields and index membership can change. A fresh download does not reproduce the historical snapshot. Use the saved feature and metadata files to reproduce experiments on that snapshot.
- Preprocessing was fitted across the full table for exploratory analysis. For held-out evaluation, fit preprocessing on the training data only.
- Ratio definitions follow Yahoo's calculations, which may differ from textbook definitions.

## Files and refresh command

[Scaled features](../data/sp500_X_scaled.csv) and [metadata](../data/sp500_metadata.csv) have matching ticker order. Use the nine numeric feature columns for training and join to metadata by `company_id` for interpretation.

```text
python -m pip install -e ".[market]"
python -m ksom.financial_data --output data/refresh
```

The refresh writes the feature and metadata CSVs plus `sp500_failed.csv` (tickers that could not be fetched and the reason). Writing to `data/refresh` keeps the included snapshot available for comparisons.
