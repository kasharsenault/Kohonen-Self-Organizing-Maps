 # Data dictionary: T13 financial feature table

## Source and universe
- Source: Yahoo Finance via yfinance (`yf.Ticker(...).info`), pulled on the date the script was run.
- Usage terms: Yahoo Finance data is for personal and educational use; check Yahoo's terms and your course's policy before redistribution. TODO: confirm with PM.
- Company universe: T (AT&T), BNS (Bank of Nova Scotia). One row per company.
- Excluded: VOO, SPY, VDY (ETFs, not companies). Kept out of the feature table; TODO: confirm with PM whether they belong in a separate reference table.
- Common observation date: the run date passed to `main()`. yfinance returns current snapshot values for most fields, so this is the date the values reflect, not a historical date. TODO: record the actual date you ran it.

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

TODO: replace the definitions and units with what your PM or course materials specify, and check the units against the actual printed values (for example, whether `debtToEquity` is a percent).

## Metadata (not features)
- company_id: ticker symbol, used as the row key. Unique per row.
- name: company short name from yfinance.
- sector, industry, currency: kept for interpretation, not used in X.
- observation_date: the date attached to every row.

## Missing values, outliers, and scaling
- Missing values: the script prints every (company, feature) pair that is missing. Record those pairs here. TODO: list them from your run.
- Features missing for all companies are dropped. TODO: note any dropped features.
- Median imputation fills remaining gaps. With two companies, the median equals the average of the two values, so imputed values are heavily influenced by the other company.
- Infinite values are converted to missing before imputation.
- Outliers: each feature is clipped to its 1st and 99th percentile. With two rows, clipping has little effect.
- Scaling: StandardScaler, fit on the feature table, subtracts the mean and divides by the standard deviation.

## Limitations
- Only two companies, so means, medians, and scaled values are not statistically meaningful.
- yfinance fields are snapshots and can change or be missing without notice.
- Ratio definitions follow Yahoo's calculations, which may differ from textbook definitions.

## Decisions
- Universe: T and BNS only. ETFs excluded from X. TODO: PM confirmation.
- Observation date: run date. TODO: PM confirmation.
- Imputation: column median. Clipping: 1st/99th percentile. Scaling: StandardScaler.