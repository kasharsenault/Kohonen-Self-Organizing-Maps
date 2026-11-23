# Mapping Financial Similarity Among S&P 500 Tickers

**Project team**

Maksym Symoni, Kasra Mohammadi Bidhendi, Joseph Kash Arsenault, and Jaden Soliven

## Abstract

We tested whether a Kohonen self-organizing map (SOM) could organize S&P 500 tickers by financial similarity. After validating the implementation on four synthetic datasets, we fit a 12×12 SOM to nine standardized features for 503 tickers from a November 2026 snapshot. The map reached a mean neighbourhood trustworthiness of 0.926 across three seeds, compared with 0.770 for two-component PCA on the same features. Among ticker pairs assigned to the same node in the reference run, 29.2% shared a sector, versus 11.3% across all labelled pairs. The map captured some sector structure and grouped tickers across sectors when they shared traits such as higher beta or leverage. These results describe one snapshot.

## 1. Introduction

Financial measures for the same company can tell different stories. Two firms may share similar growth and valuation but differ sharply in leverage. Our research question was whether a two-dimensional SOM could retain enough of those relationships to make a financial snapshot easier to explore.

A SOM represents observations using a grid of prototype vectors. For each observation, training finds the prototype with the smallest Euclidean distance and moves it and nearby prototypes toward that observation. The neighbourhood shrinks during training. This ties the fitted prototypes to a grid whose adjacencies can be inspected.

## 2. Data and methods

**Financial sample.** The saved snapshot is labelled November 15, 2026. It contains 503 unique S&P 500 tickers, including separate share classes, with Yahoo Finance measures for valuation, profitability, growth, leverage and beta. We filled missing entries with feature medians, clipped each feature at its 1st and 99th percentiles, and standardized the values. There were 190 imputed cells across 119 tickers. Sector labels were reserved for interpretation. [Feature definitions and sources](data_dictionary.md)

**Synthetic validation.** We used 600 observations per dataset and an 8×8 map for 40 epochs across seeds 7, 42, and 6767. All runs used a learning rate declining from 0.5 to 0.05 and a Gaussian radius declining from 4 to 0.5. [Validation design and figures](validation_findings.md)

**Parameter sweep and baselines.** We varied grid size, epochs, learning rate, and neighbourhood radius one at a time. We compared SOM with K-means at matched prototype counts and two-component PCA on the same financial matrix. We chose the 12×12 grid for the displayed map based on its financial-snapshot quantization error and trustworthiness. The reference map uses seed 7 and 40 epochs, with the same learning-rate and radius schedules as validation. [Comparison design and full results](comparison_findings.md)

**Evaluation.** Quantization error (QE) is the average Euclidean distance to the winning prototype. Topographic error (TE) is the percentage of observations whose two closest prototypes are not direct grid neighbours. Trustworthiness measures how well neighbours in the two-dimensional representation were also close in the original data. We report the mean and population standard deviation (SD) across the three seeds for the stochastic models. The financial analysis uses the same snapshot for fitting, model selection, and evaluation.

## 3. Results

**Synthetic validation.** QE fell in all 12 runs, but the remaining topology error depended on the dataset.

| Dataset | Initial mean QE | Final QE (mean ± SD) | Final mean TE |
| --- | ---: | ---: | ---: |
| Separated clusters | 0.05605 | 0.01819 ± 0.00008 | 14.1% |
| Overlapping clusters | 0.06004 | 0.03389 ± 0.00008 | 7.8% |
| Nonlinear moons | 0.06220 | 0.02593 ± 0.00014 | 24.3% |
| Noisy clusters | 0.06288 | 0.02620 ± 0.00026 | 11.7% |

![Learned maps and training diagnostics for separated clusters](../output/validation/separated_clusters_seed7.png)
![Learned maps and training diagnostics for overlapping clusters](../output/validation/overlapping_clusters_seed7.png)
![Learned maps and training diagnostics for nonlinear moons](../output/validation/nonlinear_moons_seed7.png)
![Learned maps and training diagnostics for noisy clusters](../output/validation/noisy_clusters_seed7.png)

*Figures 1-4. Synthetic validation at seed 7. The left panel of each figure shows the observations and learned grid. The right panel shows quantization and topographic errors by epoch.*

**Financial comparison.** The 12×12 SOM had the lowest mean QE and highest trustworthiness among the SOM settings tested. K-means achieved a lower QE at the same prototype count. PCA retained 41.4% of the original feature variance with two components.

| Model | QE (mean ± SD) | TE (mean ± SD) | Trustworthiness |
| --- | ---: | ---: | ---: |
| SOM, 8×8 | 1.144 ± 0.008 | 22.6% ± 0.1 pp | 0.906 ± 0.007 |
| SOM, 12×12 | 0.940 ± 0.009 | 19.0% ± 1.6 pp | 0.926 ± 0.001 |
| K-means, 144 centroids | 0.568 ± 0.001 | N/A | Not measured |
| PCA, two components | N/A | N/A | 0.770 |

Topographic error requires a grid, so it only applies to SOM here. PCA has no prototypes for quantization error. The experiment measured trustworthiness for SOM and PCA.

![Financial model comparison for quantization error and neighbourhood trustworthiness](../output/comparison/sp500/comparison.png)

*Figure 5. Financial model comparison. Error bars show one seed standard deviation for SOM and K-means. PCA is deterministic in this experiment.*

![Financial SOM hit map and feature weights](../output/analysis/financial_map.png)

*Figure 6. Financial SOM for seed 7. The hit map shows ticker counts per node. The other panels show prototype weights in standardized units. All panels use the same zero-based grid.*

The reference run occupied 133 of 144 nodes. Of 934 unordered pairs that landed on the same node and had sector labels, 273 shared a sector (29.2%). Across all 125,751 pairs among the same 502 labelled tickers, 14,254 shared a sector (11.3%). Eight regulated electric utilities shared node (2, 1). Node (3, 11) grouped APP, NVDA, STX, and WDC, all with scaled beta above 2.5, across technology and communication services. [Ticker assignments](../output/analysis/assignments.csv)

## 4. Discussion

The results support using the SOM to explore financial similarity. Same-node pairs were more likely to share a sector, and the beta example shows why the map can also group tickers across sectors. The comparisons reveal a trade-off. K-means fit individual prototypes more closely, while the 12×12 SOM offered a grid and preserved more input neighbourhoods than the two-component PCA embedding on this snapshot.

The comparison is descriptive. Pairs can share tickers, and separate share classes can represent the same company. Three seeds show how the metrics varied with initialization and training order on the same data. They do not measure uncertainty across time periods. Imputation and clipping can also create apparent similarities. For example, the three tickers at node (11, 0) share the maximum clipped debt-to-equity value. A second reporting period and a matched treatment of share classes would help test whether these patterns persist.

## 5. Supplementary results

**Interactive map.** The [offline explorer](../output/analysis/explorer.html) lets readers inspect ticker assignments and standardized features by node.

![Interactive SOM explorer showing NVDA and its selected node](../output/analysis/explorer-preview.png)

*Figure 7. Browser screenshot of the offline explorer. The selected node (3, 11) contains APP, NVDA, STX, and WDC. The panel shows NVDA's nine standardized inputs.*

**Market regimes.** The regime analysis classified 753 held-out SPY windows, with 108 days assigned to the high-volatility node. The dashed line separates the fitting period from the held-out windows.

![Timeline of rolling SPY market regimes](../output/regimes/timeline.png)

*Figure 8. Regime assignments from 2019 to 2024, based on rolling return, volatility, and drawdown features.*

**Performance.** Batched scoring ran 1.35× as fast as the baseline on the 12×12 financial case with matching weights and assignments. It used more memory and was slower at 24×24.

![Baseline and batched SOM training time and peak traced memory](../output/performance/benchmark.png)

*Figure 9. Median training time from three runs and peak memory from a separate traced run. [Runtime and memory](extensions.md#runtime-and-memory)*

## Reproducibility

From the repository root, in a Python virtual environment:

```bash
python -m pip install -r requirements-reproduce.txt -e ".[market,comparison]"
python -m ksom.validation
python -m ksom.comparison
python -m ksom.comparison --financial-data data/sp500_X_scaled.csv
python -m ksom.financial_analysis
```

The [feature matrix](../data/sp500_X_scaled.csv), [ticker metadata](../data/sp500_metadata.csv), [validation runs](../output/validation/runs.csv), and [financial comparison summary](../output/comparison/sp500/summary.csv) are included. Use the saved snapshot for reproduction because a fresh download can return different values.
