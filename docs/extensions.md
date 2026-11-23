# Additional analyses

## Interactive map

Open [the explorer](../output/analysis/explorer.html) in a browser. Click a node to see its tickers, or search by ticker or company name. Expand a ticker to see its nine standardized features. The page runs offline and uses the T14 assignments.

## Market regimes

We mapped rolling windows of [SPY adjusted daily prices from Yahoo Finance](https://finance.yahoo.com/quote/SPY/history/) from 2019 through 2024. The inputs were 20-day compounded return, 20-day annualized volatility, and drawdown from the 60-day high. Scaling and the 2×2 SOM were fitted on 697 windows ending before 2022. The final 753 windows were assigned to the frozen map.

![SPY regime timeline with the held-out period marked](../output/regimes/timeline.png)

| Node | 20-day return | Annualized volatility | Drawdown | Held-out days |
| --- | ---: | ---: | ---: | ---: |
| 0 · Calm gains | +2.96% | 11.21% | −0.59% | 285 |
| 1 · Faster gains | +4.37% | 19.15% | −2.02% | 117 |
| 2 · Flat to down | −0.24% | 17.92% | −2.94% | 243 |
| 3 · High volatility and drawdown | −1.45% | 40.15% | −11.92% | 108 |

These values describe the learned prototypes. Node 3 captured all 22 trading days in March 2020 (training data) and 108 days in 2022 (held-out data). Of 752 held-out transitions, 680 stayed at the same node (90.4%). The most common switch was **calm gains → flat to down** (16 times). Adjacent windows share most of their inputs, which contributes to persistence. These assignments describe past market conditions.

[Daily assignments](../output/regimes/regimes.csv) · [Regime profiles](../output/regimes/profiles.csv) · [Transitions](../output/regimes/transitions.csv)

## Runtime and memory

The optional `BatchedSOM` computes distances for up to 64 samples at a time during scoring. The benchmark includes full training, with the same eight epochs, seed, and online weight updates for each implementation. Final weights, ticker assignments, and metric history matched the baseline in every case.

| Run | Baseline | Batched | Speedup | Peak traced memory, baseline / batched |
| --- | ---: | ---: | ---: | ---: |
| 300 synthetic points, 8×8 | 108 ms | 82 ms | 1.31× | 21 / 266 KiB |
| 503 tickers, 12×12 | 255 ms | 188 ms | 1.35× | 58 / 1,606 KiB |
| 503 tickers, 24×24 | 447 ms | 488 ms | 0.92× | 189 / 6,395 KiB |

Times are medians of three local runs. A separate run measured peak allocations with `tracemalloc`. The larger distance arrays cost more memory and erased the speed benefit at 24×24. [Benchmark CSV](../output/performance/benchmark.csv)

## Reproduce

From the project folder, using the project environment:

```text
python -m pip install -e ".[market]"
python -m ksom.financial_analysis
python -m ksom.interactive_map
python -m ksom.market_regimes
python -m ksom.performance
```

The market command downloads historical SPY prices. To reuse a local series, pass a CSV with `date` and `return` columns in decimal units. The benchmark uses the saved company snapshot and generated synthetic points.
