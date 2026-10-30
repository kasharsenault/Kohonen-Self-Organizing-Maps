# S02 - Market-regime study

Reserved for studying how market patterns change over time. No regime study has
been implemented.

Planned work includes defining rolling-window financial features, preparing
observations, training the map, and examining regime transitions and stability.
Record the window definition, feature formulas, preprocessing, dates, seeds,
and interpretation rules with each experiment.

The current [daily-return loader](../../src/ksom/market_data.py) is a starting
point for time-series inputs; it does not yet build rolling-window features or
identify market regimes.
