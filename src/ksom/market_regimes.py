import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.preprocessing import StandardScaler

from .market_data import load_market_data
from .som import SOM


def run_regimes(returns, output):
    returns = returns.sort_index()
    if not returns.index.is_unique:
        raise ValueError("Return dates must be unique")
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("Returns must be finite and greater than -1")

    prices = (1 + returns).cumprod()
    windows = pd.DataFrame({
        "return_20d": np.expm1(np.log1p(returns).rolling(20).sum()),
        "volatility_20d": returns.rolling(20).std() * np.sqrt(252),
        "drawdown_60d": prices / prices.rolling(60).max() - 1,
    }).dropna()
    train = windows.loc[windows.index < "2022-01-01"]
    test = windows.loc[windows.index >= "2022-01-01"]
    if train.empty or test.empty:
        raise ValueError("Need complete windows before and after January 1, 2022")

    scaler = StandardScaler().fit(train)
    model = SOM(2, 2, train.shape[1], seed=7).fit(scaler.transform(train), epochs=40, seed=7)
    bmus = model.transform(scaler.transform(windows))
    regimes = pd.Series(bmus[:, 0] * 2 + bmus[:, 1], index=windows.index, name="regime")
    test_regimes = regimes.loc[test.index]
    profiles = pd.DataFrame(scaler.inverse_transform(model.weights.reshape(4, -1)),
                            index=pd.RangeIndex(4, name="regime"), columns=windows.columns)
    profiles["test_days"] = test_regimes.value_counts().reindex(profiles.index, fill_value=0)
    transitions = pd.crosstab(test_regimes.shift(), test_regimes).reindex(
        index=range(4), columns=range(4), fill_value=0).rename_axis(
            index="from_regime", columns="to_regime")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    regimes.to_csv(output / "regimes.csv", index_label="date")
    profiles.to_csv(output / "profiles.csv")
    transitions.to_csv(output / "transitions.csv")

    figure = Figure(figsize=(10, 3.3), layout="constrained")
    ax = figure.subplots()
    for regime, group in regimes.groupby(regimes):
        ax.scatter(group.index, group, s=9, label=f"Regime {regime}")
    ax.axvline(test.index[0], color="0.35", linestyle="--", label="Held-out period starts")
    ax.set(title="SPY rolling market regimes", xlabel="Window end date",
           ylabel="SOM node", yticks=profiles.index)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    figure.savefig(output / "timeline.png", dpi=150)
    print(f"Mapped {len(train)} training and {len(test)} held-out windows")
    print(profiles)
    print(transitions)


def main():
    parser = argparse.ArgumentParser(description="Map rolling market returns to SOM regimes.")
    parser.add_argument("returns", nargs="?", type=Path,
                        help="CSV with date and decimal return columns (default: download SPY)")
    parser.add_argument("--output", type=Path, default=Path("output/regimes"))
    args = parser.parse_args()
    if args.returns is None:
        market = load_market_data("SPY", "2019-01-01", "2025-01-01")
        returns = pd.Series(market["returns"][:, 0], index=pd.to_datetime(market["dates"]))
    else:
        returns = pd.read_csv(args.returns, index_col="date")["return"]
        returns.index = pd.to_datetime(returns.index)
    run_regimes(returns, args.output)


if __name__ == "__main__":
    main()
