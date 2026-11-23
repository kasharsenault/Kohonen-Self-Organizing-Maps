from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.manifold import trustworthiness

from .som import SOM
from .visualization import component_planes, hit_map


def main():
    data_dir = Path("data")
    features = pd.read_csv(data_dir / "sp500_X_scaled.csv", index_col="company_id")
    metadata = pd.read_csv(data_dir / "sp500_metadata.csv", index_col="company_id")
    if not features.index.is_unique or not metadata.index.is_unique:
        raise ValueError("Ticker IDs must be unique")
    if set(features.index) != set(metadata.index):
        raise ValueError("Feature and metadata tables must have the same tickers")

    data = features.to_numpy()
    model = SOM(12, 12, data.shape[1], seed=7)
    model.fit(data, epochs=40, sigma=4.0, seed=7)
    bmus = model.transform(data)
    hits = hit_map(model, data)
    assignments = metadata.loc[features.index, ["name", "sector", "industry"]].copy()
    assignments[["row", "col"]] = bmus

    output = Path("output/analysis")
    output.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(output / "assignments.csv")

    planes = component_planes(model, features.columns)
    figure = Figure(figsize=(9, 7), layout="constrained")
    panels = [("Tickers per node", hits, "viridis")]
    panels.extend((title, planes[feature], "RdBu_r") for feature, title in (
        ("profit_margin", "Profit margin"), ("debt_to_equity", "Debt-to-equity"),
        ("beta", "Beta"),
    ))
    for ax, (title, values, cmap) in zip(figure.subplots(2, 2).flat, panels):
        limits = {} if cmap == "viridis" else {
            "vmin": -np.abs(values).max(), "vmax": np.abs(values).max()
        }
        image = ax.imshow(values, origin="upper", cmap=cmap, **limits)
        ax.set(title=title, xlabel="Grid column", ylabel="Grid row")
        figure.colorbar(image, ax=ax, label="Tickers" if cmap == "viridis" else "Scaled weight")
    figure.savefig(output / "financial_map.png", dpi=160)

    sectors = pd.crosstab([assignments["row"], assignments["col"]], assignments["sector"])
    node_counts = sectors.sum(axis=1)
    sector_counts = sectors.sum(axis=0)
    known = sector_counts.sum()
    same_node = (node_counts * (node_counts - 1)).sum()
    same_sector = (sectors * (sectors - 1)).to_numpy().sum()

    print(f"Tickers: {len(data)}, occupied nodes: {np.count_nonzero(hits)}/{hits.size}")
    print(f"QE: {model.history_[-1]['quantization_error']:.5f}")
    print(f"TE: {model.history_[-1]['topographic_error']:.5f}")
    print(f"Trustworthiness: {trustworthiness(data, bmus, n_neighbors=10):.5f}")
    if same_node:
        overall = (sector_counts * (sector_counts - 1)).sum() / (known * (known - 1))
        print(f"Same sector: {same_sector / same_node:.1%} within nodes, {overall:.1%} overall")


if __name__ == "__main__":
    main()
