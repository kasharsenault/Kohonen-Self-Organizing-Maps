# Kohonen Self-Organizing Maps

This project uses a self-organizing map to group S&P 500 tickers by financial similarity. We tested the model on four synthetic datasets, then mapped 503 tickers using nine financial features.

[Final report (Google Docs)](https://docs.google.com/document/d/1XVB16veTSBwSRfeLkax28xa8HZIRJahS7HysBEGQVKE/edit?usp=sharing) · [Final report (Markdown)](docs/final_analysis.md) · [Validation results](output/validation/report.md) · [Model comparisons](docs/comparison_findings.md) · [Ticker assignments](output/analysis/assignments.csv) · [Additional analyses](docs/extensions.md)

## Run

From the project folder in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,market,comparison]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ksom.validation
.\.venv\Scripts\python.exe -m ksom.financial_analysis
.\.venv\Scripts\python.exe -m ksom.interactive_map
```

Open [explorer.html](output/analysis/explorer.html) in a browser to use the map offline.

## Results

**Synthetic validation.** Quantization error fell in all 12 runs. The plots show the learned grids and how errors changed during training.

![Separated clusters and training errors](output/validation/separated_clusters_seed7.png)
![Overlapping clusters and training errors](output/validation/overlapping_clusters_seed7.png)
![Nonlinear moons and training errors](output/validation/nonlinear_moons_seed7.png)
![Noisy clusters and training errors](output/validation/noisy_clusters_seed7.png)

**Financial map.** The reference run used 133 of 144 nodes. Tickers on the same node shared a sector 29.2% of the time, compared with 11.3% across all pairs with known sectors.

![Financial SOM hit map and feature weights](output/analysis/financial_map.png)

**Interactive explorer.** The screenshot shows the node that contains NVDA with its nine standardized features open.

![Interactive SOM explorer showing the selected node and NVDA feature values](output/analysis/explorer-preview.png)

## Project team

Maksym Symoni, Kasra Mohammadi Bidhendi, Joseph Kash Arsenault, and Jaden Soliven
