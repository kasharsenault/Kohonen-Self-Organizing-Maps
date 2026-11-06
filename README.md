# Kohonen Self-Organizing Maps

SOM training and validation on four datasets, with three seeds each.
All 86 tests pass. Training error decreased in all 12 validation runs.

[Report](docs/validation_findings.md) · [Results](output/validation/report.md)

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m ksom.validation
.\.venv\Scripts\python.exe -m pytest -q
```

## Results

![Separated clusters](output/validation/separated_clusters_seed7.png)
![Overlapping clusters](output/validation/overlapping_clusters_seed7.png)
![Nonlinear moons](output/validation/nonlinear_moons_seed7.png)
![Noisy clusters](output/validation/noisy_clusters_seed7.png)
