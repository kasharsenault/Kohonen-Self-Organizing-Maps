# Kohonen Self-Organizing Maps

A NumPy SOM implementation with synthetic-data experiments, map visualizations,
and Phase 3 validation across four datasets and three training seeds.

## Run

Requires Python 3.10 or newer. From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ksom.demo
.\.venv\Scripts\python.exe -m ksom.validation
```

On macOS/Linux, create the environment with `python3 -m venv .venv` and use
`.venv/bin/python` for the remaining commands.

## Results

- [Theory notes](docs/theory.md)
- [Validation findings and figures](docs/validation_findings.md)
- [Validation results report](output/validation/report.md)
- `output/demo/demo.png`: learned grid and training errors for the demo.
- `output/validation/`: figures, CSV metrics, training histories, and saved maps
  for the 12 validation runs.

The demo and validation commands regenerate their outputs. The versions used for
these results are in `requirements-reproduce.txt` (Python 3.12.14).

Reusable code is in `src/ksom/` and tests are in `tests/`.
Parameter sensitivity and financial-data experiments remain future work.
