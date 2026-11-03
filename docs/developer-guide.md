# Running KSOM

## On this computer

The latest version is unpacked in `C:\Users\Maksym\Documents\Github projects\KSOM`.
The Python environment is already installed. Open this folder in VS Code, then
choose **Terminal > New Terminal**.

Run the demo:

```powershell
.\.venv\Scripts\python.exe -m ksom.demo
```

Open [demo.png](../output/demo/demo.png) to see the learned map and error curves.
The model starts with random node weights, finds the closest node to each data
point, and moves that node and its neighbours towards the point. Repeating this
organizes the grid around the data.

To run the full Phase 3 validation again:

```powershell
.\.venv\Scripts\python.exe -m ksom.validation
```

To run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Read the reports

- [Validation findings](validation_findings.md): the written explanation.
- [Validation report](../output/validation/report.md): settings and result summary.
- [Verification checks](../output/validation/checks.txt): what was checked.
- `output/validation/*.png`: learned maps and error curves for the four datasets.
- `output/validation/runs.csv`: numerical results; open in Excel if preferred.

In VS Code, open a `.md` report and press **Ctrl+Shift+V** for a formatted preview.
The figures and reports are already included, so you can read them without rerunning.

## First-time setup on another computer

Use Python 3.10 or newer. Run these commands from the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

On macOS/Linux, use `python3` to create the environment and `.venv/bin/python`
for the remaining commands.

The demo creates `output/demo/` with a figure, training history, and map arrays.
Validation creates `output/validation/` with errors and stability results for
four datasets and three seeds. The Phase 3 validation results are included in
`output/validation/`; running the command again regenerates them.

For Phase 3, read [the findings](validation_findings.md) alongside the
[generated report](../output/validation/report.md). The same folder contains
`runs.csv` (12 runs), `stability.csv` (seed comparisons), four learned-map figures,
and each run's training history and saved arrays.

## Files

- `src/ksom/`: the team's Python code, kept in its original location.
- `tests/`: the original team tests and added SOM/integration checks.
- [theory.md](theory.md): T01 concepts and equations.
- [validation_findings.md](validation_findings.md): T11 reference results and limits.
- `setup.py`: package installation and optional dependencies.
- `requirements-reproduce.txt`: versions used for the reference runs (Python 3.12.14).

T04, T06, and T07 are in `src/ksom/som.py`. T10 is in `demo.py`, and T11 is in
`validation.py`. Future tasks can add folders when they have files to store.

`src/ksom/visualization.py` provides hit maps and component planes. The training
and visualization tests use the shared `make_som` fixture in `tests/conftest.py`.

For the optional market-data loader, install with `pip install -e ".[market]"`.
To reproduce the reference dependency versions, use
`pip install -r requirements-reproduce.txt -e .`.
