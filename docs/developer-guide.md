# Running KSOM

Use Python 3.10 or newer. Run these commands from the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ksom.demo
.\.venv\Scripts\python.exe -m ksom.validation
```

On macOS/Linux, use `python3` to create the environment and `.venv/bin/python`
for the remaining commands.

The demo creates `output/demo/` with a figure, training history, and map arrays.
Validation creates `output/validation/` with errors and stability results for
four datasets and three seeds. These folders are generated when needed.

## Files

- `src/ksom/`: the team's Python code, kept in its original location.
- `tests/`: the original team tests and added SOM/integration checks.
- [theory.md](theory.md): T01 concepts and equations.
- [validation_findings.md](validation_findings.md): T11 reference results and limits.
- `setup.py`: package installation and optional dependencies.
- `requirements-reproduce.txt`: versions used for the reference runs (Python 3.12.14).

T04, T06, and T07 are in `src/ksom/som.py`. T10 is in `demo.py`, and T11 is in
`validation.py`. Future tasks can add folders when they have files to store.

The original T08 `visualization.py` is unfinished and has a syntax error; the
working demo does not import it. The teammate's three empty test files are kept
unchanged.

For the optional market-data loader, install with `pip install -e ".[market]"`.
To reproduce the reference dependency versions, use
`pip install -r requirements-reproduce.txt -e .`.
