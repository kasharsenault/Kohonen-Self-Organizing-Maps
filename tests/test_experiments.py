"""Exercise the public commands and check their saved results together."""

import csv
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image


def run_command(module, output, *arguments):
    return subprocess.run(
        [sys.executable, "-B", "-m", module, "--output", str(output), *arguments],
        cwd=output.parent, capture_output=True, text=True, check=True,
    )


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_saved_map(path):
    with np.load(path) as saved:
        data = saved["data"]
        weights = saved["weights"]
        distances = np.linalg.norm(data[:, None, None, :] - weights, axis=-1)
        flat_distances = distances.reshape(len(data), -1)
        winners = np.argsort(flat_distances, axis=1, kind="stable")[:, :2]
        positions = saved["positions"].reshape(-1, 2)
        bmus = positions[winners[:, 0]]
        np.testing.assert_array_equal(saved["bmus"], bmus)
        qe = flat_distances.min(axis=1).mean()
        separation = np.abs(positions[winners[:, 0]] - positions[winners[:, 1]])
        te = np.mean(separation.sum(axis=1) != 1)
        occupancy = len(np.unique(bmus, axis=0))
        return float(qe), float(te), occupancy


def test_demo_command_saves_consistent_results(tmp_path):
    output = tmp_path / "demo"
    result = run_command("ksom.demo", output, "--samples", "12", "--epochs", "2",
                         "--rows", "2", "--cols", "3", "--seed", "42")
    assert "QE:" in result.stdout and "Final TE:" in result.stdout
    qe, te, _ = check_saved_map(output / "map.npz")
    history = read_csv(output / "history.csv")
    assert list(history[0]) == ["epoch", "learning_rate", "sigma",
                                "quantization_error", "topographic_error"]
    assert [int(row["epoch"]) for row in history] == [0, 1, 2]
    assert float(history[-1]["quantization_error"]) == pytest.approx(qe)
    assert float(history[-1]["topographic_error"]) == te
    assert float(history[-1]["learning_rate"]) == pytest.approx(0.05)
    assert float(history[-1]["sigma"]) == pytest.approx(0.5)
    with Image.open(output / "demo.png") as figure:
        figure.verify()


def test_validation_command_reports_saved_runs(tmp_path):
    output = tmp_path / "validation"
    run_command("ksom.validation", output, "--samples", "12", "--epochs", "2",
                "--rows", "2", "--cols", "3", "--seeds", "7", "42")
    runs = read_csv(output / "runs.csv")
    stability = read_csv(output / "stability.csv")
    assert len(runs) == 8
    assert len(stability) == 4
    assert list(runs[0]) == ["dataset", "seed", "initial_qe", "final_qe",
                             "final_te", "occupied_nodes"]
    datasets = {row["dataset"] for row in runs}
    assert datasets == {"separated_clusters", "overlapping_clusters",
                        "nonlinear_moons", "noisy_clusters"}
    for run in runs:
        prefix = output / f"{run['dataset']}_seed{run['seed']}"
        qe, te, occupancy = check_saved_map(prefix.with_suffix(".npz"))
        history = read_csv(prefix.with_suffix(".csv"))
        assert len(history) == 3
        assert float(run["initial_qe"]) == float(history[0]["quantization_error"])
        assert float(run["final_qe"]) == pytest.approx(qe)
        assert float(run["final_te"]) == te
        assert int(run["occupied_nodes"]) == occupancy
        assert float(history[-1]["quantization_error"]) == pytest.approx(qe)
        assert float(history[-1]["topographic_error"]) == te
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "12 observations per dataset; 2 x 3 grid; 2 epochs" in report
    assert "model/training seeds [7, 42]" in report
    for name in datasets:
        qe = [float(row["final_qe"]) for row in runs if row["dataset"] == name]
        assert f"{np.mean(qe):.5f} +/- {np.std(qe):.5f}" in report
        with np.load(output / f"{name}_seed7.npz") as first:
            with np.load(output / f"{name}_seed42.npz") as second:
                np.testing.assert_array_equal(first["data"], second["data"])
                np.testing.assert_array_equal(first["labels"], second["labels"])
        with Image.open(output / f"{name}_seed7.png") as figure:
            figure.verify()
