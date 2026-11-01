"""T08: hit map and component planes for a trained SOM."""

import re
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

UNITS = ("scaled", "original")


def hit_map(model, data):
    """BMU count per node, shape (rows, cols). The counts sum to len(data)."""
    coords = model.transform(data)                       # (n, 2) of (row, col)
    counts = np.zeros((model.rows, model.cols), dtype=int)
    np.add.at(counts, (coords[:, 0], coords[:, 1]), 1)
    return counts


def component_planes(model, feature_names):
    """Return {feature name: (rows, cols) plane}, in the same orientation as the grid."""
    names = list(feature_names)
    if len(names) != model.input_dim:
        raise ValueError(f"need {model.input_dim} feature names, got {len(names)}")
    if len(set(names)) != len(names):
        raise ValueError("feature names must be unique")
    return {name: model.weights[:, :, k].copy() for k, name in enumerate(names)}


def _settings_text(settings):
    if not settings:
        return ""
    if isinstance(settings, dict):
        return ", ".join(f"{k}={v}" for k, v in settings.items())
    return str(settings)


def _safe_name(name):
    return re.sub(r"[^\w.-]+", "_", str(name)).strip("_") or "feature"


def _save_grid(grid, title, subtitle, colorbar_label, path):
    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    image = ax.imshow(grid, origin="upper", cmap="viridis")   # row 0 at the top, always
    ax.set_xlabel("grid column")
    ax.set_ylabel("grid row")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"{title}\n{subtitle}", fontsize=9)
    fig.colorbar(image, ax=ax, label=colorbar_label)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def save_visualizations(model, data, feature_names, out_dir,
                        units="scaled", settings=None):
    """Write hits.png and component_<feature>.png into out_dir; return the paths."""
    if units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}")
    counts = hit_map(model, data)
    planes = component_planes(model, feature_names)
    safe = [_safe_name(n) for n in planes]
    if len(set(safe)) != len(safe):
        raise ValueError("feature names collide after cleaning for filenames")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run = _settings_text(settings)

    paths = [out / "hits.png"]
    _save_grid(counts, "Hit map", run, "observations per node", paths[0])
    for (name, plane), fname in zip(planes.items(), safe):
        path = out / f"component_{fname}.png"
        _save_grid(plane, f"Component plane: {name}", f"{units} units | {run}",
                   f"{name} ({units})", path)
        paths.append(path)
    return paths