import numpy as np
import pytest
from ksom.visualization import hit_map, component_planes, save_visualizations

# 2x3 map, 2 features: non-square so a row/col mix-up cannot hide
W = np.array([[[0, 0], [10, 0], [20, 0]],
              [[0, 10], [10, 10], [20, 10]]], dtype=float)

def test_hit_map_sums_to_n_and_has_right_orientation(make_som):
    som = make_som(W)
    X = np.array([[0, 1], [1, 0], [19, 9], [11, 11], [19, 11]], dtype=float)
    counts = hit_map(som, X)
    assert counts.shape == (2, 3)
    assert counts.sum() == len(X)
    assert counts.tolist() == [[2, 0, 0],
                               [0, 1, 2]]


def test_component_planes_use_correct_name_and_orientation(make_som):
    planes = component_planes(make_som(W), ["x", "y"])
    assert list(planes) == ["x", "y"]
    assert planes["x"].tolist() == [[0, 10, 20], [0, 10, 20]]
    assert planes["y"].tolist() == [[0, 0, 0], [10, 10, 10]]


def test_wrong_number_of_feature_names(make_som):
    with pytest.raises(ValueError):
        component_planes(make_som(W), ["only_one"])


def test_duplicate_feature_names(make_som):
    with pytest.raises(ValueError):
        component_planes(make_som(W), ["x", "x"])


def test_files_are_written(make_som, tmp_path):
    som = make_som(W)
    X = np.array([[0, 1], [19, 9]], dtype=float)
    paths = save_visualizations(som, X, ["price", "volume (usd)"], tmp_path,
                                units="scaled", settings={"epochs": 5, "seed": 42})
    names = sorted(p.name for p in paths)
    assert names == ["component_price.png", "component_volume_usd.png", "hits.png"]
    for p in paths:
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_bad_units(make_som, tmp_path):
    with pytest.raises(ValueError):
        save_visualizations(make_som(W), np.zeros((1, 2)), ["a", "b"],
                            tmp_path, units="normalised")