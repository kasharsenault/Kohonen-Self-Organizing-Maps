"""Regression checks for Tac100's equations and integration boundary."""

import numpy as np
import pytest

from ksom.som import SOM, exponential_decay
from ksom.validation import grid_distance_correlation


def test_distances_bmu_and_row_major_ties():
    model = SOM(2, 2, 2)
    model.weights[:] = [[[0, 0], [3, 4]], [[0, 0], [6, 8]]]
    np.testing.assert_allclose(model.distances([0, 0]), [[0, 5], [0, 10]])
    assert model.bmu([0, 0]) == (0, 0)
    np.testing.assert_array_equal(model.transform([[3, 4], [6, 8]]), [[0, 1], [1, 1]])


def test_update_matches_hand_calculation_and_gaussian_adapter():
    model = SOM(1, 2, 1)
    model.weights[:] = [[[0.0], [1.0]]]
    assert model.update([0.2], learning_rate=0.5, sigma=1.0) == (0, 0)
    np.testing.assert_allclose(model.weights.ravel(), [0.1, 1 - 0.4 * np.exp(-0.5)])


def test_topographic_error_uses_four_neighbours():
    model = SOM(2, 2, 1)
    model.weights[:] = [[[0], [10]], [[20], [0.1]]]
    assert model.topographic_error([[0]]) == 1
    model.weights[:] = [[[0], [0.1]], [[20], [10]]]
    assert model.topographic_error([[0]]) == 0
    assert model.quantization_error([[0.2]]) == pytest.approx(0.1)
    assert np.isnan(SOM(1, 1, 1).topographic_error([[0]]))


def test_schedule_endpoints_and_single_update():
    assert exponential_decay(0.5, 0.05, 0, 10) == pytest.approx(0.5)
    assert exponential_decay(0.5, 0.05, 9, 10) == pytest.approx(0.05)
    assert exponential_decay(0.5, 0.05, 1, 3) == pytest.approx(np.sqrt(0.025))
    assert exponential_decay(0.5, 0.05, 0, 1) == pytest.approx(0.5)


@pytest.mark.parametrize("arguments, exception", [
    ((0, 0.05, 0, 10), ValueError),
    ((0.5, np.nan, 0, 10), ValueError),
    ((0.5, 0.05, 0, 0), ValueError),
    ((0.5, 0.05, 0, True), TypeError),
    ((0.5, 0.05, True, 10), TypeError),
    ((0.5, 0.05, -1, 10), ValueError),
    ((0.5, 0.05, 10, 10), ValueError),
])
def test_public_schedule_preserves_input_validation(arguments, exception):
    with pytest.raises(exception):
        exponential_decay(*arguments)


def test_training_repeatability_and_error_reduction():
    rng = np.random.default_rng(12)
    data = np.vstack([rng.normal(c, 0.02, (20, 2)) for c in (0.2, 0.8)])
    first = SOM(3, 3, 2, seed=4)
    before = first.quantization_error(data)
    first.fit(data, epochs=10, seed=5)
    second = SOM(3, 3, 2, seed=4).fit(data, epochs=10, seed=5)
    np.testing.assert_array_equal(first.weights, second.weights)
    assert first.history_ == second.history_
    assert first.quantization_error(data) < before
    assert len(first.history_) == 11
    assert first.history_[-1]["learning_rate"] == pytest.approx(0.05)
    assert first.history_[-1]["sigma"] == pytest.approx(0.5)
    assert np.isfinite(first.weights).all()
    assert np.all((0 <= first.weights) & (first.weights <= 1))


def test_one_sample_one_update_training():
    model = SOM(1, 1, 1)
    model.weights[:] = 0
    model.fit([[1]], epochs=1, shuffle=False)
    assert model.weights.item() == pytest.approx(0.5)


@pytest.mark.parametrize("data", [[], [[1, 2, 3]], [[np.nan, 0]], [[np.inf, 1]]])
def test_invalid_data_rejected_without_mutation(data):
    model = SOM(2, 2, 2)
    original = model.weights.copy()
    with pytest.raises(ValueError):
        model.fit(data)
    np.testing.assert_array_equal(model.weights, original)


@pytest.mark.parametrize("kwargs", [{"epochs": 0}, {"epochs": True},
    {"learning_rate": 1.1}, {"sigma": np.nan}, {"final_sigma": 0},
    {"final_learning_rate": 0.8}, {"final_sigma": 3}])
def test_invalid_training_settings_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        SOM(2, 2, 2).fit([[0, 0]], **kwargs)


def test_stability_ignores_reflections_and_handles_collapsed_map():
    bmus = np.array([[0, 0], [1, 0], [2, 2], [0, 2]])
    assert grid_distance_correlation(bmus, 2 - bmus) == pytest.approx(1)
    assert np.isnan(grid_distance_correlation(np.zeros_like(bmus), bmus))
