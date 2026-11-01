import math

import numpy as np
import pytest
from ksom.training import exponential_decay

RTOL, ATOL = 1e-9, 1e-12          # record these in the README

# 2x2 map, 2 features. Corners of a square, so winners are obvious.
CORNERS = [[[0, 0], [10, 0]],
           [[0, 10], [10, 10]]]


def _data(n=40, features=3, seed=1):
    return np.random.default_rng(seed).random((n, features))


def _initial(rows=3, cols=3, features=3, seed=2):
    return np.random.default_rng(seed).random((rows, cols, features))


# ---------- grid shapes (T03) ----------

def test_grid_shapes(make_som):
    som = make_som(np.zeros((2, 3, 4)))
    assert som.weights.shape == (2, 3, 4)
    flat = som.positions.reshape(-1, 2)
    assert flat.tolist() == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]


# ---------- exact BMUs (T04) ----------

def test_bmu_exact(make_som):
    som = make_som(CORNERS)
    assert som.bmu([9, 1]) == (0, 1)
    assert som.bmu([1, 9]) == (1, 0)
    assert som.transform([[9, 1], [1, 9]]).tolist() == [[0, 1], [1, 0]]


def test_bmu_tie_picks_first_in_row_major_order(make_som):
    som = make_som(CORNERS)
    # [5, 0] is exactly 5 away from (0,0) and (0,1)
    assert som.bmu([5, 0]) == (0, 0)


def test_distances_shape(make_som):
    assert make_som(CORNERS).distances([1, 1]).shape == (2, 2)


# ---------- numerical update (T06), hand-calculated ----------

def test_update_matches_hand_calculation(make_som):
    # 1x2 map, 1 feature: w = [0, 1], x = 0.2, alpha = 0.5, sigma = 1
    # BMU = node 0.  h = [1, exp(-0.5)]
    # node 0: 0 + 0.5*1*(0.2 - 0)          = 0.1
    # node 1: 1 + 0.5*exp(-0.5)*(0.2 - 1)  = 1 - 0.4*exp(-0.5) = 0.757387736...
    som = make_som([[[0.0], [1.0]]])
    winner = som.update([0.2], learning_rate=0.5, sigma=1.0)
    assert winner == (0, 0)
    expected = [[[0.1], [1 - 0.4 * math.exp(-0.5)]]]
    np.testing.assert_allclose(som.weights, expected, rtol=RTOL, atol=ATOL,
                               err_msg="update step disagrees with hand calculation")


def test_update_moves_winner_toward_sample(make_som):
    som = make_som(CORNERS)
    before = np.linalg.norm(som.weights[0, 1] - [9, 1])
    som.update([9, 1], learning_rate=0.5, sigma=1.0)
    assert np.linalg.norm(som.weights[0, 1] - [9, 1]) < before


# ---------- decay schedule, hand-calculated ----------

def test_exponential_decay_hand_calculated():
    # geometric midpoint of 4 and 1 is sqrt(4) = 2
    assert exponential_decay(4.0, 1.0, 0, 3) == pytest.approx(4.0)
    assert exponential_decay(4.0, 1.0, 1, 3) == pytest.approx(2.0, rel=RTOL)
    assert exponential_decay(4.0, 1.0, 2, 3) == pytest.approx(1.0)


def test_one_step_schedule_uses_start_value():
    assert exponential_decay(4.0, 1.0, 0, 1) == pytest.approx(4.0)


@pytest.mark.parametrize("args, exc", [
    ((4.0, 1.0, 0, 0), ValueError),      # zero total steps
    ((4.0, 1.0, 3, 3), ValueError),      # step out of range
    ((4.0, 1.0, -1, 3), ValueError),
    ((4.0, 1.0, 0.5, 3), TypeError),     # step must be an integer
    ((0.0, 1.0, 0, 3), ValueError),      # endpoints must be positive
    ((4.0, -1.0, 0, 3), ValueError),
])
def test_exponential_decay_rejects_bad_input(args, exc):
    with pytest.raises(exc):
        exponential_decay(*args)


# ---------- quality metrics, hand-calculated ----------

def test_quantization_error_is_mean_unsquared_distance(make_som):
    som = make_som([[[0.0], [10.0]]])
    # distances to the closest node: 1, 1, 0  ->  mean 2/3
    assert som.quantization_error([[1.0], [9.0], [0.0]]) == pytest.approx(2 / 3)


def test_topographic_error(make_som):
    # nodes 0, 10, 1 along one row: for x = 0.4 the 1st and 2nd BMUs are
    # (0,0) and (0,2), two cells apart, so that sample is an error
    bad = make_som([[[0.0], [10.0], [1.0]]])
    assert bad.topographic_error([[0.4]]) == 1.0
    good = make_som([[[0.0], [1.0], [10.0]]])
    assert good.topographic_error([[0.4]]) == 0.0


def test_topographic_error_single_node_is_nan(make_som):
    assert math.isnan(make_som([[[0.0]]]).topographic_error([[0.3]]))


# ---------- invalid inputs ----------

@pytest.mark.parametrize("lr, sigma", [
    (0, 1), (-0.1, 1), (1.5, 1), (float("nan"), 1),
    (0.5, 0), (0.5, -1), (0.5, float("inf")),
])
def test_update_rejects_bad_parameters(make_som, lr, sigma):
    som = make_som(CORNERS)
    before = som.weights.copy()
    with pytest.raises(ValueError):
        som.update([1.0, 1.0], lr, sigma)
    np.testing.assert_array_equal(som.weights, before)    # failed call changes nothing


@pytest.mark.parametrize("sample", [[1.0], [1.0, 2.0, 3.0], [float("nan"), 1.0], [[1.0, 1.0]]])
def test_bad_samples(make_som, sample):
    with pytest.raises(ValueError):
        make_som(CORNERS).bmu(sample)


@pytest.mark.parametrize("data", [
    np.zeros(4),                         # 1-D
    np.zeros((0, 2)),                    # empty
    np.zeros((3, 5)),                    # wrong feature count
    np.array([[1.0, float("nan")]]),     # non-finite
])
def test_bad_data(make_som, data):
    with pytest.raises(ValueError):
        make_som(CORNERS).fit(data, epochs=1)


@pytest.mark.parametrize("kwargs, exc", [
    ({"epochs": 0}, ValueError),                                  # zero steps
    ({"epochs": -3}, ValueError),
    ({"epochs": True}, TypeError),
    ({"epochs": 1.5}, TypeError),
    ({"learning_rate": 2.0}, ValueError),
    ({"learning_rate": 0.01}, ValueError),                        # below default final rate
    ({"sigma": 1.0, "final_sigma": 2.0}, ValueError),             # final > start
])
def test_fit_rejects_bad_settings(make_som, kwargs, exc):
    som = make_som(_initial())
    before = som.weights.copy()
    with pytest.raises(exc):
        som.fit(_data(), **kwargs)
    np.testing.assert_array_equal(som.weights, before)


# ---------- seeded training run ----------

def test_seeded_fit_is_reproducible(make_som):
    X = _data()
    a = make_som(_initial()).fit(X, epochs=5, seed=42)
    b = make_som(_initial()).fit(X, epochs=5, seed=42)
    np.testing.assert_allclose(a.weights, b.weights, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(
        [h["quantization_error"] for h in a.history_],
        [h["quantization_error"] for h in b.history_], rtol=RTOL, atol=ATOL)


def test_different_seeds_change_the_shuffle(make_som):
    X = _data()
    a = make_som(_initial()).fit(X, epochs=5, seed=1)
    b = make_som(_initial()).fit(X, epochs=5, seed=2)
    assert not np.allclose(a.weights, b.weights, rtol=RTOL, atol=ATOL)


def test_without_shuffle_seed_does_not_matter(make_som):
    X = _data()
    a = make_som(_initial()).fit(X, epochs=3, seed=1, shuffle=False)
    b = make_som(_initial()).fit(X, epochs=3, seed=2, shuffle=False)
    np.testing.assert_allclose(a.weights, b.weights, rtol=RTOL, atol=ATOL)


# ---------- training smoke test ----------

def test_training_smoke(make_som):
    X = _data()
    som = make_som(_initial())
    out = som.fit(X, epochs=10, learning_rate=0.5, final_learning_rate=0.05,
                  sigma=1.5, final_sigma=0.5, seed=0)
    assert out is som
    h = som.history_
    assert [row["epoch"] for row in h] == list(range(11))
    assert h[-1]["quantization_error"] < h[0]["quantization_error"]
    assert h[-1]["learning_rate"] == pytest.approx(0.05)     # schedule ends at the final values
    assert h[-1]["sigma"] == pytest.approx(0.5)
    assert np.isfinite(som.weights).all()