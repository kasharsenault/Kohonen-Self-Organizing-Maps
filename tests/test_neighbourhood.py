import numpy as np
import pytest
from ksom.neighbourhood import gaussian_neighbourhood

@pytest.fixture
def grid():
        return np.array([(r, c) for r in range(5) for c in range(5)], dtype=float)
def test_shape(grid):
    h = gaussian_neighbourhood(12, grid, 1.0)
    assert h.shape == (25,)


def test_bmu_has_influence_one(grid):
    h = gaussian_neighbourhood(12, grid, 1.0)
    assert h[12] == 1.0


def test_values_in_unit_interval(grid):
    h = gaussian_neighbourhood(7, grid, 0.5)
    assert np.all(h >= 0.0) and np.all(h <= 1.0)


def test_equal_distance_equal_influence(grid):
    # BMU at centre (2,2): its four direct neighbours are all distance 1
    h = gaussian_neighbourhood(12, grid, 1.0)
    neighbours = [7, 11, 13, 17]
    assert np.allclose(h[neighbours], h[neighbours[0]])


def test_decreases_with_distance(grid):
    h = gaussian_neighbourhood(12, grid, 1.0)
    # distance 0 > 1 > sqrt(2) > 2
    assert h[12] > h[13] > h[18] > h[14]


def test_matches_formula(grid):
    sigma = 1.5
    h = gaussian_neighbourhood(0, grid, sigma)
    expected = np.exp(-(3.0**2 + 4.0**2) / (2 * sigma**2))   # node (3,4)
    assert h[3 * 5 + 4] == pytest.approx(expected)


def test_larger_sigma_is_wider(grid):
    narrow = gaussian_neighbourhood(12, grid, 0.5)
    wide = gaussian_neighbourhood(12, grid, 2.0)
    assert wide[0] > narrow[0]


@pytest.mark.parametrize("bad", [0, 0.0, -1.0])
def test_sigma_must_be_positive(grid, bad):
    with pytest.raises(ValueError):
        gaussian_neighbourhood(12, grid, bad)