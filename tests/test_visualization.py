import numpy as np
import pytest
from ksom.training import SOM


@pytest.fixture
def make_som():
    """Build a SOM with exact weights. weights has shape (rows, cols, features)."""
    def _make(weights):
        weights = np.asarray(weights, dtype=float)
        rows, cols, features = weights.shape
        som = SOM(rows, cols, features)        # CHANGE to match SOMMap.__init__
        som.weights[...] = weights
        return som
    return _make