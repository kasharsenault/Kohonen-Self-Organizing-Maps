import numpy as np


class SOMMap:
    def __init__(self, rows, cols, input_dim, seed=6767):
        for name, value in (("rows", rows), ("cols", cols),
                            ("input_dim", input_dim)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)
            ):
                raise TypeError(f"{name} must be a positive integer")
            if value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        self.rows = int(rows)
        self.cols = int(cols)
        self.input_dim = int(input_dim)
        # Each node stores its row and column.
        self.positions = np.moveaxis(np.indices((self.rows, self.cols)), 0, -1)
        rng = np.random.default_rng(seed)
        self.weights = rng.random((self.rows, self.cols, self.input_dim))
