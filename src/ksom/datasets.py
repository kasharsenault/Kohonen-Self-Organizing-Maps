import numpy as np


def minmax_scale(data):
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or 0 in data.shape:
        raise ValueError("data must be a nonempty 2D array")
    if not np.isfinite(data).all():
        raise ValueError("data must contain only finite values")
    minimum = data.min(axis=0)
    span = data.max(axis=0) - minimum
    # Constant features become zero.
    return (data - minimum) / np.where(span == 0, 1.0, span)


def generate_datasets(n_samples=600, seed=6767):
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(
        n_samples, (int, np.integer)
    ):
        raise TypeError("n_samples must be an integer of at least 6")
    if n_samples < 6:
        raise ValueError("n_samples must be at least 6")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(
        seed, (int, np.integer)
    ):
        raise TypeError("seed must be a nonnegative integer")
    if seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    centres = np.array([[-3.0, -2.0], [3.0, -2.0], [0.0, 3.0]])
    streams = np.random.SeedSequence(seed).spawn(4)
    # Each entry contains (scaled points, labels).
    datasets = {}

    for name, spread, stream in zip(
        ("separated_clusters", "overlapping_clusters"),
        (0.35, 2.0),
        streams[:2],
    ):
        rng = np.random.default_rng(stream)
        labels = np.arange(n_samples) % 3
        points = centres[labels] + rng.normal(0.0, spread, (n_samples, 2))
        order = rng.permutation(n_samples)
        datasets[name] = (minmax_scale(points[order]), labels[order])

    rng = np.random.default_rng(streams[2])
    labels = np.arange(n_samples) % 2
    angles = rng.uniform(0.0, np.pi, n_samples)
    points = np.column_stack((np.cos(angles), np.sin(angles)))
    second_moon = labels == 1
    points[second_moon, 0] = 1.0 - points[second_moon, 0]
    points[second_moon, 1] = 0.5 - points[second_moon, 1]
    points += rng.normal(0.0, 0.05, points.shape)
    order = rng.permutation(n_samples)
    datasets["nonlinear_moons"] = (minmax_scale(points[order]), labels[order])

    rng = np.random.default_rng(streams[3])
    noise_count = max(1, round(n_samples * 0.15))
    labels = np.arange(n_samples - noise_count) % 3
    clustered = centres[labels] + rng.normal(0.0, 0.5, (labels.size, 2))
    noise = rng.uniform(-6.0, 6.0, (noise_count, 2))
    points = np.concatenate((clustered, noise))
    # Noise points use label -1.
    labels = np.concatenate((labels, np.full(noise_count, -1, dtype=int)))
    order = rng.permutation(n_samples)
    datasets["noisy_clusters"] = (minmax_scale(points[order]), labels[order])

    return datasets
