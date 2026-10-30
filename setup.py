"""T10 package metadata; the team's original pyproject.toml stays unchanged."""

from setuptools import find_packages, setup


setup(
    name="ksom",
    version="0.1.0",
    description="A NumPy implementation of an online Kohonen self-organizing map",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=["numpy>=1.24", "matplotlib>=3.7"],
    extras_require={"test": ["pytest>=7"], "market": ["yfinance>=0.2"]},
)
