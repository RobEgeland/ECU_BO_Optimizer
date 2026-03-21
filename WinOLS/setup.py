"""
Setup configuration for ECU BO Optimizer.

Install in development mode:
    pip install -e .

Install with all dependencies:
    pip install -e ".[dev]"
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name="ecu-bo-optimizer",
    version="0.1.0",
    description="Bayesian Optimization for ECU fuel economy calibration — 2009 Mini Cooper Clubman JCW",
    long_description=readme,
    long_description_content_type="text/markdown",
    author="ECU BO Optimizer",
    python_requires=">=3.9",
    packages=find_packages(where="."),
    package_dir={"": "."},
    # Include YAML config files in package
    package_data={
        "": ["config/*.yaml", "data/*.csv"],
    },
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "PyYAML>=6.0",
        "click>=8.1.0",
        "matplotlib>=3.7.0",
        "openpyxl>=3.1.0",
        "python-dateutil>=2.8.0",
    ],
    extras_require={
        "bo": [
            "ax-platform>=0.3.7",  # Pulls in BoTorch + PyTorch
        ],
        "dev": [
            "ax-platform>=0.3.7",
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "ruff>=0.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ecu-bo=src.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="bayesian optimization ecu calibration obd automotive fuel-economy",
)
