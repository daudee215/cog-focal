# SPDX-License-Identifier: MIT
"""Shared pytest fixtures for cog-focal tests."""
from __future__ import annotations

import pathlib

import pytest

DATA_DIR = pathlib.Path(__file__).parent / "data"


@pytest.fixture
def planar_dem(tmp_path):
    """Path to the planar DEM test fixture."""
    return DATA_DIR / "planar_dem.tif"


@pytest.fixture
def planar_dem_nodata(tmp_path):
    """Path to the planar DEM with nodata hole."""
    return DATA_DIR / "planar_dem_nodata.tif"


@pytest.fixture
def wave_dem():
    """Path to the sinusoidal wave DEM."""
    return DATA_DIR / "wave_dem.tif"


@pytest.fixture
def expected():
    """Expected values for analytical assertions."""
    import json
    with open(DATA_DIR / "expected.json") as f:
        return json.load(f)


@pytest.fixture
def slope_output(tmp_path):
    """Temp path for slope output raster."""
    return tmp_path / "slope.tif"


@pytest.fixture
def aspect_output(tmp_path):
    return tmp_path / "aspect.tif"


@pytest.fixture
def mean_output(tmp_path):
    return tmp_path / "mean.tif"
