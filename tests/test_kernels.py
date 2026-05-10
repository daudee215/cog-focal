# SPDX-License-Identifier: MIT
"""Unit tests for focal kernels."""
from __future__ import annotations

import math
import numpy as np
import pytest

from cog_focal.kernels import (
    slope_kernel, aspect_kernel, hillshade_kernel, mean_kernel, std_kernel
)

CELL = 30.0  # metres


def _planar(n: int = 32) -> np.ndarray:
    """Planar DEM: z = 10*col + 5*row."""
    rows, cols = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return (10.0 * cols + 5.0 * rows).astype(np.float64)


class TestSlopeKernel:
    def test_planar_slope_interior(self):
        """Interior pixels of a planar DEM must equal the analytical slope."""
        data = _planar(32)
        result = slope_kernel(data, None, CELL, CELL)
        dz_dx, dz_dy = 10.0 / CELL, 5.0 / CELL
        expected = math.degrees(math.atan(math.sqrt(dz_dx**2 + dz_dy**2)))
        # Skip the outer 1-pixel ring (ghost trim handles those in practice)
        interior = result[1:-1, 1:-1]
        assert np.allclose(interior, expected, atol=1e-4), (
            f"max deviation {np.max(np.abs(interior - expected)):.6f}"
        )

    def test_flat_surface_zero_slope(self):
        data = np.full((16, 16), 100.0)
        result = slope_kernel(data, None, CELL, CELL)
        assert np.allclose(result[1:-1, 1:-1], 0.0, atol=1e-10)

    def test_nodata_propagation(self):
        data = _planar(16)
        data[8, 8] = -9999.0
        result = slope_kernel(data, -9999.0, CELL, CELL)
        # All pixels in 3x3 neighbourhood of [8,8] should be NaN
        for r in range(7, 10):
            for c in range(7, 10):
                assert np.isnan(result[r, c]), f"expected NaN at ({r},{c})"

    def test_output_range(self):
        """Slope must be in [0, 90) for any valid DEM."""
        rng = np.random.default_rng(42)
        data = rng.uniform(0, 500, (32, 32))
        result = slope_kernel(data, None, CELL, CELL)
        valid = result[1:-1, 1:-1]
        valid = valid[~np.isnan(valid)]
        assert np.all(valid >= 0) and np.all(valid < 90)


class TestAspectKernel:
    def test_east_facing_slope(self):
        """Slope only in x-direction → aspect should be ~90° (east)."""
        cols = np.tile(np.arange(16, dtype=np.float64), (16, 1))
        result = aspect_kernel(cols, None, CELL, CELL)
        interior = result[1:-1, 1:-1]
        interior = interior[interior >= 0]  # exclude flat=-1 if any
        assert np.allclose(interior, 90.0, atol=2.0)

    def test_north_facing_slope(self):
        """Slope only in positive y-direction → aspect should be ~180° (south) or 0."""
        rows = np.tile(np.arange(16, dtype=np.float64).reshape(-1, 1), (1, 16))
        result = aspect_kernel(rows, None, CELL, CELL)
        interior = result[1:-1, 1:-1]
        interior = interior[interior >= 0]
        # Positive y = downslope to south, so aspect = 180°
        assert np.allclose(interior, 180.0, atol=2.0)

    def test_flat_returns_minus1(self):
        data = np.full((16, 16), 50.0)
        result = aspect_kernel(data, None, CELL, CELL)
        assert np.all(result[1:-1, 1:-1] == -1.0)


class TestHillshadeKernel:
    def test_output_range(self):
        rng = np.random.default_rng(7)
        data = rng.uniform(0, 300, (32, 32))
        result = hillshade_kernel(data, None, CELL, CELL)
        valid = result[1:-1, 1:-1]
        assert np.all(valid >= 0) and np.all(valid <= 255)

    def test_nodata_propagates(self):
        data = np.ones((16, 16)) * 100.0
        data[8, 8] = -9999.0
        result = hillshade_kernel(data, -9999.0, CELL, CELL)
        assert np.isnan(result[8, 8])


class TestMeanKernel:
    def test_uniform_field(self):
        data = np.full((16, 16), 42.0)
        result = mean_kernel(data, None, CELL, CELL, radius=1)
        assert np.allclose(result, 42.0)

    def test_known_mean(self):
        data = np.zeros((5, 5))
        data[2, 2] = 9.0
        result = mean_kernel(data, None, CELL, CELL, radius=1)
        # 3×3 window centred on (2,2): 8 zeros + 9 = mean=9/9=1
        assert abs(result[2, 2] - 1.0) < 1e-10

    def test_nodata_propagates(self):
        data = np.ones((8, 8)) * 5.0
        data[4, 4] = -9999.0
        result = mean_kernel(data, -9999.0, CELL, CELL, radius=1)
        assert np.isnan(result[4, 4])
        assert np.isnan(result[3, 3])  # neighbour


class TestStdKernel:
    def test_uniform_field_zero_std(self):
        data = np.full((16, 16), 7.0)
        result = std_kernel(data, None, CELL, CELL, radius=1)
        assert np.allclose(result, 0.0, atol=1e-10)

    def test_nodata_propagates(self):
        data = np.ones((8, 8)) * 3.0
        data[4, 4] = -9999.0
        result = std_kernel(data, -9999.0, CELL, CELL, radius=1)
        assert np.isnan(result[4, 4])
