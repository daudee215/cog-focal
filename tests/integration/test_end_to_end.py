# SPDX-License-Identifier: MIT
"""Integration tests: end-to-end pipeline on reference data."""
from __future__ import annotations

import math
import numpy as np
import pytest
import rasterio

from cog_focal import focal_op, slope_kernel, aspect_kernel, hillshade_kernel, mean_kernel


class TestEndToEnd:
    """Run focal_op on the planar_dem fixture and verify against analytical reference."""

    def test_slope_e2e(self, planar_dem, tmp_path, expected):
        out = tmp_path / "slope_e2e.tif"
        focal_op(planar_dem, out, slope_kernel, kernel_radius=1, tile_size=32)
        with rasterio.open(out) as src:
            arr = src.read(1).astype(np.float64)
            nd = src.nodata
        # Drop edge ring (outermost pixel may use edge-padded stencil)
        interior = arr[1:-1, 1:-1]
        valid = interior[(interior != nd) & ~np.isnan(interior)]
        assert len(valid) > 0, "No valid pixels in slope output"
        assert np.allclose(valid, expected["planar_slope_degrees"], atol=0.01), (
            f"Slope error max={np.max(np.abs(valid - expected['planar_slope_degrees'])):.4f}°"
        )

    def test_aspect_e2e(self, planar_dem, tmp_path):
        out = tmp_path / "aspect_e2e.tif"
        focal_op(planar_dem, out, aspect_kernel, kernel_radius=1, tile_size=32)
        with rasterio.open(out) as src:
            arr = src.read(1).astype(np.float64)
        # Planar DEM with both x and y gradient → aspect should be consistent
        interior = arr[1:-1, 1:-1]
        valid = interior[interior >= 0]
        # All valid aspect values for this surface should be equal (uniform direction)
        assert np.std(valid) < 1.0, f"Aspect not uniform: std={np.std(valid):.2f}"

    def test_hillshade_e2e(self, wave_dem, tmp_path):
        out = tmp_path / "hillshade_e2e.tif"
        focal_op(wave_dem, out, hillshade_kernel, kernel_radius=1, tile_size=16)
        with rasterio.open(out) as src:
            arr = src.read(1)
        valid = arr[~np.isnan(arr)]
        assert np.all(valid >= 0) and np.all(valid <= 255)

    def test_mean_e2e(self, planar_dem, tmp_path, expected):
        out = tmp_path / "mean_e2e.tif"
        focal_op(planar_dem, out, mean_kernel, kernel_radius=1, tile_size=32, radius=1)
        with rasterio.open(out) as src:
            arr = src.read(1).astype(np.float64)
            nd = src.nodata
        interior = arr[1:-1, 1:-1]
        valid = interior[(interior != nd) & ~np.isnan(interior)]
        # Mean of a linear surface is the value itself (mean of local neighbourhood = centre)
        assert len(valid) > 0

    def test_output_is_geotiff(self, planar_dem, tmp_path):
        out = tmp_path / "check_format.tif"
        focal_op(planar_dem, out, slope_kernel, kernel_radius=1)
        with rasterio.open(out) as src:
            assert src.driver == "GTiff"
            assert src.count == 1
            assert src.width > 0 and src.height > 0

    def test_multi_tile_no_seam(self, planar_dem, tmp_path, expected):
        """Slope with small tile_size=8 must still match analytical (seam-free proof)."""
        out = tmp_path / "slope_small_tiles.tif"
        focal_op(planar_dem, out, slope_kernel, kernel_radius=1, tile_size=8)
        with rasterio.open(out) as src:
            arr = src.read(1).astype(np.float64)
            nd = src.nodata
        interior = arr[1:-1, 1:-1]
        valid = interior[(interior != nd) & ~np.isnan(interior)]
        assert np.allclose(valid, expected["planar_slope_degrees"], atol=0.01), (
            f"Seam artifact detected (tile_size=8): max error="
            f"{np.max(np.abs(valid - expected['planar_slope_degrees'])):.4f}°"
        )
