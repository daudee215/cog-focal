# SPDX-License-Identifier: MIT
"""Unit tests for the focal_op streaming engine — seam-artifact proof included."""
from __future__ import annotations

import math
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS

from cog_focal import focal_op, slope_kernel, mean_kernel


def _write_dem(path, data, nodata=-9999.0, cell_size=30.0):
    h, w = data.shape
    transform = from_origin(0.0, h * cell_size, cell_size, cell_size)
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=1,
        dtype="float32", crs=CRS.from_epsg(32632), transform=transform,
        nodata=nodata, tiled=True, blockxsize=16, blockysize=16,
    ) as dst:
        dst.write(data.astype(np.float32), 1)


class TestFocalOpSlope:
    def test_planar_analytical_slope(self, planar_dem, slope_output, expected):
        """focal_op slope must match analytical value for all interior pixels."""
        focal_op(planar_dem, slope_output, slope_kernel, kernel_radius=1, tile_size=16)
        expected_deg = expected["planar_slope_degrees"]
        with rasterio.open(slope_output) as src:
            arr = src.read(1)
            nd = src.nodata
        valid = arr[(arr != nd) & ~np.isnan(arr)]
        assert len(valid) > 0
        assert np.allclose(valid, expected_deg, atol=0.01), (
            f"Max deviation: {np.max(np.abs(valid - expected_deg)):.4f}°"
        )

    def test_zero_seam_at_tile_boundary(self, tmp_path, expected):
        """Key proof: slope at tile boundary pixels must equal analytical value.

        If ghost buffering is wrong, pixels at tile seams (multiples of tile_size)
        will differ from the analytical value by a measurable amount.
        This test explicitly checks those boundary pixels.
        """
        tile_size = 16
        n = 64  # 4×4 tiles of 16×16
        cell_size = 30.0

        # Planar DEM: z = 10*col + 5*row
        row_idx, col_idx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        z = (10.0 * col_idx + 5.0 * row_idx).astype(np.float32)

        src_path = tmp_path / "planar.tif"
        dst_path = tmp_path / "slope_seam_test.tif"
        _write_dem(src_path, z, cell_size=cell_size)

        focal_op(src_path, dst_path, slope_kernel,
                 kernel_radius=1, tile_size=tile_size)

        expected_deg = expected["planar_slope_degrees"]
        with rasterio.open(dst_path) as src:
            arr = src.read(1).astype(np.float64)

        # Extract pixels AT tile boundary rows/cols (excluding outermost raster edge)
        seam_rows = [tile_size, 2 * tile_size, 3 * tile_size]
        seam_cols = [tile_size, 2 * tile_size, 3 * tile_size]

        for r in seam_rows:
            for c in seam_cols:
                val = arr[r, c]
                assert not np.isnan(val), f"NaN at seam ({r},{c})"
                assert abs(val - expected_deg) < 0.05, (
                    f"Seam artifact at ({r},{c}): got {val:.4f}°, expected {expected_deg:.4f}°"
                )

    def test_nodata_tile(self, planar_dem_nodata, slope_output):
        """Pixels adjacent to nodata must produce nodata in slope output."""
        focal_op(planar_dem_nodata, slope_output, slope_kernel,
                 kernel_radius=1, tile_size=16)
        with rasterio.open(slope_output) as src:
            arr = src.read(1)
            nd = src.nodata
        nodata_mask = (arr == nd) | np.isnan(arr)
        # The nodata hole was at rows 20-25, cols 20-25;
        # its 3×3 halo must also be nodata
        assert nodata_mask[19, 19], "pixel adjacent to nodata hole must be nodata"
        assert nodata_mask[25, 25]


class TestFocalOpMean:
    def test_uniform_mean(self, tmp_path):
        n = 32
        data = np.full((n, n), 7.0, dtype=np.float32)
        src_path = tmp_path / "uniform.tif"
        dst_path = tmp_path / "uniform_mean.tif"
        _write_dem(src_path, data)
        focal_op(src_path, dst_path, mean_kernel,
                 kernel_radius=1, tile_size=8, radius=1)
        with rasterio.open(dst_path) as src:
            arr = src.read(1)
            nd = src.nodata
        valid = arr[(arr != nd) & ~np.isnan(arr)]
        assert np.allclose(valid, 7.0, atol=1e-5)

    def test_parallel_matches_sequential(self, planar_dem, tmp_path):
        """Workers=2 output must be identical to workers=1."""
        out1 = tmp_path / "seq.tif"
        out2 = tmp_path / "par.tif"
        focal_op(planar_dem, out1, slope_kernel, kernel_radius=1, tile_size=16, workers=1)
        focal_op(planar_dem, out2, slope_kernel, kernel_radius=1, tile_size=16, workers=2)
        with rasterio.open(out1) as s1, rasterio.open(out2) as s2:
            a1, a2 = s1.read(1), s2.read(1)
        assert np.allclose(a1, a2, equal_nan=True)


class TestFocalOpEdgeCases:
    def test_invalid_kernel_radius(self, planar_dem, slope_output):
        with pytest.raises(ValueError):
            focal_op(planar_dem, slope_output, slope_kernel, kernel_radius=0)

    def test_single_tile_raster(self, tmp_path):
        """Raster smaller than tile_size must work without error."""
        n = 8
        data = np.ones((n, n), dtype=np.float32) * 50.0
        src = tmp_path / "tiny.tif"
        dst = tmp_path / "tiny_slope.tif"
        _write_dem(src, data)
        focal_op(src, dst, slope_kernel, kernel_radius=1, tile_size=32)
        with rasterio.open(dst) as s:
            arr = s.read(1)
        assert arr.shape == (n, n)
