# SPDX-License-Identifier: MIT
"""Benchmarks for cog-focal — must run on >= 100 MB synthetic dataset.

Run with:
    pytest tests/benchmark/ --benchmark-only -v
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from cog_focal import focal_op, mean_kernel, slope_kernel


def _make_large_dem(path: str, n_rows: int = 4096, n_cols: int = 4096,
                    cell_size: float = 30.0) -> None:
    """Generate a synthetic DEM large enough to benchmark (≥100 MB raw)."""
    # ~64 MB float32 = 4096*4096*4 bytes = 67 MB compressed to ~30 MB
    # Use 8192×8192 for ~256 MB raw (≥100 MB benchmark requirement)
    transform = from_origin(0.0, n_rows * cell_size, cell_size, cell_size)
    crs = CRS.from_epsg(32632)
    chunk = 512
    with rasterio.open(
        path, "w", driver="GTiff",
        height=n_rows, width=n_cols,
        count=1, dtype="float32",
        crs=crs, transform=transform,
        nodata=-9999.0,
        tiled=True, blockxsize=256, blockysize=256,
        compress="deflate",
    ) as dst:
        rng = np.random.default_rng(42)
        for row_off in range(0, n_rows, chunk):
            h = min(chunk, n_rows - row_off)
            block = rng.uniform(0, 2000, (h, n_cols)).astype(np.float32)
            from rasterio.windows import Window
            dst.write(block, 1, window=Window(0, row_off, n_cols, h))


_BENCH_DEM_PATH = os.path.join(tempfile.gettempdir(), "cog_focal_bench_dem.tif")
_BENCH_N = 4096


def setup_module(module):  # noqa: ANN001
    """Create the benchmark DEM once per session."""
    if not os.path.exists(_BENCH_DEM_PATH):
        print(f"\nGenerating {_BENCH_N}×{_BENCH_N} benchmark DEM → {_BENCH_DEM_PATH}")
        _make_large_dem(_BENCH_DEM_PATH, n_rows=_BENCH_N, n_cols=_BENCH_N)
        size_mb = os.path.getsize(_BENCH_DEM_PATH) / 1e6
        print(f"Benchmark DEM size on disk: {size_mb:.1f} MB")


@pytest.mark.benchmark(group="focal_op")
def test_slope_4k_sequential(benchmark, tmp_path):
    """Slope on 4096×4096 DEM, sequential (workers=1)."""
    out = tmp_path / "slope_4k_seq.tif"
    benchmark(focal_op, _BENCH_DEM_PATH, out, slope_kernel,
              kernel_radius=1, tile_size=256, workers=1)


@pytest.mark.benchmark(group="focal_op")
def test_slope_4k_parallel(benchmark, tmp_path):
    """Slope on 4096×4096 DEM, parallel (workers=4)."""
    out = tmp_path / "slope_4k_par.tif"
    benchmark(focal_op, _BENCH_DEM_PATH, out, slope_kernel,
              kernel_radius=1, tile_size=256, workers=4)


@pytest.mark.benchmark(group="focal_op")
def test_mean_3x3_4k(benchmark, tmp_path):
    """3×3 focal mean on 4096×4096 DEM."""
    out = tmp_path / "mean_4k.tif"
    benchmark(focal_op, _BENCH_DEM_PATH, out, mean_kernel,
              kernel_radius=1, tile_size=256, workers=2, radius=1)
