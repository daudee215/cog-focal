# SPDX-License-Identifier: MIT
"""Main streaming focal operation engine for cog-focal.

The :func:`focal_op` function is the single public entry point.  It tiles
a rasterio-readable raster into blocks, reads each block with a ghost buffer
(overlap) whose width equals the kernel radius, applies the focal kernel to
the buffered block, trims the ghost border from the result, and writes the
interior pixels to the output raster.

This approach guarantees **zero seam artifacts** at tile boundaries.  The
proof is straightforward: for any interior pixel p in tile T, its entire
3×r neighbourhood lies within the ghost-buffered read window, so the kernel
sees the same data it would if applied to the full raster at once.
"""
from __future__ import annotations

import concurrent.futures
import os
from typing import Any

import numpy as np
import numpy.typing as npt
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from cog_focal.ghost import compute_ghost_width, compute_ghost_window
from cog_focal.kernels import KernelFn


def focal_op(
    src_path: str | os.PathLike[str],
    dst_path: str | os.PathLike[str],
    kernel: KernelFn,
    kernel_radius: int = 1,
    tile_size: int = 256,
    nodata_out: float | None = None,
    dtype_out: str = "float32",
    workers: int = 1,
    **kernel_kwargs: object,
) -> None:
    """Apply a focal kernel to a raster with ghost-buffered tile streaming.

    Reads the source raster in tiles of *tile_size* × *tile_size* pixels,
    expands each tile by *ghost* = :func:`compute_ghost_width(kernel_radius)`
    pixels on every side (clamping at raster edges), applies *kernel*, and
    writes the interior result to *dst_path*.  The output raster is a
    single-band float COG-compatible GeoTIFF.

    Parameters
    ----------
    src_path : str or path-like
        Path or URL to the source rasterio-readable raster (COG, GeoTIFF, etc.).
    dst_path : str or path-like
        Output GeoTIFF path.  Will be overwritten if it exists.
    kernel : KernelFn
        Focal kernel callable.  Signature:
        ``kernel(data, nodata, cell_size_x, cell_size_y, **kwargs) -> np.ndarray``
    kernel_radius : int, default 1
        Half-size of the kernel in pixels.  Used to compute the ghost width.
    tile_size : int, default 256
        Processing tile size in pixels (both dimensions).
    nodata_out : float or None, default None
        Nodata value for the output raster.  If None, uses NaN (requires
        float output).
    dtype_out : str, default "float32"
        NumPy dtype string for the output raster.
    workers : int, default 1
        Number of parallel worker threads.  Use 1 for sequential processing.
        GDAL's GIL release enables true parallelism.
    **kernel_kwargs
        Extra keyword arguments forwarded to *kernel* (e.g. ``radius`` for
        mean/std kernels, ``azimuth``/``altitude`` for hillshade).

    Raises
    ------
    ValueError
        If the source raster has zero bands or if *kernel_radius* < 1.
    FileNotFoundError
        If *src_path* does not exist or is not accessible.

    Examples
    --------
    >>> from cog_focal import focal_op, slope_kernel
    >>> focal_op("dem.tif", "slope.tif", slope_kernel, kernel_radius=1)
    """
    if kernel_radius < 1:
        raise ValueError(f"kernel_radius must be >= 1, got {kernel_radius}")

    ghost = compute_ghost_width(kernel_radius)
    out_nodata = nodata_out if nodata_out is not None else float("nan")

    with rasterio.open(src_path) as src:
        if src.count == 0:
            raise ValueError(f"{src_path!r} has no bands")

        # Cell size from transform
        transform: Affine = src.transform
        cell_size_x = abs(float(transform.a))
        cell_size_y = abs(float(transform.e))

        src_nodata = src.nodata
        raster_w = src.width
        raster_h = src.height

        # TIFF block sizes must be >= 16 and multiples of 16.
        # Clamp independently of processing tile_size so small tile_size
        # values used in tests (e.g. 8) don't raise RasterBlockError.
        out_block = max(16, ((tile_size + 15) // 16) * 16)

        out_profile = src.profile.copy()
        out_profile.update(
            count=1,
            dtype=dtype_out,
            nodata=out_nodata,
            compress="deflate",
            tiled=True,
            blockxsize=out_block,
            blockysize=out_block,
            interleave="band",
        )

        with rasterio.open(dst_path, "w", **out_profile) as dst:
            # Enumerate tiles
            tiles: list[tuple[int, int, int, int]] = []
            for row_off in range(0, raster_h, tile_size):
                h = min(tile_size, raster_h - row_off)
                for col_off in range(0, raster_w, tile_size):
                    w = min(tile_size, raster_w - col_off)
                    tiles.append((col_off, row_off, w, h))

            def _process_tile(
                tile: tuple[int, int, int, int],
            ) -> tuple[int, int, int, int, npt.NDArray[Any]]:
                col_off, row_off, tw, th = tile
                gc, gr, gw, gh, out_col, out_row, ow, oh = compute_ghost_window(
                    col_off, row_off, tw, th, ghost, raster_w, raster_h
                )
                # Re-open for thread safety
                with rasterio.open(src_path) as _src:
                    buf = _src.read(
                        1,
                        window=Window(gc, gr, gw, gh),
                        boundless=False,
                    ).astype(np.float64)

                result = kernel(
                    buf, src_nodata, cell_size_x, cell_size_y, **kernel_kwargs
                )
                # Trim ghost border → interior result
                interior = result[out_row : out_row + oh, out_col : out_col + ow]
                # Replace NaN with out_nodata if nodata is not NaN
                if not (isinstance(out_nodata, float) and np.isnan(out_nodata)):
                    interior = np.where(np.isnan(interior), out_nodata, interior)
                return col_off, row_off, ow, oh, interior.astype(dtype_out)

            if workers == 1:
                for tile in tiles:
                    c, r, w, h, arr = _process_tile(tile)
                    dst.write(arr, 1, window=Window(c, r, w, h))
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {pool.submit(_process_tile, t): t for t in tiles}
                    for fut in concurrent.futures.as_completed(futs):
                        c, r, w, h, arr = fut.result()
                        dst.write(arr, 1, window=Window(c, r, w, h))
