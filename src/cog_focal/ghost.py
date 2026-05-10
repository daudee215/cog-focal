# SPDX-License-Identifier: MIT
"""Ghost (overlap) buffer computation for focal tile streaming.

The ghost width is the number of pixels that must be read from adjacent tiles
beyond the tile boundary so that a focal kernel can produce a correct result for
every pixel in the interior of the tile without reading from any tile other than
the current one plus its ghosts.

For a kernel with radius r (the number of pixels examined in each direction
from the centre pixel), the minimum ghost width is exactly r.  Reading fewer
causes seam artifacts; reading more is wasteful but correct.
"""
from __future__ import annotations

import math


def compute_ghost_width(kernel_radius: int) -> int:
    """Return the minimum ghost buffer width for a focal kernel.

    Parameters
    ----------
    kernel_radius : int
        Half-size of the focal kernel in pixels.  For a 3×3 mean kernel,
        kernel_radius = 1; for a 5×5 kernel, kernel_radius = 2; for
        first-order derivatives (slope, aspect), kernel_radius = 1.

    Returns
    -------
    int
        Minimum number of pixels to read beyond the tile boundary on each side.

    Raises
    ------
    ValueError
        If kernel_radius is not a positive integer.

    Examples
    --------
    >>> compute_ghost_width(1)
    1
    >>> compute_ghost_width(3)
    3
    """
    if not isinstance(kernel_radius, int) or kernel_radius < 1:
        raise ValueError(f"kernel_radius must be a positive integer, got {kernel_radius!r}")
    return kernel_radius


def compute_ghost_window(
    col_off: int,
    row_off: int,
    width: int,
    height: int,
    ghost: int,
    raster_width: int,
    raster_height: int,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Compute the padded window for ghost-buffered tile reads.

    Returns both the clamped window to read from the raster (may be smaller
    than the ideal window near edges) and the offset into the result array
    at which to place the interior output.

    Parameters
    ----------
    col_off, row_off : int
        Top-left pixel coordinates of the interior tile.
    width, height : int
        Pixel dimensions of the interior tile.
    ghost : int
        Number of ghost pixels on each side.
    raster_width, raster_height : int
        Full raster dimensions (used to clamp at edges).

    Returns
    -------
    read_col_off, read_row_off, read_width, read_height : int
        Window to pass to rasterio.DatasetReader.read().
    out_col_off, out_row_off : int
        Offset of the interior result within the buffered read result.
    out_width, out_height : int
        Interior dimensions in the result.
    """
    # Ideal ghost window (may extend beyond raster bounds)
    gc = col_off - ghost
    gr = row_off - ghost
    gw = width + 2 * ghost
    gh = height + 2 * ghost

    # Clamp to raster bounds
    gc_clamped = max(0, gc)
    gr_clamped = max(0, gr)
    gc_end_clamped = min(raster_width, gc + gw)
    gr_end_clamped = min(raster_height, gr + gh)
    gw_clamped = gc_end_clamped - gc_clamped
    gh_clamped = gr_end_clamped - gr_clamped

    # Interior offset within the (possibly edge-clamped) read result
    out_col = col_off - gc_clamped
    out_row = row_off - gr_clamped

    return gc_clamped, gr_clamped, gw_clamped, gh_clamped, out_col, out_row, width, height
