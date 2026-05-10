# SPDX-License-Identifier: MIT
"""Built-in focal kernels for cog-focal.

Each kernel is a callable with the signature::

    kernel(data: npt.NDArray[Any], nodata: float | None, cell_size_x: float, cell_size_y: float)
        -> npt.NDArray[Any]

where ``data`` is a 2-D float64 array of the ghost-buffered tile (H, W) and the
return value is a 2-D array of the same shape.  The caller trims the ghost border
from the result before writing.

All kernels must propagate nodata: any output pixel whose 3×3 neighbourhood
contains a nodata pixel should itself be set to the output nodata value.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

# Type alias for a focal kernel callable.
KernelFn = Callable[["npt.NDArray[Any]", "float | None", float, float], "npt.NDArray[Any]"]


def _nodata_mask(data: npt.NDArray[Any], nodata: float | None) -> npt.NDArray[np.bool_]:
    """Return a boolean mask: True where data == nodata (or NaN)."""
    if nodata is not None and not math.isnan(nodata):
        return np.asarray(data == nodata, dtype=bool)
    return np.asarray(np.isnan(data), dtype=bool)


def _any_nodata_in_3x3(mask: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    """Return True for every (i,j) if any pixel in its 3×3 neighbourhood is nodata."""
    h, w = mask.shape
    result: npt.NDArray[np.bool_] = np.zeros((h, w), dtype=bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            r0 = max(0, dr)
            r1 = h + min(0, dr)
            c0 = max(0, dc)
            c1 = w + min(0, dc)
            result[r0:r1, c0:c1] |= mask[r0 - dr : r1 - dr, c0 - dc : c1 - dc]
    return result


def slope_kernel(
    data: npt.NDArray[Any],
    nodata: float | None,
    cell_size_x: float,
    cell_size_y: float,
) -> npt.NDArray[Any]:
    """Compute slope in degrees using the Horn (1981) 3×3 finite-difference method.

    Matches gdaldem slope output for interior pixels.  Edge pixels (outer ring)
    of the ghost-buffered tile are computed but discarded by the caller's trim step,
    so there is no need for special edge handling here.

    Parameters
    ----------
    data : np.ndarray, shape (H, W)
        Elevation values (ghost-buffered tile).
    nodata : float or None
        Nodata sentinel value in *data*.
    cell_size_x, cell_size_y : float
        Cell size in the horizontal and vertical directions (in the raster CRS units).
        For geographic CRS (degrees), convert to metres before calling if geodetic
        slope is desired.

    Returns
    -------
    np.ndarray, shape (H, W)
        Slope in degrees.  Nodata pixels propagate via 3×3 neighbourhood.
    """
    arr = data.astype(np.float64)
    nd_mask = _nodata_mask(arr, nodata)
    arr[nd_mask] = np.nan

    # Pad with NaN so the stencil works at the array boundary
    # Constant-NaN padding so pixels at the raster border (where no real
    # north/south/east/west neighbour exists) propagate NaN through the
    # Horn stencil and are correctly masked in the output.
    padded = np.pad(arr, 1, mode="constant", constant_values=np.nan)

    # Horn (1981) coefficients
    dz_dx = (
        (padded[0:-2, 2:] + 2 * padded[1:-1, 2:] + padded[2:, 2:])
        - (padded[0:-2, 0:-2] + 2 * padded[1:-1, 0:-2] + padded[2:, 0:-2])
    ) / (8.0 * cell_size_x)

    dz_dy = (
        (padded[2:, 0:-2] + 2 * padded[2:, 1:-1] + padded[2:, 2:])
        - (padded[0:-2, 0:-2] + 2 * padded[0:-2, 1:-1] + padded[0:-2, 2:])
    ) / (8.0 * cell_size_y)

    slope = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))

    # Propagate nodata
    out_nd = _any_nodata_in_3x3(nd_mask)
    slope[out_nd] = np.nan
    return slope  # type: ignore[no-any-return]


def aspect_kernel(
    data: npt.NDArray[Any],
    nodata: float | None,
    cell_size_x: float,
    cell_size_y: float,
) -> npt.NDArray[Any]:
    """Compute aspect in degrees clockwise from north (0–360, flat=−1).

    Uses the same Horn (1981) finite-difference stencil as slope_kernel.

    Parameters
    ----------
    data : np.ndarray, shape (H, W)
        Elevation values.
    nodata : float or None
    cell_size_x, cell_size_y : float

    Returns
    -------
    np.ndarray, shape (H, W)
        Aspect in degrees (0 = north, 90 = east, ...).  Flat areas set to -1.
    """
    arr = data.astype(np.float64)
    nd_mask = _nodata_mask(arr, nodata)
    arr[nd_mask] = np.nan

    padded = np.pad(arr, 1, mode="constant", constant_values=np.nan)

    dz_dx = (
        (padded[0:-2, 2:] + 2 * padded[1:-1, 2:] + padded[2:, 2:])
        - (padded[0:-2, 0:-2] + 2 * padded[1:-1, 0:-2] + padded[2:, 0:-2])
    ) / (8.0 * cell_size_x)

    dz_dy = (
        (padded[2:, 0:-2] + 2 * padded[2:, 1:-1] + padded[2:, 2:])
        - (padded[0:-2, 0:-2] + 2 * padded[0:-2, 1:-1] + padded[0:-2, 2:])
    ) / (8.0 * cell_size_y)

    # atan2(dzdx, -dzdy) matches gdaldem convention: 0=N, 90=E, 180=S, 270=W
    aspect = np.degrees(np.arctan2(dz_dx, -dz_dy))
    aspect = np.where(aspect < 0, aspect + 360.0, aspect)
    # Flat areas (both gradients ~0)
    flat = (np.abs(dz_dx) < 1e-10) & (np.abs(dz_dy) < 1e-10)
    aspect[flat] = -1.0

    out_nd = _any_nodata_in_3x3(nd_mask)
    aspect[out_nd] = np.nan
    return aspect


def hillshade_kernel(
    data: npt.NDArray[Any],
    nodata: float | None,
    cell_size_x: float,
    cell_size_y: float,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    z_factor: float = 1.0,
) -> npt.NDArray[Any]:
    """Compute hillshade (0–255) using the standard Lambertian reflectance model.

    Parameters
    ----------
    data : np.ndarray, shape (H, W)
    nodata : float or None
    cell_size_x, cell_size_y : float
    azimuth : float, default 315.0
        Sun azimuth in degrees clockwise from north.
    altitude : float, default 45.0
        Sun altitude above horizon in degrees.
    z_factor : float, default 1.0
        Vertical exaggeration scale factor.

    Returns
    -------
    np.ndarray, shape (H, W), dtype float64
        Hillshade values 0–255.
    """
    arr = data.astype(np.float64) * z_factor
    nd_mask = _nodata_mask(data, nodata)
    arr[nd_mask] = np.nan

    padded = np.pad(arr, 1, mode="constant", constant_values=np.nan)

    dz_dx = (
        (padded[0:-2, 2:] + 2 * padded[1:-1, 2:] + padded[2:, 2:])
        - (padded[0:-2, 0:-2] + 2 * padded[1:-1, 0:-2] + padded[2:, 0:-2])
    ) / (8.0 * cell_size_x)

    dz_dy = (
        (padded[2:, 0:-2] + 2 * padded[2:, 1:-1] + padded[2:, 2:])
        - (padded[0:-2, 0:-2] + 2 * padded[0:-2, 1:-1] + padded[0:-2, 2:])
    ) / (8.0 * cell_size_y)

    zenith_rad = math.radians(90.0 - altitude)
    azimuth_rad = math.radians(360.0 - azimuth + 90.0)

    hs = (
        (math.cos(zenith_rad) * np.cos(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))))
        + (
            math.sin(zenith_rad)
            * np.sin(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))
            * np.cos(azimuth_rad - np.arctan2(-dz_dy, dz_dx))
        )
    )
    hs = np.clip(hs * 255.0, 0, 255)

    out_nd = _any_nodata_in_3x3(nd_mask)
    hs[out_nd] = np.nan
    return hs  # type: ignore[no-any-return]


def mean_kernel(
    data: npt.NDArray[Any],
    nodata: float | None,
    cell_size_x: float,
    cell_size_y: float,
    radius: int = 1,
) -> npt.NDArray[Any]:
    """Compute focal mean over a (2*radius+1)×(2*radius+1) neighbourhood.

    Parameters
    ----------
    data : np.ndarray, shape (H, W)
    nodata : float or None
    cell_size_x, cell_size_y : float
        Not used for mean; present for API uniformity.
    radius : int, default 1
        Kernel half-size in pixels.

    Returns
    -------
    np.ndarray, shape (H, W)
    """
    arr = data.astype(np.float64)
    nd_mask = _nodata_mask(arr, nodata)
    arr[nd_mask] = np.nan

    from numpy.lib.stride_tricks import sliding_window_view  # noqa: PLC0415

    k = 2 * radius + 1
    padded = np.pad(arr, radius, mode="constant", constant_values=np.nan)
    windows = sliding_window_view(padded, (k, k))
    result = np.nanmean(windows.reshape(data.shape[0], data.shape[1], -1), axis=2)

    # Propagate nodata: any NaN in neighbourhood → output NaN
    has_nd = np.any(
        sliding_window_view(
            np.pad(nd_mask.astype(float), radius, mode="constant", constant_values=0.0),
            (k, k),
        ).reshape(data.shape[0], data.shape[1], -1) > 0,
        axis=2,
    )
    result[has_nd] = np.nan
    return result  # type: ignore[no-any-return]


def std_kernel(
    data: npt.NDArray[Any],
    nodata: float | None,
    cell_size_x: float,
    cell_size_y: float,
    radius: int = 1,
) -> npt.NDArray[Any]:
    """Compute focal standard deviation over a (2*radius+1)×(2*radius+1) neighbourhood.

    Parameters
    ----------
    data : np.ndarray, shape (H, W)
    nodata : float or None
    cell_size_x, cell_size_y : float
    radius : int, default 1

    Returns
    -------
    np.ndarray, shape (H, W)
    """
    arr = data.astype(np.float64)
    nd_mask = _nodata_mask(arr, nodata)
    arr[nd_mask] = np.nan

    from numpy.lib.stride_tricks import sliding_window_view  # noqa: PLC0415

    k = 2 * radius + 1
    padded = np.pad(arr, radius, mode="constant", constant_values=np.nan)
    windows = sliding_window_view(padded, (k, k))
    result = np.nanstd(windows.reshape(data.shape[0], data.shape[1], -1), axis=2, ddof=0)

    has_nd = np.any(
        sliding_window_view(
            np.pad(nd_mask.astype(float), radius, mode="constant", constant_values=0.0),
            (k, k),
        ).reshape(data.shape[0], data.shape[1], -1) > 0,
        axis=2,
    )
    result[has_nd] = np.nan
    return result  # type: ignore[no-any-return]
