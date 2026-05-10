# SPDX-License-Identifier: MIT
"""cog-focal — Streaming focal/neighborhood raster operations with ghost-buffered tile boundary correction.

Ghost-buffered streaming ensures that focal operations (slope, aspect, hillshade,
mean, std, and user-defined kernels) produce zero seam artifacts at tile boundaries
when applied to Cloud-Optimized GeoTIFFs (COGs) or any rasterio-readable raster.

References
----------
- pangeo-data/pangeo#183: Overlapping block computation request
- rasterio/rasterio#3297: Tile mode compatibility
- arXiv:2506.06235: COG tile-aligned processing complexity
- ArcGIS "Remove Raster Segment Tiling Artifacts" (commercial reference)
"""

from cog_focal.focal import focal_op
from cog_focal.kernels import (
    slope_kernel,
    aspect_kernel,
    hillshade_kernel,
    mean_kernel,
    std_kernel,
)
from cog_focal.ghost import compute_ghost_width

__all__ = [
    "focal_op",
    "slope_kernel",
    "aspect_kernel",
    "hillshade_kernel",
    "mean_kernel",
    "std_kernel",
    "compute_ghost_width",
]
__version__ = "0.1.0"
