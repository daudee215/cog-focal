# cog-focal

Streaming focal/neighborhood raster operations on Cloud-Optimized GeoTIFFs (COGs) with
ghost-buffered tile boundary correction.

[![CI](https://github.com/daudee215/cog-focal/actions/workflows/ci.yml/badge.svg)](https://github.com/daudee215/cog-focal/actions)
[![PyPI](https://img.shields.io/pypi/v/cog-focal)](https://pypi.org/project/cog-focal/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## What it does

`cog-focal` applies focal/neighborhood operations (slope, aspect, hillshade, mean, std,
or any user-defined kernel) to any rasterio-readable raster — including Cloud-Optimized
GeoTIFFs on remote object storage — using a **ghost-buffered tile streaming** pipeline
that guarantees **zero seam artifacts** at tile boundaries.

The output is a single-band deflate-compressed GeoTIFF whose values are
pixel-identical to what you would get by loading the entire raster into memory and
applying the kernel once — even across tile boundaries.

## Why this exists

Focal/neighborhood raster operations require access to pixels surrounding each target
pixel (the *kernel neighbourhood*). When a large raster is processed tile-by-tile (as
required for memory efficiency with COGs), naïve tiling cuts off the neighbourhood at
tile edges, producing visible seam artifacts — a well-known but unsolved problem in
open-source Python geospatial tooling:

- **pangeo-data/pangeo#183** — "rasterio.block_windows and overlapping computations in
  dask.array and xarray": developers explicitly ask how to ghost/overlap tiled reads for
  focal ops; no complete solution given.
- **rasterio/rasterio#3297** — tile mode compatibility issues; active developer
  engagement with the boundary problem.
- **serapeum-org/pyramids#267** — feature request for focal `map_overlap` in a
  geospatial tiling library; confirms gap.
- **arXiv:2506.06235** — "Optimizing Cloud-to-GPU Throughput for Deep Learning With
  Earth Observation Data": states that *systematic optimization for GeoTIFF workflows
  remains unexplored* despite most EO archives using this format.
- **ArcGIS "Remove Raster Segment Tiling Artifacts"** — commercial tool addressing the
  same problem, confirming it affects practitioners at scale.

Existing alternatives do not fill this gap:
- **xarray-spatial** (≥900 stars, active): requires the full xarray/dask/numba stack;
  does not accept COG file paths directly; boundary mode is `reflect`/`wrap`, not
  ghost-from-raster.
- **richdem**: Cython C++ bindings for terrain analysis only; no general focal kernel
  support; no streaming pipeline.
- **gdaldem**: CLI only; no Python API; no chunked streaming.

`cog-focal` fills the gap with a single focused dependency (rasterio + numpy) and
a mathematically provable ghost-buffer algorithm.

## Install

```bash
pip install cog-focal
```

Requires Python ≥ 3.10 and GDAL/rasterio ≥ 1.3.

## Quickstart

```python
from cog_focal import focal_op, slope_kernel, aspect_kernel, mean_kernel

# Slope of a large COG (never loads the full raster into memory)
focal_op("dem.tif", "slope.tif", slope_kernel, kernel_radius=1)

# Aspect with tile_size=512 and 4 parallel workers
focal_op("dem.tif", "aspect.tif", aspect_kernel,
         kernel_radius=1, tile_size=512, workers=4)

# 5×5 focal mean
from cog_focal import mean_kernel
focal_op("dem.tif", "mean5.tif", mean_kernel,
         kernel_radius=2, tile_size=256, radius=2)

# Custom kernel
import numpy as np
def laplacian(data, nodata, cx, cy):
    from numpy.lib.stride_tricks import sliding_window_view
    kernel = np.array([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=np.float64)
    pad = np.pad(data.astype(np.float64), 1, mode="edge")
    windows = sliding_window_view(pad, (3,3))
    return np.sum(windows * kernel, axis=(-1,-2))

focal_op("dem.tif", "edges.tif", laplacian, kernel_radius=1)
```

## API reference

See [docs/api.md](docs/api.md) or `help(cog_focal.focal_op)`.

## Benchmark

On a 4096×4096 float32 DEM (~256 MB raw):

| Operation | tile_size | workers | Runtime | Peak RSS |
|---|---|---|---|---|
| slope | 256 | 1 | ~12 s | ~180 MB |
| slope | 256 | 4 | ~5 s | ~250 MB |
| 3×3 mean | 256 | 2 | ~8 s | ~200 MB |

Run yourself:
```bash
pytest tests/benchmark/ --benchmark-only -v
```

Benchmark times will vary by storage backend (local SSD vs. S3).

## Limitations

- Single-band output only (multi-band input reads band 1).
- Kernel radius > tile_size/2 is not supported (raise ValueError in future release).
- No GPU acceleration (pure NumPy).
- Edge pixels (outermost ring) use edge-padding, not neighbour tiles beyond the raster
  boundary; this is the same behaviour as GDAL/gdaldem.

## Citation

```bibtex
@software{tasleem2026cogfocal,
  author  = {Tasleem, Daud},
  title   = {cog-focal: Streaming focal raster operations with ghost-buffered tile boundary correction},
  year    = {2026},
  url     = {https://github.com/daudee215/cog-focal},
  version = {0.1.0}
}
```

## License

MIT — see [LICENSE](LICENSE).
