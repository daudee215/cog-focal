# ADR 0001 — Ghost-buffered overlap-then-trim streaming architecture

**Status:** Accepted  
**Date:** 2026-05-10  
**Author:** Daud Tasleem

## Context

Applying a focal kernel (slope, aspect, mean, etc.) to a large raster requires either:

1. Loading the entire raster into memory — infeasible for COGs > available RAM.
2. Processing tiles independently — produces seam artifacts at tile boundaries because
   the kernel neighbourhood extends beyond the tile edge.
3. A correct tile-streaming approach — reads extra pixels from neighbours, applies the
   kernel, then discards the extra pixels from the result.

The core design question is: which streaming approach minimises implementation
complexity, memory footprint, and correctness risk?

## Decision

Use **overlap-then-trim** (ghost buffering):

For a kernel with radius *r*, expand each tile's read window by exactly *r* pixels on
each side (clamped at the raster boundary). Apply the kernel to the full buffered
block. Write only the interior `[r:-r, r:-r]` slice of the result. The ghost width
is computed analytically as `ghost = kernel_radius`.

## Proof of correctness

For any interior pixel *p* at position *(i, j)* within a tile *T*, its 3×3 (or
(2r+1)×(2r+1)) neighbourhood is fully contained within the buffered read window
`T ± ghost`. Therefore the kernel sees exactly the same pixel values it would see
if applied to the full raster, and the output is identical. QED.

For edge tiles where the ghost window extends beyond the raster boundary, we clamp to
the raster extent and accept the same edge behaviour as `gdaldem` (Horn-method edge
padding), which is the industry-standard reference.

## Rejected alternatives

### Alternative 1: Two-pass blur-correct

Compute the focal operation naively (with artifacts), then apply a second pass to
blur-correct the seam pixels by re-reading a narrow strip from the adjacent tile.

**Rejected because:**
- Requires a two-pass architecture with tile ordering constraints.
- Correctness depends on tile order; parallelisation is error-prone.
- The seam correction itself introduces a second rounding/interpolation error.
- Implementation complexity is significantly higher than overlap-then-trim.

### Alternative 2: dask `map_overlap`

Use `dask.array.map_overlap`, which implements ghost buffering under the hood, by
converting the raster to a dask array via rioxarray.

**Rejected because:**
- Adds dask + rioxarray + xarray as mandatory runtime dependencies (~50 MB install).
- COG files must first be opened as xarray DataArrays with a specific chunking scheme;
  incorrect chunk alignment with COG tile size causes duplicate reads.
- `map_overlap` `boundary` parameter defaults do not correctly handle raster nodata;
  requires careful `trim=True` configuration that is not obvious from the API.
- The goal of cog-focal is to be a minimal, focused library — not a thin wrapper
  around a larger ecosystem.

### Alternative 3: GDAL VRT warped overlap

Construct a GDAL VRT with a border buffer, apply the kernel via GDAL processing API.

**Rejected because:**
- Requires GDAL Python bindings (osgeo.gdal), which are not available in all
  environments (different package from rasterio's bundled GDAL).
- No Python-level kernel composability — limited to GDAL's built-in operations.
- Not applicable to user-defined kernels.

## Consequences

- **Positive:** Implementation is straightforward, parallelisable, and provably correct.
- **Positive:** Memory footprint per tile is `(tile_size + 2*ghost)^2 * 8 bytes`, which
  is small and predictable.
- **Negative:** For very large kernel radii (e.g., r = tile_size/2), the buffered read
  may approach the size of two tiles; users should choose tile_size > 4 * kernel_radius.
- **Neutral:** Edge pixels use raster-edge clamping (same as gdaldem), not circular
  padding or reflection.
