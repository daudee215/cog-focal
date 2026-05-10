# cog-focal — Roadmap

## v0.1.0 (current)

- Ghost-buffered streaming for slope, aspect, hillshade, mean, std kernels.
- Direct COG/GeoTIFF read via rasterio (no xarray/dask required).
- Parallel tile processing via `concurrent.futures.ThreadPoolExecutor`.
- Seam-artifact unit test proving correctness at tile boundaries.
- Benchmark suite on ≥4096×4096 synthetic DEM.

## v0.2.0 (next)

- CLI entry point: `cog-focal slope dem.tif slope.tif --tile-size 512 --workers 4`.
- Additional built-in kernels: TPI (Topographic Position Index), TRI, roughness.
- Multi-band input support (apply kernel per band, output multi-band).
- Streaming output to Cloud-Optimized GeoTIFF with correct overview generation.
- Kernel radius validation against tile_size (raise early if r > tile_size/2).
- Remote COG support tested against AWS S3 and Google Cloud Storage.

## v1.0.0 (stable goal)

- Stable public API with semantic versioning guarantees.
- Performance parity with gdaldem for terrain kernels (within 2×).
- Full mypy strict compliance and public type stubs.
- mkdocs API reference with worked examples for each kernel.
- PyPI release with manylinux wheel.
- Integration with STAC metadata: read COG URL from STAC item asset.
- Plugin interface for third-party kernels (entry_points).
