# cog-focal

Streaming focal/neighborhood raster operations on Cloud-Optimized GeoTIFFs with
ghost-buffered tile boundary correction.

Install from source: `pip install .`

Quickstart:

```python
from cog_focal import focal_op, slope_kernel

focal_op("dem.tif", "slope.tif", slope_kernel, kernel_radius=1)
```

## API reference

::: cog_focal.focal_op

::: cog_focal.compute_ghost_width

::: cog_focal.slope_kernel

::: cog_focal.aspect_kernel

::: cog_focal.hillshade_kernel

::: cog_focal.mean_kernel

::: cog_focal.std_kernel
