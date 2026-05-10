# SPDX-License-Identifier: MIT
"""Unit tests for ghost buffer computation."""
from __future__ import annotations

import pytest

from cog_focal.ghost import compute_ghost_width, compute_ghost_window


class TestComputeGhostWidth:
    def test_radius_1(self):
        assert compute_ghost_width(1) == 1

    def test_radius_3(self):
        assert compute_ghost_width(3) == 3

    def test_radius_10(self):
        assert compute_ghost_width(10) == 10

    def test_invalid_zero(self):
        with pytest.raises(ValueError, match="positive integer"):
            compute_ghost_width(0)

    def test_invalid_negative(self):
        with pytest.raises(ValueError):
            compute_ghost_width(-2)

    def test_invalid_float(self):
        with pytest.raises(ValueError):
            compute_ghost_width(1.5)  # type: ignore[arg-type]


class TestComputeGhostWindow:
    """Test ghost window computation for interior and edge tiles."""

    def test_interior_tile(self):
        # Interior tile: ghost window should extend ghost pixels in all directions
        gc, gr, gw, gh, oc, orr, ow, oh = compute_ghost_window(
            col_off=32, row_off=32, width=32, height=32,
            ghost=1, raster_width=128, raster_height=128
        )
        assert gc == 31  # col_off - ghost
        assert gr == 31
        assert gw == 34  # width + 2*ghost
        assert gh == 34
        assert oc == 1   # col_off - gc_clamped
        assert orr == 1
        assert ow == 32  # interior width unchanged
        assert oh == 32

    def test_top_left_corner_tile(self):
        # At origin: ghost clamps to 0
        gc, gr, gw, gh, oc, orr, ow, oh = compute_ghost_window(
            col_off=0, row_off=0, width=32, height=32,
            ghost=1, raster_width=128, raster_height=128
        )
        assert gc == 0
        assert gr == 0
        assert gw == 33  # only extends right/down
        assert gh == 33
        assert oc == 0   # no left ghost
        assert orr == 0
        assert ow == 32
        assert oh == 32

    def test_bottom_right_corner_tile(self):
        gc, gr, gw, gh, oc, orr, ow, oh = compute_ghost_window(
            col_off=96, row_off=96, width=32, height=32,
            ghost=1, raster_width=128, raster_height=128
        )
        assert gc == 95
        assert gr == 95
        assert gw == 33  # only extends left/up; right edge clamped
        assert gh == 33
        assert oc == 1
        assert orr == 1

    def test_left_edge_tile(self):
        gc, gr, gw, gh, oc, orr, ow, oh = compute_ghost_window(
            col_off=0, row_off=32, width=32, height=32,
            ghost=2, raster_width=128, raster_height=128
        )
        assert gc == 0    # clamped at left
        assert oc == 0    # no left ghost in result
        assert gw == 34   # right ghost only: 32 + 2

    def test_ghost_width_equals_interior_trim(self):
        """Interior offset must equal actual ghost on that side."""
        for ghost in (1, 2, 3):
            _, _, _, _, oc, orr, ow, oh = compute_ghost_window(
                col_off=64, row_off=64, width=32, height=32,
                ghost=ghost, raster_width=256, raster_height=256
            )
            assert oc == ghost, f"ghost={ghost}: out_col={oc}"
            assert orr == ghost
