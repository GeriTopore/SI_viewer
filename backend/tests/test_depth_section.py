import numpy as np
import pytest

from si_viewer.processing.depth_section import depth_section


def stack():
    rng = np.random.default_rng(0)
    return rng.random((5, 6, 8)).astype(np.float32)  # [slice, row, column]


def test_along_rows_is_the_mean_over_rows():
    s = stack()
    out, step = depth_section(s, (0.5, 0.5), (1.0, 0.0))
    assert step == 0.5
    np.testing.assert_allclose(out, s.mean(axis=1), rtol=1e-6)


def test_along_columns_is_the_mean_over_columns():
    s = stack()
    out, _ = depth_section(s, (1.0, 1.0), (0.0, 1.0))
    np.testing.assert_allclose(out, s.mean(axis=2), rtol=1e-6)


def test_a_slab_keeps_only_its_rows():
    s = stack()
    # Normal along rows; rows 2 and 3 (centres at -0.5 and 0.5 from the middle).
    out, _ = depth_section(s, (1.0, 1.0), (1.0, 0.0), (0.0, 1.0, -0.6, 0.6))
    np.testing.assert_allclose(out, s[:, 2:4].mean(axis=1), rtol=1e-6)


def test_a_turned_direction_covers_every_pixel_once():
    s = np.ones((2, 6, 8), np.float32)
    a = np.sqrt(0.5)
    out, _ = depth_section(s, (1.0, 1.0), (a, a))
    assert np.all(np.isnan(out) | (out == 1))
    assert np.isfinite(out).sum(axis=1).min() > 8


def test_pixels_a_little_wider_than_tall_leave_no_empty_column():
    s = np.ones((2, 40, 308), np.float32)
    out, step = depth_section(s, (0.0505, 0.05), (1.0, 0.0))
    assert step == 0.0505 and out.shape == (2, 308) and not np.isnan(out).any()
    out, step = depth_section(s, (0.05, 0.0505), (0.0, 1.0))
    assert step == 0.0505 and out.shape == (2, 40) and not np.isnan(out).any()


def test_a_slab_outside_the_region_is_refused():
    with pytest.raises(ValueError, match="misses"):
        depth_section(stack(), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0, 50, 60))
