"""Tests for the geometric median used by `outlier-audit` and `permdisp`."""

from __future__ import annotations

import numpy as np


def test_spatial_median_goes_past_a_sample_that_is_not_the_median():
    from amplisentinel.outlier_audit import _spatial_median

    # The median of each column falls on the last point, which is not the geometric median
    points = np.array([[4.0, 2.0], [-1.0, 2.0], [5.0, 2.0], [2.0, -1.0], [4.0, -4.0], [1.0, 2.0], [4.0, 0.0]])
    start = np.median(points, axis=0)
    assert start.tolist() == points[0].tolist()
    found = _spatial_median(points)

    def total(p):
        return np.linalg.norm(points - p, axis=1).sum()

    assert total(found) < total(start) - 0.01
    assert all(total(found + s) >= total(found) for s in 1e-3 * np.vstack([np.eye(2), -np.eye(2)]))

    # Here one sample is the median: the others pull it with a force of at most 1
    points = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.1], [0.0, 1.0], [0.1, -1.0]])
    assert _spatial_median(points).tolist() == [0.0, 0.0]
