import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from gait_analysis_pipeline import nanmean_std_without_empty_warnings


def test_nanmean_std_preserves_all_missing_cells_without_warning():
    stacked = np.array([
        [[1.0, np.nan], [3.0, 5.0]],
        [[3.0, np.nan], [5.0, 7.0]],
    ])

    mean, sd = nanmean_std_without_empty_warnings(stacked)

    np.testing.assert_allclose(mean[:, 0], [2.0, 4.0])
    np.testing.assert_allclose(sd[:, 0], [1.0, 1.0])
    assert np.isnan(mean[0, 1])
    assert np.isnan(sd[0, 1])
    assert mean[1, 1] == 6.0
    assert sd[1, 1] == 1.0
