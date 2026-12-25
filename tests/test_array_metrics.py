import numpy as np
import pytest
from dinkster_api.v1 import array_metrics


def test_partial_corner_counts_once_and_preserves_alpha_error() -> None:
    a = np.zeros((1, 9, 9, 4))
    b = a.copy()
    b[0, -1, -1, -1] = 0.5
    scores = array_metrics(a, b, image=True)
    assert scores["ssim_8x8_data_range_1"] == pytest.approx((15 + 0.0001 / 0.2501) / 16)
    assert scores["mean_squared_error"] == pytest.approx(0.25 / a.size)
    assert scores["cosine_similarity"] == 0
