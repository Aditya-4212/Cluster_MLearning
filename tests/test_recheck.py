"""Regression tests for the line-by-line recheck fixes."""
import math

import numpy as np
import pandas as pd

from pipeline.steps import generate_report
from utils.charts import silhouette_sweep

def test_report_uses_share_of_magnitude_for_negative_means():
    # Overall mean is -10; both clusters sit within 10% of it, so both are near-average.
    # The old "* 1.1 / * 0.9" thresholds flagged both as "above-average" for negative means.
    df = pd.DataFrame({
        "a": [-9.5] * 4 + [-10.5] * 4,
        "Cluster": [0] * 4 + [1] * 4,
    })
    report = generate_report(df, {"Clusters": 2}, "KMeans")
    assert "above-average" not in report
    assert "below-average" not in report
    assert report.count("near-average across all features") == 2


def test_report_still_flags_clear_differences():
    df = pd.DataFrame({
        "a": [-20.0] * 4 + [-5.0] * 4,
        "Cluster": [0] * 4 + [1] * 4,
    })
    report = generate_report(df, {"Clusters": 2}, "KMeans")
    assert "above-average a" in report
    assert "below-average a" in report


def test_silhouette_sweep_gap_is_not_a_zero_score():
    # 3 points cannot form 4 clusters, so K=4 cannot be scored and must be a gap.
    X = np.array([[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]])
    fig = silhouette_sweep(X, max_k=4)
    last = fig.data[0].y[-1]
    assert last is None or math.isnan(last)
