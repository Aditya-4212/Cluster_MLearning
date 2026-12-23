from pathlib import Path

import pytest
from sklearn.datasets import make_blobs

from config.settings import ALGO_INFO
import pipeline.steps as steps
from pipeline.steps import _build_model, _search_scores

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("algo", list(ALGO_INFO))
def test_every_listed_algorithm_builds_and_fits(algo):
    X, _ = make_blobs(n_samples=120, centers=3, random_state=0)
    labels = _build_model(algo, {}).fit_predict(X)
    assert len(labels) == 120


def test_every_algorithm_has_an_info_card():
    assert set(ALGO_INFO) == {"KMeans", "DBSCAN", "Agglomerative"}
    for info in ALGO_INFO.values():
        assert info["desc"] and info["best"] and info["worst"]


def test_unknown_algorithm_is_rejected():
    with pytest.raises(ValueError):
        _build_model("NotAnAlgorithm", {})


def test_search_scores_keep_a_real_zero(monkeypatch):
    monkeypatch.setattr("pipeline.common.safe_silhouette", lambda X, l: 0.0)
    monkeypatch.setattr("pipeline.common.safe_davies_bouldin", lambda X, l: 0.0)
    assert _search_scores([[0.0]], [0]) == (0.0, 0.0)


def test_search_scores_use_sentinels_only_when_missing(monkeypatch):
    monkeypatch.setattr("pipeline.common.safe_silhouette", lambda X, l: None)
    monkeypatch.setattr("pipeline.common.safe_davies_bouldin", lambda X, l: None)
    assert _search_scores([[0.0]], [0]) == (-1, 999)


def test_dendrogram_is_removed_from_the_project():
    for path in ROOT.rglob("*"):
        if not path.is_file() or "tests" in path.parts or ".git" in path.parts:
            continue
        if path.suffix not in {".py", ".md", ".txt", ".toml", ".json"}:
            continue
        assert "dendrogram" not in path.read_text(encoding="utf-8").lower(), str(path)
