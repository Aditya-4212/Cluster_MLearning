from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from streamlit.testing.v1 import AppTest

from config.settings import ALGO_INFO, SESSION_DEFAULTS

APP = Path(__file__).resolve().parents[1] / "app.py"


def make_df():
    X, y = make_blobs(n_samples=90, centers=3, n_features=3, random_state=1)
    df = pd.DataFrame(X, columns=["f1", "f2", "f3"])
    df.loc[5, "f1"] = np.nan
    df["group"] = np.where(y == 0, "a", "b")
    return df


def run_app(df=None):
    at = AppTest.from_file(str(APP), default_timeout=180)
    if df is not None:
        at.session_state["df_raw"] = df
    at.run()
    return at


def find_button(at, key=None, label=None):
    for b in at.button:
        if key is not None and b.key == key:
            return b
        if label is not None and label in b.label:
            return b
    raise AssertionError(f"button not found: key={key} label={label}")


def clean_df():
    return make_df().dropna().reset_index(drop=True)


def test_app_starts_without_errors():
    at = run_app()
    assert not at.exception


def go(step, **state):
    """Start a fresh app session on `step` with the given state.

    AppTest keeps widget state from the previous page after st.rerun() moves to a
    different page, so each page change is checked in a new session. The app itself
    does not have this problem in a browser."""
    at = AppTest.from_file(str(APP), default_timeout=180)
    for k, v in state.items():
        at.session_state[k] = v
    at.session_state["step"] = step
    at.run()
    return at


def test_full_manual_flow_reaches_results():
    at = run_app(make_df())
    find_button(at, key="nav_2").click().run()
    assert not at.exception

    find_button(at, key="clean_apply").click().run()
    assert not at.exception
    assert at.session_state.step == 3
    assert at.session_state["preprocessing_done"]
    df_clean = at.session_state["df_clean"]
    assert df_clean is not None

    at = go(3, df_clean=df_clean, preprocessing_done=True)
    find_button(at, key="features_proceed").click().run()
    assert not at.exception
    assert at.session_state.step == 4
    assert at.session_state["engineering_done"]
    df_eng = at.session_state["df_engineered"]
    assert df_eng is not None

    at = go(4, df_clean=df_clean, df_engineered=df_eng,
            preprocessing_done=True, engineering_done=True)
    find_button(at, key="train_manual").click().run()
    assert not at.exception
    assert at.session_state["clustering_done"]
    assert len(at.session_state["labels"]) == len(df_eng)

    state = {k: at.session_state[k] for k in [
        "df_clean", "df_engineered", "X_processed", "labels", "model",
        "model_name", "metrics", "clustering_done", "preprocessing_done",
        "engineering_done"]}
    at = go(5, **state)
    assert not at.exception
    assert at.session_state.step == 5


@pytest.mark.parametrize("algo", list(ALGO_INFO))
def test_each_algorithm_trains_from_the_ui(algo):
    at = run_app()
    at.session_state["df_clean"] = clean_df()
    at.session_state["step"] = 4
    at.run()
    algo_box = [s for s in at.selectbox if s.label == "Algorithm"][0]
    algo_box.set_value(algo).run()
    find_button(at, key="train_manual").click().run()
    assert not at.exception
    assert at.session_state["clustering_done"]
    assert at.session_state["model_name"] == algo


def test_automl_runs_and_stores_results():
    at = run_app()
    at.session_state["df_clean"] = clean_df()
    at.session_state["step"] = 4
    at.run()
    find_button(at, key="run_automl").click().run()
    assert not at.exception
    assert len(at.session_state["automl_results"]) > 0
    assert at.session_state["clustering_done"]


def test_created_features_do_not_leak_into_defaults():
    at = run_app()
    at.session_state["df_clean"] = make_df().dropna().reset_index(drop=True)
    at.session_state["step"] = 3
    at.run()
    find_button(at, key="create_ratio").click().run()
    assert not at.exception
    assert len(at.session_state["created_features"]) == 1
    assert SESSION_DEFAULTS["created_features"] == []


def test_recleaning_clears_stale_downstream_results():
    at = run_app(make_df())
    at.session_state["df_engineered"] = clean_df()
    at.session_state["engineering_done"] = True
    at.session_state["clustering_done"] = True
    at.session_state["labels"] = np.zeros(len(clean_df()), dtype=int)
    at.session_state["step"] = 2
    at.run()
    find_button(at, key="clean_apply").click().run()
    assert not at.exception
    assert at.session_state["df_engineered"] is None
    assert at.session_state["clustering_done"] is False
    assert at.session_state["labels"] is None


def test_results_page_renders_after_training():
    at = run_app()
    at.session_state["df_clean"] = clean_df()
    at.session_state["step"] = 4
    at.run()
    find_button(at, key="train_manual").click().run()
    assert at.session_state["clustering_done"]
    state = {k: at.session_state[k] for k in [
        "df_clean", "X_processed", "labels", "model", "model_name",
        "metrics", "clustering_done", "preprocessing_done"]}
    at = go(5, **state)
    assert not at.exception
    assert at.session_state.step == 5


def test_learn_page_renders_and_glossary_search_works():
    at = run_app()
    at.session_state["step"] = 6
    at.run()
    assert not at.exception
    at.text_input(key="glossary_search").input("silhouette").run()
    assert not at.exception


def test_eda_page_renders_with_data():
    at = run_app()
    at.session_state["df_raw"] = make_df()
    at.session_state["step"] = 1
    at.run()
    assert not at.exception
    assert at.session_state.eda_done
