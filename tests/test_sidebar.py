from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def sidebar_text(at):
    return [m.value for m in at.sidebar.markdown] + [c.value for c in at.sidebar.caption]


def test_sidebar_has_one_step_list():
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception
    nav = [b.key for b in at.sidebar.button if b.key and b.key.startswith("nav_")]
    assert nav == [f"nav_{i}" for i in range(7)]


def test_sidebar_has_no_second_checkpoint_list():
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    text = " ".join(sidebar_text(at))
    assert "ML Pipeline" not in text
    assert "Status" not in text
