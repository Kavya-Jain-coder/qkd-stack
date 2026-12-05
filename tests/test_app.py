"""Smoke test of the Streamlit demo: render and run real sessions through the UI."""

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file("../streamlit_app.py", default_timeout=180)
    return at.run()


def test_renders(app):
    assert not app.exception
    assert len(app.tabs) == 4


def test_bb84_session_and_intercept_abort(app):
    app.button[0].click().run()
    assert not app.exception
    assert len(app.success) == 1  # default settings: secure key
    app.radio[0].set_value("Intercept-resend").run()
    [s for s in app.slider if "intercepted" in s.label][0].set_value(0.5).run()
    app.button[0].click().run()
    assert not app.exception
    assert any("ABORT" in e.value for e in app.error)


def test_e91_compromised_devices_abort(app):
    [s for s in app.slider if "pre-programmed" in s.label][0].set_value(1.0).run()
    app.button[1].click().run()
    assert not app.exception
    assert any("Bell violation" in e.value for e in app.error)
