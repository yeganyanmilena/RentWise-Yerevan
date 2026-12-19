"""Streamlit AppTest smoke + interaction tests for the v2 pages (use the synthetic demo artifacts)."""
import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "main.py")
PAGES = ["Fair-Price Check", "Price Index", "Review Queue", "Ontology Explorer"]


@pytest.fixture(scope="module")
def demo_env(service, tmp_path_factory):
    """Point the app at the test database and model through the same config hooks the app uses."""
    import os, rentwise.config as cfg
    from api.main import get_service
    import app.views.common as common
    model_path = tmp_path_factory.mktemp("m") / "m.joblib"
    service.model.save(model_path)
    os.environ["RENTWISE_DB"], os.environ["RENTWISE_MODEL"] = str(service.store.path), str(model_path)
    cfg.DB_PATH, cfg.MODEL_PATH = service.store.path, model_path
    yield
    os.environ.pop("RENTWISE_DB"); os.environ.pop("RENTWISE_MODEL")


def _app():
    return AppTest.from_file(APP, default_timeout=120).run()


@pytest.mark.parametrize("page", PAGES)
def test_every_v2_page_renders(demo_env, page):
    at = _app()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_fair_price_form_submission_shows_verdict(demo_env):
    at = _app()
    at.sidebar.radio[0].set_value("Fair-Price Check").run()
    at.number_input(key="lat").set_value(40.1850)
    price = [n for n in at.number_input if n.label.startswith("Advertised")][0]
    price.set_value(120_000)
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    boxes = [*at.markdown, *at.error, *at.success, *at.warning, *at.info]
    text = " ".join(str(b.value) for b in boxes)
    assert "σ" in text and ("Suspiciously low" in text or "Below market" in text)


def test_review_queue_resolution_button(demo_env, service, monkeypatch):
    monkeypatch.setenv("RENTWISE_API_KEY", "test-key")
    before = service.store.counts()["pending_reviews"]
    at = _app()
    at.sidebar.radio[0].set_value("Review Queue").run()
    at.text_input(key="review_access_key").set_value("test-key").run()
    [b for b in at.button if b.label == "Dismiss"][0].click().run()
    assert not at.exception
    assert service.store.counts()["pending_reviews"] == before - 1


def test_sparql_console(demo_env):
    at = _app()
    at.sidebar.radio[0].set_value("Ontology Explorer").run()
    [b for b in at.button if b.label == "Run query"][0].click().run()
    assert not at.exception and len(at.dataframe) >= 1
