import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not ((ROOT / "data" / "final_rentals.csv").exists() and (ROOT / "models" / "rentwise_model.joblib").exists()),
    reason="original dataset / Ridge model are git-ignored; build them with the preprocessing scripts",
)
APP = ROOT / "app" / "main.py"


def load_app():
    return AppTest.from_file(
        str(APP), default_timeout=60
    ).run()


def test_app_launch():
    app = load_app()
    assert not app.exception


def test_price_estimator_page():
    app = load_app()
    assert app.title[0].value == "Rental Price Estimator"


def test_market_analytics_page():
    app = load_app()
    app.sidebar.radio[0].set_value(
        "Market Analytics"
    ).run()

    assert not app.exception
    assert app.title[0].value == "Rental Market Analytics"
    assert app.metric[0].value == "13,218"


def test_methodology_page():
    app = load_app()
    app.sidebar.radio[0].set_value(
        "Methodology"
    ).run()

    assert not app.exception
    assert app.title[0].value == "About & Methodology"


def test_prediction_without_advertised_price():
    app = load_app()

    app.button[0].click().run()

    assert not app.exception
    assert len(app.metric) == 3
    assert app.metric[0].label == "Estimated monthly rent"


def test_prediction_with_advertised_price():
    app = load_app()

    for field in app.number_input:
        if field.label.startswith("Advertised monthly rent"):
            field.set_value(400000)

    app.button[0].click().run()

    assert not app.exception
    assert len(app.metric) == 5


def test_invalid_floor_validation():
    app = load_app()

    for field in app.number_input:
        if field.label == "Total floors in building":
            field.set_value(2)

        if field.label == "Apartment floor":
            field.set_value(4)

    app.button[0].click().run()

    assert not app.exception
    assert len(app.error) == 1
    assert "cannot exceed" in app.error[0].value
    assert len(app.metric) == 0