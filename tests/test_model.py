import joblib
import pandas as pd
import numpy as np
import pytest
import json

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not ((ROOT / "data" / "final_rentals.csv").exists() and (ROOT / "models" / "rentwise_model.joblib").exists()),
    reason="original dataset / Ridge model are git-ignored; build them with the preprocessing scripts",
)


@pytest.fixture(scope="module")
def model():
    return joblib.load(
        ROOT / "models" / "rentwise_model.joblib"
    )


@pytest.fixture(scope="module")
def sample(model):
    data = pd.DataFrame([{
        "floor_area": 65.0,
        "number_of_rooms": 2,
        "number_of_bathrooms": 1,
        "floor": 4,
        "floors_in_the_building": 8,
        "ceiling_height": 2.8,
        "new_construction": 0.0,
        "elevator": 1.0,
        "construction_type": "stone",
        "balcony": "open balcony",
        "furniture": "available",
        "renovation": "euro renovation",
        "location": "yerevan › arabkir"
    }])

    return data[list(model.feature_names_in_)]


def test_model_file_exists():
    assert (
        ROOT / "models" / "rentwise_model.joblib"
    ).exists()


def test_model_loading(model):
    assert callable(model.predict)


def test_feature_count(model):
    assert model.n_features_in_ == 13


def test_prediction_shape(model, sample):
    prediction = model.predict(sample)
    assert prediction.shape == (1,)


def test_positive_prediction(model, sample):
    prediction = model.predict(sample)[0]
    assert prediction > 0


def test_finite_prediction(model, sample):
    prediction = model.predict(sample)[0]
    assert np.isfinite(prediction)


def test_prediction_consistency(model, sample):
    first = model.predict(sample)
    second = model.predict(sample)
    np.testing.assert_allclose(first, second)


def test_batch_prediction(model, sample):
    batch = pd.concat([sample] * 5, ignore_index=True)
    predictions = model.predict(batch)
    assert len(predictions) == 5
    assert np.isfinite(predictions).all()


def test_no_target_leakage_features(model):
    assert "price" not in model.feature_names_in_
    assert "price_per_m2" not in model.feature_names_in_


def test_saved_model_metrics():
    with open(ROOT / "docs" / "final_model_metrics.json") as file:
        metrics = json.load(file)

    assert metrics["mae"] == pytest.approx(78635.79, abs=1)
    assert metrics["rmse"] == pytest.approx(107800.87, abs=1)
    assert metrics["r2"] == pytest.approx(0.4488, abs=0.0001)