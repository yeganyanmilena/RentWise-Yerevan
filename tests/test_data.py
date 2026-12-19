import pandas as pd
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "final_rentals.csv").exists(),
    reason="original dataset / Ridge model are git-ignored; build them with the preprocessing scripts",
)


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(ROOT / "data" / "final_rentals.csv")


def test_dataset_not_empty(data):
    assert len(data) > 0


def test_dataset_size(data):
    assert len(data) == 13218


def test_no_missing_values(data):
    assert data.isnull().sum().sum() == 0


def test_positive_prices(data):
    assert (data["price"] > 0).all()


def test_valid_floor_area(data):
    assert data["floor_area"].between(13, 500).all()


def test_valid_room_count(data):
    assert data["number_of_rooms"].between(1, 8).all()


def test_valid_bathrooms(data):
    assert data["number_of_bathrooms"].between(1, 3).all()


def test_valid_floor(data):
    assert (data["floor"] >= 1).all()
    assert (
        data["floor"] <= data["floors_in_the_building"]
    ).all()


def test_valid_ceiling_height(data):
    assert data["ceiling_height"].between(2.5, 3.5).all()


def test_binary_features(data):
    for column in ["new_construction", "elevator"]:
        assert data[column].isin([0, 1]).all()


def test_yerevan_locations(data):
    assert data["location"].str.contains(
        r"yerevan|երևան|երեւան|ереван",
        case=False,
        na=False
    ).all()