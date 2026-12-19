"""Regression tests for issues discovered in the ZIP review."""
from datetime import timedelta
import os

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_service
from rentwise import config, fraud
from rentwise.harvest.models import make_listing, utcnow
from rentwise.harvest.parser import parse_price
from rentwise.harvest.sources import HtmlSource, RobotsDisallowed
from rentwise.storage import Store


def test_unknown_currency_and_negated_scam_text():
    assert parse_price("10000 RUB") == (None, "unsupported")
    assert parse_price("350000 AMD")[0] == 350000
    assert fraud.text_signals("No prepayment required")[0] == 0
    assert fraud.text_signals("Please send prepayment")[0] > 0


def test_listing_invalid_coordinates_and_floor(onto):
    base = dict(id="a", source="test", price=300000, floor_area=60, number_of_rooms=2)
    with pytest.raises(ValueError, match="outside Yerevan"):
        make_listing(onto, **base, lat=51.5, lon=-0.1)
    with pytest.raises(ValueError, match="invalid apartment floor"):
        make_listing(onto, **base, floor=10, floors_in_the_building=2)
    with pytest.raises(ValueError, match="room count"):
        make_listing(onto, **{**base, "number_of_rooms": -1})


def test_provenance_and_source_scoped_expiration(tmp_path, onto):
    store = Store(tmp_path / "test.db")
    store.assert_data_kind("historical-snapshot")
    with pytest.raises(ValueError, match="cannot import"):
        store.assert_data_kind("synthetic-demo")
    store = Store(tmp_path / "sources.db")
    now = utcnow()
    for source in ["a", "b"]:
        row = make_listing(onto, id=source, source=source, price=300000, floor_area=65,
                           number_of_rooms=2, location="yerevan › arabkir")
        store.upsert_listing(row, now)
    assert store.mark_expired(now + timedelta(days=30), source="a") == 1
    assert store.get_listing("b")["status"] == "active"


def test_no_key_fail_closed_and_floor_validation(service, monkeypatch):
    monkeypatch.delenv("RENTWISE_API_KEY", raising=False)
    app.dependency_overrides[get_service] = lambda: service
    try:
        client = TestClient(app)
        q = client.get("/v1/review-queue").json()
        assert q
        assert client.post(f"/v1/review-queue/{q[0]['id']}/resolve",
                           json={"decision": "dismissed"}).status_code == 401
        params = dict(lat=40.185, lon=44.511, floor_area=65, floor=10,
                      floors_in_the_building=2)
        assert client.get("/v1/valuation", params=params).status_code == 422
        assert client.post("/v1/assess", json={
            "lat":40.185, "lon":44.511, "floor_area":65, "advertised_price":300000,
            "attributes":{"floor":10,"floors_in_the_building":2}}).status_code == 422
        assert client.get("/v1/local-market", params={"lat":51.5,"lon":-0.1}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_scraper_fails_closed_when_robots_unavailable():
    class Response:
        status_code = 503
        text = ""
    class Session:
        headers = {}
        def get(self, *args, **kwargs):
            return Response()
    with pytest.raises(RobotsDisallowed):
        list(HtmlSource("https://example.invalid", session=Session(), delay_s=0).fetch())
