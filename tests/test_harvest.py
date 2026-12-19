from pathlib import Path

import pytest

from rentwise.harvest.models import make_listing
from rentwise.harvest.parser import parse_area, parse_floor, parse_listing_page, parse_price
from rentwise.harvest.sources import HtmlFolderSource, HtmlSource, RobotsDisallowed

FIX = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("text,amount,cur", [
    ("350,000 ֏", 350000, "AMD"), ("350 000 AMD", 350000, "AMD"), ("1.200.000 դր", 1200000, "AMD"),
    ("$600", 600 * 390, "USD"), ("€500.50", 500 * 420, "EUR"), ("negotiable", None, "AMD"), (None, None, "AMD"),
])
def test_parse_price(text, amount, cur):
    assert parse_price(text) == (amount, cur)


def test_parse_area_and_floor():
    assert parse_area("65 m²") == 65 and parse_area("90 sq.m") == 90 and parse_area("47,5 м2") == 47.5
    assert parse_floor("4/8") == (4, 8) and parse_floor("2 of 5") == (2, 5) and parse_floor("7") == (7, None)


def test_parse_fixture_page(onto):
    rows = parse_listing_page((FIX / "listing_page.html").read_text(encoding="utf-8"), "https://x.invalid/")
    assert len(rows) == 2                                   # card without an id is skipped
    a = make_listing(onto, **rows[0])
    assert a["price"] == 350000 and a["floor_area"] == 65 and a["floor"] == 4
    assert a["district_id"] == "arabkir" and a["geo_resolution"] == "district"
    b = make_listing(onto, **rows[1])
    assert b["price"] == 300 * 390 and b["geo_resolution"] == "point"      # lat/lon attributes win


def test_make_listing_rejects_garbage(onto):
    with pytest.raises(ValueError):
        make_listing(onto, id="x", source="t", price=10, floor_area=50, number_of_rooms=2)
    with pytest.raises(ValueError):
        make_listing(onto, id="x", source="t", price=300000, number_of_rooms=2)


def test_content_hash_ignores_contact_and_price(onto):
    base = dict(id="a", source="t", price=300000, floor_area=60, number_of_rooms=2, floor=3,
                floors_in_the_building=9, description="Nice flat 12", contact_id="c1")
    h1 = make_listing(onto, **base)["content_hash"]
    h2 = make_listing(onto, **{**base, "id": "b", "price": 150000, "contact_id": "c2"})["content_hash"]
    assert h1 == h2


def test_folder_source(onto):
    rows = list(HtmlFolderSource(FIX, base_url="https://x.invalid").fetch())
    assert len(rows) == 2


class _Resp:
    def __init__(self, text, code=200):
        self.text, self.status_code = text, code


class _Session:
    def __init__(self, robots):
        self.robots, self.headers, self.calls = robots, {}, []

    def get(self, url, timeout=0):
        self.calls.append(url)
        if url.endswith("/robots.txt"):
            return _Resp(self.robots)
        return _Resp((FIX / "listing_page.html").read_text(encoding="utf-8"))


def test_html_source_respects_robots_txt():
    s = _Session("User-agent: *\nDisallow: /")
    src = HtmlSource("https://x.invalid/rent", max_pages=1, delay_s=0, session=s)
    with pytest.raises(RobotsDisallowed):
        list(src.fetch())
    assert s.calls == ["https://x.invalid/robots.txt"]         # the listing page was never requested


def test_html_source_fetches_when_allowed():
    s = _Session("User-agent: *\nAllow: /")
    rows = list(HtmlSource("https://x.invalid/rent", max_pages=1, delay_s=0, session=s).fetch())
    assert len(rows) == 2


def test_osm_parser_and_merge(tmp_path):
    from rentwise.osm import merge_into_poi, parse_overpass
    payload = {"elements": [
        {"type": "node", "lat": 40.2, "lon": 44.5, "tags": {"name:en": "Test Station", "station": "subway"}},
        {"type": "node", "lat": 40.2, "lon": 44.5, "tags": {"name:en": "Test Station", "station": "subway"}},
        {"type": "way", "center": {"lat": 40.1, "lon": 44.4}, "tags": {"name": "Some University", "amenity": "university"}},
        {"type": "node", "tags": {"name": "no coords", "amenity": "university"}},
    ]}
    p = parse_overpass(payload)
    assert [m["name"] for m in p["metro"]] == ["Test Station"] and len(p["universities"]) == 1
    from rentwise import config
    poi = merge_into_poi(config.POI_PATH, p)
    assert poi["_meta"]["precision"] == "osm" and poi["metro"][0]["id"] == "test_station"
    assert len(poi["districts"]) == 12
