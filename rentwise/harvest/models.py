"""Canonical listing record + enrichment (geocoding, hashing)."""
from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone

from rentwise.ontology.ontology import YerevanOntology, normalise_text

# Column names deliberately match the original RentWise `final_rentals.csv`.
NUMERIC = [
    "price", "floor_area", "number_of_rooms", "number_of_bathrooms", "floor",
    "floors_in_the_building", "ceiling_height", "new_construction", "elevator",
]
CATEGORICAL = ["construction_type", "balcony", "furniture", "renovation"]
TEXT = ["title", "description", "location", "url", "contact_id"]

REQUIRED = ["id", "source", "price", "floor_area", "number_of_rooms"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def content_hash(rec: dict) -> str:
    """Fingerprint of the *content* of an ad, independent of id/contact/price.

    Two ads with the same hash but different contacts or districts are the
    classic 'copied photos/description' rental-scam signature."""
    desc = re.sub(r"\d+", "#", normalise_text(rec.get("description") or ""))[:400]
    key = "|".join(str(rec.get(k)) for k in
                   ("floor_area", "number_of_rooms", "floor", "floors_in_the_building")) + "|" + desc
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def make_listing(onto: YerevanOntology | None = None, **kw) -> dict:
    """Validate + enrich a raw record. Raises ValueError when unusable."""
    rec = {k: kw.get(k) for k in
           ["id", "source", "url", "title", "description", "location", "contact_id",
            "lat", "lon", *NUMERIC, *CATEGORICAL]}
    for k in NUMERIC + ["lat", "lon"]:
        rec[k] = _num(rec[k])
    for k in CATEGORICAL:
        v = rec[k]
        rec[k] = normalise_text(v) if isinstance(v, str) and v.strip() else "unknown"
    for k in ("title", "description", "location", "url", "contact_id"):
        rec[k] = (str(rec[k]).strip() if rec[k] is not None else None)

    missing = [k for k in REQUIRED if rec.get(k) in (None, "")]
    if missing:
        raise ValueError(f"missing required fields: {missing}")
    if not (5_000 <= rec["price"] <= 20_000_000):
        raise ValueError(f"implausible price {rec['price']}")
    if not (8 <= rec["floor_area"] <= 1000):
        raise ValueError(f"implausible area {rec['floor_area']}")

    rooms = rec["number_of_rooms"]
    if not (1 <= rooms <= 10 and rooms.is_integer()):
        raise ValueError("implausible room count")
    if rec["floor"] is not None and rec["floors_in_the_building"] is not None:
        if not 0 <= rec["floor"] <= rec["floors_in_the_building"]:
            raise ValueError("invalid apartment floor")
    # Pseudonymize contact identifiers; do not persist raw phone numbers.
    if rec["contact_id"]:
        rec["contact_id"] = hashlib.sha256(rec["contact_id"].encode()).hexdigest()

    # --- geocoding: exact coordinates > district centroid > none
    rec["geo_resolution"], rec["district_id"] = "none", None
    if onto is not None:
        did = onto.resolve_district_text(" ".join(filter(None, [rec["location"], rec["title"]])))
        rec["district_id"] = did
        if rec["lat"] is not None and rec["lon"] is not None:
            if not (-90 <= rec["lat"] <= 90 and -180 <= rec["lon"] <= 180):
                raise ValueError("invalid coordinates")
            assessment = onto.assess(rec["lat"], rec["lon"], use_sparql=False)
            if not assessment.in_yerevan:
                raise ValueError("outside Yerevan service radius")
            rec["geo_resolution"] = "point"
            rec["district_id"] = assessment.district_id
        elif did is not None:
            rec["lat"], rec["lon"] = onto.district_centroid(did)
            rec["geo_resolution"] = "district"
    rec["content_hash"] = content_hash(rec)
    return rec
