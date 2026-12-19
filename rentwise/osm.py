"""OpenStreetMap (Overpass API) loader for exact metro / university coordinates."""
from __future__ import annotations

import json
import re
from pathlib import Path

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

QUERY = """
[out:json][timeout:60];
area["name:en"="Yerevan"]["boundary"="administrative"]->.a;
(
  node(area.a)["railway"="station"]["station"="subway"];
  nwr(area.a)["amenity"="university"];
);
out center tags;
"""


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def parse_overpass(payload: dict) -> dict[str, list[dict]]:
    """Split an Overpass response into metro stations and universities (deduplicated by name)."""
    metro: dict[str, dict] = {}
    univ: dict[str, dict] = {}
    for el in payload.get("elements", []):
        tags = el.get("tags", {})
        name = tags.get("name:en") or tags.get("int_name") or tags.get("name")
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lon = el.get("lon") or el.get("center", {}).get("lon")
        if not name or lat is None or lon is None:
            continue
        item = {"id": _slug(name), "name": name, "lat": round(float(lat), 6), "lon": round(float(lon), 6)}
        if tags.get("station") == "subway":
            metro.setdefault(item["id"], item)
        elif tags.get("amenity") == "university":
            univ.setdefault(item["id"], item)
    return {"metro": sorted(metro.values(), key=lambda d: d["name"]),
            "universities": sorted(univ.values(), key=lambda d: d["name"])}


def merge_into_poi(poi_path: Path, parsed: dict[str, list[dict]]) -> dict:
    """Replace metro + universities in the POI file, keep centre and districts, mark precision=osm."""
    poi = json.loads(Path(poi_path).read_text(encoding="utf-8"))
    if parsed["metro"]:
        poi["metro"] = parsed["metro"]
    if parsed["universities"]:
        poi["universities"] = parsed["universities"]
    poi["_meta"]["precision"] = "osm"
    poi["_meta"]["note"] = "Metro stations and universities loaded from OpenStreetMap via the Overpass API."
    return poi
