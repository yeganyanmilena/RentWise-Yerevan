"""Replace the approximate metro/university coordinates with exact OpenStreetMap data.

    python scripts/refresh_poi_from_osm.py            # needs internet access
    python scripts/refresh_poi_from_osm.py --dry-run  # print what would change

Afterwards retrain the model (python -m rentwise.train ...) because the distance features change.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from rentwise import config
from rentwise.osm import OVERPASS_URL, QUERY, merge_into_poi, parse_overpass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--url", default=OVERPASS_URL)
    args = ap.parse_args()
    r = requests.post(args.url, data={"data": QUERY}, timeout=90,
                      headers={"User-Agent": config.USER_AGENT})
    r.raise_for_status()
    parsed = parse_overpass(r.json())
    print(f"metro stations: {len(parsed['metro'])}, universities: {len(parsed['universities'])}")
    for m in parsed["metro"]:
        print("  metro", m["name"], m["lat"], m["lon"])
    if len(parsed["metro"]) < 8:
        sys.exit("Fewer than 8 metro stations returned - refusing to overwrite (Yerevan has 10).")
    if args.dry_run:
        return
    poi = merge_into_poi(config.POI_PATH, parsed)
    config.POI_PATH.write_text(json.dumps(poi, ensure_ascii=False, indent=2), encoding="utf-8")
    print("updated", config.POI_PATH)


if __name__ == "__main__":
    main()
