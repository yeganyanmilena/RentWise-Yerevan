"""Public, aggregate YerevanEstate rent reference (CC BY 4.0).

Separate from RentWise's historical model and synthetic ad inventory. This is
a district-and-rooms monthly rent summary, not individual listing data.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

SOURCE_URL = "https://www.yerevanestate.am/api/press/rent.csv"
SOURCE_PAGE = "https://www.yerevanestate.am/en/press"
BUNDLED_CSV = Path(__file__).resolve().parent / "data" / "yerevanestate-rent-2026-11.csv"
FIELDS = ("district", "district_en", "month", "rooms", "median_rent_usd_month")
ROOMS = ("1", "2", "3", "4+")


@dataclass(frozen=True)
class Reference:
    records: list[dict]
    mode: str
    month: str
    detail: str = ""


def parse_csv(content: str) -> list[dict]:
    # A BOM and attribution comment are part of the publisher's CSV.
    raw_lines = [line for line in content.lstrip("\ufeff").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(raw_lines)))
    if reader.fieldnames is None or not set(FIELDS).issubset(reader.fieldnames):
        raise ValueError("Unexpected rental reference CSV schema")
    rows, seen = [], set()
    for r in reader:
        if any(r.get(f) is None for f in FIELDS):
            raise ValueError("Incomplete rental reference CSV row")
        slug = r["district"].strip()
        name = r["district_en"].strip()
        month = r["month"].strip()
        rooms = r["rooms"].strip()
        if not re.fullmatch(r"[a-z0-9_-]{1,50}", slug) or not name or len(name) > 80:
            raise ValueError("Invalid district label")
        if not re.fullmatch(r"20\d\d-(?:0[1-9]|1[0-2])", month) or rooms not in ROOMS:
            raise ValueError("Invalid observation period or room group")
        value = r["median_rent_usd_month"].strip()
        rent = float(value) if value else None
        if rent is not None and (not math.isfinite(rent) or rent <= 0):
            raise ValueError("Invalid median rent")
        key = (slug, month, rooms)
        if key in seen:
            raise ValueError("Duplicate district/month/room observation")
        seen.add(key)
        rows.append(dict(district=slug, district_en=name, month=month, rooms=rooms,
                         median_rent_usd_month=rent))
        if len(rows) > 2000:
            raise ValueError("Rental reference unexpectedly large")
    if not rows or not any(r["median_rent_usd_month"] is not None for r in rows):
        raise ValueError("No usable rental medians")
    newest = max(r["month"] for r in rows)
    return [r for r in rows if r["month"] == newest]


def fetch_csv() -> str:
    request = Request(SOURCE_URL, headers={"User-Agent": "RentWise-Yerevan/2.0 academic project"})
    with urlopen(request, timeout=8) as response:
        body = response.read(1_000_001)
    if len(body) > 1_000_000:
        raise ValueError("Rental reference response exceeds size limit")
    return body.decode("utf-8-sig")


def load_reference(fetch=True, fetcher=None) -> Reference:
    fallback = parse_csv(BUNDLED_CSV.read_text(encoding="utf-8-sig"))
    fallback_month = fallback[0]["month"]
    if fetch:
        try:
            rows = parse_csv((fetcher or fetch_csv)())
            if rows[0]["month"] < fallback_month:
                raise ValueError("Publisher response predates bundled reference")
            return Reference(rows, "publisher", rows[0]["month"])
        except (OSError, ValueError, TypeError, KeyError):
            return Reference(fallback, "bundled", fallback_month,
                             "Live reference temporarily unavailable; showing saved published data.")
    return Reference(fallback, "bundled", fallback_month, "Showing saved published data.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = load_reference(fetch=not args.offline)
    payload = {"source": SOURCE_PAGE, "license": "CC BY 4.0", "mode": result.mode,
               "month": result.month, "records": result.records, "detail": result.detail}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Source mode: {result.mode}; period: {result.month}; rows: {len(result.records)}")
    if result.detail:
        print(result.detail)


if __name__ == "__main__":
    main()
