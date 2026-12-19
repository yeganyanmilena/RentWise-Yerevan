"""Listing-page parser: HTML -> raw listing dicts.

The CSS selectors live in ``selectors.json`` (not in code) so that when the
site changes its markup you edit one JSON file instead of Python.

IMPORTANT: the shipped selectors are ILLUSTRATIVE.  They match the fixture in
``tests/fixtures/listing_page.html``; open the real page in a browser, inspect
the markup and adjust ``selectors.json`` before harvesting live data.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from rentwise import config

# Approximate FX used only to normalise rare foreign-currency ads.  Override with
# RENTWISE_USD_AMD / RENTWISE_EUR_AMD; listings converted this way get a flag.
import os
FX_TO_AMD = {"AMD": 1.0,
             "USD": float(os.environ.get("RENTWISE_USD_AMD", 390)),
             "EUR": float(os.environ.get("RENTWISE_EUR_AMD", 420))}

_CURRENCY_PATTERNS = [
    ("USD", r"\$|usd|дол"),
    ("EUR", r"€|eur|евро"),
    ("AMD", r"֏|amd|դր|драм"),
]


def parse_price(text: str | None) -> tuple[float | None, str]:
    """'350,000 ֏' -> (350000.0, 'AMD'); '$600' -> (234000.0, 'USD')."""
    if not text:
        return None, "AMD"
    low = text.lower()
    if re.search(r"\b(?:rub|gbp|gel|try|aed|chf|cny|jpy|cad|aud|inr|irr)\b|₽|£|₾|₺|руб", low):
        return None, "unsupported"
    cur = "AMD"
    for name, pat in _CURRENCY_PATTERNS:
        if re.search(pat, low):
            cur = name
            break
    core = re.sub(r"[^\d.,\s]", "", text).strip()
    core = re.sub(r"[.,]\d{1,2}$", "", core)          # drop cents: '600.50' -> '600'
    digits = re.sub(r"\D", "", core)                  # '350,000' / '350 000' / '350.000' -> 350000
    if not digits:
        return None, cur
    return float(digits) * FX_TO_AMD[cur], cur


def parse_area(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:m|м|մ|sq)", text.lower())
    m = m or re.search(r"(\d+(?:[.,]\d+)?)", text)
    return float(m.group(1).replace(",", ".")) if m else None


def parse_int(text: str | None) -> int | None:
    m = re.search(r"\d+", text or "")
    return int(m.group()) if m else None


def parse_floor(text: str | None) -> tuple[int | None, int | None]:
    """'4/8', '4 of 8', '4 из 8' -> (4, 8)."""
    m = re.search(r"(\d+)\s*(?:/|of|из|՝)\s*(\d+)", text or "", flags=re.I)
    if m:
        return int(m.group(1)), int(m.group(2))
    n = parse_int(text)
    return (n, None)


def parse_bool(text: str | None) -> int | None:
    if text is None:
        return None
    low = text.strip().lower()
    if low in {"yes", "да", "այո", "1", "true", "available"}:
        return 1
    if low in {"no", "нет", "ոչ", "0", "false", "none"}:
        return 0
    return None


def load_selectors(path: Path | None = None) -> dict:
    return json.loads(Path(path or config.HARVEST_SELECTORS).read_text(encoding="utf-8"))


def _pick(node, cfg: dict | str | None):
    """Return text (or attribute) of the first matching selector in cfg."""
    if cfg is None:
        return None
    if isinstance(cfg, str):
        cfg = {"selector": cfg}
    for sel in str(cfg["selector"]).split("||"):          # '||' = fallbacks
        el = node.select_one(sel.strip())
        if el is None:
            continue
        val = el.get(cfg["attr"]) if cfg.get("attr") else el.get_text(" ", strip=True)
        if val:
            if cfg.get("regex"):
                m = re.search(cfg["regex"], val)
                val = m.group(1) if m else None
            return val
    return None


def parse_listing_page(html: str, base_url: str = "", selectors: dict | None = None,
                       source: str = "listam") -> list[dict]:
    """Parse one search-results page into raw listing dicts (before validation)."""
    sel = selectors or load_selectors()
    soup = BeautifulSoup(html, "lxml")
    out = []
    for card in soup.select(sel["card"]):
        f = sel["fields"]
        ext_id = _pick(card, f.get("external_id"))
        if not ext_id:
            continue
        price, currency = parse_price(_pick(card, f.get("price")))
        floor, floors_total = parse_floor(_pick(card, f.get("floor")))
        rec = {
            "id": f"{source}:{ext_id}",
            "source": source,
            "url": urljoin(base_url, _pick(card, f.get("url")) or ""),
            "title": _pick(card, f.get("title")),
            "description": _pick(card, f.get("description")),
            "location": _pick(card, f.get("location")),
            "contact_id": _pick(card, f.get("contact")),
            "price": price,
            "floor_area": parse_area(_pick(card, f.get("area"))),
            "number_of_rooms": parse_int(_pick(card, f.get("rooms"))),
            "number_of_bathrooms": parse_int(_pick(card, f.get("bathrooms"))),
            "floor": floor,
            "floors_in_the_building": floors_total,
            "ceiling_height": None,
            "elevator": parse_bool(_pick(card, f.get("elevator"))),
            "new_construction": parse_bool(_pick(card, f.get("new_construction"))),
            "construction_type": _pick(card, f.get("construction_type")),
            "balcony": _pick(card, f.get("balcony")),
            "furniture": _pick(card, f.get("furniture")),
            "renovation": _pick(card, f.get("renovation")),
            "lat": parse_float_attr(_pick(card, f.get("lat"))),
            "lon": parse_float_attr(_pick(card, f.get("lon"))),
            "_currency": currency,
        }
        out.append(rec)
    return out


def parse_float_attr(v) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None
