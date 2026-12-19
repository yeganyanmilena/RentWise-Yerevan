"""Central configuration. Every value can be overridden with an env var."""
from __future__ import annotations

import os
import hmac
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(__file__).resolve().parent


def _env(name: str, default):
    return type(default)(os.environ.get(name, default))


DATA_DIR = Path(os.environ.get("RENTWISE_DATA_DIR", ROOT / "data"))
DB_PATH = Path(os.environ.get("RENTWISE_DB", DATA_DIR / "rentwise.db"))
MODEL_PATH = Path(os.environ.get("RENTWISE_MODEL", ROOT / "models" / "rentwise_geo_model.joblib"))
POI_PATH = Path(os.environ.get("RENTWISE_POI", PKG / "data" / "yerevan_poi.json"))
TBOX_PATH = PKG / "ontology" / "yerevan.ttl"
DEMO_DB_PATH = DATA_DIR / "rentwise_demo.db"
HISTORICAL_DB_PATH = DATA_DIR / "rentwise_historical.db"
DEMO_MODEL_PATH = ROOT / "models" / "rentwise_geo_model.DEMO.joblib"
REAL_DATASET = DATA_DIR / "final_rentals.csv"          # produced by the original pipeline
HARVEST_SELECTORS = PKG / "harvest" / "selectors.json"

# --- automation / lifecycle -------------------------------------------------
STALE_AFTER_DAYS = _env("RENTWISE_STALE_DAYS", 10)    # weekly harvest: tolerates ONE missed run, then 'expired'
PURGE_AFTER_DAYS = _env("RENTWISE_PURGE_DAYS", 90)    # expired for 90 d   -> deleted
REQUEST_DELAY_S = _env("RENTWISE_DELAY", 3.0)         # politeness delay between page fetches
USER_AGENT = os.environ.get(
    "RENTWISE_UA", "RentWiseBot/2.0 (academic project, UFAR; contact: set RENTWISE_UA)"
)

# --- fraud / review ---------------------------------------------------------
REVIEW_RISK_THRESHOLD = _env("RENTWISE_REVIEW_RISK", 45)   # risk score 0-100
Z_OVERPRICED = 2.0                                          # > +2 sigma
Z_BAIT = -2.0                                               # < -2 sigma

# --- geography --------------------------------------------------------------
YEREVAN_RADIUS_KM = 15.0                                    # farther than this = not Yerevan


def resolve_db_path() -> Path:
    """Prefer explicitly selected or paired real inventory; do not mix demo and real."""
    if "RENTWISE_DB" in os.environ:
        return Path(os.environ["RENTWISE_DB"])
    if MODEL_PATH.exists():
        if DB_PATH.exists():
            return DB_PATH
        if HISTORICAL_DB_PATH.exists():
            return HISTORICAL_DB_PATH
    if DEMO_DB_PATH.exists() and DEMO_MODEL_PATH.exists():
        return DEMO_DB_PATH
    return DB_PATH


def resolve_model_path() -> Path:
    if "RENTWISE_MODEL" in os.environ:
        return Path(os.environ["RENTWISE_MODEL"])
    return DEMO_MODEL_PATH if resolve_db_path() == DEMO_DB_PATH else MODEL_PATH


def admin_authorized(key: str | None) -> bool:
    """Fail closed, even when no key is configured."""
    expected = os.environ.get("RENTWISE_API_KEY", "")
    return bool(expected and key and hmac.compare_digest(expected.encode(), key.encode()))
