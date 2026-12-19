"""Shared helpers for the new RentWise pages."""
from __future__ import annotations

import streamlit as st

from rentwise.valuation import ValuationService

TIER_COLORS = {"Premium": "#7C3AED", "High": "#2563EB", "Standard": "#0D9488", "Peripheral": "#94A3B8"}
VERDICT_TEXT = {
    "suspiciously_low": ("Suspiciously low", "error"),
    "below_market": ("Below market", "info"),
    "fair": ("Fair price", "success"),
    "above_market": ("Above market", "warning"),
    "overpriced": ("Overpriced", "error"),
}
MAP_STYLE = "open-street-map"
CENTER = {"lat": 40.1850, "lon": 44.5150}


@st.cache_resource(show_spinner="Loading model, ontology and database...")
def get_service() -> ValuationService:
    return ValuationService()


def service_or_stop() -> ValuationService:
    try:
        return get_service()
    except Exception as exc:                                   # noqa: BLE001
        st.error("The geo model or listing database is not available yet.")
        st.code("python -m rentwise.jobs bootstrap-demo     # offline demo (synthetic data)\n"
                "python -m rentwise.train --csv data/final_rentals.csv   # real data", language="bash")
        st.caption(f"Details: {type(exc).__name__}: {exc}")
        st.stop()


def banner(svc: ValuationService) -> None:
    m = svc.meta()
    if m["model_is_demo"]:
        st.warning("**DEMO MODE** - the model and listings on this page are SYNTHETIC. "
                   "They demonstrate the pipeline; no number here describes the real market.",
                   icon="🧪")
    elif m["inventory_kind"] == "historical-snapshot":
        st.warning("HISTORICAL DATA — November 2022 to January 2023 rental asking prices, not today's market.")
    else:
        st.info("Real-data model: predictions reflect the model's training period. Check each inventory snapshot date.")
    if m["poi_precision"] != "osm":
        st.caption("Metro / university coordinates are approximate. Run "
                   "`python scripts/refresh_poi_from_osm.py` to load OpenStreetMap reference positions.")
