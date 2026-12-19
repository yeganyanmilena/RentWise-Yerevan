"""Neighbourhood price indexes, recomputed from the live listing store.

Two complementary measures per scope (city / district / value tier):

* median price per m2 (+ quartiles, MAD) - simple, robust, easy to explain
* quality-adjusted index  QA = 100 * exp( median_i log(price_i / fair_price_i) )
  i.e. how far the *advertised* market sits from the model's fair value for the
  same apartments.  Because it compares like with like it is not distorted by a
  change in the *mix* of listings (more big flats this week, etc.) - the same idea
  as hedonic housing indexes.  100 = asking prices equal modelled fair value.

Listings flagged high-risk by the fraud engine are excluded, to reduce the influence of suspicious ads.  Snapshots are persisted, so the history outlives purged listings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rentwise.geo import haversine_km
from rentwise.ontology.ontology import YerevanOntology, get_ontology

MIN_N = 8


def _row(date, scope, sid, g: pd.DataFrame) -> dict:
    ppm2 = (g["price"] / g["floor_area"]).to_numpy(float)
    ok = g["fair_price"].notna() & (g["fair_price"] > 0)
    lr = np.log(g.loc[ok, "price"] / g.loc[ok, "fair_price"]).to_numpy(float)
    enough = len(g) >= MIN_N
    return {
        "snapshot_date": date, "scope": scope, "scope_id": sid, "n_active": int(len(g)),
        "median_ppm2": float(np.median(ppm2)) if enough else None,
        "p25_ppm2": float(np.percentile(ppm2, 25)) if enough else None,
        "p75_ppm2": float(np.percentile(ppm2, 75)) if enough else None,
        "mad_ppm2": float(1.4826 * np.median(np.abs(ppm2 - np.median(ppm2)))) if enough else None,
        "qa_index": float(100 * np.exp(np.median(lr))) if (enough and len(lr) >= MIN_N) else None,
        "qa_index_n": int(len(lr)),
    }


def snapshot(active: pd.DataFrame, snapshot_date: str, onto: YerevanOntology | None = None) -> pd.DataFrame:
    """Compute index rows for one date from the currently active listings."""
    onto = onto or get_ontology()
    d = active[(active["price"] > 0) & (active["floor_area"] > 0)].copy()
    if "risk_level" in d:
        d = d[d["risk_level"].fillna("low") != "high"]
    rows = []
    if len(d):
        rows.append(_row(snapshot_date, "city", "yerevan", d))
        for did, g in d.dropna(subset=["district_id"]).groupby("district_id"):
            rows.append(_row(snapshot_date, "district", did, g))
        ok = d["lat"].notna() & d["lon"].notna()
        if ok.any():
            tiers = onto.proximity_frame(d.loc[ok, "lat"], d.loc[ok, "lon"])["tier"].to_numpy()
            dd = d.loc[ok].assign(_tier=tiers)
            for t, g in dd.groupby("_tier"):
                rows.append(_row(snapshot_date, "tier", t, g))
    return pd.DataFrame(rows)


def with_changes(history: pd.DataFrame) -> pd.DataFrame:
    """Add week-over-week and 4-snapshot % change of the QA index and median price/m2."""
    h = history.sort_values(["scope", "scope_id", "snapshot_date"]).copy()
    for col, name in (("qa_index", "qa"), ("median_ppm2", "ppm2")):
        grp = h.groupby(["scope", "scope_id"])[col]
        h[f"{name}_wow_pct"] = (h[col] / grp.shift(1) - 1) * 100      # no fill_method: works on pandas 2 and 3
        h[f"{name}_4w_pct"] = (h[col] / grp.shift(4) - 1) * 100
    return h


def local_market(active: pd.DataFrame, lat: float, lon: float, radius_km: float | None = None) -> dict:
    """Live, point-level neighbourhood statistics: widen the radius until >= 10 ads are found."""
    d = active.dropna(subset=["lat", "lon"])
    d = d[(d["price"] > 0) & (d["floor_area"] > 0)]
    if "risk_level" in d:
        d = d[d["risk_level"].fillna("low") != "high"]
    if d.empty:
        return {"n": 0, "radius_km": None}
    dist = haversine_km(lat, lon, d["lat"].to_numpy(float), d["lon"].to_numpy(float))
    radii = [radius_km] if radius_km else [0.75, 1.5, 3.0, 6.0]
    for r in radii:
        sel = d[dist <= r]
        if len(sel) >= 10 or r == radii[-1]:
            if sel.empty:
                return {"n": 0, "radius_km": r}
            ppm2 = (sel["price"] / sel["floor_area"]).to_numpy(float)
            return {"n": int(len(sel)), "radius_km": r,
                    "median_ppm2": float(np.median(ppm2)),
                    "p25_ppm2": float(np.percentile(ppm2, 25)),
                    "p75_ppm2": float(np.percentile(ppm2, 75)),
                    "std_ppm2": float(np.std(ppm2, ddof=1)) if len(ppm2) > 1 else None}
    return {"n": 0, "radius_km": None}
