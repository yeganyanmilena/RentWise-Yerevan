"""ValuationService - the single entry point used by the REST API, the Streamlit
pages and the weekly jobs.  It composes ontology + ML model + live market + fraud."""
from __future__ import annotations

import math
import hashlib

import numpy as np
import pandas as pd

from rentwise import config, fraud, index as index_mod
from rentwise.harvest.models import content_hash
from rentwise.model import FairPriceModel
from rentwise.ontology.ontology import YerevanOntology, get_ontology
from rentwise.storage import Store

VERDICTS = [(-2.0, "suspiciously_low"), (-1.0, "below_market"), (1.0, "fair"),
            (2.0, "above_market"), (math.inf, "overpriced")]


def verdict_from_z(z: float) -> str:
    for upper, name in VERDICTS:
        if z < upper:
            return name
    return "overpriced"


def norm_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


class ValuationService:
    def __init__(self, model: FairPriceModel | None = None, onto: YerevanOntology | None = None,
                 store: Store | None = None):
        self.onto = onto or get_ontology()
        self.model = model or FairPriceModel.load(config.resolve_model_path())
        self.store = store or Store(config.resolve_db_path())
        counts = self.store.counts()
        if counts["total"] and (counts["demo_rows"] != (counts["total"] if self.model.is_demo else 0)):
            raise ValueError("Model and database provenance differ; select matching artifacts")

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _frame(lat, lon, area, attrs: dict) -> pd.DataFrame:
        a = {k: v for k, v in (attrs or {}).items() if v is not None}
        row = {"lat": lat, "lon": lon, "floor_area": float(area)}
        row["number_of_rooms"] = a.pop("number_of_rooms", max(1, round(area / 27)))
        row.update(a)
        return pd.DataFrame([row])

    def meta(self) -> dict:
        c = self.store.counts()
        return {"model_data_source": self.model.data_source, "model_is_demo": self.model.is_demo,
                "inventory_kind": self.store.get_meta("data_kind", "unknown"),
                "poi_precision": self.onto.precision, "db": c,
                "geo_resolution_of_model": self.model.resolution}

    # -------------------------------------------------------------- valuation
    def valuation(self, lat: float, lon: float, floor_area: float, attrs: dict | None = None) -> dict:
        loc = self.onto.assess(lat, lon)
        if not loc.in_yerevan:
            raise ValueError("Coordinates outside the Yerevan service radius")
        a = attrs or {}
        if a.get("floor") is not None and a.get("floors_in_the_building") is not None:
            if a["floor"] > a["floors_in_the_building"]:
                raise ValueError("Apartment floor cannot exceed total floors")
        df = self._frame(lat, lon, floor_area, attrs)
        p = self.model.predict(df, self.onto).iloc[0]
        active = self.store.frame("active")
        market = index_mod.local_market(active, lat, lon)
        snaps = self.store.snapshots("district", loc.district_id) if loc.district_id else pd.DataFrame()
        idx = None
        if len(snaps):
            last = snaps.iloc[-1]
            idx = {"snapshot_date": last.snapshot_date, "qa_index": _f(last.qa_index),
                   "median_ppm2": _f(last.median_ppm2), "n_active": int(last.n_active)}
        q = self.model.cal.conformal_q
        return {
            "coordinates": {"lat": lat, "lon": lon},
            "in_yerevan": loc.in_yerevan,
            "fair_price_amd": round(float(p.fair_price)),
            "price_per_m2_amd": round(float(p.fair_price) / floor_area),
            "std_dev_log": round(float(p.sigma_log), 4),
            "std_dev_amd": round(float(p.sigma_amd)),
            "interval_90": {"low": round(float(p.interval_low)), "high": round(float(p.interval_high)),
                            "conformal_multiplier": round(q, 3)},
            "location": loc.to_dict(),
            "tier_baseline_ppm2": _f(p.tier_baseline_ppm2),
            "inventory_kind": self.store.get_meta("data_kind", "unknown"),
            "local_market": market,
            "district_index": idx,
            "model": {"geo_resolution": str(p.geo_resolution), "trained_on": self.model.data_source,
                      "demo": self.model.is_demo},
        }

    def assess(self, lat: float, lon: float, floor_area: float, advertised_price: float,
               attrs: dict | None = None, description: str | None = None,
               contact_id: str | None = None, title: str | None = None) -> dict:
        base = self.valuation(lat, lon, floor_area, attrs)
        mu = math.log(base["fair_price_amd"])
        sigma = base["std_dev_log"]
        z = (math.log(advertised_price) - mu) / sigma
        diff = advertised_price - base["fair_price_amd"]

        row = {"id": "__query__", "price": advertised_price, "floor_area": floor_area, "z_score": z,
               "description": description, "title": title, "contact_id": hashlib.sha256(contact_id.encode()).hexdigest() if contact_id else None,
               "district_id": base["location"]["district_id"],
               "number_of_rooms": (attrs or {}).get("number_of_rooms", max(1, round(floor_area / 27)))}
        row["content_hash"] = content_hash({**row, **(attrs or {}),
                                            "floor": (attrs or {}).get("floor"),
                                            "floors_in_the_building": (attrs or {}).get("floors_in_the_building")})
        active = self.store.frame("active")
        risk = fraud.evaluate(pd.DataFrame([row]), reference=active, use_ml=False).iloc[0]
        base.update({
            "advertised_price_amd": round(advertised_price),
            "difference_amd": round(diff),
            "difference_pct": round(100 * diff / base["fair_price_amd"], 1),
            "z_score": round(z, 2),
            "percentile": round(100 * norm_cdf(z), 1),
            "verdict": verdict_from_z(z),
            "risk": {"score": float(risk["risk_score"]), "level": risk["risk_level"],
                     "flags": fraud.explain(list(risk["flags"]))},
        })
        return base

    # ----------------------------------------------------------- batch scoring
    def score_active(self, now=None) -> pd.DataFrame:
        """Score every active listing in the store (fair price, z, fraud risk) and persist it."""
        df = self.store.frame("active")
        if df.empty:
            return df
        pred = self.model.predict(df, self.onto)
        df["fair_price"] = pred["fair_price"].to_numpy()
        df["sigma_log"] = pred["sigma_log"].to_numpy()
        df["z_score"] = np.log(df["price"].to_numpy(float) / df["fair_price"]) / df["sigma_log"]
        risk = fraud.evaluate(df, reference=None, use_ml=True)
        df["risk_score"], df["risk_level"], df["flags"] = risk["risk_score"], risk["risk_level"], risk["flags"]
        df["reasons"] = risk["reasons"]
        self.store.write_scores(df[["id", "fair_price", "sigma_log", "z_score", "risk_score",
                                    "risk_level", "flags"]], now)
        return df


def _f(v):
    try:
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 3)
    except (TypeError, ValueError):
        return None
