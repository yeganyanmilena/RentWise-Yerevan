"""Synthetic Yerevan rental market -- DEMO / TEST DATA ONLY.

Why it exists
-------------
The sandbox that built this module had no internet access, and the original
Kaggle/List.am dataset is not committed to the repository.  A synthetic market
lets the whole pipeline (harvest -> expire -> index -> fraud -> review queue ->
REST) run end-to-end, be unit-tested, and be demonstrated offline.

Every row produced here is flagged ``is_demo = 1`` in the database and the UI
shows a visible DEMO banner.  Accuracy numbers computed on synthetic data MUST
NOT be reported as real results: only the logic can be validated this way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rentwise.ontology.ontology import YerevanOntology, get_ontology

RENOVATION = {"euro renovation": 1.12, "designer renovation": 1.30, "cosmetic renovation": 1.00,
              "major renovation": 0.92, "partial renovation": 0.88, "no renovation": 0.80}
FURNITURE = {"available": 1.06, "partial": 1.02, "not available": 0.96}
CONSTRUCTION = {"stone": 1.05, "monolith": 1.08, "panel": 0.93, "other": 0.97}
BALCONY = ["open balcony", "closed balcony", "multiple balconies", "none"]
DISTRICT_WEIGHT = {"kentron": 4, "arabkir": 3, "ajapnyak": 2, "shengavit": 2, "kanaker_zeytun": 2,
                   "nork_marash": 1.5, "erebuni": 1.5, "malatia_sebastia": 1.5, "nor_nork": 1.5,
                   "davtashen": 1, "avan": 1, "nubarashen": 0.4}

SCAM_PHRASES = [
    "URGENT! I am abroad, please send advance payment to reserve, keys will be sent by mail",
    "Owner lives abroad. Pay deposit by wire transfer before viewing, no viewing possible",
    "Срочно! Я за границей, нужна предоплата, ключи вышлю почтой, без просмотра",
    "Very cheap, only today! Western Union deposit required to hold the apartment",
    "կանխավճար անհրաժեշտ է, սեփականատերը արտասահմանում է",
]
LEGIT_TEMPLATES = [
    "{rooms}-room apartment in {district}, {floor}/{total} floor, {reno}. {metro_txt}Furniture: {furn}.",
    "Bright {rooms}-room flat, {area:.0f} m2, {reno}, {constr} building. {metro_txt}",
    "Apartment for long-term rent in {district}. {rooms} rooms, floor {floor} of {total}. {metro_txt}Viewing any day.",
]


def fair_ppm2(d_centre, d_metro, d_univ):
    """Ground-truth price per m2 (AMD) used by the generator -- NOT the model."""
    return 3600 + 2600 * np.exp(-d_centre / 2.2) + 900 * np.exp(-d_metro / 0.7) + 350 * np.exp(-d_univ / 1.0)


class SyntheticMarket:
    def __init__(self, onto: YerevanOntology | None = None, seed: int = 7, n_start: int = 900,
                 weekly_new: int = 220, churn: float = 0.30, fraud_rate: float = 0.06):
        self.onto = onto or get_ontology()
        self.rng = np.random.default_rng(seed)
        self.n_start, self.weekly_new, self.churn, self.fraud_rate = n_start, weekly_new, churn, fraud_rate
        self.week = -1
        self.pool: dict[str, dict] = {}
        self._counter = 0
        self._scam_contacts = [f"scam{i}" for i in range(12)]
        ids = self.onto.district_ids()
        w = np.array([DISTRICT_WEIGHT.get(i, 1.0) for i in ids])
        self._district_ids, self._district_p = ids, w / w.sum()

    # ------------------------------------------------------------ generators
    def _location(self):
        did = self.rng.choice(self._district_ids, p=self._district_p)
        clat, clon = self.onto.district_centroid(did)
        lat = clat + self.rng.normal(0, 0.009)
        lon = clon + self.rng.normal(0, 0.012)
        return did, float(lat), float(lon)

    def _legit(self, week: int) -> dict:
        r = self.rng
        did, lat, lon = self._location()
        prox = self.onto.proximity_frame([lat], [lon]).iloc[0]
        area = float(np.clip(r.lognormal(np.log(62), 0.38), 18, 260))
        rooms = int(np.clip(round(area / 27 + r.normal(0, 0.5)), 1, 7))
        total = int(r.integers(4, 17))
        floor = int(r.integers(1, total + 1))
        reno = r.choice(list(RENOVATION), p=[.32, .08, .30, .12, .10, .08])
        furn = r.choice(list(FURNITURE), p=[.55, .25, .20])
        constr = r.choice(list(CONSTRUCTION), p=[.5, .2, .25, .05])
        new_c = int(r.random() < 0.18)
        elev = int(total > 5 and r.random() < 0.85)
        ceil = float(np.clip(r.normal(2.8, 0.15), 2.5, 3.5))
        mult = (RENOVATION[reno] * FURNITURE[furn] * CONSTRUCTION[constr] * (1.07 if new_c else 1.0)
                * (1.03 if elev else 1.0) * (0.96 if floor == 1 else 0.98 if floor == total else 1.0))
        base = fair_ppm2(prox.dist_centre_km, prox.dist_metro_km, prox.dist_university_km)
        price = base * area * (area / 65) ** -0.12 * mult * 1.004 ** week * r.lognormal(0, 0.16)
        metro_txt = f"Near {prox.nearest_metro} metro. " if prox.dist_metro_km < 0.8 else ""
        desc = r.choice(LEGIT_TEMPLATES).format(
            rooms=rooms, district=self.onto.district_name(did), floor=floor, total=total, reno=reno,
            metro_txt=metro_txt, furn=furn, area=area, constr=constr)
        self._counter += 1
        return dict(
            id=f"demo:{self._counter}", source="synthetic", url=f"https://demo.invalid/ad/{self._counter}",
            title=f"{rooms}-room apartment, {self.onto.district_name(did)}", description=desc,
            location=f"yerevan › {self.onto.district_name(did).lower()}",
            contact_id=f"c{int(r.integers(0, 6000))}", lat=lat, lon=lon,
            price=round(price / 1000) * 1000, floor_area=round(area, 1), number_of_rooms=rooms,
            number_of_bathrooms=int(1 + (area > 110) + (r.random() < 0.05)), floor=floor,
            floors_in_the_building=total, ceiling_height=round(ceil, 2), new_construction=new_c,
            elevator=elev, construction_type=constr, balcony=r.choice(BALCONY), furniture=furn,
            renovation=reno, _truth="legit")

    def _bait(self, week: int) -> dict:
        rec = self._legit(week)
        rec["price"] = round(rec["price"] * self.rng.uniform(0.33, 0.58) / 1000) * 1000
        rec["contact_id"] = str(self.rng.choice(self._scam_contacts))
        if self.rng.random() < 0.65:
            rec["description"] = str(self.rng.choice(SCAM_PHRASES))
        rec["_truth"] = "bait"
        return rec

    def _overpriced(self, week: int) -> dict:
        rec = self._legit(week)
        rec["price"] = round(rec["price"] * self.rng.uniform(1.8, 2.6) / 1000) * 1000
        rec["_truth"] = "overpriced"
        return rec

    def _duplicate_scam(self) -> dict | None:
        legit = [v for v in self.pool.values() if v["_truth"] == "legit"]
        if not legit:
            return None
        src = legit[int(self.rng.integers(len(legit)))]
        self._counter += 1
        rec = dict(src)
        rec.update(id=f"demo:{self._counter}", url=f"https://demo.invalid/ad/{self._counter}",
                   contact_id=str(self.rng.choice(self._scam_contacts)),
                   price=round(src["price"] * self.rng.uniform(0.5, 0.7) / 1000) * 1000,
                   _truth="duplicate_scam")
        return rec

    def _new_listing(self, week: int) -> dict | None:
        u = self.rng.random()
        if u < self.fraud_rate * 0.40:
            return self._bait(week)
        if u < self.fraud_rate * 0.70:
            return self._overpriced(week)
        if u < self.fraud_rate:
            return self._duplicate_scam()
        return self._legit(week)

    # --------------------------------------------------------------- public
    def step(self) -> list[dict]:
        """Advance one week and return everything currently 'on the website'."""
        self.week += 1
        if self.week == 0:
            batch = self.n_start
        else:
            for k in list(self.pool):
                p = self.churn if self.pool[k]["_truth"] == "legit" else 0.55  # scam ads are short-lived
                if self.rng.random() < p:
                    del self.pool[k]
            for rec in self.pool.values():                       # occasional price cut
                if self.rng.random() < 0.08:
                    rec["price"] = round(rec["price"] * self.rng.uniform(0.90, 0.96) / 1000) * 1000
            batch = self.weekly_new
        for _ in range(batch):
            rec = self._new_listing(self.week)
            if rec:
                self.pool[rec["id"]] = rec
        return [dict(v) for v in self.pool.values()]

    def training_frame(self, n: int = 6000, with_coords: bool = True) -> pd.DataFrame:
        """Clean (fraud-free) training data in the original final_rentals.csv schema."""
        rows = []
        while len(rows) < n:
            r = self._legit(int(self.rng.integers(0, 12)))
            rows.append({k: v for k, v in r.items() if not k.startswith("_")})
        df = pd.DataFrame(rows)
        df["location"] = df["location"].astype(str)
        if not with_coords:
            df = df.drop(columns=["lat", "lon"])
        return df.drop(columns=["id", "source", "url", "title", "description", "contact_id"])

    @staticmethod
    def truth(rec: dict) -> str:
        return rec.get("_truth", "legit")
