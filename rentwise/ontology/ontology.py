"""Municipal real-estate ontology for Yerevan.

The knowledge base is an RDF graph (OWL schema in ``yerevan.ttl`` plus
individuals loaded from ``yerevan_poi.json``).  A property is placed in a
*baseline value tier* by two-stage SPARQL CONSTRUCT rules:

  stage 1  defined classes   MetroAccessible, CentralLocation, UniversityHub, CityWide
  stage 2  value tier        Premium > High > Standard > Peripheral

The thresholds live *in the ontology* (``rw:maxDistanceKm``), so changing a
number in the Turtle file changes both the SPARQL path (single listings,
explanations) and the vectorised NumPy path (bulk scoring of thousands of
listings).  A unit test asserts that both paths agree.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import RDF, RDFS, Graph, Literal, Namespace
from rdflib.namespace import XSD
from rdflib.plugins.sparql import prepareQuery

from rentwise import config
from rentwise.geo import PointSet, haversine_km

RW = Namespace("https://rentwise.am/ontology/yerevan#")
GEO = Namespace("http://www.w3.org/2003/01/geo/wgs84_pos#")
NS = {"rw": RW, "rdfs": RDFS, "geo": GEO, "xsd": XSD}

TIER_LABELS = {3: "Premium", 2: "High", 1: "Standard", 0: "Peripheral"}

# --------------------------------------------------------------------------
# Inference rules (SPARQL CONSTRUCT).  Order matters: stage 1 then stage 2.
# --------------------------------------------------------------------------
_PFX = """
PREFIX rw: <https://rentwise.am/ontology/yerevan#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
"""

RULES: list[tuple[str, str]] = [
    ("MetroAccessible", _PFX + """
        CONSTRUCT { ?p a rw:MetroAccessible } WHERE {
          ?p a rw:Property ; rw:distToMetroKm ?d .
          rw:MetroAccessible rw:maxDistanceKm ?t . FILTER(?d <= ?t) }"""),
    ("CentralLocation", _PFX + """
        CONSTRUCT { ?p a rw:CentralLocation } WHERE {
          ?p a rw:Property ; rw:distToCentreKm ?d .
          rw:CentralLocation rw:maxDistanceKm ?t . FILTER(?d <= ?t) }"""),
    ("UniversityHub", _PFX + """
        CONSTRUCT { ?p a rw:UniversityHub } WHERE {
          ?p a rw:Property ; rw:distToUniversityKm ?d .
          rw:UniversityHub rw:maxDistanceKm ?t . FILTER(?d <= ?t) }"""),
    ("CityWide", _PFX + """
        CONSTRUCT { ?p a rw:CityWide } WHERE {
          ?p a rw:Property ; rw:distToCentreKm ?d .
          rw:CityWide rw:maxDistanceKm ?t . FILTER(?d <= ?t) }"""),
    ("TierPremium", _PFX + """
        CONSTRUCT { ?p rw:hasValueTier rw:TierPremium } WHERE {
          ?p a rw:CentralLocation , rw:MetroAccessible . }"""),
    ("TierHigh", _PFX + """
        CONSTRUCT { ?p rw:hasValueTier rw:TierHigh } WHERE {
          { ?p a rw:MetroAccessible } UNION { ?p a rw:CentralLocation } UNION { ?p a rw:UniversityHub }
          FILTER NOT EXISTS { ?p rw:hasValueTier rw:TierPremium } }"""),
    ("TierStandard", _PFX + """
        CONSTRUCT { ?p rw:hasValueTier rw:TierStandard } WHERE {
          ?p a rw:CityWide .
          FILTER NOT EXISTS { ?p rw:hasValueTier ?t } }"""),
    ("TierPeripheral", _PFX + """
        CONSTRUCT { ?p rw:hasValueTier rw:TierPeripheral } WHERE {
          ?p a rw:Property .
          FILTER NOT EXISTS { ?p rw:hasValueTier ?t } }"""),
]


def normalise_text(text: str) -> str:
    """Lower-case, strip accents/separators so address matching is robust."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[›>,;:/\\|_\-\.\(\)]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class LocationAssessment:
    lat: float
    lon: float
    in_yerevan: bool
    district_id: str | None
    district: str | None
    dist_centre_km: float
    dist_metro_km: float
    nearest_metro: str
    dist_university_km: float
    nearest_university: str
    n_metro_1km: int
    n_university_2km: int
    flags: list[str] = field(default_factory=list)
    tier: str = "Peripheral"
    tier_rank: int = 0
    explanation: list[str] = field(default_factory=list)
    poi_precision: str = "approximate"

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = round(v, 4)
        return d


class YerevanOntology:
    def __init__(self, poi_path: Path | None = None, tbox_path: Path | None = None):
        self.poi_path = Path(poi_path or config.POI_PATH)
        self.poi = json.loads(self.poi_path.read_text(encoding="utf-8"))
        self.precision = self.poi.get("_meta", {}).get("precision", "unknown")

        c = self.poi["centre"]
        self.centre = (c["lat"], c["lon"], c["name"])
        self.metro = self._pointset(self.poi["metro"])
        self.univ = self._pointset(self.poi["universities"])
        self.districts = self._pointset(self.poi["districts"])
        self._district_meta = {d["id"]: d for d in self.poi["districts"]}
        self._aliases = sorted(
            ((normalise_text(a), d["id"]) for d in self.poi["districts"] for a in d["aliases"]),
            key=lambda x: -len(x[0]),
        )

        self.graph = Graph()
        self.graph.parse(str(tbox_path or config.TBOX_PATH), format="turtle")
        self._load_individuals()
        self._queries = [(n, prepareQuery(q, initNs=NS)) for n, q in RULES]
        self.thresholds = {
            str(s).split("#")[-1]: float(o)
            for s, o in self.graph.subject_objects(RW.maxDistanceKm)
        }

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _pointset(items):
        return PointSet(
            [i["name"] for i in items],
            [i["lat"] for i in items],
            [i["lon"] for i in items],
        )

    def _load_individuals(self):
        g = self.graph
        def add(kind, item):
            node = RW[item["id"] if kind != "metro" else f"metro_{item['id']}"]
            if kind == "university":
                node = RW[f"uni_{item['id']}"]
            if kind == "district":
                node = RW[f"district_{item['id']}"]
            cls = {"metro": RW.MetroStation, "university": RW.University,
                   "district": RW.District, "centre": RW.CityCentre}[kind]
            g.add((node, RDF.type, cls))
            g.add((node, RDFS.label, Literal(item["name"], lang="en")))
            g.add((node, GEO.lat, Literal(item["lat"], datatype=XSD.decimal)))
            g.add((node, GEO.long, Literal(item["lon"], datatype=XSD.decimal)))
        for m in self.poi["metro"]:
            add("metro", m)
        for u in self.poi["universities"]:
            add("university", u)
        for d in self.poi["districts"]:
            add("district", d)
        add("centre", self.poi["centre"])

    # ------------------------------------------------------------- districts
    def resolve_district_text(self, text: str) -> str | None:
        """Map free text ('yerevan › arabkir › Mashtots av.') to a district id."""
        if not isinstance(text, str) or not text.strip():
            return None
        padded = f" {normalise_text(text)} "
        for alias, did in self._aliases:
            if f" {alias} " in padded:
                return did
        return None

    def district_centroid(self, district_id: str) -> tuple[float, float] | None:
        d = self._district_meta.get(district_id)
        return (d["lat"], d["lon"]) if d else None

    def district_name(self, district_id: str | None) -> str | None:
        d = self._district_meta.get(district_id) if district_id else None
        return d["name"] if d else None

    def district_ids(self) -> list[str]:
        return list(self._district_meta)

    def nearest_district(self, lat, lon):
        idx, dist = self.districts.nearest(lat, lon)
        ids = np.array([d["id"] for d in self.poi["districts"]])
        return ids[idx], dist

    # ------------------------------------------------------ vectorised path
    def proximity_frame(self, lat, lon) -> pd.DataFrame:
        """Distance features for arrays of coordinates (used for ML + bulk scoring)."""
        lat = np.atleast_1d(np.asarray(lat, dtype=float))
        lon = np.atleast_1d(np.asarray(lon, dtype=float))
        d_centre = haversine_km(lat, lon, self.centre[0], self.centre[1])
        mi, md = self.metro.nearest(lat, lon)
        ui, ud = self.univ.nearest(lat, lon)
        did, _ = self.nearest_district(lat, lon)
        th = self.thresholds
        metro_ok = md <= th["MetroAccessible"]
        central = d_centre <= th["CentralLocation"]
        uni = ud <= th["UniversityHub"]
        city = d_centre <= th["CityWide"]
        premium = central & metro_ok
        high = (metro_ok | central | uni) & ~premium
        standard = city & ~premium & ~high
        rank = np.select([premium, high, standard], [3, 2, 1], default=0)
        return pd.DataFrame({
            "dist_centre_km": d_centre,
            "dist_metro_km": md,
            "dist_university_km": ud,
            "n_metro_1km": self.metro.count_within(lat, lon, 1.0),
            "n_university_2km": self.univ.count_within(lat, lon, 2.0),
            "nearest_metro": np.array(self.metro.names)[mi],
            "nearest_university": np.array(self.univ.names)[ui],
            "metro_accessible": metro_ok,
            "central_location": central,
            "university_hub": uni,
            "tier_rank": rank,
            "tier": [TIER_LABELS[int(r)] for r in rank],
            "geo_district": did,
        })

    # -------------------------------------------------------- SPARQL path
    def infer_tier_sparql(self, dist_centre, dist_metro, dist_univ) -> tuple[str, list[str]]:
        """Run the two-stage rule set over a temporary graph for ONE property."""
        work = Graph()
        work += self.graph
        p = RW["query_point"]
        work.add((p, RDF.type, RW.Property))
        work.add((p, RW.distToCentreKm, Literal(round(float(dist_centre), 6), datatype=XSD.decimal)))
        work.add((p, RW.distToMetroKm, Literal(round(float(dist_metro), 6), datatype=XSD.decimal)))
        work.add((p, RW.distToUniversityKm, Literal(round(float(dist_univ), 6), datatype=XSD.decimal)))
        fired: list[str] = []
        for name, q in self._queries:
            produced = work.query(q)
            n_before = len(work)
            work += produced.graph
            if len(work) > n_before:
                fired.append(name)
        tier = next(work.objects(p, RW.hasValueTier), None)
        return str(tier).split("#")[-1].replace("Tier", ""), fired

    # ---------------------------------------------------------- public API
    def assess(self, lat: float, lon: float, use_sparql: bool = True) -> LocationAssessment:
        row = self.proximity_frame([lat], [lon]).iloc[0]
        d_centre = float(row.dist_centre_km)
        did = row.geo_district
        in_city = d_centre <= config.YEREVAN_RADIUS_KM
        if use_sparql:
            tier, fired = self.infer_tier_sparql(d_centre, row.dist_metro_km, row.dist_university_km)
        else:
            tier, fired = TIER_LABELS[int(row.tier_rank)], []
        rank = {v: k for k, v in TIER_LABELS.items()}[tier]
        th = self.thresholds
        flags = [f for f, on in (
            ("MetroAccessible", row.metro_accessible),
            ("CentralLocation", row.central_location),
            ("UniversityHub", row.university_hub),
        ) if on]
        expl = [
            f"{d_centre:.2f} km from {self.centre[2]} "
            f"({'<=' if row.central_location else '>'} {th['CentralLocation']:g} km "
            f"=> {'is' if row.central_location else 'not'} CentralLocation)",
            f"{row.dist_metro_km:.2f} km from {row.nearest_metro} metro "
            f"({'<=' if row.metro_accessible else '>'} {th['MetroAccessible']:g} km "
            f"=> {'is' if row.metro_accessible else 'not'} MetroAccessible)",
            f"{row.dist_university_km:.2f} km from {row.nearest_university} "
            f"({'<=' if row.university_hub else '>'} {th['UniversityHub']:g} km "
            f"=> {'is' if row.university_hub else 'not'} UniversityHub)",
            f"Rule chain fired: {' -> '.join(fired)}" if fired else "Rule chain: vectorised path",
            f"Baseline value tier: {tier}",
        ]
        return LocationAssessment(
            lat=float(lat), lon=float(lon), in_yerevan=bool(in_city),
            district_id=did if in_city else None,
            district=self.district_name(did) if in_city else None,
            dist_centre_km=d_centre,
            dist_metro_km=float(row.dist_metro_km), nearest_metro=str(row.nearest_metro),
            dist_university_km=float(row.dist_university_km),
            nearest_university=str(row.nearest_university),
            n_metro_1km=int(row.n_metro_1km), n_university_2km=int(row.n_university_2km),
            flags=flags, tier=tier, tier_rank=rank, explanation=expl,
            poi_precision=self.precision,
        )

    def sparql(self, query: str):
        """Free-form SPARQL over the knowledge base (used by the explorer UI)."""
        res = self.graph.query(query, initNs=NS)
        cols = [str(v) for v in res.vars]
        return pd.DataFrame(
            [[(str(x) if x is not None else None) for x in row] for row in res], columns=cols
        )

    def to_turtle(self) -> str:
        return self.graph.serialize(format="turtle")

    def poi_frame(self) -> pd.DataFrame:
        rows = [("centre", self.poi["centre"])] + \
               [("metro", m) for m in self.poi["metro"]] + \
               [("university", u) for u in self.poi["universities"]]
        return pd.DataFrame(
            [{"kind": k, "name": i["name"], "lat": i["lat"], "lon": i["lon"]} for k, i in rows]
        )


_default: YerevanOntology | None = None


def get_ontology() -> YerevanOntology:
    global _default
    if _default is None:
        _default = YerevanOntology()
    return _default
