import numpy as np
import pytest

from rentwise.geo import haversine_km


def test_haversine_known_distance():
    # Republic Square -> Barekamutyun metro is roughly 3 km
    d = haversine_km(40.1776, 44.5126, 40.2058, 44.5155)
    assert 2.5 < float(d) < 3.8


def test_ontology_loads_with_thresholds(onto):
    assert set(onto.thresholds) >= {"MetroAccessible", "CentralLocation", "UniversityHub", "CityWide"}
    assert len(onto.graph) > 150


def test_city_centre_is_premium(onto):
    a = onto.assess(40.1782, 44.5134)          # at Hanrapetutyun metro / Republic Square
    assert a.tier == "Premium" and a.tier_rank == 3
    assert {"MetroAccessible", "CentralLocation"} <= set(a.flags)
    assert a.in_yerevan and a.district == "Kentron"


def test_far_point_is_peripheral(onto):
    a = onto.assess(40.10, 44.59)
    assert a.tier == "Peripheral"
    assert a.in_yerevan


def test_outside_yerevan(onto):
    assert not onto.assess(40.60, 44.9, use_sparql=False).in_yerevan


def test_sparql_rules_match_vectorised_numpy(onto):
    """The ontology (SPARQL) path and the bulk NumPy path must agree on every point."""
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(40.08, 40.25, 80), rng.uniform(44.42, 44.63, 80)
    fr = onto.proximity_frame(lat, lon)
    for i in range(80):
        tier, _ = onto.infer_tier_sparql(fr.dist_centre_km[i], fr.dist_metro_km[i], fr.dist_university_km[i])
        assert tier == fr.tier[i]


def test_changing_threshold_in_ontology_changes_tiers(onto):
    from rentwise.ontology.ontology import RW, YerevanOntology
    o2 = YerevanOntology()
    o2.graph.set((RW.MetroAccessible, RW.maxDistanceKm,
                  __import__("rdflib").Literal("0.001", datatype=__import__("rdflib").XSD.decimal)))
    tier, _ = o2.infer_tier_sparql(1.0, 0.3, 5.0)    # centre ok (<=2.5), metro now NOT accessible
    assert tier == "High"                              # Central only -> High, not Premium


@pytest.mark.parametrize("text,expected", [
    ("Yerevan › Nor Nork › Gai av.", "nor_nork"),
    ("Yerevan, Nork", "nork_marash"),
    ("Ереван, Центр", "kentron"),
    ("yerevan › Kanaker-Zeytun", "kanaker_zeytun"),
    ("Երևան, Արաբկիր", "arabkir"),
    ("yerevan", None),
    ("", None),
])
def test_district_resolution_multilingual(onto, text, expected):
    assert onto.resolve_district_text(text) == expected


def test_sparql_console(onto):
    df = onto.sparql("SELECT ?n WHERE { ?s a rw:MetroStation ; rdfs:label ?n }")
    assert len(df) == len(onto.poi["metro"])
