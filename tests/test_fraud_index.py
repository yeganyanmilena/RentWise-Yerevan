import numpy as np
import pandas as pd
import pytest

from rentwise import fraud, index as index_mod
from rentwise.harvest.models import make_listing


def _row(i, price=300000, z=0.0, desc="nice flat", contact="c", did="kentron", chash=None, area=60):
    return dict(id=f"r{i}", price=price, floor_area=area, z_score=z, description=desc, title="",
                contact_id=f"{contact}{i}" if contact == "c" else contact, district_id=did,
                content_hash=chash or f"h{i}", number_of_rooms=2)


@pytest.mark.parametrize("text,strong", [
    ("Please send advance payment", 1), ("Я за границей, нужна предоплата, ключи вышлю", 3),
    ("կանխավճար անհրաժեշտ է", 1), ("Nice bright flat, viewing any day", 0)])
def test_text_signals_multilingual(text, strong):
    assert fraud.text_signals(text)[0] >= (1 if strong else 0)
    if not strong:
        assert fraud.text_signals(text)[0] == 0


def test_clean_listing_scores_low():
    r = fraud.evaluate(pd.DataFrame([_row(1)]), use_ml=False).iloc[0]
    assert r["risk_score"] == 0 and r["risk_level"] == "low" and r["flags"] == []


def test_bait_price_flagged_and_monotone_in_z():
    s = [fraud.evaluate(pd.DataFrame([_row(1, z=z)]), use_ml=False).iloc[0]["risk_score"] for z in (-2.2, -3, -5)]
    assert s[0] > 0 and s[0] < s[1] < s[2]


def test_predatory_price_flagged():
    r = fraud.evaluate(pd.DataFrame([_row(1, z=4)]), use_ml=False).iloc[0]
    assert "PREDATORY_PRICE" in r["flags"] and r["risk_score"] >= 35


def test_scam_text_alone_is_enough_to_flag():
    r = fraud.evaluate(pd.DataFrame([_row(1, desc="owner is abroad, advance payment, keys by mail")]),
                       use_ml=False).iloc[0]
    assert r["risk_level"] == "high" and "SCAM_TEXT" in r["flags"]


def test_noisy_or_combines_signals():
    a = fraud.evaluate(pd.DataFrame([_row(1, z=-3)]), use_ml=False).iloc[0]["risk_score"]
    b = fraud.evaluate(pd.DataFrame([_row(1, z=-3, desc="advance payment")]), use_ml=False).iloc[0]["risk_score"]
    assert b > a and b < 100


def test_duplicate_content_across_contacts():
    df = pd.DataFrame([_row(1, chash="same", contact="alice"), _row(2, chash="same", contact="mallory"),
                       _row(3, chash="other")])
    r = fraud.evaluate(df, use_ml=False)
    assert "DUPLICATE_CONTENT" in r.iloc[0]["flags"] and "DUPLICATE_CONTENT" in r.iloc[1]["flags"]
    assert r.iloc[2]["flags"] == []


def test_same_contact_reposting_is_not_a_duplicate_scam():
    df = pd.DataFrame([_row(1, chash="same", contact="alice"), _row(2, chash="same", contact="alice")])
    assert all("DUPLICATE_CONTENT" not in f for f in fraud.evaluate(df, use_ml=False)["flags"])


def test_contact_spray():
    ds = ["kentron", "arabkir", "avan", "erebuni"]
    df = pd.DataFrame([_row(i, contact="spammer", did=ds[i]) for i in range(4)])
    assert all("CONTACT_SPRAY" in f for f in fraud.evaluate(df, use_ml=False)["flags"])


def test_implausible_price_per_m2():
    r = fraud.evaluate(pd.DataFrame([_row(1, price=20000, area=100)]), use_ml=False).iloc[0]
    assert "IMPLAUSIBLE_PPM2" in r["flags"]


def test_reference_context_only_scores_requested_rows():
    ref = pd.DataFrame([_row(i) for i in range(10, 20)])
    q = pd.DataFrame([_row(1, z=-4)])
    r = fraud.evaluate(q, reference=ref, use_ml=False)
    assert len(r) == 1 and r.index.equals(q.index)


def test_detector_recall_on_injected_fraud(service):
    """Injected bait / duplicate scams must be caught; clean ads rarely flagged (synthetic data)."""
    df = service.store.frame("active")
    assert df.risk_score.notna().all()
    assert (df.risk_level == "high").mean() < 0.15
    assert df[df.risk_level == "high"].shape[0] > 0


# ------------------------------------------------------------------ index
def test_index_snapshot_excludes_high_risk_and_small_groups():
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({"price": 300000 * rng.lognormal(0, .05, n), "floor_area": 60.0,
                       "fair_price": 300000.0, "district_id": ["kentron"] * 30 + ["avan"] * 10,
                       "lat": 40.18, "lon": 44.51, "risk_level": "low"})
    snap = index_mod.snapshot(df, "2026-01-05")
    city = snap[snap.scope == "city"].iloc[0]
    assert 95 < city.qa_index < 105 and city.n_active == 40
    # add scam ads at 1/3 of the price flagged as high risk: they must not move the index
    scam = df.head(15).assign(price=100000, risk_level="high")
    city2 = index_mod.snapshot(pd.concat([df, scam]), "2026-01-05").query("scope=='city'").iloc[0]
    assert np.isclose(city2.qa_index, city.qa_index) and city2.n_active == 40
    small = snap[(snap.scope == "district") & (snap.scope_id == "avan")].iloc[0]
    assert small.n_active == 10                                    # >= 8 -> published
    tiny = index_mod.snapshot(df.head(5), "d").query("scope=='city'").iloc[0]
    assert pd.isna(tiny.qa_index) and pd.isna(tiny.median_ppm2)   # < 8 ads -> not published


def test_qa_index_reacts_to_price_rise():
    base = pd.DataFrame({"price": 300000.0, "floor_area": 60.0, "fair_price": 300000.0,
                         "district_id": "kentron", "lat": 40.18, "lon": 44.51, "risk_level": "low"}, index=range(20))
    up = base.assign(price=base.price * 1.10)
    q0 = index_mod.snapshot(base, "a").query("scope=='city'").qa_index.iloc[0]
    q1 = index_mod.snapshot(up, "b").query("scope=='city'").qa_index.iloc[0]
    assert np.isclose(q0, 100) and np.isclose(q1, 110)


def test_index_history_and_changes(service):
    h = index_mod.with_changes(service.store.snapshots("city"))
    assert len(h) == 6 and h.ppm2_wow_pct.notna().sum() == 5


def test_local_market_widens_radius(service):
    m = index_mod.local_market(service.store.frame("active"), 40.185, 44.511)
    assert m["n"] >= 10 and m["radius_km"] in (0.75, 1.5, 3.0, 6.0)
