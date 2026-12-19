import math

import numpy as np
import pandas as pd

from rentwise.model import FairPriceModel, prepare_frame, train
from rentwise.synth import SyntheticMarket


def test_geo_features_help_and_selected_model_is_sane(model):
    m = model.metrics
    assert m["selected"] in {"ridge_geo", "hist_gradient_boosting_geo"}
    legacy = m["ridge_legacy_no_geo"]["test"]["mae"]
    best = m[m["selected"]]["test"]["mae"]
    assert best < legacy                                    # ontology/geo features reduce error


def test_conformal_coverage_close_to_nominal(model):
    cov = model.metrics["uncertainty"]["empirical_test_coverage"]
    assert 0.84 <= cov <= 0.96


def test_prediction_shape_and_monotonicity(model, onto):
    near = pd.DataFrame([{"lat": 40.1782, "lon": 44.5134, "floor_area": 65}])
    far = pd.DataFrame([{"lat": 40.10, "lon": 44.59, "floor_area": 65}])
    pn, pf = model.predict(near, onto).iloc[0], model.predict(far, onto).iloc[0]
    assert pn.fair_price > pf.fair_price                    # centre + metro is dearer than the periphery
    assert pn.interval_low < pn.fair_price < pn.interval_high
    assert math.isclose(pn.sigma_amd, pn.fair_price * pn.sigma_log, rel_tol=1e-9)


def test_bigger_flat_costs_more(model, onto):
    df = pd.DataFrame([{"lat": 40.19, "lon": 44.51, "floor_area": a} for a in (40, 80, 140)])
    p = model.predict(df, onto).fair_price.to_numpy()
    assert p[0] < p[1] < p[2]


def test_local_sigma_varies_in_space_and_has_floor(model):
    s = model.cal.sigma(np.array([40.18, 40.10, np.nan]), np.array([44.51, 44.59, np.nan]))
    assert (s >= 0.04).all() and np.isfinite(s).all()
    assert s[2] == model.cal.sigma_global or math.isclose(s[2], max(model.cal.sigma_global, 0.04))


def test_district_resolution_fallback(onto):
    df = pd.DataFrame({"location": ["yerevan › arabkir", "unknown place"], "floor_area": [50, 50]})
    X, meta = prepare_frame(df, onto, "district")
    assert list(meta.geo_resolution) == ["district", "none"]
    assert X.loc[0, "dist_centre_km"] > 0 and np.isnan(X.loc[1, "dist_centre_km"])


def test_model_trained_without_coordinates_uses_district_resolution(onto):
    df = SyntheticMarket(onto, seed=8).training_frame(1500, with_coords=False)
    m = train(df, onto=onto, data_source="synthetic-test", verbose=False)
    assert m.resolution == "district"
    # a query with exact coordinates is snapped to its district, consistent with training
    p = m.predict(pd.DataFrame([{"lat": 40.1782, "lon": 44.5134, "floor_area": 60}]), onto).iloc[0]
    assert p.geo_resolution == "district"


def test_save_and_load_roundtrip(model, tmp_path, onto):
    model.save(tmp_path / "m.joblib")
    m2 = FairPriceModel.load(tmp_path / "m.joblib")
    q = pd.DataFrame([{"lat": 40.19, "lon": 44.51, "floor_area": 70}])
    assert np.isclose(model.predict(q, onto).fair_price[0], m2.predict(q, onto).fair_price[0])
