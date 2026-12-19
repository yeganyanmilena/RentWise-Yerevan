"""Geo-aware fair-price model (Pandas + scikit-learn).

What is new compared with the original Ridge/one-hot-location model
------------------------------------------------------------------
1. **Ontology features** - distance to centre / nearest metro / nearest university,
   counts of metro stations and universities nearby, and the ontology value tier.
2. **log-price target** - rents are multiplicative, errors are relative.
3. **Locally adaptive uncertainty** - for every coordinate we estimate the *local*
   residual standard deviation sigma(lat, lon) from out-of-fold residuals of the
   k nearest training listings.  The REST API therefore answers
   "how many standard deviations is this asking price from fair value?".
4. **Residual-calibrated intervals** - 90 % prediction interval mu +- q * sigma where q is
   an empirical quantile of |residual| / sigma on out-of-fold data.  Empirical
   coverage is measured on a held-out grouped test set.
5. **Honest evaluation** - grouped train/test split; model selection by grouped CV
   on the training part only; holdout results are reported for each candidate; selection uses training CV.
6. **Ablation** - the legacy model (no geo features) is re-fitted so the benefit of
   the knowledge-engineering layer is measured, not assumed.

CLI:  python -m rentwise.train --csv data/final_rentals.csv
      python -m rentwise.train --demo          (synthetic data, logic check only)
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from rentwise import config
from rentwise.geo import EARTH_RADIUS_KM
from rentwise.ontology.ontology import YerevanOntology, get_ontology

BASE_NUM = ["floor_area", "number_of_rooms", "number_of_bathrooms", "floor",
            "floors_in_the_building", "ceiling_height", "new_construction", "elevator"]
GEO_NUM = ["dist_centre_km", "dist_metro_km", "dist_university_km",
           "n_metro_1km", "n_university_2km", "tier_rank"]
CAT_BASE = ["construction_type", "balcony", "furniture", "renovation"]
CAT_GEO = ["geo_district"]
LEGACY_CAT = CAT_BASE + ["location"]

MODEL_VERSION = 2
ALPHA = 0.10                      # 90 % prediction interval


# ---------------------------------------------------------------- features
def prepare_frame(df: pd.DataFrame, onto: YerevanOntology | None = None,
                  resolution: str = "point") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build model inputs + geo metadata.

    resolution='point'    use real lat/lon when present (fallback: district centroid)
    resolution='district' ignore lat/lon precision: snap every row to its district centroid
                          (used when the training data only had district-level addresses).
    Returns (X, meta) where meta has lat, lon, geo_resolution, district_id.
    """
    onto = onto or get_ontology()
    n = len(df)
    lat = df["lat"].to_numpy(float) if "lat" in df else np.full(n, np.nan)
    lon = df["lon"].to_numpy(float) if "lon" in df else np.full(n, np.nan)
    text = df["location"].astype(str) if "location" in df else pd.Series([""] * n, index=df.index)
    has_did = "district_id" in df
    res_cache = {t: onto.resolve_district_text(t) for t in text.unique()}
    did_text = text.map(res_cache)
    if has_did:
        did_text = df["district_id"].where(df["district_id"].notna(), did_text)
    did_text = did_text.to_numpy(object)

    geo_res = np.full(n, "none", dtype=object)
    district_id = np.full(n, None, dtype=object)
    lat, lon = lat.copy(), lon.copy()
    have_pt = ~np.isnan(lat) & ~np.isnan(lon)

    for i in range(n):
        d = did_text[i] if isinstance(did_text[i], str) else None
        if resolution == "district":
            if d is None and have_pt[i]:
                d = str(onto.nearest_district(lat[i], lon[i])[0][0])
            if d is not None:
                lat[i], lon[i] = onto.district_centroid(d)
                geo_res[i] = "district"
        else:
            if have_pt[i]:
                geo_res[i] = "point"
                if d is None:
                    d = str(onto.nearest_district(lat[i], lon[i])[0][0])
            elif d is not None:
                lat[i], lon[i] = onto.district_centroid(d)
                geo_res[i] = "district"
        district_id[i] = d

    ok = ~np.isnan(lat) & ~np.isnan(lon)
    prox = pd.DataFrame(np.nan, index=range(n), columns=GEO_NUM, dtype=float)
    if ok.any():
        pf = onto.proximity_frame(lat[ok], lon[ok])
        prox.loc[ok, GEO_NUM] = pf[GEO_NUM].to_numpy(float)

    X = pd.DataFrame(index=df.index)
    for c in BASE_NUM:
        X[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c in GEO_NUM:
        X[c] = prox[c].to_numpy()
    for c in CAT_BASE:
        X[c] = (df[c].astype(str).str.lower().str.strip() if c in df else "unknown")
    X["geo_district"] = pd.Series(district_id, index=df.index).fillna("unknown")
    X["location"] = np.where(text.str.len() > 0, text.str.lower(), "unknown")
    meta = pd.DataFrame({"lat": lat, "lon": lon, "geo_resolution": geo_res,
                         "district_id": district_id}, index=df.index)
    return X, meta


# ------------------------------------------------------------- estimators
def _preprocessor(num, cat, scale: bool):
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="unknown")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=10, sparse_output=False))]), cat),
    ])


def candidate_models() -> dict[str, tuple[Pipeline, list[str]]]:
    geo_cols = BASE_NUM + GEO_NUM + CAT_BASE + CAT_GEO
    return {
        "ridge_legacy_no_geo": (
            Pipeline([("pre", _preprocessor(BASE_NUM, LEGACY_CAT, True)),
                      ("m", Ridge(alpha=10))]), BASE_NUM + LEGACY_CAT),
        "ridge_geo": (
            Pipeline([("pre", _preprocessor(BASE_NUM + GEO_NUM, CAT_BASE + CAT_GEO, True)),
                      ("m", Ridge(alpha=10))]), geo_cols),
        "hist_gradient_boosting_geo": (
            Pipeline([("pre", _preprocessor(BASE_NUM + GEO_NUM, CAT_BASE + CAT_GEO, False)),
                      ("m", HistGradientBoostingRegressor(
                          max_iter=350, learning_rate=0.06, max_leaf_nodes=15,
                          min_samples_leaf=30, l2_regularization=1.0, random_state=42))]), geo_cols),
    }


def _metrics(y_true, y_pred) -> dict:
    return {"mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))),
            "r2": float(r2_score(y_true, y_pred)),
            "median_ae": float(median_absolute_error(y_true, y_pred)),
            "mape": float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) / np.asarray(y_true)))}


def _groups(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in ["location", "floor_area", "number_of_rooms", "floor", "floors_in_the_building"]
            if c in df]
    return pd.util.hash_pandas_object(df[cols], index=False).to_numpy()


def _oof_log_predictions(pipe, X, y_log, groups, cols, n_splits=5):
    from sklearn.base import clone
    oof = np.zeros(len(y_log))
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y_log, groups):
        m = clone(pipe).fit(X.iloc[tr][cols], y_log[tr])
        oof[va] = m.predict(X.iloc[va][cols])
    return oof


# ---------------------------------------------------- local uncertainty
class Calibration:
    """Spatially varying residual scale + conformal quantile."""

    def __init__(self, lat, lon, resid, k: int = 150):
        ok = ~np.isnan(lat) & ~np.isnan(lon)
        self.lat, self.lon, self.resid = lat[ok], lon[ok], resid[ok]
        self.k = int(min(k, max(10, len(self.resid) // 5)))
        self.sigma_global = float(self._robust(resid)) if len(resid) else 0.2
        self._tree = None
        self.conformal_q = 1.645
        self.alpha = ALPHA

    @staticmethod
    def _robust(r, axis=None):
        med = np.median(r, axis=axis, keepdims=axis is not None)
        return 1.4826 * np.median(np.abs(r - med), axis=axis)

    @property
    def tree(self):
        if self._tree is None:
            self._tree = BallTree(np.radians(np.c_[self.lat, self.lon]), metric="haversine")
        return self._tree

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_tree"] = None
        return s

    def sigma(self, lat, lon, exclude_self: bool = False) -> np.ndarray:
        lat, lon = np.atleast_1d(lat).astype(float), np.atleast_1d(lon).astype(float)
        out = np.full(len(lat), self.sigma_global)
        ok = ~np.isnan(lat) & ~np.isnan(lon)
        if ok.any() and len(self.resid) >= 20:
            k = self.k + (1 if exclude_self else 0)
            _, idx = self.tree.query(np.radians(np.c_[lat[ok], lon[ok]]), k=k)
            if exclude_self:
                idx = idx[:, 1:]
            local = self._robust(self.resid[idx], axis=1)
            out[ok] = np.sqrt(0.7 * local ** 2 + 0.3 * self.sigma_global ** 2)
        return np.maximum(out, 0.04)

    def fit_conformal(self, lat, lon, resid, alpha: float = ALPHA):
        s = np.abs(resid) / self.sigma(lat, lon, exclude_self=True)
        n = len(s)
        level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
        self.conformal_q = float(np.quantile(s, level))
        self.alpha = alpha


# ------------------------------------------------------------- the model
class FairPriceModel:
    def __init__(self, artifact: dict):
        self.a = artifact
        self.pipeline = artifact["pipeline"]
        self.cols = artifact["feature_cols"]
        self.resolution = artifact["resolution"]
        self.cal: Calibration = artifact["calibration"]

    # ---- persistence
    def save(self, path: Path | str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.a, path)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "FairPriceModel":
        return cls(joblib.load(path or config.MODEL_PATH))

    # ---- metadata
    @property
    def data_source(self) -> str:
        return self.a.get("data_source", "unknown")

    @property
    def is_demo(self) -> bool:
        return str(self.data_source).startswith("synthetic")

    @property
    def metrics(self) -> dict:
        return self.a.get("metrics", {})

    # ---- prediction
    def predict(self, df: pd.DataFrame, onto: YerevanOntology | None = None) -> pd.DataFrame:
        X, meta = prepare_frame(df, onto, self.resolution)
        mu = self.pipeline.predict(X[self.cols])
        sigma = self.cal.sigma(meta["lat"].to_numpy(), meta["lon"].to_numpy())
        q = self.cal.conformal_q
        ppm2_tier = self.a.get("tier_baseline_ppm2", {})
        out = pd.DataFrame({
            "fair_price": np.exp(mu),
            "mu_log": mu,
            "sigma_log": sigma,
            "sigma_amd": np.exp(mu) * sigma,
            "interval_low": np.exp(mu - q * sigma),
            "interval_high": np.exp(mu + q * sigma),
            "geo_resolution": meta["geo_resolution"].to_numpy(),
            "district_id": meta["district_id"].to_numpy(),
            "tier_rank": X["tier_rank"].to_numpy(),
        }, index=df.index)
        out["tier_baseline_ppm2"] = out["tier_rank"].map(
            lambda r: ppm2_tier.get(str(int(r))) if pd.notna(r) else None)
        return out

    def z_scores(self, price, mu_log, sigma_log) -> np.ndarray:
        return (np.log(np.asarray(price, float)) - mu_log) / sigma_log


# ------------------------------------------------------------- training
def train(df: pd.DataFrame, *, onto: YerevanOntology | None = None, data_source: str = "unknown",
          resolution: str = "auto", seed: int = 42, verbose: bool = True) -> FairPriceModel:
    onto = onto or get_ontology()
    df = df.dropna(subset=["price", "floor_area"]).query("price > 0").reset_index(drop=True)
    has_pts = {"lat", "lon"} <= set(df.columns) and df[["lat", "lon"]].notna().all(axis=1).mean() > 0.5
    if resolution == "auto":
        resolution = "point" if has_pts else "district"
    X, meta = prepare_frame(df, onto, resolution)
    y = df["price"].to_numpy(float)
    y_log = np.log(y)
    groups = _groups(df)
    say = print if verbose else (lambda *a, **k: None)
    say(f"[train] rows={len(df)} resolution={resolution} geo_rows={(meta.geo_resolution != 'none').mean():.1%}")

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y_log, groups))
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y_log[tr], y_log[te]
    cands = candidate_models()

    report: dict[str, dict] = {}
    oof_by_model = {}
    for name, (pipe, cols) in cands.items():
        oof = _oof_log_predictions(pipe, Xtr, ytr, groups[tr], cols)
        oof_by_model[name] = oof
        cv = _metrics(np.exp(ytr), np.exp(oof))
        from sklearn.base import clone
        fit = clone(pipe).fit(Xtr[cols], ytr)
        test = _metrics(np.exp(yte), np.exp(fit.predict(Xte[cols])))
        report[name] = {"cv": cv, "test": test}
        say(f"[train] {name:28s} CV-MAE={cv['mae']:>9,.0f}  test-MAE={test['mae']:>9,.0f}  test-R2={test['r2']:.3f}")

    # model selection on CV only (test set untouched for selection)
    # The address-string baseline requires a known address, unavailable to
    # the coordinate-only endpoint. Compare it, but select a coordinate-compatible model.
    best = min((k for k in report if k != "ridge_legacy_no_geo"),
               key=lambda k: report[k]["cv"]["mae"])
    say(f"[train] selected by grouped-CV MAE: {best}")
    pipe, cols = cands[best]

    # --- uncertainty calibration, evaluated honestly on the held-out test set
    from sklearn.base import clone
    cal_tr = Calibration(meta["lat"].to_numpy()[tr], meta["lon"].to_numpy()[tr], ytr - oof_by_model[best])
    cal_tr.fit_conformal(meta["lat"].to_numpy()[tr], meta["lon"].to_numpy()[tr], ytr - oof_by_model[best])
    fit_tr = clone(pipe).fit(Xtr[cols], ytr)
    mu_te = fit_tr.predict(Xte[cols])
    sig_te = cal_tr.sigma(meta["lat"].to_numpy()[te], meta["lon"].to_numpy()[te])
    coverage = float(np.mean(np.abs(yte - mu_te) <= cal_tr.conformal_q * sig_te))
    z_te = (yte - mu_te) / sig_te
    report["uncertainty"] = {
        "nominal_coverage": 1 - ALPHA, "empirical_test_coverage": coverage,
        "conformal_q": cal_tr.conformal_q, "sigma_global_log": cal_tr.sigma_global,
        "sigma_local_min": float(sig_te.min()), "sigma_local_max": float(sig_te.max()),
        "z_std_on_test": float(np.std(z_te)),
        "share_abs_z_gt_2_on_test": float(np.mean(np.abs(z_te) > 2)),
    }
    say(f"[train] interval coverage on test: {coverage:.1%} (nominal {1 - ALPHA:.0%}); "
        f"sigma(log) range {sig_te.min():.3f}-{sig_te.max():.3f}")

    imp = permutation_importance(fit_tr, Xte[cols], yte, n_repeats=5, random_state=seed,
                                 scoring="neg_mean_absolute_error")
    report["permutation_importance"] = sorted(
        [{"feature": c, "importance": float(m), "std": float(s)}
         for c, m, s in zip(cols, imp.importances_mean, imp.importances_std)],
        key=lambda d: -d["importance"])

    # --- deployment model: refit on ALL data, calibrate from OOF residuals on ALL data
    oof_all = _oof_log_predictions(pipe, X, y_log, groups, cols)
    final = clone(pipe).fit(X[cols], y_log)
    cal = Calibration(meta["lat"].to_numpy(), meta["lon"].to_numpy(), y_log - oof_all)
    cal.fit_conformal(meta["lat"].to_numpy(), meta["lon"].to_numpy(), y_log - oof_all)

    tiers = pd.DataFrame({"tier_rank": X["tier_rank"].to_numpy(), "ppm2": y / df["floor_area"].to_numpy()})
    tier_baseline = {str(int(k)): float(v) for k, v in tiers.dropna().groupby("tier_rank")["ppm2"].median().items()}

    report.update({
        "selected": best, "n_rows": int(len(df)), "n_train": int(len(tr)), "n_test": int(len(te)),
        "resolution": resolution, "geo_coverage": float((meta.geo_resolution != "none").mean()), "data_source": data_source,
        "tier_baseline_ppm2": tier_baseline,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "poi_precision": onto.precision, "model_version": MODEL_VERSION,
        "note": ("Metrics computed on SYNTHETIC data - validates the logic only, not real accuracy."
                 if str(data_source).startswith("synthetic") else
                 "Grouped holdout; coordinate-compatible candidate chosen by grouped CV. Address-string Ridge benchmark is not eligible for the coordinate-only endpoint. OOF residual-calibrated intervals are empirically checked, not guaranteed."),
    })
    artifact = {"pipeline": final, "feature_cols": cols, "resolution": resolution, "calibration": cal,
                "tier_baseline_ppm2": tier_baseline, "metrics": report, "data_source": data_source,
                "version": MODEL_VERSION}
    return FairPriceModel(artifact)
