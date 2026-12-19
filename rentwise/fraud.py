"""Predatory-pricing and rental-fraud detection.

Design: a transparent **noisy-OR rule engine** + one unsupervised ML detector.

    risk = 1 - prod_i (1 - w_i)          (each triggered signal i has a weight w_i in [0, 1))

Noisy-OR is easy to defend: independent weak signals add up, one strong signal is
enough on its own, and every point of the score can be traced to a reason code.

Signals
-------
BAIT_PRICE        asking price far *below* fair value (z <= -2): the classic 'too good to be true'
PREDATORY_PRICE   asking price far *above* fair value (z >= +2): price gouging / predatory pricing
SCAM_TEXT         advance-payment / 'I am abroad' / keys-by-mail language (EN, RU, HY lexicon)
DUPLICATE_CONTENT identical apartment+description posted by different contacts (stolen ad)
CONTACT_SPRAY     one contact with many active ads across many districts
IMPLAUSIBLE_PPM2  absolute price/m2 outside hard sanity bounds (model-independent)
ML_ANOMALY        IsolationForest outlier in (z-score, price/m2, area, rooms) space
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from rentwise import config

FLAG_INFO = {
    "BAIT_PRICE": "Asking price is far below the fair value for this location (too-good-to-be-true).",
    "PREDATORY_PRICE": "Asking price is far above the fair value for this location (predatory pricing).",
    "SCAM_TEXT": "Description contains advance-payment / absent-owner / keys-by-mail scam language.",
    "DUPLICATE_CONTENT": "The same apartment and description is posted by different contacts.",
    "CONTACT_SPRAY": "One contact has many active ads spread over many districts.",
    "IMPLAUSIBLE_PPM2": "Price per m2 is outside plausible bounds for Yerevan.",
    "ML_ANOMALY": "Unsupervised anomaly detector marks this listing as an outlier.",
}

STRONG = [
    r"advance payment", r"pre-?payment", r"pay (a )?deposit before", r"deposit before (the )?(viewing|seeing)",
    r"wire transfer", r"western union", r"money ?gram", r"i am (currently )?(abroad|overseas)",
    r"owner (lives|is) (abroad|overseas)", r"keys? (will be )?(sent|shipped)", r"keys? by (mail|post|courier)",
    r"no viewing", r"cannot show",
    r"предоплат", r"предварительн\w+ оплат", r"залог перед", r"я за границей", r"владелец за границей",
    r"ключи (вышлю|вышлем|отправлю|по почте)", r"без просмотра",
    r"կանխավճար", r"արտասահմանում", r"բանալի\w* փոստով",
]
WEAK = [r"\burgent", r"only today", r"act fast", r"срочно", r"только сегодня", r"շտապ"]
_STRONG_RE = [re.compile(p, re.I) for p in STRONG]
_WEAK_RE = [re.compile(p, re.I) for p in WEAK]


def text_signals(text: str | None) -> tuple[int, int, list[str]]:
    if not text:
        return 0, 0, []
    # Common reassuring statements are not evidence of advance-payment fraud.
    clean = re.sub(
        r"\b(?:no|without)\s+(?:advance payment|pre-?payment|deposit)\b(?:\s+required)?",
        "", text, flags=re.I)
    s = [m.group(0) for r in _STRONG_RE if (m := r.search(clean))]
    w = [m.group(0) for r in _WEAK_RE if (m := r.search(text))]
    return len(s), len(w), s + w


def _noisy_or(ws: list[float]) -> float:
    p = 1.0
    for w in ws:
        p *= (1 - w)
    return 1 - p


def level(score: float) -> str:
    if score >= config.REVIEW_RISK_THRESHOLD:
        return "high"
    return "medium" if score >= 25 else "low"


def evaluate(df: pd.DataFrame, reference: pd.DataFrame | None = None, use_ml: bool = True) -> pd.DataFrame:
    """Score every row of ``df``.

    ``reference`` (e.g. all currently active listings) provides context for the group
    signals (duplicates, contact spraying) and for the anomaly detector.
    Returns a frame indexed like ``df`` with: risk_score, risk_level, flags (list), reasons (str).
    """
    d = df.copy()
    d["_mine"] = True
    if reference is not None and len(reference):
        ref = reference[~reference["id"].isin(d["id"])].copy()
        ref["_mine"] = False
        uni = pd.concat([ref, d], ignore_index=True, sort=False)
    else:
        uni = d.reset_index(drop=True)
        uni["_mine"] = True

    for col in ("z_score", "description", "title", "contact_id", "content_hash", "district_id"):
        if col not in uni:
            uni[col] = np.nan
    uni["_ppm2"] = uni["price"] / uni["floor_area"]
    ws: list[list[tuple[str, float]]] = [[] for _ in range(len(uni))]

    # ---- price signals
    z = uni["z_score"].to_numpy(float)
    for i, zi in enumerate(z):
        if np.isnan(zi):
            continue
        if zi <= config.Z_BAIT:
            ws[i].append(("BAIT_PRICE", min(0.35 + 0.10 * (config.Z_BAIT - zi), 0.75)))
        elif zi >= config.Z_OVERPRICED:
            ws[i].append(("PREDATORY_PRICE", min(0.35 + 0.08 * (zi - config.Z_OVERPRICED), 0.60)))
    for i, p in enumerate(uni["_ppm2"].to_numpy(float)):
        if p < 800 or p > 40_000:
            ws[i].append(("IMPLAUSIBLE_PPM2", 0.40))

    # ---- text signals
    for i, (t, ti) in enumerate(zip(uni["description"], uni["title"])):
        s, w, _ = text_signals(f"{t or ''} {ti or ''}")
        if s:
            ws[i].append(("SCAM_TEXT", min(0.50 + 0.10 * (s - 1), 0.75)))
        elif w:
            ws[i].append(("SCAM_TEXT", min(0.12 * w, 0.25)))

    # ---- duplicate content across contacts
    g = uni.dropna(subset=["content_hash"]).groupby("content_hash")
    nuniq = g["contact_id"].transform(lambda s: s.dropna().nunique())
    size = g["id"].transform("size")
    dup = ((nuniq >= 2) & (size >= 2)).reindex(uni.index, fill_value=False)
    for i in np.flatnonzero(dup.to_numpy()):
        ws[i].append(("DUPLICATE_CONTENT", 0.55))

    # ---- contact spraying
    gc = uni.dropna(subset=["contact_id"]).groupby("contact_id")
    n_ads = gc["id"].transform("size")
    n_dist = gc["district_id"].transform(lambda s: s.dropna().nunique())
    spray = ((n_ads >= 4) & (n_dist >= 3)).reindex(uni.index, fill_value=False)
    for i in np.flatnonzero(spray.to_numpy()):
        ws[i].append(("CONTACT_SPRAY", 0.25))

    # ---- unsupervised anomaly detector
    if use_ml and len(uni) >= 80:
        feats = pd.DataFrame({
            "z": np.nan_to_num(uni["z_score"].to_numpy(float), nan=0.0),
            "lppm2": np.log(uni["_ppm2"].clip(lower=1)),
            "larea": np.log(uni["floor_area"].clip(lower=1)),
            "rooms": uni.get("number_of_rooms", pd.Series(2, index=uni.index)).fillna(2),
        })
        iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=0).fit(feats)
        anom = iso.predict(feats) == -1
        for i in np.flatnonzero(anom):
            ws[i].append(("ML_ANOMALY", 0.20))

    mine = np.flatnonzero(uni["_mine"].to_numpy())
    rows = []
    for i in mine:
        flags = [f for f, _ in ws[i]]
        score = 100 * _noisy_or([w for _, w in ws[i]])
        rows.append((round(score, 1), level(score), flags, "; ".join(flags)))
    out = pd.DataFrame(rows, columns=["risk_score", "risk_level", "flags", "reasons"], index=df.index)
    return out


def explain(flags: list[str]) -> list[dict]:
    return [{"code": f, "meaning": FLAG_INFO.get(f, f)} for f in flags]
