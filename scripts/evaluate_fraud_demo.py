"""Measure the fraud engine against INJECTED fraud in the synthetic market.

Because the ground truth is injected by us, this validates the *logic* (do the
rules fire on the traits they were designed for? what is the false-positive
rate on clean ads?).  It says nothing about performance on real List.am data -
for that you need human-labelled listings from the review queue (see
docs/DEFENSE_GUIDE.md, 'How would you evaluate on real data?').

    python scripts/evaluate_fraud_demo.py [--weeks 4] [--seed 99]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from rentwise import config, fraud
from rentwise.harvest.models import make_listing
from rentwise.model import FairPriceModel
from rentwise.ontology.ontology import get_ontology
from rentwise.synth import SyntheticMarket


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    onto = get_ontology()
    model = FairPriceModel.load(config.DEMO_MODEL_PATH)
    market = SyntheticMarket(onto, seed=args.seed)
    for _ in range(args.weeks):
        raw = market.step()
    rows = []
    for r in raw:
        rec = make_listing(onto, **r)
        rec["truth"] = r["_truth"]
        rows.append(rec)
    df = pd.DataFrame(rows)
    pred = model.predict(df, onto)
    df["fair_price"], df["sigma_log"] = pred.fair_price.to_numpy(), pred.sigma_log.to_numpy()
    df["z_score"] = np.log(df["price"] / df["fair_price"]) / df["sigma_log"]
    df = df.join(fraud.evaluate(df, use_ml=True))
    df["flagged"] = df["risk_score"] >= config.REVIEW_RISK_THRESHOLD
    bad = df["truth"] != "legit"

    out = {
        "n_listings": int(len(df)), "n_injected_fraud": int(bad.sum()),
        "recall_overall": float(df.loc[bad, "flagged"].mean()),
        "precision_overall": float(bad[df["flagged"]].mean()),
        "false_positive_rate_on_clean_ads": float(df.loc[~bad, "flagged"].mean()),
        "recall_by_type": {t: float(g["flagged"].mean()) for t, g in df[bad].groupby("truth")},
        "review_threshold": config.REVIEW_RISK_THRESHOLD,
        "note": "Synthetic injected fraud - validates the logic only.",
    }
    print(json.dumps(out, indent=2))
    (config.ROOT / "docs" / "fraud_eval_demo.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
