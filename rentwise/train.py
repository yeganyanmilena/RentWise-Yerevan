"""Training CLI (kept out of model.py so pickled artifacts reference `rentwise.model`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rentwise import config
from rentwise.model import train
from rentwise.ontology.ontology import get_ontology


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the RentWise geo fair-price model")
    ap.add_argument("--csv", type=Path, help="final_rentals.csv (real data)")
    ap.add_argument("--demo", action="store_true", help="train on synthetic demo data")
    ap.add_argument("--from-db", action="store_true",
                    help="retrain on harvested listings (excludes high-risk and human-confirmed fraud)")
    ap.add_argument("--n", type=int, default=7000, help="rows for --demo")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--metrics-out", type=Path)
    args = ap.parse_args(argv)

    onto = get_ontology()
    if args.demo:
        from rentwise.synth import SyntheticMarket
        df = SyntheticMarket(onto, seed=11).training_frame(args.n)
        source, out = "synthetic-demo", args.out or config.DEMO_MODEL_PATH
    elif args.from_db:
        from rentwise.storage import Store
        store = Store(config.resolve_db_path())
        raw = store.frame(None)
        bad = store.confirmed_fraud_ids()
        keep = raw[(raw["risk_level"].fillna("low") != "high") & ~raw["id"].isin(bad)]
        keep = keep[keep["price"].between(30_000, 5_000_000)]
        if len(keep) < 2000:
            raise SystemExit(f"only {len(keep)} clean listings in the database; need >= 2000 to retrain.")
        kind = store.get_meta("data_kind", "harvested")
        if kind == "historical-snapshot":
            raise SystemExit("Train static historical observations with --csv instead")
        df, source = keep, ("synthetic-demo" if kind == "synthetic-demo" else "real:harvested-db")
        out = args.out or (config.DEMO_MODEL_PATH if kind == "synthetic-demo" else config.MODEL_PATH)
        print(f"[train] {len(keep)} clean listings ({len(raw) - len(keep)} excluded as flagged/fraud)")
    else:
        path = args.csv or config.REAL_DATASET
        if not path.exists():
            raise SystemExit(f"{path} not found. Build it with the original preprocessing scripts "
                             "(see README) or use --demo.")
        df, source, out = pd.read_csv(path), f"real:{path.name}", args.out or config.MODEL_PATH
    model = train(df, onto=onto, data_source=source)
    model.save(out)
    mout = args.metrics_out or (config.ROOT / "docs" / ("geo_model_metrics.DEMO.json" if args.demo
                                                        else "geo_model_metrics.json"))
    mout.parent.mkdir(parents=True, exist_ok=True)
    mout.write_text(json.dumps(model.metrics, indent=2), encoding="utf-8")
    print(f"[train] model -> {out}\n[train] metrics -> {mout}")


if __name__ == "__main__":
    main()
