"""Automation & orchestration: the weekly pipeline and its cron entry points.

    harvest -> expire obsolete -> purge old -> score (fair price + fraud) ->
    index snapshot -> push outliers into the review queue

Run one step:        python -m rentwise.jobs expire
Run everything:      python -m rentwise.jobs weekly --source html --url https://.../listings
Offline demo:        python -m rentwise.jobs bootstrap-demo --weeks 16
Schedulers:          deploy/crontab, .github/workflows/weekly.yml, Dockerfile (supercronic)

Every run is recorded in the ``job_runs`` table (visible in the API and the UI), and
every function takes an explicit ``now`` so the whole pipeline can be simulated
week by week and unit-tested.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from rentwise import config, index as index_mod
from rentwise.harvest.models import iso, make_listing, utcnow
from rentwise.model import FairPriceModel
from rentwise.ontology.ontology import YerevanOntology, get_ontology
from rentwise.storage import Store
from rentwise.valuation import ValuationService


# ----------------------------------------------------------------- steps
def harvest(store: Store, source, onto: YerevanOntology, now: datetime) -> dict:
    ok, rejected = [], Counter()
    for raw in source.fetch():
        try:
            ok.append(make_listing(onto, **raw))
        except ValueError as e:
            rejected[" ".join(str(e).split()[:2])] += 1       # e.g. 'implausible price'
    if not ok:
        raise RuntimeError("no valid listings harvested; inventory left unchanged")
    kind = "synthetic-demo" if source.is_demo else ("historical-snapshot" if source.name == "csv" else "harvested")
    store.assert_data_kind(kind)
    counts = store.upsert_many(ok, now=now, is_demo=source.is_demo)
    return {**counts, "parsed": len(ok), "rejected": dict(rejected), "source": source.name}


def expire_step(store: Store, now: datetime, source: str | None = None) -> dict:
    if store.get_meta("data_kind") == "historical-snapshot":
        return {"expired": 0, "purged": 0}
    return {"expired": store.mark_expired(now, source=source), **store.purge(now)}


def index_step(store: Store, svc: ValuationService, scored: pd.DataFrame, now: datetime) -> dict:
    snaps = index_mod.snapshot(scored, now.strftime("%Y-%m-%d"), svc.onto)
    if len(snaps):
        store.save_snapshots(snaps)
    return {"snapshot_rows": int(len(snaps)), "snapshot_date": now.strftime("%Y-%m-%d")}


def review_step(store: Store, scored: pd.DataFrame, now: datetime) -> dict:
    """Push outliers/high-risk listings into the human review queue (deduplicated)."""
    if scored.empty:
        return {"queued": 0}
    flagged = scored[scored["risk_score"] >= config.REVIEW_RISK_THRESHOLD]
    queued = sum(
        store.enqueue_review(r.id, r.reasons or "risk threshold", r.risk_score, now)
        for r in flagged.itertuples())
    return {"flagged": int(len(flagged)), "queued": int(queued),
            "pending_total": store.counts()["pending_reviews"]}


# ----------------------------------------------------------- orchestration
def run_weekly(store: Store, svc: ValuationService, source, now: datetime | None = None) -> dict:
    now = now or utcnow()
    run_id = store.start_job("weekly", now)
    stats: dict = {}
    try:
        t = time.time()
        if svc.model.is_demo != source.is_demo:
            raise ValueError("Model and harvest source provenance differ")
        stats["harvest"] = harvest(store, source, svc.onto, now)
        stats["expire"] = expire_step(store, now, source=source.name)
        scored = svc.score_active(now)
        stats["scored"] = int(len(scored))
        stats["index"] = index_step(store, svc, scored, now)
        stats["review"] = review_step(store, scored, now)
        stats["seconds"] = round(time.time() - t, 2)
        store.finish_job(run_id, "ok", stats, now)
    except Exception as e:                                   # noqa: BLE001
        stats["error"] = f"{type(e).__name__}: {e}"
        stats["traceback"] = traceback.format_exc(limit=4)
        store.finish_job(run_id, "failed", stats, now)
        raise
    return stats


def bootstrap_demo(weeks: int = 16, seed: int = 7, retrain: bool = False) -> dict:
    """Create the demo model + a demo database by simulating `weeks` weekly cron runs."""
    from rentwise.synth import SyntheticMarket
    from rentwise.harvest.sources import SyntheticSource
    from rentwise import train as train_mod

    onto = get_ontology()
    if retrain or not config.DEMO_MODEL_PATH.exists():
        train_mod.main(["--demo", "--n", "6000"])
    model = FairPriceModel.load(config.DEMO_MODEL_PATH)

    db = config.DEMO_DB_PATH
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    store = Store(db)
    store.set_meta("data_kind", "synthetic-demo")
    svc = ValuationService(model, onto, store)
    market = SyntheticMarket(onto, seed=seed)
    source = SyntheticSource(market)
    start = utcnow() - timedelta(weeks=weeks - 1)
    last = {}
    for w in range(weeks):
        last = run_weekly(store, svc, source, now=start + timedelta(weeks=w))
    return {"weeks": weeks, "db": str(db), "last_run": last, "counts": store.counts()}


# -------------------------------------------------------------------- CLI
def _source_from_args(a, onto):
    from rentwise.harvest import sources as S
    if a.source == "synthetic":
        from rentwise.synth import SyntheticMarket
        return S.SyntheticSource(SyntheticMarket(onto, seed=a.seed))
    if a.source == "csv":
        return S.CsvSource(a.path or config.REAL_DATASET, limit=a.limit)
    if a.source == "folder":
        return S.HtmlFolderSource(a.path, base_url=a.url or "")
    if a.source == "html":
        if not a.url:
            raise SystemExit("--url is required for --source html")
        return S.HtmlSource(a.url, max_pages=a.max_pages)
    raise SystemExit(f"unknown source {a.source}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rentwise.jobs")
    ap.add_argument("command", choices=["harvest", "expire", "score", "index", "review", "weekly",
                                        "bootstrap-demo", "status"])
    ap.add_argument("--db", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--source", default="html", choices=["html", "folder", "csv", "synthetic"])
    ap.add_argument("--url"); ap.add_argument("--path", type=Path)
    ap.add_argument("--max-pages", type=int, default=5)
    ap.add_argument("--limit", type=int); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--weeks", type=int, default=16)
    ap.add_argument("--retrain", action="store_true")
    a = ap.parse_args(argv)

    if a.command == "bootstrap-demo":
        print(json.dumps(bootstrap_demo(a.weeks, a.seed, a.retrain), indent=2, default=str))
        return
    onto = get_ontology()
    ingest = a.command in {"weekly", "harvest"}
    if ingest:
        default_db = (config.DEMO_DB_PATH if a.source == "synthetic" else
                      config.HISTORICAL_DB_PATH if a.source == "csv" else config.DB_PATH)
    else:
        default_db = config.resolve_db_path()
    store = Store(a.db or default_db)
    now = utcnow()
    if ingest and a.source == "csv":
        # The static Kaggle observations are not today's active ads. Date this
        # retrospective snapshot using the most recent recorded collection day.
        path = a.path or config.REAL_DATASET
        dates = pd.read_csv(path, usecols=["datetime"])["datetime"]
        last = pd.to_datetime(dates, errors="coerce", utc=True).max()
        if pd.isna(last):
            raise SystemExit("CSV must contain valid historical collection dates")
        now = last.to_pydatetime()
    if a.command == "status":
        print(json.dumps({"db": str(store.path), "counts": store.counts(),
                          "last_runs": store.job_runs(5).to_dict("records")}, indent=2, default=str))
        return
    if a.command == "expire":
        rid = store.start_job("expire", now); st = expire_step(store, now); store.finish_job(rid, "ok", st)
        print(st); return
    default_model = (config.DEMO_MODEL_PATH if a.source == "synthetic" else config.MODEL_PATH) if ingest else config.resolve_model_path()
    model = FairPriceModel.load(a.model or default_model)
    if ingest and model.is_demo != (a.source == "synthetic"):
        raise SystemExit("Source and model provenance do not match; train the appropriate model first")
    svc = ValuationService(model, onto, store)
    if a.command == "weekly":
        print(json.dumps(run_weekly(store, svc, _source_from_args(a, onto), now), indent=2, default=str))
    elif a.command == "harvest":
        rid = store.start_job("harvest", now)
        st = harvest(store, _source_from_args(a, onto), onto, now); store.finish_job(rid, "ok", st); print(st)
    elif a.command in ("score", "index", "review"):
        rid = store.start_job(a.command, now)
        scored = svc.score_active(now)
        st = {"score": {"scored": len(scored)},
              "index": lambda: index_step(store, svc, scored, now),
              "review": lambda: review_step(store, scored, now)}[a.command]
        st = st() if callable(st) else st
        store.finish_job(rid, "ok", st); print(st)


if __name__ == "__main__":
    main()
