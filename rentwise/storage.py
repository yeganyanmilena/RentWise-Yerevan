"""SQLite persistence: listings, price history, review queue, index history, job log.

Plain `sqlite3` (standard library) keeps the project dependency-free and the
database a single file that can be committed, copied or inspected with any
SQLite browser.  All timestamps are UTC ISO-8601 strings and every mutating
method accepts an explicit `now` so jobs are deterministic and testable.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from rentwise import config
from rentwise.harvest.models import CATEGORICAL, NUMERIC, iso, utcnow

LISTING_FIELDS = (
    ["id", "source", "url", "title", "description", "location", "contact_id",
     "lat", "lon", "geo_resolution", "district_id", "content_hash"]
    + NUMERIC + CATEGORICAL
)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS listings (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL, url TEXT, title TEXT, description TEXT, location TEXT, contact_id TEXT,
    lat REAL, lon REAL, geo_resolution TEXT, district_id TEXT, content_hash TEXT,
    {", ".join(f"{c} REAL" for c in NUMERIC)},
    {", ".join(f"{c} TEXT" for c in CATEGORICAL)},
    first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active', expired_at TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0,
    fair_price REAL, sigma_log REAL, z_score REAL,
    risk_score REAL, risk_level TEXT, flags TEXT, scored_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_listings_status ON listings(status);
CREATE INDEX IF NOT EXISTS ix_listings_district ON listings(district_id);
CREATE INDEX IF NOT EXISTS ix_listings_hash ON listings(content_hash);

CREATE TABLE IF NOT EXISTS price_history (
    listing_id TEXT NOT NULL, seen_at TEXT NOT NULL, price REAL NOT NULL,
    PRIMARY KEY (listing_id, seen_at)
);

CREATE TABLE IF NOT EXISTS review_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id TEXT NOT NULL, reason TEXT NOT NULL, risk_score REAL NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',   -- pending | confirmed_fraud | legit | dismissed
    resolved_at TEXT, reviewer TEXT, note TEXT
);
CREATE INDEX IF NOT EXISTS ix_queue_status ON review_queue(status);

CREATE TABLE IF NOT EXISTS index_snapshots (
    snapshot_date TEXT NOT NULL, scope TEXT NOT NULL, scope_id TEXT NOT NULL,
    n_active INTEGER, median_ppm2 REAL, p25_ppm2 REAL, p75_ppm2 REAL, mad_ppm2 REAL,
    qa_index REAL, qa_index_n INTEGER,
    PRIMARY KEY (snapshot_date, scope, scope_id)
);

CREATE TABLE IF NOT EXISTS job_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
    status TEXT NOT NULL, stats TEXT
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class Store:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or config.DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --------------------------------------------------------------- meta
    def set_meta(self, key: str, value: str):
        with self._conn() as c:
            c.execute("INSERT INTO meta(key,value) VALUES(?,?) "
                      "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._conn() as c:
            r = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    # ----------------------------------------------------------- listings
    @staticmethod
    def _upsert(c, rec: dict, ts: str, is_demo: bool) -> str:
        row = c.execute("SELECT price FROM listings WHERE id=?", (rec["id"],)).fetchone()
        if row is None:
            cols = LISTING_FIELDS + ["first_seen", "last_seen", "status", "is_demo"]
            vals = [rec.get(f) for f in LISTING_FIELDS] + [ts, ts, "active", int(is_demo)]
            c.execute(f"INSERT INTO listings({','.join(cols)}) VALUES({','.join('?' * len(cols))})", vals)
            c.execute("INSERT OR IGNORE INTO price_history VALUES(?,?,?)", (rec["id"], ts, rec["price"]))
            return "new"
        sets = ",".join(f"{f}=?" for f in LISTING_FIELDS if f != "id")
        vals = [rec.get(f) for f in LISTING_FIELDS if f != "id"]
        c.execute(f"UPDATE listings SET {sets}, last_seen=?, status='active', expired_at=NULL WHERE id=?",
                  vals + [ts, rec["id"]])
        if abs(float(row["price"]) - float(rec["price"])) > 0.5:
            c.execute("INSERT OR IGNORE INTO price_history VALUES(?,?,?)", (rec["id"], ts, rec["price"]))
            return "price_changed"
        return "seen"

    def upsert_listing(self, rec: dict, now: datetime | None = None, is_demo: bool = False) -> str:
        """Insert or refresh a listing. Returns 'new' | 'price_changed' | 'seen'."""
        with self._conn() as c:
            return self._upsert(c, rec, iso(now or utcnow()), is_demo)

    def upsert_many(self, recs, now: datetime | None = None, is_demo: bool = False) -> dict:
        """Batch upsert in ONE transaction (thousands of rows per second)."""
        ts = iso(now or utcnow())
        counts = {"new": 0, "price_changed": 0, "seen": 0}
        with self._conn() as c:
            for rec in recs:
                counts[self._upsert(c, rec, ts, is_demo)] += 1
        return counts

    def assert_data_kind(self, kind: str):
        existing = self.get_meta("data_kind")
        counts = self.counts()
        if existing and existing != kind:
            raise ValueError(f"Database contains {existing}; cannot import {kind}")
        if counts["total"]:
            n_demo = counts["demo_rows"]
            if (kind == "synthetic-demo" and n_demo != counts["total"]) or (kind != "synthetic-demo" and n_demo):
                raise ValueError("Refusing to combine synthetic and real listings")
        self.set_meta("data_kind", kind)

    def mark_expired(self, now: datetime | None = None, stale_days: int | None = None,
                     source: str | None = None) -> int:
        """Active listings not seen for `stale_days` become 'expired' (obsolete inventory)."""
        now = now or utcnow()
        cutoff = iso(now - timedelta(days=stale_days or config.STALE_AFTER_DAYS))
        with self._conn() as c:
            sql = "UPDATE listings SET status='expired', expired_at=? WHERE status='active' AND last_seen < ?"
            args = (iso(now), cutoff)
            if source is not None:
                sql += " AND source=?"
                args += (source,)
            cur = c.execute(sql, args)
            return cur.rowcount

    def purge(self, now: datetime | None = None, purge_days: int | None = None) -> dict:
        """Hard-delete long-expired listings (and their price history).
        Listings still awaiting human review are kept."""
        now = now or utcnow()
        cutoff = iso(now - timedelta(days=purge_days or config.PURGE_AFTER_DAYS))
        with self._conn() as c:
            ids = [r["id"] for r in c.execute(
                "SELECT id FROM listings WHERE status='expired' AND expired_at < ? AND id NOT IN "
                "(SELECT listing_id FROM review_queue WHERE status='pending')", (cutoff,))]
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                q = ",".join("?" * len(chunk))
                c.execute(f"DELETE FROM price_history WHERE listing_id IN ({q})", chunk)
                c.execute(f"DELETE FROM listings WHERE id IN ({q})", chunk)
        return {"purged": len(ids)}

    def frame(self, status: str | None = "active") -> pd.DataFrame:
        q, args = "SELECT * FROM listings", ()
        if status:
            q, args = q + " WHERE status=?", (status,)
        with self._conn() as c:
            return pd.read_sql_query(q, c, params=args)

    def get_listing(self, listing_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM listings WHERE id=?", (listing_id,)).fetchone()
        return dict(r) if r else None

    def price_history(self, listing_id: str) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query(
                "SELECT seen_at, price FROM price_history WHERE listing_id=? ORDER BY seen_at",
                c, params=(listing_id,))

    def counts(self) -> dict:
        with self._conn() as c:
            by_status = {r["status"]: r["n"] for r in
                         c.execute("SELECT status, COUNT(*) n FROM listings GROUP BY status")}
            demo = c.execute("SELECT COALESCE(SUM(is_demo),0) s, COUNT(*) n FROM listings").fetchone()
            pend = c.execute("SELECT COUNT(*) n FROM review_queue WHERE status='pending'").fetchone()["n"]
        return {"by_status": by_status, "total": demo["n"],
                "demo_rows": int(demo["s"]), "pending_reviews": pend}

    def write_scores(self, scores: pd.DataFrame, now: datetime | None = None):
        ts = iso(now or utcnow())
        rows = [(r.fair_price, r.sigma_log, r.z_score, r.risk_score, r.risk_level,
                 json.dumps(r.flags), ts, r.id) for r in scores.itertuples()]
        with self._conn() as c:
            c.executemany(
                "UPDATE listings SET fair_price=?, sigma_log=?, z_score=?, risk_score=?, "
                "risk_level=?, flags=?, scored_at=? WHERE id=?", rows)

    # ------------------------------------------------------- review queue
    def enqueue_review(self, listing_id: str, reason: str, risk: float,
                       now: datetime | None = None) -> bool:
        """Add to the queue unless the listing is already pending OR a human already decided on it."""
        with self._conn() as c:
            if c.execute("SELECT 1 FROM review_queue WHERE listing_id=?", (listing_id,)).fetchone():
                return False
            c.execute("INSERT INTO review_queue(listing_id, reason, risk_score, created_at) VALUES(?,?,?,?)",
                      (listing_id, reason, float(risk), iso(now or utcnow())))
            return True

    def queue(self, status: str | None = "pending", limit: int = 200) -> pd.DataFrame:
        q = ("SELECT q.id, q.listing_id, q.reason, q.risk_score, q.created_at, q.status, q.resolved_at, "
             "q.reviewer, q.note, l.price, l.floor_area, l.number_of_rooms, l.district_id, l.location, "
             "l.fair_price, l.z_score, l.url, l.title FROM review_queue q "
             "LEFT JOIN listings l ON l.id = q.listing_id")
        args: tuple = ()
        if status:
            q += " WHERE q.status=?"
            args = (status,)
        q += " ORDER BY q.risk_score DESC, q.id LIMIT ?"
        with self._conn() as c:
            return pd.read_sql_query(q, c, params=args + (limit,))

    def resolve_review(self, queue_id: int, decision: str, reviewer: str = "anonymous",
                       note: str | None = None, now: datetime | None = None) -> bool:
        if decision not in {"confirmed_fraud", "legit", "dismissed"}:
            raise ValueError("decision must be confirmed_fraud | legit | dismissed")
        with self._conn() as c:
            cur = c.execute(
                "UPDATE review_queue SET status=?, resolved_at=?, reviewer=?, note=? "
                "WHERE id=? AND status='pending'",
                (decision, iso(now or utcnow()), reviewer, note, queue_id))
            return cur.rowcount == 1

    def confirmed_fraud_ids(self) -> set[str]:
        with self._conn() as c:
            return {r["listing_id"] for r in c.execute(
                "SELECT listing_id FROM review_queue WHERE status='confirmed_fraud'")}

    # ---------------------------------------------------- index snapshots
    def save_snapshots(self, snaps: pd.DataFrame):
        cols = ["snapshot_date", "scope", "scope_id", "n_active", "median_ppm2", "p25_ppm2",
                "p75_ppm2", "mad_ppm2", "qa_index", "qa_index_n"]
        with self._conn() as c:
            c.executemany(
                f"INSERT OR REPLACE INTO index_snapshots({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                snaps[cols].astype(object).where(snaps[cols].notna(), None).values.tolist())

    def snapshots(self, scope: str | None = None, scope_id: str | None = None) -> pd.DataFrame:
        q, args = "SELECT * FROM index_snapshots WHERE 1=1", []
        if scope:
            q, args = q + " AND scope=?", args + [scope]
        if scope_id:
            q, args = q + " AND scope_id=?", args + [scope_id]
        with self._conn() as c:
            return pd.read_sql_query(q + " ORDER BY snapshot_date", c, params=args)

    # ------------------------------------------------------------ job log
    def start_job(self, job: str, now: datetime | None = None) -> int:
        with self._conn() as c:
            cur = c.execute("INSERT INTO job_runs(job, started_at, status) VALUES(?,?,?)",
                            (job, iso(now or utcnow()), "running"))
            return cur.lastrowid

    def finish_job(self, run_id: int, status: str, stats: dict, now: datetime | None = None):
        with self._conn() as c:
            c.execute("UPDATE job_runs SET finished_at=?, status=?, stats=? WHERE id=?",
                      (iso(now or utcnow()), status, json.dumps(stats, default=str), run_id))

    def job_runs(self, limit: int = 50) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query(
                "SELECT * FROM job_runs ORDER BY id DESC LIMIT ?", c, params=(limit,))
