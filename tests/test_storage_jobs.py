from datetime import timedelta

import pytest

from rentwise import config
from rentwise.harvest.models import make_listing, utcnow
from rentwise.storage import Store


def _rec(onto, i, price=300000, **kw):
    base = dict(id=f"t:{i}", source="t", price=price, floor_area=60, number_of_rooms=2,
                location="yerevan › kentron", description=f"flat {i}", contact_id=f"c{i}")
    return make_listing(onto, **{**base, **kw})


def test_upsert_price_history_and_reactivation(tmp_path, onto):
    s, t0 = Store(tmp_path / "a.db"), utcnow()
    assert s.upsert_listing(_rec(onto, 1), t0) == "new"
    assert s.upsert_listing(_rec(onto, 1), t0 + timedelta(days=7)) == "seen"
    assert s.upsert_listing(_rec(onto, 1, price=250000), t0 + timedelta(days=14)) == "price_changed"
    assert list(s.price_history("t:1").price) == [300000, 250000]
    s.mark_expired(t0 + timedelta(days=60))
    assert s.get_listing("t:1")["status"] == "expired"
    s.upsert_listing(_rec(onto, 1, price=250000), t0 + timedelta(days=61))      # seen again
    assert s.get_listing("t:1")["status"] == "active"


def test_expire_then_purge_lifecycle(tmp_path, onto):
    s, t0 = Store(tmp_path / "b.db"), utcnow()
    s.upsert_many([_rec(onto, i) for i in range(5)], t0)
    assert s.mark_expired(t0 + timedelta(days=config.STALE_AFTER_DAYS - 1)) == 0       # still fresh
    assert s.mark_expired(t0 + timedelta(days=config.STALE_AFTER_DAYS + 1)) == 5       # obsolete
    assert s.purge(t0 + timedelta(days=config.STALE_AFTER_DAYS + 5))["purged"] == 0    # not old enough
    assert s.purge(t0 + timedelta(days=config.STALE_AFTER_DAYS + config.PURGE_AFTER_DAYS + 5))["purged"] == 5
    assert s.counts()["total"] == 0


def test_purge_keeps_listings_awaiting_review(tmp_path, onto):
    s, t0 = Store(tmp_path / "c.db"), utcnow()
    s.upsert_many([_rec(onto, 1), _rec(onto, 2)], t0)
    s.enqueue_review("t:1", "BAIT_PRICE", 80, t0)
    s.mark_expired(t0 + timedelta(days=30))
    assert s.purge(t0 + timedelta(days=400))["purged"] == 1
    assert s.get_listing("t:1") is not None


def test_review_queue_dedup_and_resolution(tmp_path, onto):
    s, t0 = Store(tmp_path / "d.db"), utcnow()
    s.upsert_listing(_rec(onto, 1), t0)
    assert s.enqueue_review("t:1", "X", 70, t0) is True
    assert s.enqueue_review("t:1", "X", 70, t0) is False                 # already pending
    qid = int(s.queue("pending").id[0])
    assert s.resolve_review(qid, "legit", "elen", "checked by phone")
    assert not s.resolve_review(qid, "legit")                            # cannot resolve twice
    assert s.enqueue_review("t:1", "X", 90, t0) is False                 # human decision is respected
    with pytest.raises(ValueError):
        s.resolve_review(qid, "banana")


def test_weekly_pipeline_end_to_end(service):
    st = service.store
    c = st.counts()
    assert c["by_status"].get("active", 0) > 200 and c["by_status"].get("expired", 0) > 0
    runs = st.job_runs()
    assert len(runs) == 6 and set(runs.status) == {"ok"}
    snaps = st.snapshots("city")
    assert snaps.snapshot_date.nunique() == 6                              # one index snapshot per weekly run
    assert c["pending_reviews"] > 0
    assert (st.frame("active").scored_at.notna()).all()


def test_failed_run_is_logged(tmp_path, service):
    from rentwise.jobs import run_weekly

    class Boom:
        name, is_demo = "boom", True
        def fetch(self):
            raise RuntimeError("site down")
            yield

    s = Store(tmp_path / "e.db")
    svc = type(service)(service.model, service.onto, s)
    with pytest.raises(RuntimeError):
        run_weekly(s, svc, Boom())
    assert s.job_runs().iloc[0].status == "failed"


def test_scheduler_has_weekly_and_daily_cron_jobs():
    from rentwise.scheduler import build_scheduler
    jobs = {j.name: j for j in build_scheduler().get_jobs()}
    assert set(jobs) == {"weekly-pipeline", "daily-expire"}
    assert "day_of_week='1'" in str(jobs["weekly-pipeline"].trigger)
