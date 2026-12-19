"""In-process cron (APScheduler) for containers / servers without a system crontab.

    python -m rentwise.scheduler            # blocks, runs the jobs on their cron schedules

Schedules are standard 5-field cron strings, overridable with env vars:
    RENTWISE_CRON_WEEKLY  (default "0 3 * * 1"   Monday 03:00)  harvest+expire+score+index+review
    RENTWISE_CRON_EXPIRE  (default "30 4 * * *"  daily 04:30)   obsolete-inventory cleanup only
    RENTWISE_CRON_RETRAIN (default ""            disabled)      e.g. "0 5 1 * *" = monthly retrain
"""
from __future__ import annotations

import logging
import os
import sys

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from rentwise import jobs

log = logging.getLogger("rentwise.scheduler")

DEFAULTS = {"RENTWISE_CRON_WEEKLY": "0 3 * * 1", "RENTWISE_CRON_EXPIRE": "30 4 * * *",
            "RENTWISE_CRON_RETRAIN": ""}


def _weekly():
    source = os.environ.get("RENTWISE_SOURCE", "html")
    args = ["weekly", "--source", source]
    if os.environ.get("RENTWISE_SOURCE_URL"):
        args += ["--url", os.environ["RENTWISE_SOURCE_URL"]]
    if os.environ.get("RENTWISE_SOURCE_PATH"):
        args += ["--path", os.environ["RENTWISE_SOURCE_PATH"]]
    jobs.main(args)


def _expire():
    jobs.main(["expire"])


def _retrain():
    from rentwise import train
    train.main(["--from-db"])


def build_scheduler() -> BlockingScheduler:
    sched = BlockingScheduler(timezone=os.environ.get("RENTWISE_TZ", "Asia/Yerevan"))
    for env, func, name in (("RENTWISE_CRON_WEEKLY", _weekly, "weekly-pipeline"),
                            ("RENTWISE_CRON_EXPIRE", _expire, "daily-expire"),
                            ("RENTWISE_CRON_RETRAIN", _retrain, "monthly-retrain")):
        expr = os.environ.get(env, DEFAULTS[env]).strip()
        if expr:
            sched.add_job(func, CronTrigger.from_crontab(expr, timezone=sched.timezone), id=name,
                          name=name, misfire_grace_time=3600, coalesce=True, max_instances=1)
    return sched


def main():
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    sched = build_scheduler()
    for j in sched.get_jobs():
        log.info("scheduled %-16s trigger=%s", j.name, j.trigger)
    sched.start()


if __name__ == "__main__":
    main()
