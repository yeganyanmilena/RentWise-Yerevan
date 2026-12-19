"""Shared fixtures for the v2 test-suite.

Everything here runs on SYNTHETIC data (no internet, no Kaggle file needed):
a small demo model is trained once per session and a throw-away database is
filled by simulating weekly cron runs.
"""
import sys
from datetime import timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rentwise.harvest.models import utcnow                      # noqa: E402
from rentwise.harvest.sources import SyntheticSource             # noqa: E402
from rentwise.jobs import run_weekly                             # noqa: E402
from rentwise.model import train                                 # noqa: E402
from rentwise.ontology.ontology import get_ontology              # noqa: E402
from rentwise.storage import Store                               # noqa: E402
from rentwise.synth import SyntheticMarket                       # noqa: E402
from rentwise.valuation import ValuationService                  # noqa: E402


@pytest.fixture(scope="session")
def onto():
    return get_ontology()


@pytest.fixture(scope="session")
def model(onto):
    df = SyntheticMarket(onto, seed=3).training_frame(2500)
    return train(df, onto=onto, data_source="synthetic-test", verbose=False)


@pytest.fixture(scope="session")
def service(tmp_path_factory, model, onto):
    store = Store(tmp_path_factory.mktemp("db") / "test.db")
    svc = ValuationService(model, onto, store)
    src = SyntheticSource(SyntheticMarket(onto, seed=5, n_start=500, weekly_new=120))
    start = utcnow() - timedelta(weeks=5)
    for w in range(6):
        run_weekly(store, svc, src, now=start + timedelta(weeks=w))
    return svc
