"""Listing sources.  Every source exposes ``name``, ``is_demo`` and ``fetch()``
which yields raw listing dicts for :func:`rentwise.harvest.models.make_listing`.

* HtmlSource        - polite live fetcher (robots.txt, rate limit, User-Agent)
* HtmlFolderSource  - parse pages you saved from the browser (offline, no ToS risk)
* CsvSource         - import the original Kaggle-derived CSV or any export
* SyntheticSource   - weekly steps of the demo market
"""
from __future__ import annotations

import time
import urllib.robotparser
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

import pandas as pd

from rentwise import config
from rentwise.harvest.parser import load_selectors, parse_listing_page


class RobotsDisallowed(RuntimeError):
    pass


class HtmlSource:
    """Fetch result pages over HTTP -- only where robots.txt allows it."""

    is_demo = False

    def __init__(self, base_url: str, name: str = "listam", max_pages: int = 5,
                 delay_s: float | None = None, session=None, selectors: dict | None = None):
        self.base_url, self.name, self.max_pages = base_url, name, max_pages
        self.delay_s = config.REQUEST_DELAY_S if delay_s is None else delay_s
        self.selectors = selectors or load_selectors()
        if session is None:
            import requests
            session = requests.Session()
        self.session = session
        self.session.headers.update({"User-Agent": config.USER_AGENT})
        self._robots: urllib.robotparser.RobotFileParser | None = None

    def _allowed(self, url: str) -> bool:
        if self._robots is None:
            p = urlparse(url)
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.session.get(f"{p.scheme}://{p.netloc}/robots.txt", timeout=15)
                if r.status_code != 200:
                    rp.disallow_all = True
                else:
                    rp.parse(r.text.splitlines())
            except Exception:
                rp.disallow_all = True   # fail closed
            self._robots = rp
        return self._robots.can_fetch(config.USER_AGENT, url)

    def fetch(self) -> Iterator[dict]:
        tpl = self.selectors.get("pagination", {}).get("url_template", "{base}?page={page}")
        start = self.selectors.get("pagination", {}).get("start", 1)
        for page in range(start, start + self.max_pages):
            url = tpl.format(base=self.base_url, page=page)
            if not self._allowed(url):
                raise RobotsDisallowed(f"robots.txt forbids fetching {url}")
            resp = self.session.get(url, timeout=30)
            if resp.status_code != 200:
                raise RuntimeError(f"listing fetch failed: HTTP {resp.status_code}")
            rows = parse_listing_page(resp.text, self.base_url, self.selectors, self.name)
            if not rows:
                if page == start:
                    raise RuntimeError("no cards parsed on first page; check selectors or access")
                break
            yield from rows
            time.sleep(self.delay_s)


class HtmlFolderSource:
    """Parse ``*.html`` files saved manually (File -> Save page as...)."""

    is_demo = False

    def __init__(self, folder: Path | str, name: str = "listam", base_url: str = "",
                 selectors: dict | None = None):
        self.folder, self.name, self.base_url = Path(folder), name, base_url
        self.selectors = selectors or load_selectors()

    def fetch(self) -> Iterator[dict]:
        files = sorted(self.folder.glob("*.html"))
        if not files:
            raise RuntimeError("no saved HTML pages")
        for f in files:
            yield from parse_listing_page(f.read_text(encoding="utf-8", errors="ignore"),
                                          self.base_url, self.selectors, self.name)


class CsvSource:
    """Import rows from the original ``final_rentals.csv`` (or any CSV with that schema)."""

    is_demo = False

    def __init__(self, path: Path | str, name: str = "csv", limit: int | None = None):
        self.path, self.name, self.limit = Path(path), name, limit

    def fetch(self) -> Iterator[dict]:
        df = pd.read_csv(self.path)
        if self.limit:
            df = df.head(self.limit)
        for i, row in df.iterrows():
            d = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
            d["id"] = f"{self.name}:{i}"
            d["source"] = self.name
            d["location"] = d.get("location") or d.get("address")
            yield d


class SyntheticSource:
    """One call to ``fetch()`` == one simulated week on the marketplace."""

    is_demo = True
    name = "synthetic"

    def __init__(self, market):
        self.market = market

    def fetch(self) -> Iterator[dict]:
        yield from self.market.step()
