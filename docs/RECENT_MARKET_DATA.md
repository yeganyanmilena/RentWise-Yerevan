# Recent real market reference

The Price Index page displays a licensed aggregate reference separately from the RentWise
model and simulated inventory. The source is YerevanEstate, https://www.yerevanestate.am/en/press,
CC BY 4.0. The publisher reports weekly data refreshes and exposes a rental-statistics CSV:
https://www.yerevanestate.am/api/press/rent.csv.

The initial bundled reference is November 2026, covering city and available district medians
by room group in USD/month. Missing medians remain missing, not zero. No individual addresses,
listings, or personal information are included. Source: YerevanEstate (yerevanestate.am), Nov 2026.
Data reformatted for display; no currency conversion or synthetic replacement.

The app attempts to fetch the published CSV and caches it for six hours; if fetching or validation
fails, it labels the bundled snapshot as a fallback. The weekly GitHub Actions job retrieves
the same public reference, preserves its period and provenance, and uploads an aggregate JSON
artifact. The source response must still be verified on a network-enabled machine before claiming
a successful online refresh. The separate demonstration inventory, synthetic fraud checks, and
weekly simulation remain educational demonstrations. These monthly aggregates are not a stream of
individual ads and cannot establish real-world fraud performance or current model accuracy.

To check: python -m rentwise.market_reference
Offline check: python -m rentwise.market_reference --offline
Tests: python -m pytest tests/test_market_reference.py -q
