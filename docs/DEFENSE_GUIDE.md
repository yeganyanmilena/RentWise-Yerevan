# Defense guide - RentWise Yerevan 2.0

## 1. The 60-second pitch
"List.am has thousands of rental ads and no way to tell whether a price is fair or a trap. We built a pipeline that
(1) harvests ads every week, (2) places every apartment in a **municipal ontology** - distance to metro, centre and
universities gives it a value tier, (3) predicts a fair rent with a **geo-aware ML model that also tells you how
uncertain it is**, so any asking price becomes *'-2.9 standard deviations from fair value'*, (4) flags predatory pricing
and scam traits, and (5) routes suspicious ads to a human **review queue** whose decisions feed back into retraining.
Everything is exposed through a **REST API** that takes coordinates. Weekly live harvesting is configured but not verified; the bundled weekly history is synthetic."

## 2. Live demo script (about 6 minutes)
Prepare once: `python -m rentwise.jobs bootstrap-demo` (or your real data - see section 5), then two terminals (set RENTWISE_API_KEY to your own secret before launch):
`uvicorn api.main:app` and `streamlit run app/main.py`.

1. **Ontology Explorer -> Tier map.** Show the city coloured by tier; change nothing, explain the rule
   (Central AND Metro = Premium). *Explain a point* -> read the reasoning chain. *SPARQL console* -> "Rule thresholds stored in the ontology".
2. **Fair-Price Check.** Start from a metro station, enter 65 m², advertised price far below fair, paste the scam text
   *"URGENT! I am abroad, send advance payment, keys by mail"*. Show: verdict, z-score, bell curve with the red line, reason codes.
3. **Swagger** `http://127.0.0.1:8000/docs` -> `GET /v1/valuation` for the same coordinates -> point at `std_dev_log`, `interval_90`.
4. **Price Index.** District lines, WoW change, note "high-risk flagged ads are excluded from the index".
5. **Review Queue.** Open an item, show price history and flags, enter the configured reviewer access key, then resolve a synthetic item. Then the *Weekly automation* tab:
   run history, expired / purged / queued per run. Show `deploy/crontab` and `.github/workflows/weekly.yml`.
6. Finish with `pytest -q` (83 v2 tests; 28 original tests when artifacts are present) and `docs/REQUIREMENTS_TRACEABILITY.md`.

## 3. Architecture in one picture
See `docs/diagrams/architecture_v2.md` (Mermaid). Layers: **Knowledge** (ontology) -> **Data** (harvest, SQLite) ->
**Analytics** (model, index, fraud) -> **Orchestration** (cron / scheduler / jobs) -> **Interfaces** (REST, Streamlit).

## 4. Questions the professors are likely to ask - and honest answers

**Why an ontology instead of just feeding coordinates to the model?**
Three reasons: it is *explainable* (a reviewer can read why a flat is "Premium"), the thresholds are *data, not code*
(change `rw:maxDistanceKm` in the Turtle file and behaviour changes), and it gives *baseline tiers* that are independent of
any training set, which is exactly what the assignment's knowledge layer asks for. The model additionally uses the same
distances as numeric features. Ablation: `ridge_legacy_no_geo` vs `*_geo` in `docs/geo_model_metrics*.json`.

**How do you know the SPARQL reasoning and the fast code agree?**
`test_sparql_rules_match_vectorised_numpy` compares them on random points; thresholds are read from the same ontology.

**Why predict log(price)?** Rents are multiplicative (a 20 % renovation premium on a cheap or a dear flat), residuals become
roughly homoscedastic in relative terms, and z-scores are symmetric in log space.

**Where does the "standard deviation" come from?** Out-of-fold residuals (grouped CV, so no leakage) of the *k = 150 nearest*
training listings give a robust local sigma (1.4826 x MAD), shrunk 30 % toward the global sigma. z = (ln asking - mu) / sigma.
Normality is an assumption - hence also a **OOF residual-calibrated** 90 % interval whose empirical hold-out coverage is reported
(`uncertainty.empirical_test_coverage`).

**Why a noisy-OR for fraud instead of a classifier?** There are no labelled fraud data. Noisy-OR is transparent (every point of
the score has a reason code), combines independent weak evidence correctly, and needs no labels. The review queue *creates* the
labels; once there are a few hundred, train a supervised model and compare it with the rules.

**How did you evaluate the fraud detector?** Only on **injected synthetic fraud** (`scripts/evaluate_fraud_demo.py`): it
checks the rules fire on the traits they were designed for and measures the false-positive rate on clean ads. It does *not*
prove performance on real List.am data - say so before they ask.

**Is scraping legal/ethical?** Check the site's terms of service and robots.txt; the fetcher refuses anything robots.txt disallows,
rate-limits, identifies itself, and there is a *folder source* for authorized saved pages and a CSV source for licensed datasets.
Collected data is used for an academic project, personal data (phone numbers) is hashed/not required.

**Why not just use the 2022-23 Kaggle snapshot?** It is static. The assignment asks for a *living* market: weekly harvest,
expiry, drift-aware index and retraining (`python -m rentwise.train --from-db`, which excludes high-risk and human-confirmed
fraud ads from the training set).

**What are the limitations?** (say these yourself)
- Bundled metro/university coordinates are approximate until refreshed from OpenStreetMap.
- If the dataset has no coordinates, the model runs at **district resolution** (reported in every response) and cannot see
  within-district variation; the ontology tier and distances still work at exact-coordinate precision.
- Asking prices are not transaction prices; fair price means "typical asking price for comparable flats".
- Free-text parsing of landmarks and photo analysis are not implemented (future work).
- Synthetic demo numbers validate logic, not real accuracy - the UI shows a DEMO banner whenever demo data is loaded.

**Concept drift?** The index is recomputed weekly; the model can be retrained monthly from the database; the QA index drifting
away from 100 is itself a signal that the model's baseline is ageing.

## 5. Before the defense - checklist (things only you can do)
1. Put the real dataset at `data/final_rentals.csv` (rebuild with the original preprocessing scripts). **Check whether the
   original Kaggle CSV has latitude/longitude columns** - if yes, keep them in the final CSV as `lat` / `lon`; the model then
   trains at point resolution.
2. With internet: `python scripts/refresh_poi_from_osm.py` -> exact metro and university coordinates (sets `precision: osm`).
3. `python -m rentwise.train --csv data/final_rentals.csv` -> real model + `docs/geo_model_metrics.json`. Quote *these* numbers.
4. Save one or two real listing result pages from the browser into a folder, open them in DevTools and adapt
   `rentwise/harvest/selectors.json`; run `python -m rentwise.jobs weekly --source folder --path <folder>`.
5. Run the weekly job once (or `--source csv`) so the real database, index and queue are populated; keep the demo artifacts separate: the CSV import uses rentwise_historical.db.
6. Decide which team member explains which layer; rehearse the demo script above.


## Reproduced historical results
See README and geo_model_metrics.json: 13,218 records, district match 14.24%, selected histogram gradient boosting (coordinate-compatible), holdout MAE 80,016 AMD, RMSE 112,407 AMD, R² 0.4007, nominal 90% interval empirical coverage 89.63%. Address-string Ridge benchmark had lower MAE but requires a text address. Do not claim geo features improved prediction on this real dataset. Real-world fraud accuracy is unknown.
