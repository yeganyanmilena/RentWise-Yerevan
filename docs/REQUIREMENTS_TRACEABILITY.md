# Requirement 18 - traceability matrix

Topic: **Algorithmic Rental Housing Market Fair-Price Estimator**.
Each phrase of the assignment is split into one atomic requirement, scored **before (v1)** and **after (v2)**,
and linked to the code that implements it and a relevant test; tests establish only the covered behavior.

Scoring rubric (my own, subjective - state it as such in the defense): 0 = absent, 0.5 = partial, 1 = complete and tested.
Scores below 1 name the remaining gap honestly.

| # | Requirement (assignment wording) | v1 | v2 | Implementation | Evidence (test) | Remaining gap |
|---|---|---|---|---|---|---|
| 1 | **Parse web listings** | 0 | 0.8 | `rentwise/harvest/parser.py`, `sources.py`, `selectors.json` (config-driven CSS selectors, robots.txt, rate limit; also offline folder + CSV sources) | `tests/test_harvest.py` (fixture page, price/area/floor parsers, robots.txt enforcement) | Selectors are *illustrative*; must be tuned to the live site's markup (needs internet) |
| 2 | **Real-time neighbourhood price indexes** | 0.15 | 0.9 | `rentwise/index.py`: median ppm², quartiles, MAD and a quality-adjusted index per city / district / tier, recomputed after every run; live point-level `local_market()` | `tests/test_fraud_index.py` (index ignores high-risk ads, hides groups < 8, reacts +10 % to +10 % prices) | "Real-time" = refreshed per weekly harvest + live query over the active inventory, not streaming |
| 3 | **Flag predatory pricing** | 0.3 | 1 | `fraud.py` `PREDATORY_PRICE` (z >= +2) and `BAIT_PRICE` (z <= -2), z measured in *local* standard deviations | `test_predatory_price_flagged`, `test_assess_fair_vs_bait` | - |
| 4 | **Flag rental-fraud traits** | 0 | 0.9 | `fraud.py`: noisy-OR engine - scam-language lexicon (EN/RU/HY), duplicate content across contacts, contact spraying, implausible price/m², IsolationForest | `tests/test_fraud_index.py` (11 tests), `scripts/evaluate_fraud_demo.py` | Evaluated on *injected* synthetic fraud only; needs human labels from the review queue for real precision/recall |
| 5 | **Municipal real-estate ontology** | 0 | 0.8 | `rentwise/ontology/yerevan.ttl` (OWL schema) + individuals from `yerevan_poi.json`, RDF graph via rdflib, SPARQL rules | `tests/test_ontology.py` | Hand-built from public geography, not an official municipal data set |
| 6 | **Evaluates property descriptions against geographic proximities** | 0 | 0.8 | `ontology.resolve_district_text()` maps free-text addresses (EN/RU/HY) to districts; coordinates -> proximity facts -> inferred classes | `test_district_resolution_multilingual`, `test_parse_fixture_page` | Free-text *landmark* mentions ("near the cascade") are not parsed |
| 7 | **Distance to metro nodes, city centre, universities** | 0 | 0.9 | `geo.py` (haversine + BallTree), `ontology.proximity_frame()` | `test_haversine_known_distance`, tier tests | Bundled coordinates are approximate until `scripts/refresh_poi_from_osm.py` is run |
| 8 | **Establish baseline property value tiers** | 0 | 1 | `rw:TierPremium/High/Standard/Peripheral` via two-stage SPARQL CONSTRUCT rules; median price/m² per tier stored in the model | `test_sparql_rules_match_vectorised_numpy`, `test_changing_threshold_in_ontology_changes_tiers` | - |
| 9 | **Scheduled cron jobs harvesting listings weekly** | 0 | 0.9 | `deploy/crontab`, `.github/workflows/weekly.yml`, `rentwise/scheduler.py` (APScheduler cron triggers) | `test_scheduler_has_weekly_and_daily_cron_jobs`, `test_weekly_pipeline_end_to_end` (6 simulated weekly runs) | GitHub workflow simulates weekly offline runs; actual authorized live harvest not verified |
| 10 | **Clear obsolete inventory records** | 0 | 1 | `Store.mark_expired()` (not seen for 10 d) + `Store.purge()` (expired 90 d, never while awaiting review) | `test_expire_then_purge_lifecycle`, `test_purge_keeps_listings_awaiting_review` | - |
| 11 | **Push outliers into processing review queues** | 0 | 1 | `jobs.review_step()` -> `review_queue` table, deduplicated, human decisions respected and fed back into retraining; UI page + REST endpoints | `test_review_queue_dedup_and_resolution`, `test_review_queue_flow`, `test_review_queue_resolution_button` | - |
| 12 | **Python data-analysis pipeline using Pandas** | 0.9 | 1 | `preprocessing/*` (v1) + `rentwise/model.py`, `index.py`, `jobs.py` | whole suite | - |
| 13 | **...using Scikit-Learn** | 1 | 1 | Ridge + HistGradientBoosting, ColumnTransformer, GroupKFold, IsolationForest, BallTree, permutation importance | `tests/test_model_geo.py` | - |
| 14 | **REST endpoint** | 0 | 1 | `api/main.py` (FastAPI, OpenAPI at `/docs`, API-key on mutating call) | `tests/test_api.py` (7 tests) | - |
| 15 | **...returning price standard deviations** | 0 | 1 | `std_dev_log`, `std_dev_amd`, `z_score`, nominal 90 % OOF residual-calibrated interval; local sigma from out-of-fold residuals of the k nearest listings | `test_valuation_returns_std_dev_for_coordinates`, `test_conformal_coverage_close_to_nominal` | - |
| 16 | **...and valuation assessments** | 0.5 | 1 | `/v1/assess`: verdict (suspiciously_low ... overpriced), percentile, difference %, risk score + reason codes | `test_assess_fair_vs_bait` | - |
| 17 | **...for given coordinates** | 0 | 0.9 | API takes `lat` / `lon`; model uses exact coordinates when trained on them, else snaps to the district centroid (reported as `geo_resolution`) | `test_district_resolution_fallback`, `test_model_trained_without_coordinates_uses_district_resolution` | If the Kaggle file has no coordinates the model is district-resolution (see below) |

## Coverage summary

| | Sum of scores | Out of 17 | Share |
|---|---|---|---|
| **v1** (original project) | 2.85 | 17 | **about 17 %** |
| **v2** (this upgrade) | 15.9 | 17 | **about 94 % (subjective checklist estimate, not a grade)** |

By assignment block (average of the atoms in each block): *Description* (atoms 1-4) 0.11 -> 0.90,
*Knowledge engineering layer* (5-8) 0 -> 0.88, *Automation & orchestration* (9-11) 0 -> 0.97,
*Expected outcome* (12-17) 0.40 -> 0.98.

The missing ~6 % cannot be closed from inside a sandbox: it needs (a) the real data file, (b) internet for OpenStreetMap
coordinates, (c) one saved real listing page to tune the selectors, (d) human-labelled fraud cases. See
`docs/DEFENSE_GUIDE.md`, section "Before the defense".


Revision note: the self-scoring table is not an official assessment. Real data results and the current implementation limits are in the README. No verified live harvest or current-market data; the bundled demo is synthetic.
