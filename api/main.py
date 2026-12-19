"""RentWise REST API.

    uvicorn api.main:app --reload            ->  http://127.0.0.1:8000/docs  (interactive Swagger UI)

Headline endpoint for the project requirement:

    GET /v1/valuation?lat=40.185&lon=44.511&floor_area=65
        -> fair price, price standard deviation (log + AMD), 90 % interval,
           ontology tier + explanation, live neighbourhood market, district index

    POST /v1/assess   (adds an advertised price)
        -> z-score ("standard deviations from fair value"), percentile, verdict,
           fraud / predatory-pricing risk score with reason codes
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from rentwise import __version__, config, index as index_mod
from rentwise.valuation import ValuationService

app = FastAPI(
    title="RentWise Yerevan - Fair-Price API",
    version=__version__,
    description=("Algorithmic rental-housing fair-price estimator for Yerevan: ontology-based location "
                 "tiers, geo-aware ML valuation with price standard deviations, live neighbourhood "
                 "indexes and rental-fraud / predatory-pricing flags."),
)


@lru_cache(maxsize=1)
def get_service() -> ValuationService:
    return ValuationService()


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))          # NaN -> null


def check_area_of_service(svc: ValuationService, lat: float, lon: float):
    a = svc.onto.assess(lat, lon, use_sparql=False)
    if not a.in_yerevan:
        raise HTTPException(422, f"Coordinates are {a.dist_centre_km:.1f} km from the centre of Yerevan; "
                                 f"the service covers a {config.YEREVAN_RADIUS_KM:.0f} km radius.")


# ------------------------------------------------------------------ schemas
class Attributes(BaseModel):
    number_of_rooms: int | None = Field(None, ge=1, le=10)
    number_of_bathrooms: int | None = Field(None, ge=1, le=6)
    floor: int | None = Field(None, ge=0, le=60)
    floors_in_the_building: int | None = Field(None, ge=1, le=60)
    ceiling_height: float | None = Field(None, ge=2.0, le=6.0)
    new_construction: int | None = Field(None, ge=0, le=1)
    elevator: int | None = Field(None, ge=0, le=1)
    construction_type: str | None = None
    balcony: str | None = None
    furniture: str | None = None
    renovation: str | None = None


class AssessRequest(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    floor_area: float = Field(..., gt=8, le=1000, description="m2")
    advertised_price: float = Field(..., gt=0, le=20_000_000, description="monthly rent in AMD")
    attributes: Attributes = Attributes()
    description: str | None = Field(None, max_length=5000)
    title: str | None = Field(None, max_length=300)
    contact_id: str | None = Field(None, max_length=100)

    model_config = {"json_schema_extra": {"examples": [{
        "lat": 40.185, "lon": 44.511, "floor_area": 65, "advertised_price": 150000,
        "attributes": {"number_of_rooms": 2, "renovation": "euro renovation", "floor": 4,
                       "floors_in_the_building": 9, "elevator": 1},
        "description": "Urgent! I am abroad, please send advance payment, keys by mail."}]}}


class ResolveRequest(BaseModel):
    decision: Literal["confirmed_fraud", "legit", "dismissed"]
    reviewer: str = Field("anonymous", max_length=80)
    note: str | None = Field(None, max_length=1000)


def require_key(x_api_key: str | None = Header(None)):
    """Mutating endpoints always require a configured key."""
    if not config.admin_authorized(x_api_key):
        raise HTTPException(401, "invalid or missing X-API-Key")


# ----------------------------------------------------------------- endpoints
@app.get("/v1/health", tags=["system"])
def health(svc: ValuationService = Depends(get_service)):
    return {"status": "ok", "version": __version__, **svc.meta()}


@app.get("/v1/valuation", tags=["valuation"], summary="Fair price + standard deviation for a coordinate")
def valuation(
    lat: float = Query(..., ge=-90, le=90, examples=[40.185]),
    lon: float = Query(..., ge=-180, le=180, examples=[44.511]),
    floor_area: float = Query(..., gt=8, le=1000, description="m2"),
    number_of_rooms: int | None = Query(None, ge=1, le=10),
    number_of_bathrooms: int | None = Query(None, ge=1, le=6),
    floor: int | None = Query(None, ge=0, le=60),
    floors_in_the_building: int | None = Query(None, ge=1, le=60),
    ceiling_height: float | None = Query(None, ge=2.0, le=6.0),
    new_construction: int | None = Query(None, ge=0, le=1),
    elevator: int | None = Query(None, ge=0, le=1),
    construction_type: str | None = None, balcony: str | None = None,
    furniture: str | None = None, renovation: str | None = None,
    svc: ValuationService = Depends(get_service),
):
    check_area_of_service(svc, lat, lon)
    attrs = dict(number_of_rooms=number_of_rooms, number_of_bathrooms=number_of_bathrooms, floor=floor,
                 floors_in_the_building=floors_in_the_building, ceiling_height=ceiling_height,
                 new_construction=new_construction, elevator=elevator, construction_type=construction_type,
                 balcony=balcony, furniture=furniture, renovation=renovation)
    try:
        return svc.valuation(lat, lon, floor_area, attrs)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/v1/assess", tags=["valuation"],
          summary="Is this advertised price fair? Standard deviations, verdict and fraud flags")
def assess(req: AssessRequest, svc: ValuationService = Depends(get_service)):
    check_area_of_service(svc, req.lat, req.lon)
    try:
        return svc.assess(req.lat, req.lon, req.floor_area, req.advertised_price,
                          attrs=req.attributes.model_dump(exclude_none=True),
                          description=req.description, contact_id=req.contact_id, title=req.title)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/v1/ontology/location", tags=["ontology"], summary="Ontology reasoning for a coordinate")
def ontology_location(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180),
                      svc: ValuationService = Depends(get_service)):
    return svc.onto.assess(lat, lon).to_dict()


@app.get("/v1/ontology/pois", tags=["ontology"])
def ontology_pois(svc: ValuationService = Depends(get_service)):
    return {"precision": svc.onto.precision, "thresholds_km": svc.onto.thresholds,
            "points": records(svc.onto.poi_frame())}


@app.get("/v1/price-index", tags=["index"], summary="Neighbourhood price-index history")
def price_index(scope: Literal["city", "district", "tier"] = "district",
                scope_id: str | None = None, limit: int = Query(200, ge=1, le=2000),
                svc: ValuationService = Depends(get_service)):
    h = svc.store.snapshots(scope, scope_id)
    if h.empty:
        return []
    return records(index_mod.with_changes(h).tail(limit))


@app.get("/v1/price-index/latest", tags=["index"])
def price_index_latest(scope: Literal["city", "district", "tier"] = "district",
                       svc: ValuationService = Depends(get_service)):
    h = svc.store.snapshots(scope)
    if h.empty:
        return []
    h = index_mod.with_changes(h)
    return records(h[h["snapshot_date"] == h["snapshot_date"].max()])


@app.get("/v1/local-market", tags=["index"], summary="Live neighbourhood statistics around a point")
def local_market(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180),
                 radius_km: float | None = Query(None, gt=0, le=15),
                 svc: ValuationService = Depends(get_service)):
    check_area_of_service(svc, lat, lon)
    return {**index_mod.local_market(svc.store.frame("active"), lat, lon, radius_km),
            "inventory_kind": svc.store.get_meta("data_kind", "unknown")}


@app.get("/v1/review-queue", tags=["review"], summary="Outliers waiting for a human decision")
def review_queue(status: Literal["pending", "confirmed_fraud", "legit", "dismissed", "all"] = "pending",
                 limit: int = Query(100, ge=1, le=1000), svc: ValuationService = Depends(get_service),
                 x_api_key: str | None = Header(None)):
    if not svc.model.is_demo:
        require_key(x_api_key)
    return records(svc.store.queue(None if status == "all" else status, limit))


@app.post("/v1/review-queue/{queue_id}/resolve", tags=["review"], dependencies=[Depends(require_key)])
def resolve(queue_id: int, body: ResolveRequest, svc: ValuationService = Depends(get_service)):
    if not svc.store.resolve_review(queue_id, body.decision, body.reviewer, body.note):
        raise HTTPException(404, "no pending queue entry with that id")
    return {"id": queue_id, "status": body.decision}


@app.get("/v1/listings/{listing_id}", tags=["review"])
def listing(listing_id: str, svc: ValuationService = Depends(get_service), x_api_key: str | None = Header(None)):
    if not svc.model.is_demo:
        require_key(x_api_key)
    rec = svc.store.get_listing(listing_id)
    if not rec:
        raise HTTPException(404, "listing not found")
    rec["flags"] = json.loads(rec["flags"]) if rec.get("flags") else []
    rec["price_history"] = records(svc.store.price_history(listing_id))
    return rec


@app.get("/v1/jobs", tags=["automation"], summary="History of the scheduled weekly runs")
def jobs(limit: int = Query(20, ge=1, le=200), svc: ValuationService = Depends(get_service)):
    df = svc.store.job_runs(limit)
    df["stats"] = df["stats"].map(lambda s: json.loads(s) if s else None)
    return records(df)
