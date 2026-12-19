import pytest
from fastapi.testclient import TestClient

from api.main import app, get_service


@pytest.fixture()
def client(service):
    app.dependency_overrides[get_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    j = client.get("/v1/health").json()
    assert j["status"] == "ok" and j["db"]["total"] > 0


def test_valuation_returns_std_dev_for_coordinates(client):
    r = client.get("/v1/valuation", params=dict(lat=40.185, lon=44.511, floor_area=65, number_of_rooms=2))
    assert r.status_code == 200
    j = r.json()
    assert j["fair_price_amd"] > 0 and j["std_dev_log"] > 0 and j["std_dev_amd"] > 0
    assert j["interval_90"]["low"] < j["fair_price_amd"] < j["interval_90"]["high"]
    assert j["location"]["tier"] in {"Premium", "High", "Standard", "Peripheral"}
    assert j["location"]["explanation"] and j["local_market"]["n"] > 0


def test_assess_fair_vs_bait(client):
    fair = client.get("/v1/valuation", params=dict(lat=40.185, lon=44.511, floor_area=65)).json()["fair_price_amd"]
    ok = client.post("/v1/assess", json=dict(lat=40.185, lon=44.511, floor_area=65, advertised_price=fair)).json()
    assert abs(ok["z_score"]) < 0.3 and ok["verdict"] == "fair" and ok["risk"]["level"] == "low"
    bait = client.post("/v1/assess", json=dict(
        lat=40.185, lon=44.511, floor_area=65, advertised_price=fair * 0.4,
        description="URGENT! I am abroad, send advance payment, keys by mail")).json()
    assert bait["z_score"] < -2 and bait["verdict"] == "suspiciously_low"
    assert bait["risk"]["level"] == "high"
    assert {"BAIT_PRICE", "SCAM_TEXT"} <= {f["code"] for f in bait["risk"]["flags"]}
    greedy = client.post("/v1/assess", json=dict(lat=40.185, lon=44.511, floor_area=65, advertised_price=fair * 2.3)).json()
    assert greedy["verdict"] == "overpriced" and "PREDATORY_PRICE" in {f["code"] for f in greedy["risk"]["flags"]}


def test_outside_service_area_and_validation(client):
    assert client.get("/v1/valuation", params=dict(lat=41.5, lon=45.5, floor_area=65)).status_code == 422
    assert client.get("/v1/valuation", params=dict(lat=40.18, lon=44.5, floor_area=3)).status_code == 422
    assert client.get("/v1/valuation", params=dict(lat=40.18, lon=44.5)).status_code == 422
    assert client.post("/v1/assess", json=dict(lat=40.18, lon=44.5, floor_area=60, advertised_price=-5)).status_code == 422


def test_index_and_ontology_endpoints(client):
    latest = client.get("/v1/price-index/latest", params=dict(scope="district")).json()
    assert len(latest) >= 5 and "qa_index" in latest[0]
    assert len(client.get("/v1/price-index", params=dict(scope="city")).json()) == 6
    o = client.get("/v1/ontology/location", params=dict(lat=40.1782, lon=44.5134)).json()
    assert o["tier"] == "Premium"
    assert client.get("/v1/ontology/pois").json()["thresholds_km"]["MetroAccessible"] > 0
    assert client.get("/v1/local-market", params=dict(lat=40.185, lon=44.511)).json()["n"] > 0


def test_review_queue_flow(client, monkeypatch):
    q = client.get("/v1/review-queue", params=dict(limit=5)).json()
    assert q and q[0]["risk_score"] >= 45
    qid = q[0]["id"]
    assert client.get(f"/v1/listings/{q[0]['listing_id']}").json()["flags"]
    monkeypatch.setenv("RENTWISE_API_KEY", "secret")
    assert client.post(f"/v1/review-queue/{qid}/resolve", json={"decision": "legit"}).status_code == 401
    ok = client.post(f"/v1/review-queue/{qid}/resolve", json={"decision": "confirmed_fraud", "reviewer": "t"},
                     headers={"X-API-Key": "secret"})
    assert ok.status_code == 200
    assert client.post(f"/v1/review-queue/{qid}/resolve", json={"decision": "legit"},
                       headers={"X-API-Key": "secret"}).status_code == 404
    assert client.post(f"/v1/review-queue/{qid}/resolve", json={"decision": "nope"},
                       headers={"X-API-Key": "secret"}).status_code == 422


def test_jobs_and_openapi(client):
    jobs = client.get("/v1/jobs").json()
    assert jobs[0]["job"] == "weekly" and jobs[0]["stats"]["harvest"]["parsed"] > 0
    assert client.get("/v1/listings/does-not-exist").status_code == 404
    spec = client.get("/openapi.json").json()
    assert "/v1/valuation" in spec["paths"] and "/v1/assess" in spec["paths"]
