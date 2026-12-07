from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def frontend(tmp_path_factory):
    """A stand-in build, so the Python suite never needs Node."""
    directory = tmp_path_factory.mktemp("frontend")
    (directory / "index.html").write_text("<!doctype html><title>page</title>")
    return directory


@pytest.fixture(scope="module")
def client(served, frontend):
    from serve.api import create_app

    with pytest.MonkeyPatch.context() as env:
        env.setenv("RECOMMENDER_RATE_LIMIT", "0")
        env.setenv("RECOMMENDER_RATE_LIMIT_TOTAL", "0")
        app = create_app(served, frontend=frontend)
    with TestClient(app) as client:
        yield client


def _payload(registry, category_key, n=3):
    from ingest.generators.parametric import ideal_alternative

    category = registry.category(category_key)
    context = category.default_context_key
    base = ideal_alternative(registry, category_key, [context])
    return {
        "category": category_key,
        "context": [context],
        "stakeholders": sorted(registry.stakeholders)[:1],
        "alternatives": [
            {"id": f"a{i}", "values": dict(base.values), "levels": dict(base.levels)}
            for i in range(n)
        ],
    }


def test_health_reports_what_is_loaded(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["categories"]


def test_health_names_the_deployed_commit(client, monkeypatch):
    """The smoke test waits for this commit."""
    from serve.api import COMMIT_ENV

    monkeypatch.setenv(COMMIT_ENV, "b11d5ea3")
    assert client.get("/api/health").json()["commit"] == "b11d5ea3"


def test_scoring_echoes_the_eligibility_precondition(client, registry, category_key):
    response = client.post("/api/score", json=_payload(registry, category_key))
    assert response.status_code == 200
    body = response.json()

    declared = registry.category(category_key).eligibility_precondition_text
    assert body["eligibility_precondition"] == declared
    assert body["functional_unit"]
    assert len(body["results"]) == 3
    assert sorted(r["rank"] for r in body["results"]) == [1, 2, 3]


def test_unavailable_context_is_refused(client, registry, category_key):
    category = registry.category(category_key)
    unavailable = [k for k in registry.contexts if k not in category.available_contexts]
    if not unavailable:
        pytest.skip("every context is available for this category")

    payload = _payload(registry, category_key)
    payload["context"] = [unavailable[0]]
    response = client.post("/api/score", json=payload)
    assert response.status_code == 400
    assert "not available" in response.json()["detail"]


def test_missing_values_are_reported_not_imputed(client, registry, category_key):
    payload = _payload(registry, category_key, n=2)
    dropped = sorted(payload["alternatives"][0]["values"])[0]
    payload["alternatives"][0]["values"].pop(dropped)

    body = client.post("/api/score", json=payload).json()
    assert dropped in body["results"][0]["missing_indicators"]
    assert dropped not in body["results"][1]["missing_indicators"]


def test_a_disqualifying_level_is_surfaced(client, registry, category_key):
    category = registry.category(category_key)
    target = None
    for key in category.token_order:
        indicator = registry.indicator(key)
        for level in indicator.levels:
            if level.is_disqualifying:
                target = (key, level.key)
                break
        if target:
            break
    if target is None:
        pytest.skip("no disqualifying level in the seeded registry")

    key, level_key = target
    payload = _payload(registry, category_key, n=2)
    payload["alternatives"][0]["levels"][key] = level_key

    body = client.post("/api/score", json=payload).json()
    assert f"{key}={level_key}" in body["results"][0]["disqualifying_levels"]
    assert body["notes"]


def test_indicator_listing_exposes_the_definitions(client, category_key):
    body = client.get(f"/api/categories/{category_key}/indicators").json()
    assert body
    for row in body:
        assert row["definition"].strip()
        assert row["value_type"] in ("continuous", "ordinal", "nominal", "boolean")


def test_unknown_category_is_a_404(client, registry, category_key):
    payload = _payload(registry, category_key)
    payload["category"] = "not_a_category"
    response = client.post("/api/score", json=payload)
    assert response.status_code == 404
    assert "unknown category" in response.json()["detail"]


def test_the_bare_domain_reaches_the_tool(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


def test_a_missing_frontend_build_fails_at_startup(served, tmp_path):
    from serve.api import create_app

    with pytest.raises(RuntimeError):
        create_app(served, frontend=tmp_path / "dist")


def test_the_page_endpoints_answer_in_their_declared_shape(client, registry, category_key):
    form = client.get("/api/explore/form").json()
    assert {c["key"] for c in form["categories"]} == set(registry.categories)

    payload = _payload(registry, category_key)
    payload["alternatives"][1]["values"] = {}
    compared = client.post("/api/explore/compare", json=payload)
    assert compared.status_code == 200
    assert len(compared.json()["scores"]) == len(payload["alternatives"])


def test_a_category_trained_on_synthetic_labels_is_shown_as_a_preview(client, registry):
    from core.registry import SYNTHETIC_PROVENANCE

    form = client.get("/api/explore/form").json()
    shown = {c["key"]: c["preview"] for c in form["categories"]}
    assert shown == {
        key: category.provenance_weights.get(SYNTHETIC_PROVENANCE, 0.0) > 0.0
        for key, category in registry.categories.items()
    }


def test_the_page_marks_ties_with_the_tolerance_the_evaluation_uses(client):
    from core.scoring import TIE_EPSILON

    assert client.get("/api/explore/form").json()["tie_epsilon"] == TIE_EPSILON


def test_every_example_is_a_complete_shortlist_the_api_accepts(client):
    examples = client.get("/api/explore/form").json()["examples"]
    assert examples, "the page has no example to offer"
    for example in examples:
        scored = client.post("/api/score", json=example["request"])
        assert scored.status_code == 200, (example["title"], scored.json())
        missing = {r["id"]: r["missing_indicators"] for r in scored.json()["results"]}
        assert not any(missing.values()), (example["title"], missing)


def test_the_sensitivity_endpoints_name_their_rows(client, registry, category_key):
    payload = _payload(registry, category_key)
    by_context = client.post("/api/explore/context-sensitivity", json=payload).json()
    by_stakeholder = client.post("/api/explore/stakeholder-sensitivity", json=payload).json()

    assert [row["label"] for row in by_context["rows"]] == sorted(
        registry.category(category_key).available_contexts
    )
    assert [row["label"] for row in by_stakeholder["rows"]] == sorted(registry.stakeholders)
    assert all(len(row["scores"]) == len(payload["alternatives"]) for row in by_context["rows"])


def test_a_page_path_serves_the_frontend_and_an_api_path_never_does(client):
    browser = {"Accept": "text/html"}
    assert client.get("/a/page/path", headers=browser).headers["content-type"].startswith(
        "text/html"
    )
    missing = client.get("/api/no-such-endpoint", headers=browser)
    assert missing.status_code == 404
    assert missing.headers["content-type"] == "application/json"


def test_the_former_page_address_still_reaches_the_tool(client):
    for old in ("/explore/", "/explore"):
        response = client.get(old, follow_redirects=True)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")


def test_a_caller_past_the_rate_limit_is_refused(served, registry, category_key, monkeypatch):
    from serve.api import create_app

    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT", "2")
    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT_TOTAL", "0")
    payload = _payload(registry, category_key)
    headers = {"x-forwarded-for": "198.51.100.4"}

    with TestClient(create_app(served, frontend=None)) as limited:
        assert limited.post("/api/score", json=payload, headers=headers).status_code == 200
        assert limited.post("/api/score", json=payload, headers=headers).status_code == 200
        refused = limited.post("/api/score", json=payload, headers=headers)

    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) >= 1


def test_the_rate_limit_is_per_caller(served, registry, category_key, monkeypatch):
    from serve.api import create_app

    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT", "1")
    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT_TOTAL", "0")
    payload = _payload(registry, category_key)

    with TestClient(create_app(served, frontend=None)) as limited:
        first = {"x-forwarded-for": "198.51.100.4"}
        assert limited.post("/api/score", json=payload, headers=first).status_code == 200
        assert limited.post("/api/score", json=payload, headers=first).status_code == 429
        second = {"x-forwarded-for": "198.51.100.9"}
        assert limited.post("/api/score", json=payload, headers=second).status_code == 200


def test_the_page_stays_reachable_when_scoring_is_rate_limited(
    served, registry, category_key, monkeypatch
):
    from serve.api import create_app

    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT", "1")
    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT_TOTAL", "0")
    payload = _payload(registry, category_key)
    headers = {"x-forwarded-for": "198.51.100.4"}

    with TestClient(create_app(served, frontend=None)) as limited:
        limited.post("/api/score", json=payload, headers=headers)
        assert limited.post("/api/score", json=payload, headers=headers).status_code == 429
        assert limited.get("/api/health", headers=headers).status_code == 200
        assert limited.get("/api/explore/form", headers=headers).status_code == 200


def test_an_oversized_shortlist_is_refused(client, registry, category_key):
    from core.scoring import MAX_ALTERNATIVES

    payload = _payload(registry, category_key, n=MAX_ALTERNATIVES + 1)
    assert client.post("/api/score", json=payload).status_code == 422


def test_a_shortlist_wider_than_the_corpus_is_refused(client, registry, category_key):
    payload = _payload(registry, category_key, n=6)
    assert client.post("/api/score", json=payload).status_code == 422


SHORTLIST_ENDPOINTS = [
    "/api/score",
    "/api/explore/compare",
    "/api/explore/context-sensitivity",
    "/api/explore/stakeholder-sensitivity",
]


@pytest.mark.parametrize("endpoint", SHORTLIST_ENDPOINTS)
def test_an_undeclared_indicator_is_refused_with_the_declared_ones(
    client, registry, category_key, endpoint
):
    payload = _payload(registry, category_key)
    payload["alternatives"][0]["values"]["not_an_indicator"] = 1.0

    response = client.post(endpoint, json=payload)
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "not_an_indicator" in detail
    assert registry.category(category_key).token_order[0] in detail


@pytest.mark.parametrize("endpoint", SHORTLIST_ENDPOINTS)
def test_a_shortlist_without_stakeholders_is_refused(client, registry, category_key, endpoint):
    payload = _payload(registry, category_key)
    payload["stakeholders"] = []
    assert client.post(endpoint, json=payload).status_code == 422


@pytest.mark.parametrize("endpoint", SHORTLIST_ENDPOINTS)
def test_a_single_alternative_is_refused(client, registry, category_key, endpoint):
    assert client.post(endpoint, json=_payload(registry, category_key, n=1)).status_code == 422


def test_repeated_alternative_ids_are_refused(client, registry, category_key):
    payload = _payload(registry, category_key)
    payload["alternatives"][1]["id"] = payload["alternatives"][0]["id"]
    response = client.post("/api/score", json=payload)
    assert response.status_code == 400
    assert "unique" in response.json()["detail"]


def test_the_page_and_the_api_score_the_same_shortlist_alike(client, registry, category_key):
    payload = _payload(registry, category_key)
    payload["alternatives"][1]["values"] = {}

    scored = client.post("/api/score", json=payload).json()["results"]
    compared = client.post("/api/explore/compare", json=payload).json()["scores"]
    assert [r["score"] for r in scored] == pytest.approx(compared, abs=1e-4)


def _partner_app(served, monkeypatch, public: int, partner: int, key: str = "partner-key"):
    from serve import partners
    from serve.api import create_app

    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT", str(public))
    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT_TOTAL", "0")
    monkeypatch.setenv("RECOMMENDER_PARTNER_RATE_LIMIT", str(partner))
    monkeypatch.setenv(partners.KEYS_ENV, f"someone:{partners.digest(key)}")
    return TestClient(create_app(served, frontend=None))


def test_a_partner_key_is_metered_apart_from_the_public_limit(
    served, registry, category_key, monkeypatch
):
    payload = _payload(registry, category_key)
    address = {"x-forwarded-for": "198.51.100.4"}
    keyed = {**address, "Authorization": "Bearer partner-key"}

    with _partner_app(served, monkeypatch, public=1, partner=3) as app:
        assert app.post("/api/score", json=payload, headers=address).status_code == 200
        assert app.post("/api/score", json=payload, headers=address).status_code == 429
        served_with_key = [
            app.post("/api/score", json=payload, headers=keyed).status_code for _ in range(4)
        ]

    assert served_with_key == [200, 200, 200, 429]


def test_an_unrecognised_key_is_refused_before_scoring(served, registry, category_key, monkeypatch):
    with _partner_app(served, monkeypatch, public=10, partner=10) as app:
        response = app.post(
            "/api/score",
            json=_payload(registry, category_key),
            headers={"Authorization": "Bearer mistyped-key"},
        )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_a_listed_origin_may_call_the_api_from_a_browser(served, registry, category_key, monkeypatch):
    from serve.api import CORS_ENV, create_app

    monkeypatch.setenv(CORS_ENV, "https://bim.example.org")
    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT", "1")
    monkeypatch.setenv("RECOMMENDER_RATE_LIMIT_TOTAL", "0")
    origin = {"Origin": "https://bim.example.org"}

    with TestClient(create_app(served, frontend=None)) as app:
        preflight = app.options(
            "/api/score",
            headers={
                **origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        app.post("/api/score", json=_payload(registry, category_key), headers=origin)
        refused = app.post("/api/score", json=_payload(registry, category_key), headers=origin)

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin["Origin"]
    assert refused.status_code == 429
    assert "retry-after" in refused.headers["access-control-expose-headers"].lower()


def test_an_unlisted_origin_receives_no_cors_permission(served, monkeypatch):
    from serve.api import CORS_ENV, create_app

    monkeypatch.setenv(CORS_ENV, "https://bim.example.org")
    with TestClient(create_app(served, frontend=None)) as app:
        response = app.get("/api/health", headers={"Origin": "https://elsewhere.example.org"})
    assert "access-control-allow-origin" not in response.headers
