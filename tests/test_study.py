import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from serve import study

FIRST, SECOND = "ABCD-EFGH-JKMN", "PQRS-TUVW-XYZ2"
ANSWER = {"scores": {"A": 70, "B": 40}, "confidence": 80, "note": "B is too thick"}
SCENARIO = "validation_facade_system_03"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv(study.CODE_DIGESTS_ENV, ",".join(study.code_digest(c) for c in (FIRST, SECOND)))
    app = FastAPI()
    app.include_router(study.build_router(study.FileStore(tmp_path)))
    return TestClient(app)


def _answers(client, code):
    return client.get("/study/answers", headers={"x-study-code": code}).json()["responses"]


def test_a_code_finds_its_answers_again_however_it_is_typed(client):
    assert client.post(f"/study/answers/{SCENARIO}", json=ANSWER, headers={"x-study-code": FIRST}).status_code == 200
    assert _answers(client, "abcd efgh jkmn") == {SCENARIO: ANSWER}


def test_each_code_keeps_its_own_answers(client):
    client.post(f"/study/answers/{SCENARIO}", json=ANSWER, headers={"x-study-code": FIRST})
    assert _answers(client, SECOND) == {}


def test_nothing_is_read_or_written_without_an_issued_code(client):
    assert client.get("/study/answers", headers={"x-study-code": "guess"}).status_code == 403
    assert client.post(f"/study/answers/{SCENARIO}", json=ANSWER).status_code == 403
