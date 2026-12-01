import hashlib

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from serve import study


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv(study.CODE_DIGEST_ENV, hashlib.sha256(b"open sesame").hexdigest())
    app = FastAPI()
    app.include_router(study.build_router(study.FileStore(tmp_path)))
    return TestClient(app)


def test_a_saved_answer_comes_back_when_the_session_resumes(client):
    code = {"x-study-code": "open sesame"}
    session = client.post("/study/sessions", headers=code).json()["session"]
    answer = {"scores": {"A": 70, "B": 40}, "confidence": {"A": 90, "B": 60}, "note": "B is too thick"}
    assert client.post(f"/study/sessions/{session}/validation_facade_system_03", json=answer, headers=code).status_code == 200
    assert client.get(f"/study/sessions/{session}", headers=code).json()["responses"]["validation_facade_system_03"] == answer


def test_nothing_is_read_or_written_without_the_access_code(client):
    assert client.post("/study/sessions", headers={"x-study-code": "guess"}).status_code == 403
    assert client.get(f"/study/sessions/{'0' * 32}").status_code == 403
