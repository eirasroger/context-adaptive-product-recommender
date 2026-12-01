"""Answers to the expert study: one record per session and scenario, behind a shared access code."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

CODE_DIGEST_ENV = "RECOMMENDER_STUDY_CODE_SHA256"
REDIS_URL_ENV = "STUDY_KV_REST_API_URL"
REDIS_TOKEN_ENV = "STUDY_KV_REST_API_TOKEN"
LOCAL_DIR = Path(__file__).resolve().parents[1] / "data" / "expert" / "answers"

SESSION = re.compile(r"^[0-9a-f]{32}$")
SCENARIO = re.compile(r"^(validation|labelling)_[a-z_]+_[0-9]{2,4}$")
LETTER = re.compile(r"^[A-Z]$")


class StudyResponse(BaseModel):
    scores: dict[str, int] = Field(description="Score per product letter, 0 to 100.")
    confidence: dict[str, int] = Field(description="Confidence per product letter, 0 to 100.")
    note: str = Field(default="", max_length=2000)


class StudySession(BaseModel):
    session: str
    responses: dict[str, StudyResponse]


class Store(Protocol):
    def save(self, session: str, scenario: str, record: dict) -> None: ...
    def load(self, session: str) -> dict[str, dict]: ...


class FileStore:
    """Local development: one JSON file per session under gitignored data/."""

    def __init__(self, root: Path = LOCAL_DIR):
        self.root = root

    def save(self, session: str, scenario: str, record: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        records = self.load(session)
        records[scenario] = record
        (self.root / f"{session}.json").write_text(json.dumps(records, indent=1), encoding="utf-8")

    def load(self, session: str) -> dict[str, dict]:
        path = self.root / f"{session}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


class RedisStore:
    """Upstash Redis over its REST API: a hash per session, one field per scenario."""

    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.token = token

    def _command(self, *parts: str):
        request = urllib.request.Request(
            self.url,
            data=json.dumps(parts).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as reply:
            return json.loads(reply.read())["result"]

    def save(self, session: str, scenario: str, record: dict) -> None:
        self._command("HSET", f"study:{session}", scenario, json.dumps(record))

    def load(self, session: str) -> dict[str, dict]:
        flat = self._command("HGETALL", f"study:{session}") or []
        return {flat[i]: json.loads(flat[i + 1]) for i in range(0, len(flat), 2)}


def store_from_env() -> Store:
    url, token = os.environ.get(REDIS_URL_ENV), os.environ.get(REDIS_TOKEN_ENV)
    return RedisStore(url, token) if url and token else FileStore()


def _check_code(code: str | None) -> None:
    expected = os.environ.get(CODE_DIGEST_ENV)
    if not expected:
        raise HTTPException(status_code=503, detail="the study is closed")
    given = hashlib.sha256((code or "").encode("utf-8")).hexdigest()
    if not hmac.compare_digest(given, expected):
        raise HTTPException(status_code=403, detail="wrong access code")


def _check_session(session: str) -> None:
    if not SESSION.match(session):
        raise HTTPException(status_code=400, detail="malformed session")


def _check_response(response: StudyResponse) -> None:
    for answers in (response.scores, response.confidence):
        if not all(LETTER.match(k) and 0 <= v <= 100 for k, v in answers.items()):
            raise HTTPException(status_code=422, detail="answers are letters A to Z with values 0 to 100")


def build_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/study", tags=["study"])

    @router.post("/sessions")
    def start(x_study_code: str | None = Header(default=None)) -> StudySession:
        """A new expert: an anonymous session id and nothing else."""
        _check_code(x_study_code)
        return StudySession(session=secrets.token_hex(16), responses={})

    @router.get("/sessions/{session}")
    def resume(session: str, x_study_code: str | None = Header(default=None)) -> StudySession:
        _check_code(x_study_code)
        _check_session(session)
        saved = store.load(session)
        return StudySession(session=session, responses={k: StudyResponse(**v["response"]) for k, v in saved.items()})

    @router.post("/sessions/{session}/{scenario}")
    def save(session: str, scenario: str, response: StudyResponse, x_study_code: str | None = Header(default=None)) -> dict:
        _check_code(x_study_code)
        _check_session(session)
        if not SCENARIO.match(scenario):
            raise HTTPException(status_code=400, detail="malformed scenario id")
        _check_response(response)
        saved_at = datetime.now(timezone.utc).isoformat()
        store.save(session, scenario, {"response": response.model_dump(), "saved_at": saved_at})
        return {"saved_at": saved_at}

    return router
