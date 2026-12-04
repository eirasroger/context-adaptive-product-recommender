"""Answers to the expert study: one access code per expert, one record per code and scenario."""

from __future__ import annotations

import argparse
import hashlib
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

CODE_DIGESTS_ENV = "RECOMMENDER_STUDY_CODES_SHA256"
REDIS_URL_ENV = "STUDY_KV_REST_API_URL"
REDIS_TOKEN_ENV = "STUDY_KV_REST_API_TOKEN"
LOCAL_DIR = Path(__file__).resolve().parents[1] / "data" / "expert" / "answers"

CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_GROUPS, CODE_GROUP_LENGTH = 3, 4
SCENARIO = re.compile(r"^(validation|labelling)_[a-z_]+_[0-9]{2,4}$")
LETTER = re.compile(r"^[A-Z]$")


class StudyResponse(BaseModel):
    scores: dict[str, int] = Field(description="Score per product letter, 0 to 100.")
    confidence: int = Field(ge=0, le=100, description="Confidence in the scenario's scores, 0 to 100.")
    note: str = Field(default="", max_length=2000)


class StudyAnswers(BaseModel):
    responses: dict[str, StudyResponse]


class Store(Protocol):
    def save(self, expert: str, scenario: str, record: dict) -> None: ...
    def load(self, expert: str) -> dict[str, dict]: ...


class FileStore:
    """Local development: one JSON file per expert under gitignored data/."""

    def __init__(self, root: Path = LOCAL_DIR):
        self.root = root

    def save(self, expert: str, scenario: str, record: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        records = self.load(expert)
        records[scenario] = record
        (self.root / f"{expert}.json").write_text(json.dumps(records, indent=1), encoding="utf-8")

    def load(self, expert: str) -> dict[str, dict]:
        path = self.root / f"{expert}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


class RedisStore:
    """Upstash Redis over its REST API: a hash per expert, one field per scenario."""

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

    def save(self, expert: str, scenario: str, record: dict) -> None:
        self._command("HSET", f"study:{expert}", scenario, json.dumps(record))

    def load(self, expert: str) -> dict[str, dict]:
        flat = self._command("HGETALL", f"study:{expert}") or []
        return {flat[i]: json.loads(flat[i + 1]) for i in range(0, len(flat), 2)}


def store_from_env() -> Store:
    url, token = os.environ.get(REDIS_URL_ENV), os.environ.get(REDIS_TOKEN_ENV)
    return RedisStore(url, token) if url and token else FileStore()


def code_digest(code: str) -> str:
    """The code's anonymous key: case, spaces and dashes do not matter."""
    canonical = re.sub(r"[\s-]", "", code).upper()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def new_code() -> str:
    groups = ("".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_GROUP_LENGTH)) for _ in range(CODE_GROUPS))
    return "-".join(groups)


def _expert(code: str | None) -> str:
    """The digest that keys this expert's answers, once the code is one the author issued."""
    issued = {d.strip() for d in os.environ.get(CODE_DIGESTS_ENV, "").split(",") if d.strip()}
    if not issued:
        raise HTTPException(status_code=503, detail="the study is closed")
    digest = code_digest(code or "")
    if digest not in issued:
        raise HTTPException(status_code=403, detail="unknown access code")
    return digest


def _check_response(response: StudyResponse) -> None:
    if not all(LETTER.match(k) and 0 <= v <= 100 for k, v in response.scores.items()):
        raise HTTPException(status_code=422, detail="scores are letters A to Z with values 0 to 100")


def build_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/study", tags=["study"])

    @router.get("/answers")
    def answers(x_study_code: str | None = Header(default=None)) -> StudyAnswers:
        """Everything this code has answered so far, from any browser."""
        saved = store.load(_expert(x_study_code))
        return StudyAnswers(responses={k: StudyResponse(**v["response"]) for k, v in saved.items()})

    @router.post("/answers/{scenario}")
    def save(scenario: str, response: StudyResponse, x_study_code: str | None = Header(default=None)) -> dict:
        expert = _expert(x_study_code)
        if not SCENARIO.match(scenario):
            raise HTTPException(status_code=400, detail="malformed scenario id")
        _check_response(response)
        saved_at = datetime.now(timezone.utc).isoformat()
        store.save(expert, scenario, {"response": response.model_dump(), "saved_at": saved_at})
        return {"saved_at": saved_at}

    return router


def main() -> None:
    parser = argparse.ArgumentParser(description="Issue access codes for the expert study.")
    parser.add_argument("count", type=int)
    parser.add_argument("--add-to", default="", help="the current value of the environment variable, to extend it")
    args = parser.parse_args()
    codes = [new_code() for _ in range(args.count)]
    digests = [d for d in args.add_to.split(",") if d] + [code_digest(c) for c in codes]
    print("Codes, one per expert:")
    print("\n".join(codes))
    print(f"\n{CODE_DIGESTS_ENV}={','.join(digests)}")


if __name__ == "__main__":
    main()
