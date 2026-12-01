from fastapi.testclient import TestClient

from serve.api import create_app


def _client(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<script src='/assets/index-new.js'></script>", encoding="utf-8")
    (tmp_path / "assets" / "index-new.js").write_text("console.log(1)", encoding="utf-8")
    return TestClient(create_app(frontend=tmp_path))


def test_a_page_is_always_sent_fresh_even_when_the_browser_holds_a_copy(tmp_path):
    """A rebuilt page of the same size kept the old ETag on Vercel, so browsers kept a stale page (blank screen)."""
    client = _client(tmp_path)
    stale = client.get("/").headers.get("etag") or '"anything"'
    reply = client.get("/", headers={"if-none-match": stale, "if-modified-since": "Sat, 20 Oct 2018 01:46:40 GMT"})
    assert reply.status_code == 200
    assert reply.headers["cache-control"] == "no-store"
    assert "etag" not in reply.headers


def test_hashed_assets_are_cached_for_good(tmp_path):
    reply = _client(tmp_path).get("/assets/index-new.js")
    assert reply.status_code == 200
    assert "immutable" in reply.headers["cache-control"]
