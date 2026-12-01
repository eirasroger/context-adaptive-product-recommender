"""Cache rules for the frontend build: pages never stored, hashed assets stored for good (docs/PLAN.md 2.6)."""

from __future__ import annotations

ASSETS = "/assets/"
API = "/api"
CONDITIONAL = {b"if-none-match", b"if-modified-since"}
VALIDATORS = {b"etag", b"last-modified", b"cache-control"}
PAGE_CACHE = b"no-store"
ASSET_CACHE = b"public, max-age=31536000, immutable"


class FrontendCaching:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or path.startswith(API):
            await self.app(scope, receive, send)
            return

        asset = path.startswith(ASSETS)
        if not asset:
            scope = {**scope, "headers": [(k, v) for k, v in scope["headers"] if k not in CONDITIONAL]}

        async def send_with_rules(message):
            if message["type"] == "http.response.start" and message["status"] == 200:
                headers = [(k, v) for k, v in message.get("headers", []) if asset or k not in VALIDATORS]
                headers = [(k, v) for k, v in headers if k != b"cache-control"]
                headers.append((b"cache-control", ASSET_CACHE if asset else PAGE_CACHE))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_rules)
