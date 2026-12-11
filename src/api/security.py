from collections import defaultdict, deque
import os
import time
from typing import Deque, Dict
from fastapi import Header, HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


def get_configured_api_key() -> str:
    return os.environ.get("F12_API_KEY", "").strip()


async def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """
    Protect mutating/admin endpoints when F12_API_KEY is configured.
    If F12_API_KEY is unset/empty (local dev convenience), allow requests unless strict mode is enabled.
    """
    expected = get_configured_api_key()
    strict = os.environ.get("F12_REQUIRE_API_KEY", "false").lower() == "true"
    if not expected and not strict:
        return
    if not expected or x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


class SlidingWindowRateLimiter(BaseHTTPMiddleware):
    """In-memory per-client sliding-window rate limiter."""

    def __init__(self, app, max_requests: int = 240, window_seconds: int = 60):
        super().__init__(app)
        self.max_requests = int(os.environ.get("F12_RATE_LIMIT_RPM", max_requests))
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next):
        if request.url.path in ("/health", "/"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = self._hits[client_ip]
        cutoff = now - self.window_seconds
        while bucket and bucket[0] < cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please retry shortly."},
            )
        bucket.append(now)
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(max(0, self.max_requests - len(bucket)))
        return response
