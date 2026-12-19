"""HTTP-level protections: login throttling, security headers and metrics access control."""

from __future__ import annotations

import hmac
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Final

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import Settings, settings

# Conservative defaults for a JSON API: nothing may be framed, sniffed or loaded.
_API_SECURITY_HEADERS: Final[tuple[tuple[bytes, bytes], ...]] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
)
_API_CSP: Final[tuple[bytes, bytes]] = (
    b"content-security-policy",
    b"default-src 'none'; frame-ancestors 'none'",
)
_NO_STORE: Final[tuple[bytes, bytes]] = (b"cache-control", b"no-store")


class SecurityHeadersMiddleware:
    """Pure-ASGI middleware adding security headers without buffering response bodies.

    The strict CSP and ``Cache-Control: no-store`` apply to ``/api/`` responses only so the
    interactive docs (when enabled) keep working.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        is_api = str(scope.get("path", "")).startswith("/api/")

        async def _send(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                extra = list(_API_SECURITY_HEADERS)
                if is_api:
                    extra.extend((_API_CSP, _NO_STORE))
                for name, value in extra:
                    if name not in present:
                        headers.append((name, value))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, _send)


class LoginRateLimiter:
    """In-process throttle for failed password logins, keyed by client address + email.

    Failed attempts inside a sliding window are counted; once ``max_failures`` is reached
    further attempts are refused until the window passes. A successful login clears the
    key. Memory is bounded (LRU). With several worker processes each keeps its own
    counters, so the effective limit is per worker; a shared store (e.g. Redis) would be
    needed for a strict global limit.
    """

    def __init__(
        self,
        *,
        max_failures: int,
        window_seconds: float,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_failures = max_failures
        self._window = window_seconds
        self._max_keys = max_keys
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: OrderedDict[str, list[float]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self._max_failures > 0 and self._window > 0

    @staticmethod
    def key_for(client_host: str | None, email: str) -> str:
        return f"{(client_host or 'unknown').strip()}|{email.strip().lower()}"

    def _recent(self, key: str, now: float) -> list[float]:
        stamps = [t for t in self._failures.get(key, []) if now - t < self._window]
        if stamps:
            self._failures[key] = stamps
            self._failures.move_to_end(key)
        else:
            self._failures.pop(key, None)
        return stamps

    def retry_after_seconds(self, key: str) -> int | None:
        """Return seconds until the key may retry, or None when not throttled."""
        if not self.enabled:
            return None
        with self._lock:
            now = self._clock()
            stamps = self._recent(key, now)
            if len(stamps) < self._max_failures:
                return None
            return max(1, int(self._window - (now - stamps[0])) + 1)

    def record_failure(self, key: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            now = self._clock()
            stamps = self._recent(key, now)
            stamps.append(now)
            self._failures[key] = stamps
            self._failures.move_to_end(key)
            while len(self._failures) > self._max_keys:
                self._failures.popitem(last=False)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


login_rate_limiter = LoginRateLimiter(
    max_failures=settings.AUTH_LOGIN_MAX_FAILED_ATTEMPTS,
    window_seconds=settings.AUTH_LOGIN_LOCKOUT_SECONDS,
)


def metrics_request_authorized(authorization_header: str | None, cfg: Settings | None = None) -> bool:
    """Return True when /metrics may be served for this request.

    When METRICS_BEARER_TOKEN is configured, a matching ``Authorization: Bearer`` header is
    required (constant-time comparison). Without a token the endpoint is open, which the
    production guardrail only permits with an explicit METRICS_ALLOW_UNAUTHENTICATED=true.
    """
    active = cfg or settings
    expected = (
        active.METRICS_BEARER_TOKEN.get_secret_value().strip()
        if active.METRICS_BEARER_TOKEN is not None
        else ""
    )
    if not expected:
        return True
    raw = (authorization_header or "").strip()
    scheme, _, supplied = raw.partition(" ")
    if scheme.lower() != "bearer" or not supplied.strip():
        return False
    return hmac.compare_digest(supplied.strip().encode("utf-8"), expected.encode("utf-8"))
