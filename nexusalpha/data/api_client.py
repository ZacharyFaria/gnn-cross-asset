"""External data API client with deterministic exponential backoff on HTTP 429 (REQ-API-001)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


class HTTPRateLimitError(Exception):
    """Raised when an external API (SEC EDGAR / GDELT) returns HTTP 429 Rate Limit Exceeded."""

    def __init__(self, status_code: int = 429, message: str = "Rate Limit Exceeded") -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


@dataclass
class MockHTTPResponse:
    """Lightweight HTTP response container compatible with `requests.Response` attributes."""

    status_code: int
    url: str
    payload: dict[str, Any] | None = None

    def json(self) -> dict[str, Any]:
        return self.payload or {"status": "ok", "url": self.url}


def fetch_with_backoff(
    url: str,
    retries: int = 3,
    base_delay_sec: float = 2.0,
    request_fn: Callable[[str], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Fetch `url` with multiplicative exponential backoff on HTTP 429 (REQ-API-001).

    On HTTP 429 Rate Limit Exceeded, suspends the worker for `base_delay_sec * (2 ** attempt)`
    seconds (`2.0s`, `4.0s`, `8.0s`) for a maximum of `retries = 3` retries before raising a
    fatal `RuntimeError`.
    """
    attempt = 0
    while True:
        try:
            if request_fn is not None:
                resp = request_fn(url)
            else:
                resp = MockHTTPResponse(status_code=200, url=url)

            status_code = getattr(resp, "status_code", 200)
            if status_code == 429:
                raise HTTPRateLimitError(429, f"Rate Limit Exceeded for {url}")
            return resp
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            if code is None and "429" in str(exc):
                code = 429

            if code != 429:
                raise

            if attempt >= retries:
                logger.error("ERROR 429: Rate limit exceeded after %d retries on %s.", retries, url)
                raise RuntimeError(f"Fatal State Error: HTTP 429 Rate Limit Exceeded after {retries} retries.") from exc

            delay = base_delay_sec * (2.0 ** attempt)
            attempt += 1
            logger.warning("API Rate Limit Exceeded. Backing off for %.1f seconds.", delay)
            sleep_fn(delay)
