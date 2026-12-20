"""Shared HTTP client: bounded rate, retries with backoff, on-disk cache.

Every ingester goes through ``CachedClient.get``. A response is cached under
``data/cache/<namespace>/...`` the first time it is fetched successfully, so
re-running an ingest over the same window reads the cache and makes no
network calls (idempotent, deterministic). Pass ``refresh=True`` to refetch.

No credentials are sent anywhere: every source used here is anonymous.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import requests
from requests.adapters import HTTPAdapter

USER_AGENT = "sports-benchmark/0.1 (research; anonymous)"


class RateLimiter:
    """Minimum spacing between request starts, shared across threads."""

    def __init__(self, per_second: float):
        self.min_gap = 1.0 / per_second
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.min_gap
        delay = start - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def penalize(self, seconds: float) -> None:
        """Push every later request back (after a 429)."""
        with self._lock:
            self._next = max(self._next, time.monotonic() + seconds)


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int, body: bytes):
        super().__init__(f"HTTP {status} for {url}: {body[:200]!r}")
        self.url, self.status, self.body = url, status, body


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.{threading.get_ident()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class CachedClient:
    def __init__(
        self,
        cache_root: str | os.PathLike,
        *,
        per_second: float,
        max_retries: int = 8,
        timeout: float = 120.0,
        pool: int = 32,
        refresh: bool = False,
    ):
        self.cache_root = Path(cache_root)
        self.limiter = RateLimiter(per_second)
        self.max_retries = max_retries
        self.timeout = timeout
        self.refresh = refresh
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        adapter = HTTPAdapter(pool_connections=pool, pool_maxsize=pool)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.stats = {"network": 0, "cache_hits": 0, "retries": 0, "bytes": 0, "bucket_brakes": 0}
        self._stats_lock = threading.Lock()

    def _bump(self, key: str, n: int = 1) -> None:
        with self._stats_lock:
            self.stats[key] += n

    def cache_path(self, key: str) -> Path:
        return self.cache_root / key

    def fetch(
        self,
        url: str,
        params: Sequence[tuple[str, Any]] | Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        ok: tuple[int, ...] = (200, 206),
        allow_status: tuple[int, ...] = (),
    ) -> requests.Response:
        """Uncached GET with rate limiting and retries on 429/5xx/network errors."""
        last: requests.Response | None = None
        for attempt in range(self.max_retries):
            self.limiter.wait()
            try:
                r = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
            except requests.RequestException:
                self._bump("retries")
                time.sleep(min(60.0, 2.0 * 2**attempt))
                continue
            self._bump("network")
            if r.status_code in ok or r.status_code in allow_status:
                self._bump("bytes", len(r.content))
                self._bucket_brake(r)
                return r
            last = r
            if r.status_code == 429 or r.status_code >= 500:
                self._bump("retries")
                # Kalshi sends x-ratelimit-reset (seconds until the token bucket refills);
                # other hosts may send Retry-After; otherwise exponential backoff.
                ra = r.headers.get("Retry-After") or r.headers.get("x-ratelimit-reset")
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(60.0, 2.0 * 2**attempt)
                self.limiter.penalize(wait)
                time.sleep(wait)
                continue
            raise HttpError(r.url, r.status_code, r.content)
        if last is not None:
            raise HttpError(last.url, last.status_code, last.content)
        raise HttpError(url, -1, b"network error after retries")

    def _bucket_brake(self, r: requests.Response) -> None:
        """Opt-in (``SPORTS_KALSHI_BUCKET_FLOOR``, default off): when Kalshi reports fewer remaining rate-limit units
        than the floor, push every later request back by the refill time, so a research ingest never drains the
        bucket it shares with other processes on the same IP (the live shadow daemons). Only ever slows down."""
        floor = float(os.environ.get("SPORTS_KALSHI_BUCKET_FLOOR", "0") or 0)
        rem = r.headers.get("x-ratelimit-remaining")
        if floor <= 0 or rem is None:
            return
        try:
            if float(rem) < floor:
                self._bump("bucket_brakes")
                self.limiter.penalize(max(0.5, float(r.headers.get("x-ratelimit-reset") or 1.0)))
        except ValueError:
            return

    def get(
        self,
        key: str,
        url: str,
        params: Sequence[tuple[str, Any]] | Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        allow_status: tuple[int, ...] = (),
        validate=None,
    ) -> bytes:
        """Cached GET. ``key`` is the cache path relative to the cache root.

        Responses with a status in ``allow_status`` (e.g. 404) are cached as
        an empty marker file ``<key>.status<code>`` and returned as b"".
        ``validate(bytes)`` may raise to reject (and not cache) a body.
        """
        path = self.cache_path(key)
        if not self.refresh:
            if path.exists():
                self._bump("cache_hits")
                return path.read_bytes()
            for code in allow_status:
                if path.with_name(path.name + f".status{code}").exists():
                    self._bump("cache_hits")
                    return b""
        r = self.fetch(url, params=params, headers=headers, allow_status=allow_status)
        if r.status_code in allow_status and r.status_code not in (200, 206):
            _atomic_write(path.with_name(path.name + f".status{r.status_code}"), b"")
            return b""
        body = r.content
        if validate is not None:
            validate(body)
        _atomic_write(path, body)
        return body

    def get_json(self, key: str, url: str, params=None, allow_status: tuple[int, ...] = ()) -> Any:
        b = self.get(key, url, params=params, allow_status=allow_status, validate=lambda x: json.loads(x))
        return json.loads(b) if b else None


def stable_key(*parts: Any) -> str:
    """Short deterministic digest for cache file names built from many params."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]
