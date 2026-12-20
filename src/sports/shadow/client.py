"""Hard read-only market-data clients for the shadow daemon (paper mode only).

* ``ReadOnlySession``: a ``requests.Session`` that refuses every method except GET/HEAD, every account /
  order path (``FORBIDDEN_PATH_FRAGMENTS``: /portfolio, /orders, batched, RFQ / quotes, API keys) and every
  signed request (``KALSHI-ACCESS-*`` / ``Authorization`` headers), both in ``request`` and in ``send``.
  There is no order-placement code in this package.
* ``KalshiPublic``: public REST (no key): open markets of a series and the L2 order book
  ``/markets/{ticker}/orderbook``.
* Optional authenticated WebSocket (``KALSHI_API_KEY_ID`` + ``KALSHI_PRIVATE_KEY_PATH``): used only when
  both variables are set and the optional ``websockets`` and ``cryptography`` packages are importable;
  otherwise ``select_feed`` returns the public REST feed with the reason. The WebSocket path is
  subscribe-only (``orderbook_delta``); it never sends an order message.
"""

from __future__ import annotations

import base64
import datetime as dt
import importlib.util
import os
from dataclasses import dataclass

import requests

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_WS = "wss://api.elections.kalshi.com/trade-api/ws/v2"
IEM = "https://mesonet.agron.iastate.edu"
USER_AGENT = "sports-benchmark/0.1 (research; anonymous; paper only)"
ENV_KEY_ID = "KALSHI_API_KEY_ID"
ENV_KEY_PATH = "KALSHI_PRIVATE_KEY_PATH"
PAPER_ONLY = True  # there is no live-order code path; tests assert this module never sends one


class LiveOrderRefused(RuntimeError):
    """A non-read request, an account / order path, or a signed request was attempted in paper mode."""


# Any URL path containing one of these fragments is refused whatever the method: account state
# (/portfolio: balance, positions, fills, settlements), order entry / amend / cancel (/orders, /order,
# batched, RFQ / quotes) and the authenticated API-key endpoints.
FORBIDDEN_PATH_FRAGMENTS = ("/portfolio", "/orders", "/order/", "/batched", "/communications", "/rfqs",
                            "/quotes", "/api_keys", "/fcm", "/structured_targets/positions")
# Signed-request headers: their presence means a trading key is in use. Paper mode never signs.
FORBIDDEN_HEADERS = ("KALSHI-ACCESS-KEY", "KALSHI-ACCESS-SIGNATURE", "KALSHI-ACCESS-TIMESTAMP", "Authorization")


def refusal_reason(method: str, url: str, headers=None) -> str | None:
    """Why a request must be refused in paper mode (None = allowed). Pure; used by every session."""
    m = str(method).upper()
    if m not in ReadOnlySession.ALLOWED:
        return f"method {m} is not read-only"
    u = str(url).split("?", 1)[0].lower()
    for frag in FORBIDDEN_PATH_FRAGMENTS:
        if frag in u or u.endswith(frag.rstrip("/")):
            return f"path fragment {frag!r} is an account / order endpoint"
    for h in headers or {}:
        if str(h).lower() in {x.lower() for x in FORBIDDEN_HEADERS}:
            return f"signed / authorised header {h!r} (no trading keys in paper mode)"
    return None


class ReadOnlySession(requests.Session):
    ALLOWED = frozenset({"GET", "HEAD"})

    def __init__(self):
        super().__init__()
        self.headers["User-Agent"] = USER_AGENT
        self.trust_env = False  # no ~/.netrc credentials or env-injected auth ever reach a request
        self.log: list[tuple[str, str]] = []

    def request(self, method, url, *args, **kwargs):  # noqa: D401 - requests API
        hdrs = dict(self.headers)
        hdrs.update(kwargs.get("headers") or {})
        why = refusal_reason(method, url, hdrs)
        if why:
            raise LiveOrderRefused(f"paper mode: refused {str(method).upper()} {url}: {why}")
        self.log.append((str(method).upper(), str(url)))
        return super().request(method, url, *args, **kwargs)

    def send(self, request, **kwargs):  # second line of defence: prepared requests bypassing request()
        why = refusal_reason(request.method, request.url, request.headers)
        if why:
            raise LiveOrderRefused(f"paper mode: refused {request.method} {request.url}: {why}")
        return super().send(request, **kwargs)


class KalshiPublic:
    def __init__(self, session: ReadOnlySession | None = None, timeout: float = 20.0):
        self.s = session or ReadOnlySession()
        self.timeout = timeout

    def open_markets(self, series: str) -> list[dict]:
        out, cursor = [], None
        while True:
            params = {"series_ticker": series, "status": "open", "limit": 200}
            if cursor:
                params["cursor"] = cursor
            r = self.s.get(f"{KALSHI_API}/markets", params=params, timeout=self.timeout)
            r.raise_for_status()
            d = r.json()
            out += d.get("markets", [])
            cursor = d.get("cursor")
            if not cursor:
                return out

    def orderbook(self, ticker: str, depth: int = 0) -> dict:
        params = {"depth": depth} if depth else None
        r = self.s.get(f"{KALSHI_API}/markets/{ticker}/orderbook", params=params, timeout=self.timeout)
        r.raise_for_status()
        return r.json().get("orderbook") or r.json().get("orderbook_fp") or {}


class IemLive:
    """Latest METAR/SPECI/HFMETAR rows (raw text) and the newest station guidance runs.

    IEM throttles bursts (HTTP 429), so requests are spaced by ``min_gap`` seconds and a 429 is retried
    after ``Retry-After`` (default 10 s), at most ``retries`` times.
    """

    def __init__(self, session: ReadOnlySession | None = None, timeout: float = 30.0, min_gap: float = 3.0,
                 retries: int = 3, sleep=None):
        import time as _t

        self.s = session or ReadOnlySession()
        self.timeout = timeout
        self.min_gap = min_gap
        self.retries = retries
        self._sleep = sleep or _t.sleep
        self._mono = _t.monotonic
        self._last = -1e9

    def _get(self, url: str, params):
        for attempt in range(self.retries + 1):
            wait = self.min_gap - (self._mono() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = self._mono()
            r = self.s.get(url, params=params, timeout=self.timeout)
            if r.status_code == 429 and attempt < self.retries:
                ra = r.headers.get("Retry-After", "")
                self._sleep(float(ra) if ra.replace(".", "", 1).isdigit() else 10.0)
                continue
            r.raise_for_status()
            return r
        raise RuntimeError("unreachable")

    def recent_obs(self, station: str, hours: int = 3, report_types=(3, 4, 1)) -> str:
        now = dt.datetime.now(dt.timezone.utc)
        a = now - dt.timedelta(hours=hours)
        params = [("station", station[1:]), ("data", "metar"), ("tz", "UTC"), ("format", "onlycomma"),
                  ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"),
                  ("year1", a.year), ("month1", a.month), ("day1", a.day), ("hour1", a.hour), ("minute1", a.minute),
                  ("year2", now.year), ("month2", now.month), ("day2", now.day), ("hour2", 23), ("minute2", 59)]
        params += [("report_type", t) for t in report_types]
        return self._get(f"{IEM}/cgi-bin/request/asos.py", params).text

    def latest_guidance(self, station: str, model: str = "NBS", hours: int = 30) -> str:
        now = dt.datetime.now(dt.timezone.utc)
        params = {"station": station, "model": model, "format": "csv",
                  "sts": f"{(now - dt.timedelta(hours=hours)):%Y-%m-%dT%H:00Z}", "ets": f"{now:%Y-%m-%dT%H:%MZ}"}
        return self._get(f"{IEM}/cgi-bin/request/mos.py", params).text


@dataclass(frozen=True)
class FeedChoice:
    kind: str  # "rest" | "websocket"
    reason: str


def select_feed(env: dict | None = None) -> FeedChoice:
    env = dict(os.environ) if env is None else env
    if not env.get(ENV_KEY_ID) or not env.get(ENV_KEY_PATH):
        return FeedChoice("rest", f"{ENV_KEY_ID}/{ENV_KEY_PATH} not set: public REST L2 polling (no key needed)")
    missing = [m for m in ("websockets", "cryptography") if importlib.util.find_spec(m) is None]
    if missing:
        return FeedChoice("rest", f"optional packages missing ({', '.join(missing)}): public REST L2 polling")
    if not os.path.exists(env[ENV_KEY_PATH]):
        return FeedChoice("rest", f"{ENV_KEY_PATH} does not exist: public REST L2 polling")
    return FeedChoice("websocket", "authenticated orderbook_delta subscription (read-only)")


def ws_auth_message(timestamp_ms: int, method: str = "GET", path: str = "/trade-api/ws/v2") -> bytes:
    """The string Kalshi signs for an authenticated request: timestamp + method + path."""
    return f"{timestamp_ms}{method}{path}".encode()


def ws_auth_headers(key_id: str, key_path: str, now_ms: int) -> dict:  # pragma: no cover - needs optional deps
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    with open(key_path, "rb") as fh:
        key = serialization.load_pem_private_key(fh.read(), password=None)
    sig = key.sign(ws_auth_message(now_ms), padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                                                        salt_length=padding.PSS.DIGEST_LENGTH), hashes.SHA256())
    return {"KALSHI-ACCESS-KEY": key_id, "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "KALSHI-ACCESS-TIMESTAMP": str(now_ms)}
