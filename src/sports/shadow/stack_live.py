"""Live predictor slot of the Milestone-4 maker shadow: the frozen M3 hybrid stack.

The daemon calls ``predict`` once per (event, entry anchor), in a worker thread. A predictor returns
bracket probabilities for every market of the event, or ``None`` with a status string; the daemon then
records a decision row with that status and posts nothing. No other model can stand in: the strategy is
pre-registered on the hybrid stack only.

``FrozenStackPredictor`` serves the stack from a model artifact in ``data/shadow_l2/model/`` whose
``manifest.json`` must carry the pre-registered ``model_config_sha256`` and a development end on or
before the frozen ``dev_end`` (fit on development dates only, never on the burned holdout). Without a
valid artifact it reports ``model_unavailable`` and the daemon records books, trades and decision
rows without quoting.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Prediction:
    probs: dict[str, float] | None
    status: str
    meta: dict = field(default_factory=dict)


class FrozenStackPredictor:
    name = "hybrid_stack"

    def __init__(self, model_dir: str | Path, model_config_sha256: str, dev_end: dt.date):
        self.model_dir = Path(model_dir)
        self.model_config_sha256 = model_config_sha256
        self.dev_end = dev_end
        self._impl = None
        self._status = self._load()

    def _load(self) -> str:
        man = self.model_dir / "manifest.json"
        if not man.exists():
            return f"model_unavailable: no frozen hybrid-stack artifact at {man}"
        try:
            m = json.loads(man.read_text())
        except ValueError as e:
            return f"model_unavailable: unreadable manifest ({e})"
        if m.get("model_config_sha256") != self.model_config_sha256:
            return "model_unavailable: artifact model_config_sha256 does not match the pre-registered config"
        try:
            if dt.date.fromisoformat(m["train_end"]) > self.dev_end:
                return "model_unavailable: artifact trained past the development end"
        except (KeyError, ValueError):
            return "model_unavailable: artifact has no valid train_end"
        try:
            from .stack_runtime import LiveStack  # heavy imports only when an artifact exists

            self._impl = LiveStack(self.model_dir, m)
        except Exception as e:  # noqa: BLE001 - reported as a status, never crashes the recorder
            return f"model_unavailable: artifact failed to load ({type(e).__name__}: {e})"
        return "ready"

    def status(self) -> str:
        impl = self._impl
        if impl is None or self._status != "ready":
            return self._status
        if not impl.ready.is_set():
            return "loading: fitting the frozen base models"
        if impl.models is None:
            return f"model_unavailable: base-model fit failed ({impl.fit_error})"
        return "ready"

    def warm(self) -> None:
        """Fit the frozen base models now (called on the daemon's predictor thread at start-up)."""
        if self._impl is not None:
            self._impl.warm()

    def predict(self, series: str, event_ticker: str, climate_date: dt.date, as_of: dt.datetime,
                markets: list[dict]) -> Prediction:
        if self._impl is None:
            return Prediction(None, self._status)
        return self._impl.predict(series, event_ticker, climate_date, as_of, markets)
