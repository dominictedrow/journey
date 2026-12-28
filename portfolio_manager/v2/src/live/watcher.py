"""24/7 Alpaca paper-only crypto exit watcher (Wave 1, Task S4).

Alpaca cannot attach linked bracket (TP + SL OCO) orders to crypto positions. This watcher
maintains safety around the clock for every open crypto long position:

1. **Protective stop-limit always armed at Alpaca:** Reconciles open broker positions and open
   orders on startup, restart, and every poll cycle. If an open crypto position has no matching
   active ``stop_limit`` sell order, immediately arms one (``time_in_force="gtc"``,
   ``stop_price`` rounded ``ROUND_UP``, ``limit_price`` buffered below ``stop_price`` and rounded
   ``ROUND_DOWN``) so the position is never left unprotected.
2. **Take-profit trigger:** When live ``bid >= take_profit_price``:
   - Step A: Cancel the protective ``stop_limit`` FIRST and poll until Alpaca confirms it is
     terminal (handling the already-filled race cleanly so zero duplicate sells are sent!).
   - Step B: Submit a marketable limit (or market) sell-to-close for the exact remaining broker
     position quantity.
3. **Day-14 calendar exit:** When ``now_utc >= day14_exit_utc``, cancel the protective
   ``stop_limit`` FIRST, confirm cancel (checking for the fill race), then submit the close sell.
4. **Triggered-but-unfilled stop-limit recovery:** If ``bid < stop_loss_price`` and the protective
   ``stop_limit`` remains unfilled past ``stop_grace_seconds`` (fast drop gapped past the limit
   price), cancel the stale ``stop_limit``, confirm cancel (checking for the fill race), and
   submit an aggressive marketable exit for the exact remaining quantity.
5. **Crash / restart / disconnect resilience:** Atomically persists watcher state via
   ``tmp -> fsync -> replace`` JSON under ``data/live/crypto_watcher_state.json`` (configurable).
   Retries transient ``ConnectionError`` / timeout / HTTP 429 & 5xx errors with exponential
   backoff and reconciles broker state idempotently after restarts or network drops.

Hard paper lock:
- ``ALPACA_PAPER_BASE_URL`` is hard-coded to ``"https://paper-api.alpaca.markets"``.
- Key ID must start with ``"PK"`` and account number must start with ``"PA"``.
- Any live Alpaca trading URL is refused unconditionally. Live trading is unreachable in code.
- API keys and secrets are never logged or printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, ROUND_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import quote, urlparse

import httpx
import pandas as pd
import yaml

from contracts.calendar import get_xnys
from src.ingest.common import get_env_key
from src.paths import CONFIGS_DIR, DATA_DIR

logger = logging.getLogger(__name__)

# Hard paper lock constants — live trading URL is strictly forbidden everywhere.
ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
ALPACA_DATA_BASE_URL = "https://data.alpaca.markets"
_PAPER_HOST = "paper-api.alpaca.markets"
_DATA_HOST = "data.alpaca.markets"
_REQUIRED_KEY_PREFIX = "PK"
_REQUIRED_ACCOUNT_PREFIX = "PA"

DEFAULT_RULES_PATH = CONFIGS_DIR / "rules.yaml"
DEFAULT_STATE_PATH = DATA_DIR / "live" / "crypto_watcher_state.json"
DEFAULT_TRADE_LEDGER_PATH = DATA_DIR / "live" / "open_trades.json"

TERMINAL_ORDER_STATUSES: frozenset[str] = frozenset(
    {
        "filled",
        "canceled",
        "expired",
        "rejected",
        "done_for_day",
        "replaced",
        "stopped",
        "suspended",
    }
)
_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_DEFAULT_CRYPTO_QTY_STEP = Decimal("0.000000001")  # Matches live Alpaca BTC/USD min_trade_increment


class PaperLockError(ValueError):
    """Raised whenever a non-paper URL, key ID, account number, or config is detected."""


class BrokerRejectError(RuntimeError):
    """Non-retryable 4xx rejection from the broker API."""

    def __init__(self, status: int, detail: str = "") -> None:
        super().__init__(f"Broker rejected request (HTTP {status})" + (f": {detail}" if detail else ""))
        self.status = status
        self.detail = detail


class BrokerConnectionError(RuntimeError):
    """Transient network, timeout, or HTTP 429/5xx failure communicating with the broker."""


_TRANSIENT_ERRORS = (BrokerConnectionError, ConnectionError, TimeoutError, httpx.HTTPError)


def validate_paper_url(url: str) -> str:
    """Strictly validate that ``url`` targets Alpaca's paper endpoint only."""
    if not isinstance(url, str) or not url.strip():
        raise PaperLockError("Alpaca base URL must be a non-empty paper URL")
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if "api.alpaca.markets" in cleaned.lower() and "paper-" not in cleaned.lower():
        raise PaperLockError("Live Alpaca trading URL is strictly forbidden; paper-api.alpaca.markets only")
    if parsed.scheme != "https" or host != _PAPER_HOST:
        raise PaperLockError(
            f"Refusing non-paper broker URL host={host!r}; only https://{_PAPER_HOST} is allowed"
        )
    if parsed.port not in (None, 443) or parsed.username is not None or parsed.password is not None:
        raise PaperLockError("Unexpected port or embedded credentials in broker URL")
    return cleaned


def _validate_data_url(url: str) -> str:
    """Strictly validate the read-only Alpaca market data URL (never trading endpoints)."""
    if not isinstance(url, str) or not url.strip():
        raise PaperLockError("Alpaca data URL must be non-empty")
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if "api.alpaca.markets" in cleaned.lower() and host != _DATA_HOST:
        raise PaperLockError("Refusing non-data Alpaca URL for market data quotes")
    if parsed.scheme != "https" or host != _DATA_HOST:
        raise PaperLockError(f"Refusing unexpected market data host={host!r}; only https://{_DATA_HOST} allowed")
    if parsed.port not in (None, 443) or parsed.username is not None or parsed.password is not None:
        raise PaperLockError("Unexpected port or embedded credentials in market data URL")
    return cleaned


def validate_paper_key_id(key_id: str) -> str:
    """Require a non-empty Alpaca API key ID starting with ``PK`` without leaking it."""
    if not isinstance(key_id, str) or not key_id.strip():
        raise PaperLockError("Alpaca API key ID is missing")
    cleaned = key_id.strip()
    if not cleaned.startswith(_REQUIRED_KEY_PREFIX):
        raise PaperLockError(
            f"Alpaca API key ID must start with '{_REQUIRED_KEY_PREFIX}' (paper keys only)"
        )
    return cleaned


def validate_paper_account(account: Mapping[str, Any]) -> dict[str, Any]:
    """Require broker ``account_number`` to start with ``PA``."""
    if not isinstance(account, Mapping):
        raise PaperLockError("Invalid account payload returned by broker")
    acct_num = str(account.get("account_number") or "").strip()
    if not acct_num.startswith(_REQUIRED_ACCOUNT_PREFIX):
        raise PaperLockError(
            f"Refusing to watch/trade: broker account_number must start with '{_REQUIRED_ACCOUNT_PREFIX}'"
        )
    return dict(account)


def validate_rules_paper_lock(rules_path: Path | None = None) -> dict[str, Any]:
    """Validate ``configs/rules.yaml`` enforces paper-only mode and crypto long-only rules."""
    path = Path(rules_path) if rules_path is not None else DEFAULT_RULES_PATH
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    broker_cfg = raw.get("broker") or {}
    if broker_cfg.get("live_trading_enabled", False) is not False:
        raise PaperLockError("configs/rules.yaml must have broker.live_trading_enabled: false")
    if str(broker_cfg.get("mode", "paper_only")) != "paper_only":
        raise PaperLockError("configs/rules.yaml must have broker.mode: paper_only")
    if "alpaca_paper_base_url" in broker_cfg:
        validate_paper_url(str(broker_cfg["alpaca_paper_base_url"]))
    if str(broker_cfg.get("required_key_prefix", _REQUIRED_KEY_PREFIX)) != _REQUIRED_KEY_PREFIX:
        raise PaperLockError("configs/rules.yaml must require key prefix 'PK'")
    if str(broker_cfg.get("required_account_prefix", _REQUIRED_ACCOUNT_PREFIX)) != _REQUIRED_ACCOUNT_PREFIX:
        raise PaperLockError("configs/rules.yaml must require account prefix 'PA'")
    direction_cfg = raw.get("direction") or {}
    if direction_cfg.get("crypto_allow_short", False) is not False:
        raise PaperLockError("Crypto shorting is strictly forbidden by Portfolio Manager v2 rules")
    return raw


def _to_decimal(value: Decimal | int | float | str, *, name: str = "value") -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"{name} could not be parsed as Decimal: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    return dec


def _opt_decimal(value: Any, *, name: str = "value") -> Decimal | None:
    if value in (None, ""):
        return None
    return _to_decimal(value, name=name)


def _format_decimal(value: Decimal) -> str:
    return format(value, "f")


def _ensure_utc_datetime(ts: datetime | pd.Timestamp | str) -> datetime:
    if isinstance(ts, str):
        parsed = pd.Timestamp(ts)
    elif isinstance(ts, pd.Timestamp):
        parsed = ts
    elif isinstance(ts, datetime):
        parsed = pd.Timestamp(ts)
    else:
        raise TypeError(f"Expected datetime/Timestamp/str, got {type(ts).__name__}")
    if parsed.tzinfo is None:
        raise ValueError("Timestamp must be timezone-aware UTC (naive timestamps are rejected)")
    return parsed.tz_convert("UTC").to_pydatetime()


def _opt_utc_datetime(ts: Any) -> datetime | None:
    if ts in (None, ""):
        return None
    return _ensure_utc_datetime(ts)


def normalize_symbol(symbol: str) -> str:
    """Normalize symbol for cross-endpoint comparison (``BTC/USD`` == ``BTCUSD``)."""
    return symbol.strip().upper().replace("/", "")


def format_crypto_api_symbol(symbol: str) -> str:
    """Format crypto symbol with ``/`` for Alpaca order/quote/asset APIs (``BTCUSD`` -> ``BTC/USD``)."""
    cleaned = symbol.strip().upper()
    if "/" in cleaned:
        return cleaned
    if cleaned.endswith("USD") and len(cleaned) > 3:
        return f"{cleaned[:-3]}/USD"
    return cleaned


def _is_xnys_open(now_utc: datetime) -> bool:
    """Return True if XNYS regular trading hours are open at ``now_utc``."""
    cal = get_xnys()
    ts_min = pd.Timestamp(now_utc).tz_convert("UTC").floor("min")
    if ts_min < cal.first_minute or ts_min > cal.last_minute:
        return False
    return bool(cal.is_open_on_minute(ts_min, ignore_breaks=True))


def _price_step(price: Decimal, price_increment: Decimal | None = None) -> Decimal:
    if price_increment is not None and price_increment > 0:
        return price_increment
    return Decimal("0.01") if price >= Decimal("1") else Decimal("0.0001")


def round_crypto_price(
    price: Decimal | int | float | str,
    *,
    rounding: str,
    price_increment: Decimal | None = None,
) -> Decimal:
    """Quantize crypto price to broker tick using explicit directional Decimal rounding."""
    px = _to_decimal(price, name="price")
    if px <= 0:
        raise ValueError(f"Crypto price must be > 0, got {px}")
    step = _price_step(px, price_increment)
    rounded = ((px / step).to_integral_value(rounding=rounding) * step).quantize(step)
    return rounded


def round_crypto_qty(
    qty: Decimal | int | float | str,
    min_trade_increment: Decimal | None = None,
) -> Decimal:
    """Round crypto quantity strictly DOWN so sells never exceed actual held balance."""
    raw = _to_decimal(qty, name="qty")
    if raw <= 0:
        return Decimal("0")
    step = (
        min_trade_increment
        if (min_trade_increment is not None and min_trade_increment > 0)
        else _DEFAULT_CRYPTO_QTY_STEP
    )
    return ((raw / step).to_integral_value(rounding=ROUND_DOWN) * step).quantize(step)


def compute_stop_limit_prices(
    stop_loss_price: Decimal,
    buffer_pct: Decimal,
    price_increment: Decimal | None = None,
) -> tuple[Decimal, Decimal]:
    """Compute Decimal-rounded ``(stop_price, limit_price)`` with ``0 < limit_price < stop_price``."""
    if buffer_pct <= 0 or buffer_pct >= Decimal("0.50"):
        raise ValueError(f"stop_limit_buffer_pct must lie in (0, 0.50), got {buffer_pct}")
    stop_px = round_crypto_price(stop_loss_price, rounding=ROUND_UP, price_increment=price_increment)
    raw_limit = stop_px * (Decimal("1") - buffer_pct)
    step = _price_step(stop_px, price_increment)
    if raw_limit <= 0:
        raise ValueError(f"Computed stop-limit limit price <= 0 for stop_price={stop_px}")
    limit_px = round_crypto_price(raw_limit, rounding=ROUND_DOWN, price_increment=price_increment)
    if limit_px >= stop_px:
        limit_px = (stop_px - step).quantize(step)
    if limit_px <= 0:
        raise ValueError(f"Unable to place limit_price strictly in (0, {stop_px}) with step={step}")
    return stop_px, limit_px


def compute_marketable_sell_limit(
    bid: Decimal,
    buffer_pct: Decimal,
    price_increment: Decimal | None = None,
) -> Decimal:
    """Compute aggressive sell limit below live bid, rounded ``ROUND_DOWN``."""
    if bid <= 0:
        raise ValueError(f"bid must be > 0, got {bid}")
    if buffer_pct < 0 or buffer_pct >= Decimal("0.50"):
        raise ValueError(f"buffer_pct must lie in [0, 0.50), got {buffer_pct}")
    step = _price_step(bid, price_increment)
    raw = bid * (Decimal("1") - buffer_pct)
    if raw <= 0:
        return step
    px = round_crypto_price(raw, rounding=ROUND_DOWN, price_increment=price_increment)
    return px if px > 0 else step


def make_client_order_id(
    prefix: str,
    symbol: str,
    seq: int,
    *,
    tag: str = "",
    trade_key: str = "",
) -> str:
    """Create a deterministic Alpaca-safe (<=128 char) ``client_order_id``."""
    norm = normalize_symbol(symbol)
    safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in tag).strip("-")[:32]
    digest = hashlib.sha256(f"{prefix}|{norm}|sell|{seq}|{safe_tag}|{trade_key}".encode()).hexdigest()[:10]
    parts = ["pm2", prefix, norm, "sell", str(seq)]
    if safe_tag:
        parts.append(safe_tag)
    parts.append(digest)
    return "-".join(parts)[:128]


def _extract_order_legs(order: Mapping[str, Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = [dict(order)]
    legs = order.get("legs")
    if isinstance(legs, list):
        for leg in legs:
            if isinstance(leg, Mapping):
                found.extend(_extract_order_legs(leg))
    return found


def _sanitize_error_body(body: str | None, max_len: int = 240) -> str:
    if not body:
        return ""
    return body.replace("\n", " ").replace("\r", " ").strip()[:max_len]


def _order_filled_qty(order: Mapping[str, Any] | None) -> Decimal:
    if not order:
        return Decimal("0")
    val = _opt_decimal(order.get("filled_qty"), name="filled_qty")
    return val if val is not None and val > 0 else Decimal("0")


def _order_avg_price(order: Mapping[str, Any] | None) -> Decimal | None:
    if not order:
        return None
    val = _opt_decimal(order.get("filled_avg_price"), name="filled_avg_price")
    return val if val is not None and val > 0 else None


@dataclass(frozen=True)
class WatcherConfig:
    """Configuration for :class:`CryptoExitWatcher`."""

    stop_limit_buffer_pct: Decimal = Decimal("0.0075")
    tp_limit_buffer_pct: Decimal = Decimal("0.002")
    fallback_limit_buffer_pct: Decimal = Decimal("0.02")
    exit_order_type: Literal["marketable_limit", "market"] = "marketable_limit"
    fallback_order_type: Literal["marketable_limit", "market"] = "marketable_limit"
    stop_grace_seconds: float = 15.0
    poll_interval_seconds: float = 5.0
    cancel_poll_attempts: int = 10
    cancel_poll_interval_seconds: float = 0.5
    exit_order_timeout_seconds: float = 30.0
    max_call_retries: int = 4
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 30.0
    qty_tolerance: Decimal = Decimal("0.00000001")
    default_max_calendar_days: int = 14

    def __post_init__(self) -> None:
        buf = _to_decimal(self.stop_limit_buffer_pct, name="stop_limit_buffer_pct")
        tp_buf = _to_decimal(self.tp_limit_buffer_pct, name="tp_limit_buffer_pct")
        fb_buf = _to_decimal(self.fallback_limit_buffer_pct, name="fallback_limit_buffer_pct")
        if buf <= 0 or buf >= Decimal("0.25"):
            raise ValueError(f"stop_limit_buffer_pct must lie in (0, 0.25), got {buf}")
        if tp_buf < 0 or tp_buf >= Decimal("0.25"):
            raise ValueError(f"tp_limit_buffer_pct must lie in [0, 0.25), got {tp_buf}")
        if fb_buf < 0 or fb_buf >= Decimal("0.50"):
            raise ValueError(f"fallback_limit_buffer_pct must lie in [0, 0.50), got {fb_buf}")
        if self.exit_order_type not in ("marketable_limit", "market"):
            raise ValueError(f"Invalid exit_order_type: {self.exit_order_type!r}")
        if self.fallback_order_type not in ("marketable_limit", "market"):
            raise ValueError(f"Invalid fallback_order_type: {self.fallback_order_type!r}")
        if self.stop_grace_seconds < 0:
            raise ValueError("stop_grace_seconds must be >= 0")
        if self.poll_interval_seconds < 0:
            raise ValueError("poll_interval_seconds must be >= 0")
        if self.cancel_poll_attempts < 1:
            raise ValueError("cancel_poll_attempts must be >= 1")
        if self.cancel_poll_interval_seconds < 0:
            raise ValueError("cancel_poll_interval_seconds must be >= 0")
        if self.exit_order_timeout_seconds < 0:
            raise ValueError("exit_order_timeout_seconds must be >= 0")
        if self.max_call_retries < 0:
            raise ValueError("max_call_retries must be >= 0")
        if self.backoff_base_seconds < 0 or self.backoff_max_seconds < self.backoff_base_seconds:
            raise ValueError("Invalid backoff bounds")
        if _to_decimal(self.qty_tolerance, name="qty_tolerance") < 0:
            raise ValueError("qty_tolerance must be >= 0")
        if self.default_max_calendar_days <= 0:
            raise ValueError("default_max_calendar_days must be > 0")


@dataclass
class WatchedCryptoPosition:
    """State tracked and atomically persisted per open crypto long position."""

    symbol: str
    qty: Decimal
    entry_price: Decimal
    take_profit_price: Decimal
    stop_loss_price: Decimal
    opened_at_utc: datetime
    day14_exit_utc: datetime
    asset_class: Literal["crypto", "us_equity"] = "crypto"
    status: Literal["active", "arming_stop", "exiting", "closed"] = "active"
    stop_order_id: str | None = None
    stop_client_order_id: str | None = None
    stop_price: Decimal | None = None
    stop_limit_price: Decimal | None = None
    stop_qty: Decimal | None = None
    stop_triggered_at_utc: datetime | None = None
    pending_exit_order_id: str | None = None
    pending_exit_client_order_id: str | None = None
    pending_exit_reason: str | None = None
    pending_exit_qty: Decimal | None = None
    pending_exit_submitted_at_utc: datetime | None = None
    exit_reason: str | None = None
    closed_at_utc: datetime | None = None
    close_price: Decimal | None = None
    filled_exit_qty: Decimal | None = None
    stop_seq: int = 0
    exit_seq: int = 0
    canceled_order_ids: list[str] = field(default_factory=list)
    price_increment: Decimal | None = None
    min_trade_increment: Decimal | None = None
    updated_at_utc: datetime | None = None

    def __post_init__(self) -> None:
        if self.asset_class not in ("crypto", "us_equity"):
            raise ValueError(f"Unsupported watched asset_class: {self.asset_class!r}")
        self.symbol = (
            format_crypto_api_symbol(self.symbol)
            if self.asset_class == "crypto"
            else str(self.symbol).strip().upper()
        )
        self.qty = _to_decimal(self.qty, name="qty")
        self.entry_price = _to_decimal(self.entry_price, name="entry_price")
        self.take_profit_price = _to_decimal(self.take_profit_price, name="take_profit_price")
        self.stop_loss_price = _to_decimal(self.stop_loss_price, name="stop_loss_price")
        self.opened_at_utc = _ensure_utc_datetime(self.opened_at_utc)
        self.day14_exit_utc = _ensure_utc_datetime(self.day14_exit_utc)
        self.stop_price = _opt_decimal(self.stop_price, name="stop_price")
        self.stop_limit_price = _opt_decimal(self.stop_limit_price, name="stop_limit_price")
        self.stop_qty = _opt_decimal(self.stop_qty, name="stop_qty")
        self.stop_triggered_at_utc = _opt_utc_datetime(self.stop_triggered_at_utc)
        self.pending_exit_qty = _opt_decimal(self.pending_exit_qty, name="pending_exit_qty")
        self.pending_exit_submitted_at_utc = _opt_utc_datetime(self.pending_exit_submitted_at_utc)
        self.closed_at_utc = _opt_utc_datetime(self.closed_at_utc)
        self.close_price = _opt_decimal(self.close_price, name="close_price")
        self.filled_exit_qty = _opt_decimal(self.filled_exit_qty, name="filled_exit_qty")
        self.price_increment = _opt_decimal(self.price_increment, name="price_increment")
        self.min_trade_increment = _opt_decimal(self.min_trade_increment, name="min_trade_increment")
        self.updated_at_utc = _opt_utc_datetime(self.updated_at_utc)

        if self.qty <= 0:
            raise ValueError(f"Watched crypto qty must be > 0 (long-only), got {self.qty}")
        if self.entry_price <= 0 or self.take_profit_price <= 0 or self.stop_loss_price <= 0:
            raise ValueError("entry_price, take_profit_price, and stop_loss_price must all be > 0")
        if self.stop_loss_price >= self.take_profit_price:
            raise ValueError(
                f"Invalid crypto exit levels: stop_loss_price {self.stop_loss_price} "
                f"must be < take_profit_price {self.take_profit_price}"
            )
        if self.day14_exit_utc <= self.opened_at_utc:
            raise ValueError("day14_exit_utc must be strictly after opened_at_utc")
        if self.status not in ("active", "arming_stop", "exiting", "closed"):
            raise ValueError(f"Invalid watched position status: {self.status!r}")

    @property
    def normalized_symbol(self) -> str:
        return normalize_symbol(self.symbol)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        out: dict[str, Any] = {}
        for key, val in raw.items():
            if isinstance(val, Decimal):
                out[key] = _format_decimal(val)
            elif isinstance(val, datetime):
                out[key] = val.astimezone(UTC).isoformat()
            else:
                out[key] = val
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WatchedCryptoPosition:
        return cls(
            symbol=str(data["symbol"]),
            qty=_to_decimal(data["qty"], name="qty"),
            entry_price=_to_decimal(data["entry_price"], name="entry_price"),
            take_profit_price=_to_decimal(data["take_profit_price"], name="take_profit_price"),
            stop_loss_price=_to_decimal(data["stop_loss_price"], name="stop_loss_price"),
            opened_at_utc=_ensure_utc_datetime(data["opened_at_utc"]),
            day14_exit_utc=_ensure_utc_datetime(data["day14_exit_utc"]),
            asset_class="us_equity" if str(data.get("asset_class", "crypto")).lower() == "us_equity" else "crypto",
            status=data.get("status", "active"),
            stop_order_id=data.get("stop_order_id"),
            stop_client_order_id=data.get("stop_client_order_id"),
            stop_price=_opt_decimal(data.get("stop_price"), name="stop_price"),
            stop_limit_price=_opt_decimal(data.get("stop_limit_price"), name="stop_limit_price"),
            stop_qty=_opt_decimal(data.get("stop_qty"), name="stop_qty"),
            stop_triggered_at_utc=_opt_utc_datetime(data.get("stop_triggered_at_utc")),
            pending_exit_order_id=data.get("pending_exit_order_id"),
            pending_exit_client_order_id=data.get("pending_exit_client_order_id"),
            pending_exit_reason=data.get("pending_exit_reason"),
            pending_exit_qty=_opt_decimal(data.get("pending_exit_qty"), name="pending_exit_qty"),
            pending_exit_submitted_at_utc=_opt_utc_datetime(data.get("pending_exit_submitted_at_utc")),
            exit_reason=data.get("exit_reason"),
            closed_at_utc=_opt_utc_datetime(data.get("closed_at_utc")),
            close_price=_opt_decimal(data.get("close_price"), name="close_price"),
            filled_exit_qty=_opt_decimal(data.get("filled_exit_qty"), name="filled_exit_qty"),
            stop_seq=int(data.get("stop_seq", 0)),
            exit_seq=int(data.get("exit_seq", 0)),
            canceled_order_ids=list(data.get("canceled_order_ids") or []),
            price_increment=_opt_decimal(data.get("price_increment"), name="price_increment"),
            min_trade_increment=_opt_decimal(data.get("min_trade_increment"), name="min_trade_increment"),
            updated_at_utc=_opt_utc_datetime(data.get("updated_at_utc")),
        )


@dataclass(frozen=True)
class WatcherEvent:
    """Structured event emitted for every meaningful state transition in a watcher cycle."""

    symbol: str
    action: str
    reason: str
    order_id: str | None = None
    client_order_id: str | None = None
    qty: Decimal | None = None
    price: Decimal | None = None
    canceled_order_ids: tuple[str, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class WatcherCycleResult:
    """Outcome summary returned by one :meth:`CryptoExitWatcher.step` execution."""

    timestamp_utc: datetime
    status: Literal["ok", "idle", "retrying"]
    events: tuple[WatcherEvent, ...] = ()
    active_count: int = 0
    closed_count: int = 0
    retry_delay_seconds: float = 0.0
    error: str | None = None


class WatcherStateStore:
    """Atomic JSON persistence (``tmp -> fsync -> replace``) for watcher crash/restart recovery."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_STATE_PATH

    def load(self) -> dict[str, WatchedCryptoPosition]:
        if not self.path.is_file():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping) or "positions" not in raw:
            raise ValueError(f"Corrupt watcher state file at {self.path}")
        positions_raw = raw["positions"]
        if not isinstance(positions_raw, Mapping):
            raise ValueError(f"Invalid positions mapping in watcher state file at {self.path}")
        out: dict[str, WatchedCryptoPosition] = {}
        for key, item in positions_raw.items():
            if not isinstance(item, Mapping):
                raise ValueError(f"Invalid position entry for {key!r} in {self.path}")
            pos = WatchedCryptoPosition.from_dict(item)
            out[pos.normalized_symbol] = pos
        return out

    def save(
        self,
        positions: Mapping[str, WatchedCryptoPosition],
        *,
        now_utc: datetime | None = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at_utc": (now_utc or datetime.now(UTC)).astimezone(UTC).isoformat(),
            "positions": {k: v.to_dict() for k, v in sorted(positions.items())},
        }
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        encoded = json.dumps(payload, indent=2, sort_keys=True)
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(self.path)


@runtime_checkable
class CryptoBrokerProtocol(Protocol):
    """Minimal broker interface implemented by :class:`AlpacaPaperCryptoClient` and test fakes."""

    def get_account(self) -> dict[str, Any]: ...
    def get_positions(self) -> list[dict[str, Any]]: ...
    def get_open_orders(self) -> list[dict[str, Any]]: ...
    def get_order(self, order_id: str) -> dict[str, Any] | None: ...
    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None: ...
    def get_asset(self, symbol: str) -> dict[str, Any]: ...
    def get_latest_quotes(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]: ...
    def submit_order(self, payload: dict[str, Any]) -> dict[str, Any]: ...
    def cancel_order(self, order_id: str) -> bool: ...


class AlpacaPaperCryptoClient:
    """Hard-locked Alpaca PAPER REST client for crypto exit watching. Live trading is unreachable."""

    def __init__(
        self,
        key_id: str,
        secret_key: str,
        *,
        base_url: str = ALPACA_PAPER_BASE_URL,
        data_url: str = ALPACA_DATA_BASE_URL,
        http_client: httpx.Client | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = validate_paper_url(base_url)
        self.data_url = _validate_data_url(data_url)
        validated_key = validate_paper_key_id(key_id)
        if not isinstance(secret_key, str) or not secret_key.strip():
            raise PaperLockError("Alpaca API secret key is missing")
        self._headers = {
            "APCA-API-KEY-ID": validated_key,
            "APCA-API-SECRET-KEY": secret_key.strip(),
        }
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout, follow_redirects=False)

    def __repr__(self) -> str:
        return f"AlpacaPaperCryptoClient(base_url={self.base_url!r}, keys=<redacted>)"

    @classmethod
    def from_env(
        cls,
        *,
        http_client: httpx.Client | None = None,
        timeout: float = 15.0,
    ) -> AlpacaPaperCryptoClient:
        """Load paper-only Alpaca keys from env / ``.env`` without printing or logging values."""
        env_base = os.environ.get("APCA_API_BASE_URL", "").strip()
        if env_base:
            validate_paper_url(env_base)
        key_id = get_env_key("ALPACA_API_KEY_ID") or ""
        secret = get_env_key("ALPACA_API_SECRET_KEY") or ""
        return cls(
            key_id,
            secret,
            base_url=ALPACA_PAPER_BASE_URL,
            data_url=ALPACA_DATA_BASE_URL,
            http_client=http_client,
            timeout=timeout,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> AlpacaPaperCryptoClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _trading_url(self, path: str) -> str:
        full = f"{self.base_url}{path}"
        parsed = urlparse(full)
        validate_paper_url(f"{parsed.scheme}://{parsed.netloc}")
        return full

    def _data_url(self, path: str) -> str:
        full = f"{self.data_url}{path}"
        parsed = urlparse(full)
        _validate_data_url(f"{parsed.scheme}://{parsed.netloc}")
        return full

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        allow_404: bool = False,
    ) -> httpx.Response | None:
        try:
            resp = self._client.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=self._headers,
            )
        except httpx.HTTPError as exc:
            raise BrokerConnectionError(f"Network error calling {method}: {type(exc).__name__}") from exc

        if 300 <= resp.status_code < 400:
            raise PaperLockError(f"Refusing HTTP redirect (status {resp.status_code}) on broker request")
        if allow_404 and resp.status_code == 404:
            return None
        if resp.status_code in _RETRYABLE_STATUSES:
            raise BrokerConnectionError(f"Transient broker error HTTP {resp.status_code} on {method}")
        if 400 <= resp.status_code < 500:
            raise BrokerRejectError(resp.status_code, _sanitize_error_body(resp.text))
        return resp

    def get_account(self) -> dict[str, Any]:
        resp = self._request("GET", self._trading_url("/v2/account"))
        assert resp is not None
        return validate_paper_account(resp.json())

    def get_positions(self) -> list[dict[str, Any]]:
        resp = self._request("GET", self._trading_url("/v2/positions"))
        assert resp is not None
        data = resp.json()
        return list(data) if isinstance(data, list) else []

    def get_open_orders(self) -> list[dict[str, Any]]:
        resp = self._request(
            "GET",
            self._trading_url("/v2/orders"),
            params={"status": "open", "limit": 500, "direction": "asc", "nested": "false"},
        )
        assert resp is not None
        data = resp.json()
        return list(data) if isinstance(data, list) else []

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        resp = self._request(
            "GET",
            self._trading_url(f"/v2/orders/{quote(str(order_id), safe='')}"),
            allow_404=True,
        )
        return None if resp is None else dict(resp.json())

    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        resp = self._request(
            "GET",
            self._trading_url("/v2/orders:by_client_order_id"),
            params={"client_order_id": client_order_id},
            allow_404=True,
        )
        return None if resp is None else dict(resp.json())

    def get_asset(self, symbol: str) -> dict[str, Any]:
        cleaned = symbol.strip().upper()
        api_sym = format_crypto_api_symbol(cleaned) if ("/" in cleaned or (cleaned.endswith("USD") and len(cleaned) > 4)) else cleaned
        encoded = quote(api_sym, safe="")
        resp = self._request("GET", self._trading_url(f"/v2/assets/{encoded}"))
        assert resp is not None
        return dict(resp.json())

    def get_latest_quotes(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not symbols:
            return {}
        crypto_syms: list[str] = []
        stock_syms: list[str] = []
        for s in symbols:
            cleaned = str(s).strip().upper()
            if "/" in cleaned or (cleaned.endswith("USD") and len(cleaned) > 4):
                crypto_syms.append(format_crypto_api_symbol(cleaned))
            elif cleaned:
                stock_syms.append(cleaned)
        out: dict[str, dict[str, Any]] = {}
        if crypto_syms:
            resp = self._request(
                "GET",
                self._data_url("/v1beta3/crypto/us/latest/quotes"),
                params={"symbols": ",".join(crypto_syms)},
            )
            assert resp is not None
            payload = resp.json()
            raw_quotes = payload.get("quotes", {}) if isinstance(payload, Mapping) else {}
            for sym, q in raw_quotes.items():
                if not isinstance(q, Mapping):
                    continue
                bid = q.get("bp", q.get("bid"))
                ask = q.get("ap", q.get("ask"))
                out[normalize_symbol(str(sym))] = {
                    "symbol": format_crypto_api_symbol(str(sym)),
                    "bid": bid,
                    "ask": ask,
                    "t": q.get("t"),
                }
        if stock_syms:
            resp = self._request(
                "GET",
                self._data_url("/v2/stocks/quotes/latest"),
                params={"symbols": ",".join(stock_syms), "feed": "iex"},
            )
            assert resp is not None
            payload = resp.json()
            raw_quotes = payload.get("quotes", {}) if isinstance(payload, Mapping) else {}
            for sym, q in raw_quotes.items():
                if not isinstance(q, Mapping):
                    continue
                bid = q.get("bp", q.get("bid"))
                ask = q.get("ap", q.get("ask"))
                out[normalize_symbol(str(sym))] = {
                    "symbol": str(sym).strip().upper(),
                    "bid": bid,
                    "ask": ask,
                    "t": q.get("t"),
                }
        return out

    def submit_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = str(payload.get("client_order_id") or "").strip()
        if not cid or len(cid) > 128:
            raise ValueError("payload must include client_order_id (1..128 chars)")
        order_class = str(payload.get("order_class") or "").lower()
        if order_class in ("bracket", "oto", "oco"):
            raise ValueError(f"Alpaca crypto does not support order_class={order_class!r}")
        if str(payload.get("side") or "").lower() != "sell":
            raise ValueError("CryptoExitWatcher client only submits sell-to-close / stop_limit sell orders")

        try:
            resp = self._request("POST", self._trading_url("/v2/orders"), json_body=payload)
            assert resp is not None
            return dict(resp.json())
        except BrokerRejectError as exc:
            if exc.status == 422 and "client_order_id" in exc.detail.lower():
                found = self.get_order_by_client_id(cid)
                if found is not None:
                    logger.info("Recovered duplicate exit/stop order via client_order_id=%s", cid)
                    return found
            raise

    def cancel_order(self, order_id: str) -> bool:
        try:
            self._request(
                "DELETE",
                self._trading_url(f"/v2/orders/{quote(str(order_id), safe='')}"),
                allow_404=True,
            )
            return True
        except BrokerRejectError as exc:
            if exc.status in (404, 422):
                # Order is already terminal (canceled/filled/expired); caller confirms final status.
                return True
            raise


class CryptoExitWatcher:
    """24/7 state machine keeping protective stop-limits armed and safely exiting crypto positions."""

    def __init__(
        self,
        broker: CryptoBrokerProtocol,
        *,
        config: WatcherConfig | None = None,
        state_path: Path | None = None,
        rules_path: Path | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        validate_rules_paper_lock(rules_path)
        self.broker = broker
        self.config = config if config is not None else WatcherConfig()
        self.store = WatcherStateStore(state_path)
        self._sleep = sleep_fn
        self.positions: dict[str, WatchedCryptoPosition] = self.store.load()
        self._consecutive_errors = 0
        self._account_verified = False

    def _persist(self, now_utc: datetime) -> None:
        self.store.save(self.positions, now_utc=now_utc)

    def _backoff_delay(self, attempt: int) -> float:
        return min(
            self.config.backoff_base_seconds * (2**attempt),
            self.config.backoff_max_seconds,
        )

    def _call_with_backoff(
        self,
        label: str,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        attempts = self.config.max_call_retries + 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return fn(*args, **kwargs)
            except _TRANSIENT_ERRORS as exc:
                last_exc = exc
                if attempt + 1 >= attempts:
                    break
                delay = self._backoff_delay(attempt)
                logger.warning(
                    "Transient error during %s (attempt %d/%d): %s; retrying in %.2fs",
                    label,
                    attempt + 1,
                    attempts,
                    type(exc).__name__,
                    delay,
                )
                if delay > 0:
                    self._sleep(delay)
        assert last_exc is not None
        raise BrokerConnectionError(f"{label} failed after {attempts} attempts: {type(last_exc).__name__}") from last_exc

    def _verify_paper_account(self) -> dict[str, Any]:
        acct = self._call_with_backoff("get_account", self.broker.get_account)
        validated = validate_paper_account(acct)
        self._account_verified = True
        return validated

    def register_position(
        self,
        position: WatchedCryptoPosition,
        *,
        now_utc: datetime | None = None,
    ) -> WatchedCryptoPosition:
        """Idempotently register a crypto position to watch and persist immediately."""
        now = _ensure_utc_datetime(now_utc or datetime.now(UTC))
        norm = position.normalized_symbol
        existing = self.positions.get(norm)
        if existing is not None and existing.status != "closed":
            return existing
        position.updated_at_utc = now
        self.positions[norm] = position
        self._persist(now)
        return position

    def sync_from_trade_ledger(
        self,
        ledger_path: Path | None = None,
        *,
        now_utc: datetime | None = None,
    ) -> list[str]:
        """Import open crypto entries marked ``needs_watcher_exit`` from S3's ``open_trades.json``.

        Entries still in ``"submitting"`` / ``"submitted"`` are only imported once the broker
        reports a non-zero position (preventing premature ``closed`` marks on resting buy limits).
        """
        path = Path(ledger_path) if ledger_path is not None else DEFAULT_TRADE_LEDGER_PATH
        if not path.is_file():
            return []
        now = _ensure_utc_datetime(now_utc or datetime.now(UTC))
        raw = json.loads(path.read_text(encoding="utf-8"))
        trades = raw.get("trades", {}) if isinstance(raw, Mapping) else {}
        added: list[str] = []
        confirmed_open_statuses = {"open", "closing", "cancel_pending"}
        pending_statuses = {"submitting", "submitted"}
        broker_positions: dict[str, dict[str, Any]] | None = None
        for item in trades.values():
            if not isinstance(item, Mapping):
                continue
            raw_cls = str(item.get("asset_class") or "").lower()
            if raw_cls not in ("crypto", "us_equity"):
                continue
            if not item.get("needs_watcher_exit", False):
                continue
            status = str(item.get("status") or "").lower()
            if status not in confirmed_open_statuses and status not in pending_statuses:
                continue
            norm = normalize_symbol(str(item["symbol"]))
            existing = self.positions.get(norm)
            if existing is not None and existing.status != "closed":
                continue
            if status in pending_statuses:
                if broker_positions is None:
                    self._verify_paper_account()
                    broker_positions = self._positions_by_norm()
                if self._broker_pos_qty(broker_positions, norm) <= self.config.qty_tolerance:
                    continue
            opened = _ensure_utc_datetime(item["entry_time_utc"])
            deadline = _opt_utc_datetime(item.get("day14_deadline_utc")) or (
                opened + timedelta(days=self.config.default_max_calendar_days)
            )
            watched = WatchedCryptoPosition(
                symbol=str(item["symbol"]),
                qty=_to_decimal(item["qty"], name="qty"),
                entry_price=_to_decimal(item["entry_price"], name="entry_price"),
                take_profit_price=_to_decimal(item["take_profit"], name="take_profit"),
                stop_loss_price=_to_decimal(item["stop_loss"], name="stop_loss"),
                opened_at_utc=opened,
                day14_exit_utc=deadline,
                asset_class="us_equity" if raw_cls == "us_equity" else "crypto",
            )
            self.register_position(watched, now_utc=now)
            added.append(watched.symbol)
        return added

    def _positions_by_norm(self) -> dict[str, dict[str, Any]]:
        raw = self._call_with_backoff("get_positions", self.broker.get_positions)
        out: dict[str, dict[str, Any]] = {}
        for pos in raw:
            if not isinstance(pos, Mapping):
                continue
            sym = normalize_symbol(str(pos.get("symbol") or ""))
            if not sym:
                continue
            out[sym] = dict(pos)
        return out

    def _open_orders_by_norm(self) -> dict[str, list[dict[str, Any]]]:
        raw = self._call_with_backoff("get_open_orders", self.broker.get_open_orders)
        grouped: dict[str, list[dict[str, Any]]] = {}
        seen: set[str] = set()
        for raw_order in raw:
            if not isinstance(raw_order, Mapping):
                continue
            for order in _extract_order_legs(raw_order):
                status = str(order.get("status") or "open").lower()
                if status in TERMINAL_ORDER_STATUSES:
                    continue
                norm = normalize_symbol(str(order.get("symbol") or ""))
                if not norm:
                    continue
                oid = str(order.get("id") or "")
                dedup = oid or f"{order.get('client_order_id')}:{status}"
                if dedup in seen:
                    continue
                seen.add(dedup)
                grouped.setdefault(norm, []).append(order)
        return grouped

    def _fetch_order_safe(
        self,
        *,
        order_id: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any] | None:
        if order_id:
            found = self._call_with_backoff(f"get_order:{order_id}", self.broker.get_order, order_id)
            if found is not None:
                return dict(found)
        if client_order_id:
            found = self._call_with_backoff(
                f"get_order_by_client_id:{client_order_id}",
                self.broker.get_order_by_client_id,
                client_order_id,
            )
            if found is not None:
                return dict(found)
        return None

    def _extract_bid(self, quotes: Mapping[str, Mapping[str, Any]], pos: WatchedCryptoPosition) -> Decimal | None:
        raw_q = quotes.get(pos.normalized_symbol) or quotes.get(pos.symbol)
        if not isinstance(raw_q, Mapping):
            return None
        bid_raw = raw_q.get("bid", raw_q.get("bp"))
        bid = _opt_decimal(bid_raw, name="bid")
        if bid is None or bid <= 0:
            return None
        ask = _opt_decimal(raw_q.get("ask", raw_q.get("ap")), name="ask")
        if ask is not None and ask > 0 and bid > ask:
            logger.warning("Ignoring crossed quote for %s (bid=%s ask=%s)", pos.symbol, bid, ask)
            return None
        return bid

    def _fetch_quotes_for(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not symbols:
            return {}
        raw = self._call_with_backoff("get_latest_quotes", self.broker.get_latest_quotes, list(symbols))
        out: dict[str, dict[str, Any]] = {}
        if isinstance(raw, Mapping):
            for sym, q in raw.items():
                if isinstance(q, Mapping):
                    out[normalize_symbol(str(sym))] = dict(q)
        return out

    def _ensure_asset_increments(self, pos: WatchedCryptoPosition) -> None:
        if pos.price_increment is not None and pos.min_trade_increment is not None:
            return
        try:
            asset = self._call_with_backoff(f"get_asset:{pos.symbol}", self.broker.get_asset, pos.symbol)
        except BrokerRejectError:
            return
        if isinstance(asset, Mapping):
            if pos.price_increment is None:
                inc = _opt_decimal(asset.get("price_increment"), name="price_increment")
                if inc is not None and inc > 0:
                    pos.price_increment = inc
            if pos.min_trade_increment is None:
                min_inc = _opt_decimal(asset.get("min_trade_increment"), name="min_trade_increment")
                if min_inc is not None and min_inc > 0:
                    pos.min_trade_increment = min_inc

    def _mark_closed(
        self,
        pos: WatchedCryptoPosition,
        *,
        reason: str,
        now_utc: datetime,
        close_price: Decimal | None = None,
        filled_exit_qty: Decimal | None = None,
    ) -> None:
        pos.status = "closed"
        pos.exit_reason = reason
        pos.closed_at_utc = now_utc
        if close_price is not None:
            pos.close_price = close_price
        if filled_exit_qty is not None:
            pos.filled_exit_qty = filled_exit_qty
        pos.stop_order_id = None
        pos.stop_price = None
        pos.stop_limit_price = None
        pos.stop_qty = None
        pos.stop_triggered_at_utc = None
        pos.pending_exit_order_id = None
        pos.pending_exit_client_order_id = None
        pos.pending_exit_reason = None
        pos.pending_exit_qty = None
        pos.pending_exit_submitted_at_utc = None
        pos.updated_at_utc = now_utc
        self._persist(now_utc)

    def _record_canceled_id(self, pos: WatchedCryptoPosition, order_id: str) -> None:
        if order_id and order_id not in pos.canceled_order_ids:
            pos.canceled_order_ids.append(order_id)

    def _broker_pos_qty(self, broker_positions: Mapping[str, Mapping[str, Any]], norm_sym: str) -> Decimal:
        row = broker_positions.get(norm_sym)
        if row is None:
            return Decimal("0")
        raw_qty = _to_decimal(row.get("qty", "0"), name="position.qty")
        side = str(row.get("side") or "").lower()
        if side == "short" or raw_qty < 0:
            raise ValueError(f"Unexpected short crypto position detected for {norm_sym}: qty={raw_qty}")
        return raw_qty

    def _cancel_orders_and_confirm(
        self,
        pos: WatchedCryptoPosition,
        orders_to_cancel: Sequence[Mapping[str, Any]],
    ) -> tuple[bool, list[str], dict[str, dict[str, Any]]]:
        """Cancel orders FIRST and poll until every one is confirmed terminal.

        Returns ``(all_terminal, canceled_ids, final_orders_by_id)``.
        """
        ids: list[str] = []
        seen: set[str] = set()
        for order in orders_to_cancel:
            oid = str(order.get("id") or "")
            if oid and oid not in seen:
                seen.add(oid)
                ids.append(oid)
        if not ids:
            return True, [], {}

        # Step A: Issue cancels for every target order (with backoff on network/5xx outages).
        for oid in ids:
            self._call_with_backoff(f"cancel_order:{oid}", self.broker.cancel_order, oid)
            self._record_canceled_id(pos, oid)

        # Step B: Poll broker until every order leaves active state and reports terminal status.
        final_orders: dict[str, dict[str, Any]] = {}
        pending = list(ids)
        for attempt in range(self.config.cancel_poll_attempts):
            still_open_ids: list[str] = []
            open_now = {
                str(o.get("id") or "")
                for o in self._open_orders_by_norm().get(pos.normalized_symbol, [])
                if o.get("id")
            }
            for oid in pending:
                order_obj = self._fetch_order_safe(order_id=oid)
                if order_obj is not None:
                    final_orders[oid] = order_obj
                    status = str(order_obj.get("status") or "").lower()
                    if status in TERMINAL_ORDER_STATUSES:
                        continue
                elif oid not in open_now:
                    # 404 and absent from open orders -> treated as no longer active.
                    continue
                still_open_ids.append(oid)

            pending = still_open_ids
            if not pending:
                return True, ids, final_orders
            if attempt + 1 < self.config.cancel_poll_attempts and self.config.cancel_poll_interval_seconds > 0:
                self._sleep(self.config.cancel_poll_interval_seconds)

        logger.warning(
            "Cancel confirmation timed out for %s; still open=%s",
            pos.symbol,
            pending,
        )
        return False, ids, final_orders

    def _find_active_stop_orders(self, open_orders: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [
            dict(o)
            for o in open_orders
            if str(o.get("side") or "").lower() == "sell"
            and str(o.get("type") or "").lower() in ("stop_limit", "stop")
        ]

    def _submit_order_idempotent(
        self,
        label: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Submit order with exponential backoff and ``client_order_id`` recovery on ambiguity."""
        cid = str(payload["client_order_id"])
        attempts = self.config.max_call_retries + 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return dict(self.broker.submit_order(payload))
            except BrokerRejectError as exc:
                if exc.status == 422 and "client_order_id" in exc.detail.lower():
                    found = self._fetch_order_safe(client_order_id=cid)
                    if found is not None:
                        return found
                raise
            except _TRANSIENT_ERRORS as exc:
                last_exc = exc
                # Before retrying POST, check if the broker already accepted the order.
                try:
                    found = self.broker.get_order_by_client_id(cid)
                except _TRANSIENT_ERRORS:
                    found = None
                if found is not None:
                    logger.info("Recovered order %s after transient error via client_order_id=%s", label, cid)
                    return dict(found)
                if attempt + 1 >= attempts:
                    break
                delay = self._backoff_delay(attempt)
                if delay > 0:
                    self._sleep(delay)
        assert last_exc is not None
        raise BrokerConnectionError(
            f"{label} failed after {attempts} attempts: {type(last_exc).__name__}"
        ) from last_exc

    def _cancel_stop_and_exit(
        self,
        pos: WatchedCryptoPosition,
        open_for_sym: Sequence[Mapping[str, Any]],
        *,
        reason: str,
        race_reason: str,
        now_utc: datetime,
        bid: Decimal | None,
        aggressive: bool,
    ) -> WatcherEvent:
        """Cancel all protective/open sell orders FIRST, detect fill race, then submit exit sell."""
        orders_to_cancel = [
            o for o in open_for_sym if str(o.get("side") or "").lower() == "sell"
        ]
        # Include tracked stop_order_id / pending_exit_order_id defensively if open_orders snapshot lagged.
        tracked_ids = {str(o.get("id") or "") for o in orders_to_cancel if o.get("id")}
        if pos.stop_order_id and pos.stop_order_id not in tracked_ids:
            orders_to_cancel.append({"id": pos.stop_order_id, "side": "sell", "type": "stop_limit"})
            tracked_ids.add(pos.stop_order_id)
        if pos.pending_exit_order_id and pos.pending_exit_order_id not in tracked_ids:
            orders_to_cancel.append({"id": pos.pending_exit_order_id, "side": "sell", "type": "limit"})

        # Step A: Cancel protective stop-limit FIRST and poll until terminal.
        all_canceled, canceled_ids, final_orders = self._cancel_orders_and_confirm(pos, orders_to_cancel)
        if not all_canceled:
            pos.status = "exiting"
            pos.pending_exit_reason = reason
            pos.updated_at_utc = now_utc
            self._persist(now_utc)
            return WatcherEvent(
                symbol=pos.symbol,
                action="cancel_pending",
                reason=reason,
                canceled_order_ids=tuple(canceled_ids),
                detail="protective stop-limit cancel not yet confirmed; delaying exit sell",
            )

        # Check if the protective stop-limit filled while canceling (fill race guard).
        stop_filled_order: dict[str, Any] | None = None
        if pos.stop_order_id and pos.stop_order_id in final_orders:
            candidate = final_orders[pos.stop_order_id]
            if str(candidate.get("status") or "").lower() == "filled":
                stop_filled_order = candidate
        if stop_filled_order is None:
            for obj in final_orders.values():
                if (
                    str(obj.get("type") or "").lower() in ("stop_limit", "stop")
                    and str(obj.get("status") or "").lower() == "filled"
                ):
                    stop_filled_order = obj
                    break

        # Re-read broker position AFTER cancel confirms to get exact remaining quantity.
        fresh_positions = self._positions_by_norm()
        remaining_qty = self._broker_pos_qty(fresh_positions, pos.normalized_symbol)

        if stop_filled_order is not None and remaining_qty <= self.config.qty_tolerance:
            fill_px = _order_avg_price(stop_filled_order)
            fill_qty = _order_filled_qty(stop_filled_order) or pos.qty
            self._mark_closed(
                pos,
                reason=race_reason,
                now_utc=now_utc,
                close_price=fill_px,
                filled_exit_qty=fill_qty,
            )
            logger.info(
                "Protective stop already filled during %s cancel race for %s; zero duplicate sell sent",
                reason,
                pos.symbol,
            )
            return WatcherEvent(
                symbol=pos.symbol,
                action="closed_fill_race",
                reason=race_reason,
                order_id=str(stop_filled_order.get("id") or "") or None,
                qty=fill_qty,
                price=fill_px,
                canceled_order_ids=tuple(canceled_ids),
            )

        if remaining_qty <= self.config.qty_tolerance:
            any_filled = next(
                (o for o in final_orders.values() if str(o.get("status") or "").lower() == "filled"),
                None,
            )
            self._mark_closed(
                pos,
                reason=race_reason if canceled_ids else "position_closed_externally",
                now_utc=now_utc,
                close_price=_order_avg_price(any_filled),
                filled_exit_qty=_order_filled_qty(any_filled) or None,
            )
            return WatcherEvent(
                symbol=pos.symbol,
                action="closed_already_flat",
                reason=pos.exit_reason or "already_flat",
                price=pos.close_price,
                qty=pos.filled_exit_qty,
                canceled_order_ids=tuple(canceled_ids),
            )

        # Clear canceled stop state now that broker confirmed it is dead and position remains open.
        pos.stop_order_id = None
        pos.stop_price = None
        pos.stop_limit_price = None
        pos.stop_qty = None
        pos.stop_triggered_at_utc = None

        self._ensure_asset_increments(pos)
        sell_qty = round_crypto_qty(remaining_qty, pos.min_trade_increment)
        if sell_qty <= 0:
            self._persist(now_utc)
            return WatcherEvent(
                symbol=pos.symbol,
                action="exit_skipped",
                reason="qty_rounds_to_zero",
                canceled_order_ids=tuple(canceled_ids),
            )

        pos.qty = sell_qty
        order_type = self.config.fallback_order_type if aggressive else self.config.exit_order_type
        buf_pct = self.config.fallback_limit_buffer_pct if aggressive else self.config.tp_limit_buffer_pct
        if bid is None or bid <= 0:
            order_type = "market"

        pos.exit_seq += 1
        exit_cid = make_client_order_id(
            "exit",
            pos.symbol,
            pos.exit_seq,
            tag=reason,
            trade_key=pos.opened_at_utc.isoformat(),
        )
        payload: dict[str, Any] = {
            "symbol": pos.symbol,
            "qty": _format_decimal(sell_qty),
            "side": "sell",
            "time_in_force": "day" if pos.asset_class == "us_equity" else "gtc",
            "client_order_id": exit_cid,
        }
        limit_px: Decimal | None = None
        if order_type == "market":
            payload["type"] = "market"
        else:
            assert bid is not None
            limit_px = compute_marketable_sell_limit(bid, buf_pct, pos.price_increment)
            payload["type"] = "limit"
            payload["limit_price"] = _format_decimal(limit_px)

        # Persist intent BEFORE POST so crash/restart recovers via client_order_id without duplicate sells.
        pos.status = "exiting"
        pos.pending_exit_client_order_id = exit_cid
        pos.pending_exit_order_id = None
        pos.pending_exit_reason = reason
        pos.pending_exit_qty = sell_qty
        pos.pending_exit_submitted_at_utc = now_utc
        pos.updated_at_utc = now_utc
        self._persist(now_utc)

        broker_order = self._submit_order_idempotent(f"submit_exit:{pos.symbol}:{reason}", payload)
        oid = str(broker_order.get("id") or "") or None
        pos.pending_exit_order_id = oid
        if str(broker_order.get("status") or "").lower() == "filled":
            fill_px = _order_avg_price(broker_order) or limit_px or bid
            fill_qty = _order_filled_qty(broker_order) or sell_qty
            self._mark_closed(
                pos,
                reason=reason,
                now_utc=now_utc,
                close_price=fill_px,
                filled_exit_qty=fill_qty,
            )
            return WatcherEvent(
                symbol=pos.symbol,
                action="exited",
                reason=reason,
                order_id=oid,
                client_order_id=exit_cid,
                qty=fill_qty,
                price=fill_px,
                canceled_order_ids=tuple(canceled_ids),
            )

        pos.updated_at_utc = now_utc
        self._persist(now_utc)
        return WatcherEvent(
            symbol=pos.symbol,
            action="exit_submitted",
            reason=reason,
            order_id=oid,
            client_order_id=exit_cid,
            qty=sell_qty,
            price=limit_px if limit_px is not None else bid,
            canceled_order_ids=tuple(canceled_ids),
        )

    def _arm_protective_stop(
        self,
        pos: WatchedCryptoPosition,
        live_qty: Decimal,
        existing_stops: Sequence[Mapping[str, Any]],
        *,
        now_utc: datetime,
    ) -> WatcherEvent:
        """Ensure exactly one matching protective ``stop_limit`` sell order is active at Alpaca."""
        self._ensure_asset_increments(pos)
        stop_qty = round_crypto_qty(live_qty, pos.min_trade_increment)
        if stop_qty <= 0:
            return WatcherEvent(symbol=pos.symbol, action="stop_skipped", reason="qty_rounds_to_zero")
        stop_px, limit_px = compute_stop_limit_prices(
            pos.stop_loss_price,
            self.config.stop_limit_buffer_pct,
            pos.price_increment,
        )
        step = _price_step(stop_px, pos.price_increment)

        # Keep matching active stop-limit without churn.
        keep: Mapping[str, Any] | None = None
        for order in existing_stops:
            if str(order.get("type") or "").lower() != "stop_limit":
                continue
            o_qty = _opt_decimal(order.get("qty"), name="order.qty") or Decimal("0")
            o_filled = _order_filled_qty(order)
            o_rem = o_qty - o_filled
            o_stop = _opt_decimal(order.get("stop_price"), name="order.stop_price")
            if (
                o_stop is not None
                and abs(o_rem - stop_qty) <= self.config.qty_tolerance
                and abs(o_stop - stop_px) <= step
            ):
                keep = order
                break

        extras = [o for o in existing_stops if o is not keep]
        canceled_ids: list[str] = []
        if extras:
            all_ok, canceled_ids, final_orders = self._cancel_orders_and_confirm(pos, extras)
            if not all_ok:
                return WatcherEvent(
                    symbol=pos.symbol,
                    action="cancel_pending",
                    reason="replace_stop_wait",
                    canceled_order_ids=tuple(canceled_ids),
                )
            # Guard against fill race while replacing an outdated stop.
            fresh_qty = self._broker_pos_qty(self._positions_by_norm(), pos.normalized_symbol)
            if fresh_qty <= self.config.qty_tolerance:
                filled_stop = next(
                    (o for o in final_orders.values() if str(o.get("status") or "").lower() == "filled"),
                    None,
                )
                self._mark_closed(
                    pos,
                    reason="stop_limit_filled" if filled_stop else "position_closed_externally",
                    now_utc=now_utc,
                    close_price=_order_avg_price(filled_stop),
                    filled_exit_qty=_order_filled_qty(filled_stop) or None,
                )
                return WatcherEvent(
                    symbol=pos.symbol,
                    action="closed_fill_race",
                    reason=pos.exit_reason or "stop_limit_filled",
                    canceled_order_ids=tuple(canceled_ids),
                )
            stop_qty = round_crypto_qty(fresh_qty, pos.min_trade_increment)
            if keep is not None and abs((_opt_decimal(keep.get("qty")) or Decimal("0")) - _order_filled_qty(keep) - stop_qty) > self.config.qty_tolerance:
                ok2, c2, _ = self._cancel_orders_and_confirm(pos, [keep])
                canceled_ids.extend(c2)
                if not ok2:
                    return WatcherEvent(
                        symbol=pos.symbol,
                        action="cancel_pending",
                        reason="replace_stop_qty_mismatch",
                        canceled_order_ids=tuple(canceled_ids),
                    )
                keep = None

        if keep is not None:
            pos.status = "active"
            pos.qty = stop_qty
            pos.stop_order_id = str(keep.get("id") or "") or None
            pos.stop_client_order_id = str(keep.get("client_order_id") or "") or pos.stop_client_order_id
            pos.stop_price = _opt_decimal(keep.get("stop_price"), name="stop_price") or stop_px
            pos.stop_limit_price = _opt_decimal(keep.get("limit_price"), name="limit_price") or limit_px
            pos.stop_qty = stop_qty
            pos.updated_at_utc = now_utc
            self._persist(now_utc)
            return WatcherEvent(
                symbol=pos.symbol,
                action="stop_active",
                reason="already_armed",
                order_id=pos.stop_order_id,
                client_order_id=pos.stop_client_order_id,
                qty=pos.stop_qty,
                price=pos.stop_price,
                canceled_order_ids=tuple(canceled_ids),
            )

        # Arm new protective GTC stop_limit sell order at Alpaca.
        pos.stop_seq += 1
        stop_cid = make_client_order_id(
            "stop",
            pos.symbol,
            pos.stop_seq,
            tag="protect",
            trade_key=pos.opened_at_utc.isoformat(),
        )
        payload = {
            "symbol": pos.symbol,
            "qty": _format_decimal(stop_qty),
            "side": "sell",
            "type": "stop_limit",
            "time_in_force": "gtc",
            "stop_price": _format_decimal(stop_px),
            "limit_price": _format_decimal(limit_px),
            "client_order_id": stop_cid,
        }
        pos.status = "arming_stop"
        pos.qty = stop_qty
        pos.stop_client_order_id = stop_cid
        pos.stop_order_id = None
        pos.stop_price = stop_px
        pos.stop_limit_price = limit_px
        pos.stop_qty = stop_qty
        pos.updated_at_utc = now_utc
        self._persist(now_utc)

        broker_order = self._submit_order_idempotent(f"arm_stop:{pos.symbol}", payload)
        oid = str(broker_order.get("id") or "") or None
        status = str(broker_order.get("status") or "").lower()
        if status == "filled":
            self._mark_closed(
                pos,
                reason="stop_limit_filled",
                now_utc=now_utc,
                close_price=_order_avg_price(broker_order),
                filled_exit_qty=_order_filled_qty(broker_order) or stop_qty,
            )
            return WatcherEvent(
                symbol=pos.symbol,
                action="closed_stop_filled",
                reason="stop_limit_filled",
                order_id=oid,
                client_order_id=stop_cid,
                qty=stop_qty,
                price=_order_avg_price(broker_order),
                canceled_order_ids=tuple(canceled_ids),
            )

        pos.status = "active"
        pos.stop_order_id = oid
        pos.updated_at_utc = now_utc
        self._persist(now_utc)
        return WatcherEvent(
            symbol=pos.symbol,
            action="stop_armed",
            reason="protective_stop_missing",
            order_id=oid,
            client_order_id=stop_cid,
            qty=stop_qty,
            price=stop_px,
            canceled_order_ids=tuple(canceled_ids),
            detail=f"limit={_format_decimal(limit_px)}",
        )

    def _reconcile_pending_exit(
        self,
        pos: WatchedCryptoPosition,
        live_qty: Decimal,
        open_for_sym: Sequence[Mapping[str, Any]],
        quotes: Mapping[str, Mapping[str, Any]],
        *,
        now_utc: datetime,
    ) -> WatcherEvent | None:
        """Check status of an in-flight exit order; return event if handled, else None to resume."""
        exit_order = self._fetch_order_safe(
            order_id=pos.pending_exit_order_id,
            client_order_id=pos.pending_exit_client_order_id,
        )
        if exit_order is not None:
            status = str(exit_order.get("status") or "").lower()
            pos.pending_exit_order_id = str(exit_order.get("id") or "") or pos.pending_exit_order_id
            if status == "filled" or live_qty <= self.config.qty_tolerance:
                reason = pos.pending_exit_reason or "exit_filled"
                fill_px = _order_avg_price(exit_order)
                fill_qty = _order_filled_qty(exit_order) or pos.pending_exit_qty or pos.qty
                self._mark_closed(
                    pos,
                    reason=reason,
                    now_utc=now_utc,
                    close_price=fill_px,
                    filled_exit_qty=fill_qty,
                )
                return WatcherEvent(
                    symbol=pos.symbol,
                    action="exited",
                    reason=reason,
                    order_id=str(exit_order.get("id") or "") or None,
                    client_order_id=pos.pending_exit_client_order_id,
                    qty=fill_qty,
                    price=fill_px,
                )
            if status in TERMINAL_ORDER_STATUSES:
                # Exit order was canceled/expired/rejected while position still open -> resume cleanly.
                pos.pending_exit_order_id = None
                pos.pending_exit_client_order_id = None
                pos.pending_exit_qty = None
                pos.pending_exit_submitted_at_utc = None
                pos.status = "active"
                pos.updated_at_utc = now_utc
                self._persist(now_utc)
                return None

            # Still working: check timeout so a stale limit exit never leaves the position exposed.
            submitted_at = pos.pending_exit_submitted_at_utc
            if (
                submitted_at is not None
                and (now_utc - submitted_at).total_seconds() >= self.config.exit_order_timeout_seconds
            ):
                bid = self._extract_bid(quotes, pos)
                return self._cancel_stop_and_exit(
                    pos,
                    open_for_sym,
                    reason=pos.pending_exit_reason or "exit_reprice",
                    race_reason="exit_filled_during_reprice",
                    now_utc=now_utc,
                    bid=bid,
                    aggressive=True,
                )
            pos.updated_at_utc = now_utc
            self._persist(now_utc)
            return WatcherEvent(
                symbol=pos.symbol,
                action="exit_pending",
                reason=pos.pending_exit_reason or "awaiting_fill",
                order_id=pos.pending_exit_order_id,
                client_order_id=pos.pending_exit_client_order_id,
                qty=live_qty,
            )

        # Broker has no record of pending exit order yet: if already flat, close; else resume cleanly.
        if live_qty <= self.config.qty_tolerance:
            self._mark_closed(
                pos,
                reason=pos.pending_exit_reason or "position_closed_externally",
                now_utc=now_utc,
            )
            return WatcherEvent(symbol=pos.symbol, action="closed_already_flat", reason=pos.exit_reason or "flat")

        pos.pending_exit_order_id = None
        pos.pending_exit_client_order_id = None
        pos.pending_exit_qty = None
        pos.pending_exit_submitted_at_utc = None
        pos.status = "active"
        pos.updated_at_utc = now_utc
        self._persist(now_utc)
        return None

    def _step_position(
        self,
        pos: WatchedCryptoPosition,
        broker_positions: Mapping[str, Mapping[str, Any]],
        open_orders_map: Mapping[str, list[dict[str, Any]]],
        quotes: Mapping[str, Mapping[str, Any]],
        *,
        now_utc: datetime,
    ) -> WatcherEvent:
        norm = pos.normalized_symbol
        open_for_sym = open_orders_map.get(norm, [])
        live_qty = self._broker_pos_qty(broker_positions, norm)

        # 1A. Recover / monitor any previously submitted exit order first (prevents duplicate sells).
        if pos.pending_exit_order_id or pos.pending_exit_client_order_id:
            event = self._reconcile_pending_exit(pos, live_qty, open_for_sym, quotes, now_utc=now_utc)
            if event is not None:
                return event

        # 1B. If broker position is already flat, reconcile stop fill & clean up any orphan sell orders.
        if live_qty <= self.config.qty_tolerance:
            stop_order = self._fetch_order_safe(
                order_id=pos.stop_order_id,
                client_order_id=pos.stop_client_order_id,
            )
            if open_for_sym:
                orphans = [o for o in open_for_sym if str(o.get("side") or "").lower() == "sell"]
                if orphans:
                    self._cancel_orders_and_confirm(pos, orphans)
            if stop_order is not None and str(stop_order.get("status") or "").lower() == "filled":
                self._mark_closed(
                    pos,
                    reason="stop_limit_filled",
                    now_utc=now_utc,
                    close_price=_order_avg_price(stop_order),
                    filled_exit_qty=_order_filled_qty(stop_order) or pos.qty,
                )
                return WatcherEvent(
                    symbol=pos.symbol,
                    action="closed_stop_filled",
                    reason="stop_limit_filled",
                    order_id=str(stop_order.get("id") or "") or None,
                    qty=pos.filled_exit_qty,
                    price=pos.close_price,
                )
            self._mark_closed(pos, reason="position_closed_externally", now_utc=now_utc)
            return WatcherEvent(symbol=pos.symbol, action="closed_already_flat", reason="position_closed_externally")

        # 1C. Recover any pending "arming_stop" order created just before a crash.
        existing_stops = self._find_active_stop_orders(open_for_sym)
        if not existing_stops and (pos.status == "arming_stop" or pos.stop_client_order_id) and not pos.stop_order_id:
            recovered = self._fetch_order_safe(client_order_id=pos.stop_client_order_id)
            if recovered is not None:
                r_status = str(recovered.get("status") or "").lower()
                if r_status not in TERMINAL_ORDER_STATUSES:
                    existing_stops = [recovered]
                    pos.stop_order_id = str(recovered.get("id") or "") or None
                    pos.status = "active"
                    pos.updated_at_utc = now_utc
                    self._persist(now_utc)
        if pos.stop_order_id and not any(str(o.get("id") or "") == pos.stop_order_id for o in existing_stops):
            old_stop = self._fetch_order_safe(order_id=pos.stop_order_id)
            if old_stop is not None and str(old_stop.get("status") or "").lower() in TERMINAL_ORDER_STATUSES:
                pos.stop_order_id = None
                pos.stop_price = None
                pos.stop_limit_price = None
                pos.stop_qty = None
                pos.updated_at_utc = now_utc
                self._persist(now_utc)

        # Keep local qty aligned with exact broker balance (accounts for fees / partial fills).
        pos.qty = live_qty
        if pos.asset_class == "us_equity" and not _is_xnys_open(now_utc):
            pos.status = "active"
            pos.updated_at_utc = now_utc
            self._persist(now_utc)
            return WatcherEvent(
                symbol=pos.symbol,
                action="market_closed_wait",
                reason="xnys_closed",
                qty=live_qty,
                price=pos.stop_loss_price,
            )
        bid = self._extract_bid(quotes, pos)

        # 2. Day-14 calendar exit (cancel protective stop-limit FIRST, then close).
        if now_utc >= pos.day14_exit_utc:
            return self._cancel_stop_and_exit(
                pos,
                open_for_sym,
                reason="day14_exit",
                race_reason="day14_stop_filled_race",
                now_utc=now_utc,
                bid=bid,
                aggressive=True,
            )

        # 3. Take-profit trigger (cancel protective stop-limit FIRST, then sell).
        if bid is not None and bid >= pos.take_profit_price:
            return self._cancel_stop_and_exit(
                pos,
                open_for_sym,
                reason="take_profit",
                race_reason="take_profit_stop_filled_race",
                now_utc=now_utc,
                bid=bid,
                aggressive=False,
            )

        # 4. Triggered-but-unfilled stop-limit recovery (fast drop gapped past limit_price).
        if bid is not None and bid < pos.stop_loss_price:
            if not existing_stops:
                # Position is unarmed and already below stop -> exit aggressively immediately.
                return self._cancel_stop_and_exit(
                    pos,
                    open_for_sym,
                    reason="stop_fallback_exit",
                    race_reason="stop_fallback_filled_race",
                    now_utc=now_utc,
                    bid=bid,
                    aggressive=True,
                )
            if pos.stop_triggered_at_utc is None:
                pos.stop_triggered_at_utc = now_utc
                pos.updated_at_utc = now_utc
                self._persist(now_utc)
            elapsed = (now_utc - pos.stop_triggered_at_utc).total_seconds()
            if elapsed >= self.config.stop_grace_seconds:
                return self._cancel_stop_and_exit(
                    pos,
                    open_for_sym,
                    reason="stop_fallback_exit",
                    race_reason="stop_fallback_filled_race",
                    now_utc=now_utc,
                    bid=bid,
                    aggressive=True,
                )
            return WatcherEvent(
                symbol=pos.symbol,
                action="stop_grace_wait",
                reason="stop_triggered_unfilled",
                order_id=str(existing_stops[0].get("id") or "") or pos.stop_order_id,
                price=bid,
                detail=f"elapsed={elapsed:.2f}s grace={self.config.stop_grace_seconds:.2f}s",
            )

        if bid is not None and bid >= pos.stop_loss_price and pos.stop_triggered_at_utc is not None:
            pos.stop_triggered_at_utc = None
            pos.updated_at_utc = now_utc
            self._persist(now_utc)

        # Unarmed and sitting right on stop level -> exit immediately rather than arming a crossed stop.
        if bid is not None and bid <= pos.stop_loss_price and not existing_stops:
            return self._cancel_stop_and_exit(
                pos,
                open_for_sym,
                reason="stop_fallback_exit",
                race_reason="stop_fallback_filled_race",
                now_utc=now_utc,
                bid=bid,
                aggressive=True,
            )

        # 5. Normal state: guarantee a matching protective GTC stop_limit is armed at Alpaca
        # (fractional sub-share us_equity uses intraday watcher quote polling instead of stop_limit).
        if pos.asset_class == "us_equity":
            pos.status = "active"
            pos.updated_at_utc = now_utc
            self._persist(now_utc)
            return WatcherEvent(
                symbol=pos.symbol,
                action="polled_stop_active",
                reason="fractional_equity_polled",
                qty=live_qty,
                price=pos.stop_loss_price,
            )
        return self._arm_protective_stop(pos, live_qty, existing_stops, now_utc=now_utc)

    def step(self, now_utc: datetime | None = None) -> WatcherCycleResult:
        """Run one complete reconciliation, protection, and exit evaluation cycle."""
        now = _ensure_utc_datetime(now_utc or datetime.now(UTC))
        active_positions = [p for p in self.positions.values() if p.status != "closed"]
        closed_count = sum(1 for p in self.positions.values() if p.status == "closed")
        if not active_positions:
            self._consecutive_errors = 0
            return WatcherCycleResult(
                timestamp_utc=now,
                status="idle",
                active_count=0,
                closed_count=closed_count,
            )

        try:
            # Always confirm paper account prefix (PA...) before taking any action.
            self._verify_paper_account()
            broker_positions = self._positions_by_norm()
            open_orders_map = self._open_orders_by_norm()
            active_symbols = [p.symbol for p in active_positions]
            quotes: dict[str, dict[str, Any]] = {}
            try:
                quotes = self._fetch_quotes_for(active_symbols)
            except BrokerConnectionError as exc:
                # If all active positions are due for Day-14 close we can still close with market orders;
                # otherwise let retry logic kick in cleanly so TP/SL checks aren't skipped silently.
                if all(now >= p.day14_exit_utc for p in active_positions):
                    logger.warning("Quotes unavailable on Day-14 exit (%s); proceeding with market close", exc)
                else:
                    raise

            events: list[WatcherEvent] = []
            for pos in active_positions:
                event = self._step_position(pos, broker_positions, open_orders_map, quotes, now_utc=now)
                events.append(event)

            self._consecutive_errors = 0
            return WatcherCycleResult(
                timestamp_utc=now,
                status="ok",
                events=tuple(events),
                active_count=sum(1 for p in self.positions.values() if p.status != "closed"),
                closed_count=sum(1 for p in self.positions.values() if p.status == "closed"),
            )
        except PaperLockError:
            raise
        except _TRANSIENT_ERRORS as exc:
            self._consecutive_errors += 1
            delay = self._backoff_delay(self._consecutive_errors - 1)
            self._persist(now)
            logger.warning(
                "Watcher cycle hit transient error (#%d): %s; next retry in %.2fs",
                self._consecutive_errors,
                type(exc).__name__,
                delay,
            )
            return WatcherCycleResult(
                timestamp_utc=now,
                status="retrying",
                active_count=sum(1 for p in self.positions.values() if p.status != "closed"),
                closed_count=sum(1 for p in self.positions.values() if p.status == "closed"),
                retry_delay_seconds=delay,
                error=str(exc),
            )

    def run_forever(
        self,
        *,
        max_cycles: int | None = None,
        stop_event: threading.Event | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> list[WatcherCycleResult]:
        """Run the 24/7 watcher loop with exponential backoff on disconnects."""
        results: list[WatcherCycleResult] = []
        cycles = 0
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            res = self.step(now_utc=clock())
            results.append(res)
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                break
            delay = res.retry_delay_seconds if res.status == "retrying" else self.config.poll_interval_seconds
            if stop_event is not None:
                if stop_event.wait(delay):
                    break
            elif delay > 0:
                self._sleep(delay)
        return results


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running the 24/7 Alpaca paper crypto exit watcher."""
    parser = argparse.ArgumentParser(description="Portfolio Manager v2 24/7 Alpaca paper crypto exit watcher")
    parser.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_TRADE_LEDGER_PATH)
    parser.add_argument("--rules-path", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--stop-buffer-pct", type=str, default="0.0075")
    parser.add_argument("--stop-grace-seconds", type=float, default=15.0)
    parser.add_argument("--once", action="store_true", help="Run one reconciliation/watch cycle and exit")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = WatcherConfig(
        stop_limit_buffer_pct=_to_decimal(args.stop_buffer_pct, name="stop_buffer_pct"),
        stop_grace_seconds=args.stop_grace_seconds,
        poll_interval_seconds=args.poll_seconds,
    )
    with AlpacaPaperCryptoClient.from_env() as client:
        watcher = CryptoExitWatcher(
            client,
            config=cfg,
            state_path=args.state_path,
            rules_path=args.rules_path,
        )
        watcher.sync_from_trade_ledger(args.ledger_path)
        if args.once:
            res = watcher.step()
            logger.info("Watcher single cycle finished: status=%s events=%d", res.status, len(res.events))
            return 0 if res.status != "retrying" else 1
        watcher.run_forever()
    return 0


__all__ = [
    "ALPACA_DATA_BASE_URL",
    "ALPACA_PAPER_BASE_URL",
    "DEFAULT_RULES_PATH",
    "DEFAULT_STATE_PATH",
    "DEFAULT_TRADE_LEDGER_PATH",
    "TERMINAL_ORDER_STATUSES",
    "AlpacaPaperCryptoClient",
    "BrokerConnectionError",
    "BrokerRejectError",
    "CryptoBrokerProtocol",
    "CryptoExitWatcher",
    "PaperLockError",
    "WatchedCryptoPosition",
    "WatcherConfig",
    "WatcherCycleResult",
    "WatcherEvent",
    "WatcherStateStore",
    "compute_marketable_sell_limit",
    "compute_stop_limit_prices",
    "format_crypto_api_symbol",
    "main",
    "normalize_symbol",
    "round_crypto_price",
    "round_crypto_qty",
    "validate_paper_account",
    "validate_paper_key_id",
    "validate_paper_url",
    "validate_rules_paper_lock",
]

if __name__ == "__main__":
    raise SystemExit(main())
