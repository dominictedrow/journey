"""Alpaca paper-only order executor, shorting guards, bracket orders, and Day-14 close (Task S3).

Hard paper lock:
- ``ALPACA_PAPER_BASE_URL`` is hard-coded to ``"https://paper-api.alpaca.markets"``.
- Any URL containing ``"api.alpaca.markets"`` without ``"paper-"`` (or any host other than
  ``paper-api.alpaca.markets``) is rejected unconditionally.
- API key ID must start with ``"PK"``; account number returned by broker must start with ``"PA"``.
- Live trading is unreachable in code. API keys and secrets are never logged or printed.

Trading rules enforced from ``configs/rules.yaml``:
- Equities: long or short bracket orders (``order_class="bracket"``, limit entry + take profit +
  stop loss, Decimal tick-rounded, idempotent ``client_order_id``).
- Shorts require account equity >= ``$2,000``, asset ``tradable=True``, ``shortable=True``,
  ``easy_to_borrow=True``, and single-short notional <= ``3%`` of account equity.
- Crypto: long-only limit entries (any short attempt is rejected immediately). Protective exit
  levels and Day-14 deadline are persisted for S4 (``src/live/watcher.py``) to manage.
- Repeat-pick guard skips opening if a position or pending opening order already exists.
- Ranker vs O1 direction disagreement and locked alt coins are skipped/rejected when supplied.
- Day-14 close uses ``contracts.calendar.get_xnys()``: stocks roll back to the last XNYS session
  strictly before Day 14 when Day 14 falls on a weekend or holiday (early-close aware); crypto
  closes on exact Day 14 UTC. All leftover exit/TP/SL orders for the symbol are canceled and
  confirmed terminal BEFORE submitting the closing order.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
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

ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
_PAPER_HOST = "paper-api.alpaca.markets"
_REQUIRED_KEY_PREFIX = "PK"
_REQUIRED_ACCOUNT_PREFIX = "PA"

DEFAULT_RULES_PATH = CONFIGS_DIR / "rules.yaml"
DEFAULT_LEDGER_PATH = DATA_DIR / "live" / "open_trades.json"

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
ACTIVE_LEDGER_STATUSES: frozenset[str] = frozenset(
    {
        "submitting",
        "submitted",
        "open",
        "closing",
        "cancel_pending",
    }
)
_ROUNDING_MODES: dict[str, str] = {
    "buy_limit": ROUND_DOWN,
    "stop_limit_limit": ROUND_DOWN,
    "buy_stop": ROUND_DOWN,
    "sell_limit": ROUND_UP,
    "sell_stop": ROUND_UP,
}
_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_BULLISH_TOKENS: frozenset[str] = frozenset({"long", "buy", "bullish", "up"})
_BEARISH_TOKENS: frozenset[str] = frozenset({"short", "sell", "bearish", "down"})
_NEUTRAL_TOKENS: frozenset[str] = frozenset({"neutral", "flat", "none"})


class PaperLockError(ValueError):
    """Raised whenever a non-paper URL, key ID, account number, or config is detected."""


class BrokerRejectError(RuntimeError):
    """Non-retryable 4xx order or API rejection from the broker."""

    def __init__(self, status: int, detail: str = "") -> None:
        super().__init__(f"Broker rejected request (HTTP {status})" + (f": {detail}" if detail else ""))
        self.status = status
        self.detail = detail


class BrokerConnectionError(RuntimeError):
    """Network, timeout, or repeated 5xx failure communicating with the broker."""


def validate_paper_url(url: str) -> str:
    """Strictly validate that ``url`` targets Alpaca's paper endpoint only."""
    if not isinstance(url, str) or not url.strip():
        raise PaperLockError("Alpaca base URL must be a non-empty paper URL")
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if "api.alpaca.markets" in cleaned.lower() and "paper-" not in cleaned.lower():
        raise PaperLockError("Live Alpaca URL is strictly forbidden; paper-api.alpaca.markets only")
    if parsed.scheme != "https" or host != _PAPER_HOST:
        raise PaperLockError(
            f"Refusing non-paper broker URL host={host!r}; only https://{_PAPER_HOST} is allowed"
        )
    if parsed.port not in (None, 443) or parsed.username is not None or parsed.password is not None:
        raise PaperLockError("Unexpected port or embedded credentials in broker URL")
    return cleaned


def validate_paper_key_id(key_id: str) -> str:
    """Ensure Alpaca API key ID is non-empty and starts with ``PK`` without leaking it."""
    if not isinstance(key_id, str) or not key_id.strip():
        raise PaperLockError("Alpaca API key ID is missing")
    cleaned = key_id.strip()
    if not cleaned.startswith(_REQUIRED_KEY_PREFIX):
        raise PaperLockError(f"Alpaca API key ID must start with '{_REQUIRED_KEY_PREFIX}' (paper keys only)")
    return cleaned


def validate_paper_account(account: Mapping[str, Any]) -> dict[str, Any]:
    """Verify broker account metadata represents an Alpaca paper account (``PA...``)."""
    if not isinstance(account, Mapping):
        raise PaperLockError("Invalid account payload returned by broker")
    acct_num = str(account.get("account_number") or "").strip()
    if not acct_num.startswith(_REQUIRED_ACCOUNT_PREFIX):
        raise PaperLockError(
            f"Refusing to trade: broker account_number must start with '{_REQUIRED_ACCOUNT_PREFIX}'"
        )
    return dict(account)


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


def _format_decimal(value: Decimal) -> str:
    """Format Decimal without scientific notation or unnecessary trailing noise."""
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


def normalize_symbol(symbol: str) -> str:
    """Normalize stock/crypto symbol for cross-endpoint comparison (``BTC/USD`` -> ``BTCUSD``)."""
    return symbol.strip().upper().replace("/", "")


def is_crypto_symbol(
    symbol: str,
    asset_info: Mapping[str, Any] | None = None,
    explicit_class: str | None = None,
) -> bool:
    """Identify crypto symbols without misclassifying tickers such as equity ETF ``USD``."""
    if explicit_class is not None:
        norm_cls = explicit_class.strip().lower()
        if norm_cls == "crypto":
            return True
        if norm_cls in ("us_equity", "equity", "stock"):
            return "/" in symbol
    if "/" in symbol:
        return True
    if asset_info is not None:
        return str(asset_info.get("class") or "").strip().lower() == "crypto"
    return False


def _order_api_symbol(symbol: str, *, asset_class: str) -> str:
    """Format symbol for Alpaca ``/v2/orders`` (preserving ``BASE/USD`` slash for crypto)."""
    cleaned = symbol.strip().upper()
    if asset_class == "crypto" and "/" not in cleaned and cleaned.endswith("USD") and len(cleaned) > 3:
        return f"{cleaned[:-3]}/USD"
    return cleaned


def _tick_size(
    price: Decimal,
    asset_class: str,
    price_increment: Decimal | None = None,
) -> Decimal:
    if asset_class == "crypto":
        if price_increment is not None and price_increment > 0:
            return price_increment
        return Decimal("0.01") if price >= Decimal("1") else Decimal("0.0001")
    return Decimal("0.01") if price >= Decimal("1") else Decimal("0.0001")


def round_price_for_role(
    price: Decimal | int | float | str,
    role: str,
    asset_class: str = "us_equity",
    price_increment: Decimal | int | float | str | None = None,
) -> Decimal:
    """Quantize a price to the valid tick using directional Decimal rounding.

    Roles:
      - ``buy_limit`` / ``buy_stop`` / ``stop_limit_limit``: ``ROUND_DOWN``
      - ``sell_limit`` / ``sell_stop``: ``ROUND_UP``
    """
    if role not in _ROUNDING_MODES:
        raise ValueError(f"Unsupported rounding role: {role!r}")
    px = _to_decimal(price, name=role)
    if px <= 0:
        raise ValueError(f"{role} price must be > 0, got {px}")
    inc = _to_decimal(price_increment, name="price_increment") if price_increment is not None else None
    step = _tick_size(px, asset_class, inc)
    return ((px / step).to_integral_value(rounding=_ROUNDING_MODES[role]) * step).quantize(step)


def round_qty(
    qty: Decimal | int | float | str,
    asset_class: str = "us_equity",
    min_trade_increment: Decimal | int | float | str | None = None,
    *,
    allow_fractional_equity: bool = False,
) -> Decimal:
    """Round quantity down to valid broker precision (whole shares >=1, or fractional <1 when enabled)."""
    raw = _to_decimal(qty, name="qty")
    if raw <= 0:
        return Decimal("0")
    if asset_class != "crypto":
        if raw >= Decimal("1") or not allow_fractional_equity:
            return raw.to_integral_value(rounding=ROUND_DOWN)
        return raw.quantize(Decimal("0.000000001"), rounding=ROUND_DOWN)
    if min_trade_increment is not None:
        inc = _to_decimal(min_trade_increment, name="min_trade_increment")
        if inc <= 0:
            raise ValueError(f"min_trade_increment must be > 0, got {inc}")
        return ((raw / inc).to_integral_value(rounding=ROUND_DOWN) * inc).quantize(inc)
    return raw.quantize(Decimal("0.00000001"), rounding=ROUND_DOWN)


def compute_day14_deadline(
    entry_time_utc: datetime | pd.Timestamp | str,
    *,
    asset_class: str = "us_equity",
    max_calendar_days: int = 14,
) -> datetime:
    """Compute exact UTC Day-14 close deadline.

    - Stocks (``us_equity``): ``entry_ny_date + max_calendar_days``. If that date is a weekend or
      XNYS holiday, roll back to the last XNYS session strictly before it and use that session's
      close UTC timestamp (early-close and DST aware).
    - Crypto (``crypto``): exact ``entry_time_utc + timedelta(days=max_calendar_days)`` in UTC.
    """
    if max_calendar_days <= 0:
        raise ValueError(f"max_calendar_days must be > 0, got {max_calendar_days}")
    entry_utc = _ensure_utc_datetime(entry_time_utc)
    if asset_class == "crypto":
        return entry_utc + timedelta(days=max_calendar_days)

    cal = get_xnys()
    entry_ny_day = pd.Timestamp(entry_utc).tz_convert("America/New_York").normalize().tz_localize(None)
    target_day = entry_ny_day + pd.Timedelta(days=max_calendar_days)
    if target_day < cal.first_session or target_day > cal.last_session:
        raise ValueError(f"Target Day-14 date {target_day.date()} outside XNYS calendar range")
    if cal.is_session(target_day):
        exit_session = target_day
    else:
        exit_session = cal.date_to_session(target_day, direction="previous")
    return pd.Timestamp(cal.session_close(exit_session)).tz_convert("UTC").to_pydatetime()


def make_client_order_id(
    prefix: str,
    symbol: str,
    side: str,
    *,
    tag: str,
    fingerprint_parts: Sequence[object] = (),
) -> str:
    """Create a deterministic, Alpaca-safe (<=128 char) ``client_order_id`` for idempotent retries."""
    norm_sym = normalize_symbol(symbol)
    safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in tag).strip("-")[:40]
    digest_input = "|".join([prefix, norm_sym, side.lower(), safe_tag, *(str(p) for p in fingerprint_parts)])
    short_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:12]
    cid = f"pm2-{prefix}-{norm_sym}-{side.lower()}-{safe_tag}-{short_hash}"
    if len(cid) > 128:
        cid = cid[:128]
    return cid


def _parse_direction(token: str | None) -> int | None:
    if token is None:
        return None
    norm = token.strip().lower()
    if norm in _BULLISH_TOKENS:
        return 1
    if norm in _BEARISH_TOKENS:
        return -1
    if norm in _NEUTRAL_TOKENS:
        return 0
    raise ValueError(f"Unrecognized direction token: {token!r}")


def _sanitize_error_body(body: str | None, max_len: int = 240) -> str:
    if not body:
        return ""
    text = body.replace("\n", " ").replace("\r", " ").strip()
    return text[:max_len]


def _extract_order_legs(order: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the order itself plus any nested child legs (defensive against ``nested=true``)."""
    found: list[dict[str, Any]] = [dict(order)]
    legs = order.get("legs")
    if isinstance(legs, list):
        for leg in legs:
            if isinstance(leg, Mapping):
                found.extend(_extract_order_legs(leg))
    return found


@dataclass(frozen=True)
class TradingOrderRules:
    """Order execution rules loaded from ``configs/rules.yaml`` with paper lock verification."""

    max_calendar_days: int = 14
    cancel_leftover_exits_before_day14_close: bool = True
    equities_allow_long: bool = True
    equities_allow_short: bool = True
    crypto_allow_long: bool = True
    crypto_allow_short: bool = False
    min_short_equity_usd: Decimal = Decimal("2000")
    require_easy_to_borrow: bool = True
    max_single_short_nav_frac: Decimal = Decimal("0.03")
    skip_if_already_held: bool = True
    skip_on_ranker_chart_disagreement: bool = True
    allow_fractional_equities: bool = False

    def __post_init__(self) -> None:
        if self.crypto_allow_short:
            raise PaperLockError("Crypto shorting is not permitted by Portfolio Manager v2 rules")
        if self.min_short_equity_usd < Decimal("2000"):
            raise ValueError("min_short_equity_usd cannot be below Reg-T $2,000 minimum")
        if self.max_single_short_nav_frac <= 0 or self.max_single_short_nav_frac > Decimal("1"):
            raise ValueError("max_single_short_nav_frac must lie in (0, 1]")


def load_order_rules(rules_path: Path | None = None) -> TradingOrderRules:
    """Load and validate trading & paper-lock rules from ``configs/rules.yaml``."""
    path = Path(rules_path) if rules_path is not None else DEFAULT_RULES_PATH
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

    holding = raw.get("holding") or {}
    direction = raw.get("direction") or {}
    shorts = raw.get("shorts") or {}
    filters = raw.get("filters") or {}

    return TradingOrderRules(
        max_calendar_days=int(holding.get("max_calendar_days", 14)),
        cancel_leftover_exits_before_day14_close=bool(
            holding.get("cancel_leftover_exits_before_day14_close", True)
        ),
        equities_allow_long=bool(direction.get("equities_allow_long", True)),
        equities_allow_short=bool(direction.get("equities_allow_short", True)),
        crypto_allow_long=bool(direction.get("crypto_allow_long", True)),
        crypto_allow_short=bool(direction.get("crypto_allow_short", False)),
        min_short_equity_usd=_to_decimal(
            shorts.get("min_account_equity_usd", "2000"), name="min_account_equity_usd"
        ),
        require_easy_to_borrow=bool(shorts.get("require_alpaca_easy_to_borrow", True)),
        max_single_short_nav_frac=_to_decimal(
            shorts.get("max_single_short_nav_frac", "0.03"), name="max_single_short_nav_frac"
        ),
        skip_if_already_held=bool(filters.get("skip_if_already_held", True)),
        skip_on_ranker_chart_disagreement=bool(filters.get("skip_on_ranker_chart_disagreement", True)),
        allow_fractional_equities=bool(broker_cfg.get("allow_fractional_equities", False)),
    )


def build_entry_order_payload(
    *,
    symbol: str,
    side: Literal["buy", "sell"],
    asset_class: Literal["us_equity", "crypto"],
    qty: Decimal,
    entry_price: Decimal,
    take_profit: Decimal,
    stop_loss: Decimal,
    client_order_id: str,
    time_in_force: Literal["gtc", "day"] = "gtc",
    price_increment: Decimal | None = None,
    allow_fractional_equity: bool = False,
) -> dict[str, Any]:
    """Build a tick-rounded, validated Alpaca ``POST /v2/orders`` payload.

    - Equities: bracket order (``order_class="bracket"``) with limit entry + TP + SL.
    - Crypto: long-only limit entry (raises ``ValueError`` immediately for crypto shorts).
      Protective TP/SL levels are managed by S4 (``src/live/watcher.py``).
    """
    side_norm = side.strip().lower()
    if side_norm not in ("buy", "sell"):
        raise ValueError(f"Invalid order side: {side!r}")
    if asset_class == "crypto" and side_norm == "sell":
        raise ValueError("Crypto short orders are strictly forbidden (long-only)")
    if not client_order_id or len(client_order_id) > 128:
        raise ValueError("client_order_id must be 1..128 characters")
    if qty <= 0:
        raise ValueError(f"Order qty must be > 0, got {qty}")
    if entry_price <= 0 or take_profit <= 0 or stop_loss <= 0:
        raise ValueError("entry_price, take_profit, and stop_loss must all be > 0")

    step = _tick_size(entry_price, asset_class, price_increment)
    if side_norm == "buy":
        if take_profit < entry_price + step:
            raise ValueError(
                f"Invalid long bracket: take_profit {take_profit} must be >= entry {entry_price} + {step}"
            )
        if stop_loss > entry_price - step:
            raise ValueError(
                f"Invalid long bracket: stop_loss {stop_loss} must be <= entry {entry_price} - {step}"
            )
    else:
        if take_profit > entry_price - step:
            raise ValueError(
                f"Invalid short bracket: take_profit {take_profit} must be <= entry {entry_price} - {step}"
            )
        if stop_loss < entry_price + step:
            raise ValueError(
                f"Invalid short bracket: stop_loss {stop_loss} must be >= entry {entry_price} + {step}"
            )

    api_symbol = _order_api_symbol(symbol, asset_class=asset_class)
    if asset_class == "crypto":
        return {
            "symbol": api_symbol,
            "qty": _format_decimal(qty),
            "side": "buy",
            "type": "limit",
            "time_in_force": "gtc",
            "limit_price": _format_decimal(entry_price),
            "client_order_id": client_order_id,
        }

    if qty != qty.to_integral_value():
        if allow_fractional_equity and side_norm == "buy":
            return {
                "symbol": api_symbol,
                "qty": _format_decimal(qty),
                "side": "buy",
                "type": "limit",
                "time_in_force": "day",
                "limit_price": _format_decimal(entry_price),
                "client_order_id": client_order_id,
            }
        raise ValueError(f"Alpaca equity bracket orders require whole-share qty, got {qty}")
    if time_in_force not in ("gtc", "day"):
        raise ValueError(f"Unsupported equity bracket time_in_force: {time_in_force!r}")

    return {
        "symbol": api_symbol,
        "qty": _format_decimal(qty),
        "side": side_norm,
        "type": "limit",
        "time_in_force": time_in_force,
        "order_class": "bracket",
        "limit_price": _format_decimal(entry_price),
        "take_profit": {"limit_price": _format_decimal(take_profit)},
        "stop_loss": {"stop_price": _format_decimal(stop_loss)},
        "client_order_id": client_order_id,
    }


@dataclass(frozen=True)
class OrderIntent:
    """Trade opening request passed into :meth:`OrderExecutor.open_position`."""

    symbol: str
    side: Literal["buy", "sell"]
    entry_price: Decimal | int | float | str
    take_profit: Decimal | int | float | str
    stop_loss: Decimal | int | float | str
    qty: Decimal | int | float | str | None = None
    notional_usd: Decimal | int | float | str | None = None
    asset_class: Literal["us_equity", "crypto"] | None = None
    time_in_force: Literal["gtc", "day"] = "gtc"
    entry_time_utc: datetime | None = None
    client_order_id: str | None = None
    run_id: str | None = None
    ranker_direction: str | None = None
    o1_direction: str | None = None
    is_alt_coin: bool = False
    crypto_risk_unlocked: bool | None = None

    @classmethod
    def from_pipeline_intent(
        cls,
        pipeline_intent: Any,
        *,
        run_id: str | None = None,
        entry_time_utc: datetime | None = None,
        is_alt_coin: bool = False,
        crypto_risk_unlocked: bool | None = None,
    ) -> "OrderIntent":
        """Adapt an S2 ``src.live.run.OrderIntent`` directly into a broker ``OrderIntent``."""
        raw_side = str(getattr(pipeline_intent, "side", "")).strip().lower()
        side_map = {"long": "buy", "buy": "buy", "short": "sell", "sell": "sell"}
        if raw_side not in side_map:
            raise ValueError(f"Unsupported pipeline_intent side: {raw_side!r}")
        raw_cls = str(getattr(pipeline_intent, "asset_class", "")).strip().lower()
        asset_class: Literal["us_equity", "crypto"] = "crypto" if raw_cls == "crypto" else "us_equity"
        return cls(
            symbol=str(pipeline_intent.symbol),
            side=side_map[raw_side],  # type: ignore[arg-type]
            entry_price=pipeline_intent.entry_price,
            take_profit=pipeline_intent.take_profit_price,
            stop_loss=pipeline_intent.stop_loss_price,
            notional_usd=abs(float(pipeline_intent.target_dollars)),
            asset_class=asset_class,
            entry_time_utc=entry_time_utc,
            run_id=run_id,
            ranker_direction=raw_side,
            o1_direction=getattr(pipeline_intent, "o1_direction", None),
            is_alt_coin=is_alt_coin,
            crypto_risk_unlocked=crypto_risk_unlocked,
        )


@dataclass(frozen=True)
class OrderResult:
    """Structured outcome returned by open/close operations."""

    symbol: str
    status: Literal[
        "submitted",
        "closing",
        "already_flat",
        "skipped",
        "rejected",
        "cancel_failed",
        "error",
    ]
    reason: str
    side: str | None = None
    asset_class: str | None = None
    qty: Decimal | None = None
    entry_price: Decimal | None = None
    take_profit: Decimal | None = None
    stop_loss: Decimal | None = None
    order_id: str | None = None
    client_order_id: str | None = None
    day14_deadline_utc: str | None = None
    canceled_order_ids: tuple[str, ...] = ()
    recovered_existing: bool = False
    needs_watcher_exit: bool = False
    raw_order: dict[str, Any] | None = None


@dataclass
class TradeLedgerEntry:
    """Persisted record tracking planned exits and Day-14 deadlines across restarts."""

    normalized_symbol: str
    symbol: str
    asset_class: str
    side: str
    qty: str
    entry_price: str
    take_profit: str
    stop_loss: str
    entry_time_utc: str
    day14_deadline_utc: str
    client_order_id: str
    status: str
    needs_watcher_exit: bool = False
    order_id: str | None = None
    close_order_id: str | None = None
    close_client_order_id: str | None = None
    close_reason: str | None = None
    canceled_order_ids: list[str] = field(default_factory=list)
    updated_at_utc: str = ""

    def deadline_datetime(self) -> datetime:
        return _ensure_utc_datetime(self.day14_deadline_utc)


class OpenTradeLedger:
    """Crash-safe JSON ledger of open/pending trades and Day-14 exit deadlines."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_LEDGER_PATH
        self.entries: dict[str, TradeLedgerEntry] = self._load()

    def _load(self) -> dict[str, TradeLedgerEntry]:
        if not self.path.is_file():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        out: dict[str, TradeLedgerEntry] = {}
        trades = raw.get("trades", {}) if isinstance(raw, dict) else {}
        for key, item in trades.items():
            if isinstance(item, dict):
                out[normalize_symbol(key)] = TradeLedgerEntry(**item)
        return out

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "trades": {k: asdict(v) for k, v in sorted(self.entries.items())},
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, symbol: str) -> TradeLedgerEntry | None:
        return self.entries.get(normalize_symbol(symbol))

    def active_entries(self) -> list[TradeLedgerEntry]:
        return [e for e in self.entries.values() if e.status in ACTIVE_LEDGER_STATUSES]

    def upsert(self, entry: TradeLedgerEntry, *, now_utc: datetime | None = None) -> None:
        stamp = (now_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
        entry.updated_at_utc = stamp
        self.entries[normalize_symbol(entry.symbol)] = entry
        self.save()

    def update_status(
        self,
        symbol: str,
        status: str,
        *,
        now_utc: datetime | None = None,
        **updates: Any,
    ) -> TradeLedgerEntry | None:
        entry = self.get(symbol)
        if entry is None:
            return None
        entry.status = status
        for key, val in updates.items():
            setattr(entry, key, val)
        entry.updated_at_utc = (now_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
        self.save()
        return entry


@runtime_checkable
class BrokerProtocol(Protocol):
    """Minimal broker interface implemented by :class:`AlpacaPaperClient` and test fakes."""

    def get_account(self) -> dict[str, Any]: ...
    def get_positions(self) -> list[dict[str, Any]]: ...
    def get_asset(self, symbol: str) -> dict[str, Any]: ...
    def get_open_orders(self) -> list[dict[str, Any]]: ...
    def get_order(self, order_id: str) -> dict[str, Any] | None: ...
    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None: ...
    def submit_order(self, payload: dict[str, Any]) -> dict[str, Any]: ...
    def cancel_order(self, order_id: str) -> bool: ...


class AlpacaPaperClient:
    """Hard-locked Alpaca PAPER REST client. Live trading is unreachable."""

    def __init__(
        self,
        key_id: str,
        secret_key: str,
        *,
        base_url: str = ALPACA_PAPER_BASE_URL,
        http_client: httpx.Client | None = None,
        timeout: float = 15.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = validate_paper_url(base_url)
        validated_key = validate_paper_key_id(key_id)
        if not isinstance(secret_key, str) or not secret_key.strip():
            raise PaperLockError("Alpaca API secret key is missing")
        self._headers = {
            "APCA-API-KEY-ID": validated_key,
            "APCA-API-SECRET-KEY": secret_key.strip(),
        }
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout, follow_redirects=False)
        self._max_retries = max(0, max_retries)
        self._sleep = sleep_fn

    def __repr__(self) -> str:
        return f"AlpacaPaperClient(base_url={self.base_url!r}, keys=<redacted>)"

    @classmethod
    def from_env(
        cls,
        *,
        http_client: httpx.Client | None = None,
        timeout: float = 15.0,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> AlpacaPaperClient:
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
            http_client=http_client,
            timeout=timeout,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> AlpacaPaperClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _url(self, path: str) -> str:
        full = f"{self.base_url}{path}"
        # Validate every outbound URL so redirects/mutations can never leave paper host.
        parsed = urlparse(full)
        validate_paper_url(f"{parsed.scheme}://{parsed.netloc}")
        return full

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        allow_404: bool = False,
        retry_on_network_error: bool = True,
    ) -> httpx.Response | None:
        url = self._url(path)
        last_exc: Exception | None = None
        attempts = self._max_retries + 1 if retry_on_network_error else 1
        for attempt in range(attempts):
            try:
                resp = self._client.request(
                    method,
                    url,
                    params=params,
                    json=json_body,
                    headers=self._headers,
                )
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    self._sleep(min(0.5 * (2**attempt), 8.0))
                    continue
                raise BrokerConnectionError(f"Network error calling {method} {path}: {type(exc).__name__}") from exc

            if allow_404 and resp.status_code == 404:
                return None
            if resp.status_code in _RETRYABLE_STATUSES and retry_on_network_error and attempt + 1 < attempts:
                retry_after = resp.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else 0.5 * (2**attempt)
                )
                self._sleep(min(delay, 10.0))
                continue
            if resp.status_code in _RETRYABLE_STATUSES:
                raise BrokerConnectionError(
                    f"Transient broker error HTTP {resp.status_code} on {method} {path}"
                )
            if 400 <= resp.status_code < 500:
                raise BrokerRejectError(resp.status_code, _sanitize_error_body(resp.text))
            return resp
        raise BrokerConnectionError(
            f"Exhausted retries calling {method} {path}"
            + (f" ({type(last_exc).__name__})" if last_exc else "")
        )

    def get_account(self) -> dict[str, Any]:
        resp = self._request("GET", "/v2/account")
        assert resp is not None
        return validate_paper_account(resp.json())

    def verify_paper(self) -> dict[str, Any]:
        """Explicit startup check verifying the paper account prefix (``PA...``)."""
        return self.get_account()

    def get_positions(self) -> list[dict[str, Any]]:
        resp = self._request("GET", "/v2/positions")
        assert resp is not None
        data = resp.json()
        return list(data) if isinstance(data, list) else []

    def get_asset(self, symbol: str) -> dict[str, Any]:
        encoded = quote(symbol.strip().upper(), safe="")
        resp = self._request("GET", f"/v2/assets/{encoded}")
        assert resp is not None
        return dict(resp.json())

    def get_open_orders(self) -> list[dict[str, Any]]:
        # nested=false exposes individual bracket TP/SL legs so cancel-before-close catches every leg.
        resp = self._request(
            "GET",
            "/v2/orders",
            params={"status": "open", "limit": 500, "direction": "asc", "nested": "false"},
        )
        assert resp is not None
        data = resp.json()
        return list(data) if isinstance(data, list) else []

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        resp = self._request("GET", f"/v2/orders/{quote(order_id, safe='')}", allow_404=True)
        return None if resp is None else dict(resp.json())

    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        resp = self._request(
            "GET",
            "/v2/orders:by_client_order_id",
            params={"client_order_id": client_order_id},
            allow_404=True,
        )
        return None if resp is None else dict(resp.json())

    def submit_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit order idempotently with ``client_order_id`` recovery across drops/5xx/422 dup."""
        cid = str(payload.get("client_order_id") or "").strip()
        if not cid or len(cid) > 128:
            raise ValueError("payload must include client_order_id (1..128 chars)")
        order_class = str(payload.get("order_class") or "").lower()
        symbol_str = str(payload.get("symbol") or "")
        if "/" in symbol_str and order_class in ("bracket", "oto", "oco"):
            raise ValueError(f"Alpaca crypto does not support order_class={order_class!r}")

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._request(
                    "POST",
                    "/v2/orders",
                    json_body=payload,
                    retry_on_network_error=False,
                )
                assert resp is not None
                return dict(resp.json())
            except BrokerRejectError as exc:
                is_dup = exc.status == 422 and "client_order_id" in exc.detail.lower()
                if is_dup:
                    found = self.get_order_by_client_id(cid)
                    if found is not None:
                        logger.info("Recovered duplicate order via client_order_id=%s", cid)
                        return found
                raise
            except BrokerConnectionError as exc:
                last_exc = exc
                # Before retrying POST, check if the broker already accepted the order.
                try:
                    found = self.get_order_by_client_id(cid)
                except BrokerConnectionError:
                    found = None
                if found is not None:
                    logger.info("Recovered order after connection drop via client_order_id=%s", cid)
                    return found
                if attempt + 1 < self._max_retries + 1:
                    self._sleep(min(0.5 * (2**attempt), 8.0))
                    continue
                raise
        raise BrokerConnectionError(
            f"Exhausted idempotent submit retries for client_order_id={cid}"
            + (f" ({type(last_exc).__name__})" if last_exc else "")
        )

    def cancel_order(self, order_id: str) -> bool:
        """Cancel one order; 404 or 422 (already terminal) is treated as already canceled."""
        try:
            self._request("DELETE", f"/v2/orders/{quote(str(order_id), safe='')}", allow_404=True)
            return True
        except BrokerRejectError as exc:
            if exc.status in (404, 422):
                return True
            raise


class OrderExecutor:
    """Enforces Portfolio Manager v2 trading rules over an Alpaca paper-only broker."""

    def __init__(
        self,
        broker: BrokerProtocol,
        *,
        rules: TradingOrderRules | None = None,
        ledger: OpenTradeLedger | None = None,
        ledger_path: Path | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        cancel_wait_attempts: int = 10,
        cancel_wait_seconds: float = 0.5,
    ) -> None:
        self.broker = broker
        self.rules = rules if rules is not None else load_order_rules()
        self.ledger = ledger if ledger is not None else OpenTradeLedger(ledger_path)
        self._sleep = sleep_fn
        self._cancel_wait_attempts = max(1, cancel_wait_attempts)
        self._cancel_wait_seconds = max(0.0, cancel_wait_seconds)

    def _verified_account(self) -> dict[str, Any]:
        return validate_paper_account(self.broker.get_account())

    def _positions_by_norm(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for pos in self.broker.get_positions():
            try:
                qty = _to_decimal(pos.get("qty", "0"), name="position.qty")
            except ValueError:
                continue
            if qty != 0:
                out[normalize_symbol(str(pos.get("symbol", "")))] = dict(pos)
        return out

    def _open_orders_for(self, norm_symbol: str) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for raw_order in self.broker.get_open_orders():
            for order in _extract_order_legs(raw_order):
                if normalize_symbol(str(order.get("symbol", ""))) != norm_symbol:
                    continue
                status = str(order.get("status") or "open").lower()
                if status in TERMINAL_ORDER_STATUSES:
                    continue
                oid = str(order.get("id") or "")
                dedup_key = oid or f"{order.get('client_order_id')}:{status}"
                if dedup_key not in seen_ids:
                    seen_ids.add(dedup_key)
                    matches.append(order)
        return matches

    def _cancel_and_await(self, norm_symbol: str) -> tuple[bool, list[str]]:
        """Cancel every open order/leg for ``norm_symbol`` and poll until none remain open."""
        canceled_ids: list[str] = []
        seen_cancel_ids: set[str] = set()
        for attempt in range(self._cancel_wait_attempts):
            remaining = self._open_orders_for(norm_symbol)
            if not remaining:
                return True, canceled_ids
            for order in remaining:
                oid = str(order.get("id") or "")
                if oid and oid not in seen_cancel_ids:
                    self.broker.cancel_order(oid)
                    seen_cancel_ids.add(oid)
                    canceled_ids.append(oid)
            # Re-check immediately on first pass if cancel was synchronous; sleep between polls otherwise.
            if not self._open_orders_for(norm_symbol):
                return True, canceled_ids
            if attempt + 1 < self._cancel_wait_attempts and self._cancel_wait_seconds > 0:
                self._sleep(self._cancel_wait_seconds)
        return not self._open_orders_for(norm_symbol), canceled_ids

    def open_position(
        self,
        intent: OrderIntent,
        *,
        now_utc: datetime | None = None,
    ) -> OrderResult:
        """Validate rules and submit an opening order (bracket for stocks, limit entry for crypto)."""
        now = _ensure_utc_datetime(intent.entry_time_utc or now_utc or datetime.now(UTC))
        norm_sym = normalize_symbol(intent.symbol)
        side = intent.side.strip().lower()
        if side not in ("buy", "sell"):
            return OrderResult(intent.symbol, "rejected", "invalid_side", side=side)

        # 1. Hard paper account lock check (PA...)
        acct = self._verified_account()

        # 2. Crypto short guard before asset lookup / submission
        prelim_crypto = is_crypto_symbol(intent.symbol, explicit_class=intent.asset_class)
        if prelim_crypto and (side == "sell" or not self.rules.crypto_allow_long):
            reason = "crypto_short_forbidden" if side == "sell" else "crypto_long_disabled"
            return OrderResult(intent.symbol, "rejected", reason, side=side, asset_class="crypto")

        # 3. Alt-coin unlock gate (when provided by upstream decider/X1)
        if intent.is_alt_coin and intent.crypto_risk_unlocked is False:
            return OrderResult(intent.symbol, "skipped", "alt_coin_locked", side=side, asset_class="crypto")

        # 4. Ranker vs O1 direction disagreement guard (only opposing bullish vs bearish disagrees; neutral passes)
        if self.rules.skip_on_ranker_chart_disagreement:
            r_dir = _parse_direction(intent.ranker_direction)
            o_dir = _parse_direction(intent.o1_direction)
            if r_dir is not None and o_dir is not None and r_dir != 0 and o_dir != 0 and r_dir != o_dir:
                return OrderResult(intent.symbol, "skipped", "ranker_o1_disagreement", side=side)

        # 5. Repeat-pick guard: skip if already held or has pending open order
        if self.rules.skip_if_already_held:
            held = self._positions_by_norm()
            if norm_sym in held:
                return OrderResult(intent.symbol, "skipped", "already_held", side=side)
            existing_open = self._open_orders_for(norm_sym)
            if any(str(o.get("side") or "").lower() == side for o in existing_open):
                return OrderResult(intent.symbol, "skipped", "pending_entry_exists", side=side)

        # 6. Asset lookup & tradability verification
        asset = self.broker.get_asset(intent.symbol)
        asset_class: Literal["us_equity", "crypto"] = (
            "crypto" if is_crypto_symbol(intent.symbol, asset, intent.asset_class) else "us_equity"
        )
        if asset_class == "crypto" and side == "sell":
            return OrderResult(intent.symbol, "rejected", "crypto_short_forbidden", side=side, asset_class="crypto")
        if asset_class == "us_equity":
            if side == "buy" and not self.rules.equities_allow_long:
                return OrderResult(intent.symbol, "rejected", "equity_long_disabled", side=side, asset_class=asset_class)
            if side == "sell" and not self.rules.equities_allow_short:
                return OrderResult(intent.symbol, "rejected", "equity_short_disabled", side=side, asset_class=asset_class)

        if asset.get("tradable") is not True:
            return OrderResult(intent.symbol, "rejected", "asset_not_tradable", side=side, asset_class=asset_class)
        asset_status = str(asset.get("status", "active")).lower()
        if asset_status != "active":
            return OrderResult(intent.symbol, "rejected", "asset_not_active", side=side, asset_class=asset_class)

        # 7. Tick rounding & bracket geometry validation
        price_inc_raw = asset.get("price_increment")
        price_inc = _to_decimal(price_inc_raw, name="price_increment") if price_inc_raw is not None else None
        min_trade_inc_raw = asset.get("min_trade_increment")
        min_trade_inc = (
            _to_decimal(min_trade_inc_raw, name="min_trade_increment")
            if min_trade_inc_raw is not None
            else None
        )
        try:
            entry_role = "buy_limit" if side == "buy" else "sell_limit"
            tp_role = "sell_limit" if side == "buy" else "buy_limit"
            sl_role = "sell_stop" if side == "buy" else "buy_stop"
            entry_px = round_price_for_role(intent.entry_price, entry_role, asset_class, price_inc)
            tp_px = round_price_for_role(intent.take_profit, tp_role, asset_class, price_inc)
            sl_px = round_price_for_role(intent.stop_loss, sl_role, asset_class, price_inc)
        except ValueError as exc:
            return OrderResult(intent.symbol, "rejected", f"invalid_price: {exc}", side=side, asset_class=asset_class)

        if intent.qty is not None:
            raw_qty = _to_decimal(intent.qty, name="qty")
        elif intent.notional_usd is not None:
            notional = _to_decimal(intent.notional_usd, name="notional_usd")
            if notional <= 0:
                return OrderResult(intent.symbol, "rejected", "invalid_notional", side=side, asset_class=asset_class)
            raw_qty = notional / entry_px
        else:
            return OrderResult(intent.symbol, "rejected", "missing_qty_or_notional", side=side, asset_class=asset_class)

        can_frac_eq = (
            asset_class == "us_equity"
            and side == "buy"
            and self.rules.allow_fractional_equities
            and asset.get("fractionable", True) is not False
        )
        qty = round_qty(raw_qty, asset_class, min_trade_inc, allow_fractional_equity=can_frac_eq)
        if qty <= 0:
            return OrderResult(intent.symbol, "rejected", "qty_rounds_to_zero", side=side, asset_class=asset_class)
        is_fractional_eq = asset_class == "us_equity" and qty != qty.to_integral_value()
        if is_fractional_eq and qty * entry_px < Decimal("1.00"):
            return OrderResult(
                intent.symbol,
                "rejected",
                "fractional_notional_below_1_usd",
                side=side,
                asset_class=asset_class,
            )
        min_order_size_raw = asset.get("min_order_size")
        if min_order_size_raw is not None:
            min_order_size = _to_decimal(min_order_size_raw, name="min_order_size")
            if qty < min_order_size:
                return OrderResult(
                    intent.symbol, "rejected", "qty_below_min_order_size", side=side, asset_class=asset_class
                )

        # 8. Equity shorting checks ($2k equity, shortable, ETB, 3% single-short cap)
        order_notional = qty * entry_px
        if asset_class == "us_equity" and side == "sell":
            equity = _to_decimal(acct.get("equity", "0"), name="account.equity")
            if equity < self.rules.min_short_equity_usd:
                return OrderResult(
                    intent.symbol,
                    "rejected",
                    "short_equity_below_minimum",
                    side=side,
                    asset_class=asset_class,
                    qty=qty,
                    entry_price=entry_px,
                )
            if asset.get("shortable") is not True:
                return OrderResult(
                    intent.symbol,
                    "rejected",
                    "asset_not_shortable",
                    side=side,
                    asset_class=asset_class,
                    qty=qty,
                    entry_price=entry_px,
                )
            if self.rules.require_easy_to_borrow and asset.get("easy_to_borrow") is not True:
                return OrderResult(
                    intent.symbol,
                    "rejected",
                    "asset_not_easy_to_borrow",
                    side=side,
                    asset_class=asset_class,
                    qty=qty,
                    entry_price=entry_px,
                )
            max_short_notional = equity * self.rules.max_single_short_nav_frac
            if order_notional > max_short_notional:
                return OrderResult(
                    intent.symbol,
                    "rejected",
                    "short_cap_exceeded",
                    side=side,
                    asset_class=asset_class,
                    qty=qty,
                    entry_price=entry_px,
                )

        # 9. Build validated payload and deterministic idempotent client_order_id
        tag = intent.run_id or now.strftime("%Y%m%d")
        cid = intent.client_order_id or make_client_order_id(
            "open",
            intent.symbol,
            side,
            tag=tag,
            fingerprint_parts=(qty, entry_px, tp_px, sl_px, asset_class),
        )
        try:
            payload = build_entry_order_payload(
                symbol=intent.symbol,
                side=side,  # type: ignore[arg-type]
                asset_class=asset_class,
                qty=qty,
                entry_price=entry_px,
                take_profit=tp_px,
                stop_loss=sl_px,
                client_order_id=cid,
                time_in_force=intent.time_in_force,
                price_increment=price_inc,
                allow_fractional_equity=can_frac_eq,
            )
        except ValueError as exc:
            return OrderResult(
                intent.symbol,
                "rejected",
                f"invalid_bracket_levels: {exc}",
                side=side,
                asset_class=asset_class,
            )

        # 10. Persist deadline & planned exits BEFORE submit so restarts never lose them
        deadline_dt = compute_day14_deadline(
            now,
            asset_class=asset_class,
            max_calendar_days=self.rules.max_calendar_days,
        )
        api_symbol = payload["symbol"]
        needs_watcher_exit = asset_class == "crypto" or is_fractional_eq
        ledger_entry = TradeLedgerEntry(
            normalized_symbol=norm_sym,
            symbol=api_symbol,
            asset_class=asset_class,
            side=side,
            qty=_format_decimal(qty),
            entry_price=_format_decimal(entry_px),
            take_profit=_format_decimal(tp_px),
            stop_loss=_format_decimal(sl_px),
            entry_time_utc=now.isoformat(),
            day14_deadline_utc=deadline_dt.isoformat(),
            client_order_id=cid,
            status="submitting",
            needs_watcher_exit=needs_watcher_exit,
        )
        self.ledger.upsert(ledger_entry, now_utc=now)

        # 11. Submit order idempotently
        try:
            broker_order = self.broker.submit_order(payload)
        except BrokerRejectError as exc:
            self.ledger.update_status(api_symbol, "rejected", now_utc=now, close_reason=str(exc))
            return OrderResult(
                api_symbol,
                "rejected",
                str(exc),
                side=side,
                asset_class=asset_class,
                client_order_id=cid,
            )
        except BrokerConnectionError as exc:
            # Keep ledger record in "submitting" so restart/reconcile recovers via client_order_id.
            return OrderResult(
                api_symbol,
                "error",
                str(exc),
                side=side,
                asset_class=asset_class,
                qty=qty,
                entry_price=entry_px,
                take_profit=tp_px,
                stop_loss=sl_px,
                client_order_id=cid,
                day14_deadline_utc=deadline_dt.isoformat(),
                needs_watcher_exit=needs_watcher_exit,
            )

        order_id = str(broker_order.get("id") or "")
        self.ledger.update_status(
            api_symbol,
            "submitted",
            now_utc=now,
            order_id=order_id or None,
        )
        return OrderResult(
            api_symbol,
            "submitted",
            "ok",
            side=side,
            asset_class=asset_class,
            qty=qty,
            entry_price=entry_px,
            take_profit=tp_px,
            stop_loss=sl_px,
            order_id=order_id or None,
            client_order_id=cid,
            day14_deadline_utc=deadline_dt.isoformat(),
            needs_watcher_exit=needs_watcher_exit,
            raw_order=broker_order,
        )

    def close_position_day14(
        self,
        symbol: str,
        *,
        reason: str = "day14_exit",
        close_order_type: Literal["market", "limit"] = "market",
        limit_price: Decimal | int | float | str | None = None,
        run_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> OrderResult:
        """Cancel all leftover exit/TP/SL orders first, confirm flat orders, then close position."""
        now = _ensure_utc_datetime(now_utc or datetime.now(UTC))
        norm_sym = normalize_symbol(symbol)
        ledger_entry = self.ledger.get(norm_sym)

        # 1. Hard paper account lock check (PA...)
        self._verified_account()

        # 1b. If a previous Day-14 closing order is still active at the broker, recover it instead of canceling it.
        if ledger_entry is not None and ledger_entry.close_client_order_id:
            existing_open = self._open_orders_for(norm_sym)
            for order in existing_open:
                if str(order.get("client_order_id") or "") == ledger_entry.close_client_order_id:
                    return OrderResult(
                        ledger_entry.symbol,
                        "closing",
                        ledger_entry.close_reason or reason,
                        side=str(order.get("side") or "") or None,
                        asset_class=ledger_entry.asset_class,
                        qty=_to_decimal(order.get("qty", ledger_entry.qty), name="order.qty"),
                        order_id=str(order.get("id") or "") or None,
                        client_order_id=ledger_entry.close_client_order_id,
                        recovered_existing=True,
                        raw_order=order,
                    )

        # 2. ALWAYS cancel leftover exit/TP/SL orders FIRST and await confirmation
        canceled_ok, canceled_ids = self._cancel_and_await(norm_sym)
        if not canceled_ok:
            if ledger_entry is not None:
                self.ledger.update_status(
                    norm_sym,
                    "cancel_pending",
                    now_utc=now,
                    canceled_order_ids=list(dict.fromkeys([*ledger_entry.canceled_order_ids, *canceled_ids])),
                )
            return OrderResult(
                symbol,
                "cancel_failed",
                "leftover_orders_still_open",
                canceled_order_ids=tuple(canceled_ids),
            )

        # 3. Re-read positions AFTER cancellation (guards against TP/SL fill racing the cancel)
        pos = self._positions_by_norm().get(norm_sym)
        if pos is None:
            if ledger_entry is not None:
                self.ledger.update_status(
                    norm_sym,
                    "closed",
                    now_utc=now,
                    close_reason="already_flat",
                    canceled_order_ids=list(dict.fromkeys([*ledger_entry.canceled_order_ids, *canceled_ids])),
                )
            return OrderResult(
                symbol,
                "already_flat",
                "no_open_position",
                canceled_order_ids=tuple(canceled_ids),
            )

        raw_pos_qty = _to_decimal(pos.get("qty", "0"), name="position.qty")
        is_short = str(pos.get("side") or "").lower() == "short" or raw_pos_qty < 0
        close_qty = abs(raw_pos_qty)
        close_side: Literal["buy", "sell"] = "buy" if is_short else "sell"
        pos_class = str(pos.get("asset_class") or (ledger_entry.asset_class if ledger_entry else "")).lower()
        asset_class: Literal["us_equity", "crypto"] = (
            "crypto" if is_crypto_symbol(symbol, {"class": pos_class}) else "us_equity"
        )
        api_symbol = ledger_entry.symbol if ledger_entry else _order_api_symbol(
            str(pos.get("symbol") or symbol), asset_class=asset_class
        )

        # 4. Build idempotent closing order payload
        tag = run_id or (ledger_entry.day14_deadline_utc[:10] if ledger_entry else now.strftime("%Y%m%d"))
        close_cid = make_client_order_id(
            "close",
            api_symbol,
            close_side,
            tag=tag,
            fingerprint_parts=(close_qty, close_order_type, reason),
        )
        payload: dict[str, Any] = {
            "symbol": api_symbol,
            "qty": _format_decimal(close_qty),
            "side": close_side,
            "type": close_order_type,
            "time_in_force": "gtc" if asset_class == "crypto" else "day",
            "client_order_id": close_cid,
        }
        if close_order_type == "limit":
            if limit_price is None:
                return OrderResult(
                    api_symbol,
                    "rejected",
                    "missing_close_limit_price",
                    side=close_side,
                    asset_class=asset_class,
                    canceled_order_ids=tuple(canceled_ids),
                )
            role = "buy_limit" if close_side == "buy" else "sell_limit"
            payload["limit_price"] = _format_decimal(round_price_for_role(limit_price, role, asset_class))

        # 5. Submit closing order idempotently
        try:
            broker_order = self.broker.submit_order(payload)
        except BrokerRejectError as exc:
            return OrderResult(
                api_symbol,
                "rejected",
                str(exc),
                side=close_side,
                asset_class=asset_class,
                qty=close_qty,
                client_order_id=close_cid,
                canceled_order_ids=tuple(canceled_ids),
            )
        except BrokerConnectionError as exc:
            if ledger_entry is not None:
                self.ledger.update_status(
                    norm_sym,
                    "closing",
                    now_utc=now,
                    close_client_order_id=close_cid,
                    close_reason=reason,
                    canceled_order_ids=list(dict.fromkeys([*ledger_entry.canceled_order_ids, *canceled_ids])),
                )
            return OrderResult(
                api_symbol,
                "error",
                str(exc),
                side=close_side,
                asset_class=asset_class,
                qty=close_qty,
                client_order_id=close_cid,
                canceled_order_ids=tuple(canceled_ids),
            )

        close_order_id = str(broker_order.get("id") or "")
        if ledger_entry is not None:
            self.ledger.update_status(
                norm_sym,
                "closing",
                now_utc=now,
                close_order_id=close_order_id or None,
                close_client_order_id=close_cid,
                close_reason=reason,
                canceled_order_ids=list(dict.fromkeys([*ledger_entry.canceled_order_ids, *canceled_ids])),
            )
        return OrderResult(
            api_symbol,
            "closing",
            reason,
            side=close_side,
            asset_class=asset_class,
            qty=close_qty,
            order_id=close_order_id or None,
            client_order_id=close_cid,
            canceled_order_ids=tuple(canceled_ids),
            raw_order=broker_order,
        )

    def close_due_positions(
        self,
        now_utc: datetime | None = None,
        *,
        run_id: str | None = None,
        close_order_type: Literal["market", "limit"] = "market",
    ) -> list[OrderResult]:
        """Close every active trade whose persisted Day-14 deadline has arrived."""
        now = _ensure_utc_datetime(now_utc or datetime.now(UTC))
        self._verified_account()
        results: list[OrderResult] = []
        for entry in list(self.ledger.active_entries()):
            if now < entry.deadline_datetime():
                continue
            try:
                res = self.close_position_day14(
                    entry.symbol,
                    reason="day14_exit",
                    close_order_type=close_order_type,
                    run_id=run_id,
                    now_utc=now,
                )
            except (BrokerConnectionError, BrokerRejectError) as exc:
                res = OrderResult(entry.symbol, "error", str(exc), asset_class=entry.asset_class)
            results.append(res)
        return results

    def reconcile_ledger(self, *, now_utc: datetime | None = None) -> dict[str, str]:
        """Reconcile persisted ledger entries against broker state after restart or connection drop."""
        now = _ensure_utc_datetime(now_utc or datetime.now(UTC))
        self._verified_account()
        positions = self._positions_by_norm()
        open_by_cid = {
            str(o.get("client_order_id")): o
            for o in self.broker.get_open_orders()
            if o.get("client_order_id")
        }
        transitions: dict[str, str] = {}
        for entry in list(self.ledger.active_entries()):
            norm = entry.normalized_symbol
            if entry.status == "submitting":
                found = open_by_cid.get(entry.client_order_id) or self.broker.get_order_by_client_id(
                    entry.client_order_id
                )
                if found is not None:
                    self.ledger.update_status(
                        norm,
                        "submitted",
                        now_utc=now,
                        order_id=str(found.get("id") or "") or entry.order_id,
                    )
                    transitions[norm] = "submitted"
                elif norm in positions:
                    self.ledger.update_status(norm, "open", now_utc=now)
                    transitions[norm] = "open"
            elif entry.status == "submitted":
                if norm in positions:
                    self.ledger.update_status(norm, "open", now_utc=now)
                    transitions[norm] = "open"
                elif entry.client_order_id not in open_by_cid:
                    found = self.broker.get_order_by_client_id(entry.client_order_id)
                    if found and str(found.get("status") or "").lower() in TERMINAL_ORDER_STATUSES:
                        self.ledger.update_status(
                            norm,
                            "closed",
                            now_utc=now,
                            close_reason=f"entry_{found.get('status')}",
                        )
                        transitions[norm] = "closed"
            elif entry.status in ("open", "closing", "cancel_pending"):
                if norm not in positions:
                    self.ledger.update_status(norm, "closed", now_utc=now, close_reason=entry.close_reason or "flat")
                    transitions[norm] = "closed"
        return transitions


__all__ = [
    "ALPACA_PAPER_BASE_URL",
    "ACTIVE_LEDGER_STATUSES",
    "DEFAULT_LEDGER_PATH",
    "DEFAULT_RULES_PATH",
    "TERMINAL_ORDER_STATUSES",
    "AlpacaPaperClient",
    "BrokerConnectionError",
    "BrokerProtocol",
    "BrokerRejectError",
    "OpenTradeLedger",
    "OrderExecutor",
    "OrderIntent",
    "OrderResult",
    "PaperLockError",
    "TradeLedgerEntry",
    "TradingOrderRules",
    "build_entry_order_payload",
    "compute_day14_deadline",
    "is_crypto_symbol",
    "load_order_rules",
    "make_client_order_id",
    "normalize_symbol",
    "round_price_for_role",
    "round_qty",
    "validate_paper_account",
    "validate_paper_key_id",
    "validate_paper_url",
]
