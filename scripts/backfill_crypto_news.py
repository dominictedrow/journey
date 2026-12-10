"""One-off PIT-safe historical crypto news backfill into ``articles`` (source='crypto_archive').

Pulls two verified HuggingFace datasets strictly inside ``[2018-01-01, holdout.start)``:
1. ``ExponentialScience/DLT-Sentiment-News`` (2021-2025 multi-coin CryptoPanic/CoinTelegraph/etc.)
2. ``edaschau/bitcoin_news`` (2018-2025 Bitcoin/crypto news; filtered to title-relevant articles)

Idempotent via ``ON CONFLICT (url_hash) DO NOTHING``. Never mutates existing rows.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
from datetime import UTC, datetime
from typing import Any

from datasets import load_dataset

from qt.collect.base import insert_rows
from qt.collect.news.feeds import canonical_url, url_hash
from qt.collect.news.tag import Alias, Tagger, load_aliases
from qt.common import config
from qt.common import logging as qtlog
from qt.db import conn as dbconn

log = logging.getLogger("qt.scripts.backfill_crypto_news")

SOURCE = "crypto_archive"
FLUSH_BATCH = 500
COLS = [
    "url",
    "url_hash",
    "source",
    "published_at",
    "released_at",
    "title",
    "body",
    "tickers",
    "word_count",
    "extract_status",
    "title_hash",
]

_EXTRA_CRYPTO_NAMES: dict[str, tuple[str, ...]] = {
    "BTC/USD": ("bitcoin", "btc", "satoshi"),
    "ETH/USD": ("ethereum", "ether", "eth"),
    "SOL/USD": ("solana",),
    "XRP/USD": ("ripple", "xrp"),
    "ADA/USD": ("cardano", "ada"),
    "DOGE/USD": ("dogecoin", "doge"),
    "AVAX/USD": ("avalanche", "avax"),
    "LINK/USD": ("chainlink",),
    "DOT/USD": ("polkadot",),
    "LTC/USD": ("litecoin", "ltc"),
    "BCH/USD": ("bitcoin cash", "bch"),
    "UNI/USD": ("uniswap",),
    "AAVE/USD": ("aave",),
    "SHIB/USD": ("shiba inu", "shib"),
    "PEPE/USD": ("pepe",),
    "ARB/USD": ("arbitrum",),
    "FIL/USD": ("filecoin",),
    "XTZ/USD": ("tezos",),
    "CRV/USD": ("curve dao",),
    "LDO/USD": ("lido dao",),
    "MKR/USD": ("makerdao",),
    "SUSHI/USD": ("sushiswap",),
    "YFI/USD": ("yearn.finance", "yearn finance"),
    "GRT/USD": ("the graph",),
    "BAT/USD": ("basic attention token",),
    "BONK/USD": ("bonk",),
    "ONDO/USD": ("ondo finance",),
    "POL/USD": ("polygon", "matic"),
    "RENDER/USD": ("render token", "rndr"),
}


def _clean(s: Any, max_chars: int = 8000) -> str:
    if not s or not isinstance(s, str):
        return ""
    return " ".join(s.replace("\x00", "").split())[:max_chars]


def _parse_ts(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.astimezone(UTC) if val.tzinfo else val.replace(tzinfo=UTC)
    if isinstance(val, (int, float)):
        try:
            return datetime.fromtimestamp(float(val), tz=UTC)
        except (ValueError, OSError, OverflowError):
            return None
    s = str(val).strip()
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _title_hash(title: str) -> str:
    norm = re.sub(r"\W+", " ", title.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _build_crypto_tagger(conn: Any, finance_cues: list[str]) -> Tagger:
    crypto_tickers = {
        r[0]
        for r in conn.execute("SELECT ticker FROM assets WHERE asset_class = 'crypto'").fetchall()
    }
    aliases = [a for a in load_aliases(conn) if a.ticker in crypto_tickers]
    seen = {(a.ticker, a.alias.lower()) for a in aliases}
    for ticker, names in _EXTRA_CRYPTO_NAMES.items():
        if ticker not in crypto_tickers:
            continue
        for name in names:
            if (ticker, name.lower()) not in seen:
                aliases.append(
                    Alias(ticker=ticker, alias=name, case_sensitive=False, needs_cue=False)
                )
                seen.add((ticker, name.lower()))
    return Tagger(aliases, finance_cues)


def _flush(conn: Any, batch: list[dict[str, Any]]) -> int:
    if not batch:
        return 0
    rows = [tuple(item[c] for c in COLS) for item in batch]
    stats = insert_rows(conn, "articles", COLS, rows)
    conn.commit()
    batch.clear()
    return stats.inserted


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill 2018-2025 crypto news into articles.")
    ap.add_argument("--start", default="2018-01-01", help="Inclusive UTC start date (YYYY-MM-DD)")
    ap.add_argument(
        "--max-bitcoin-news",
        type=int,
        default=30000,
        help="Cap for edaschau/bitcoin_news title-matched rows",
    )
    args = ap.parse_args()

    settings = config.load()
    qtlog.setup(settings)

    start_dt = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    holdout_start = settings.config.validation.holdout.start
    end_dt = datetime(holdout_start.year, holdout_start.month, holdout_start.day, tzinfo=UTC)

    with dbconn.connect(settings) as conn:
        tagger = _build_crypto_tagger(conn, list(settings.config.aliases.finance_cues))
        log.info(
            "crypto_tagger_ready n_rules=%d window=%s..%s",
            len(tagger),
            start_dt.date(),
            end_dt.date(),
        )

        seen_url_hashes: set[str] = set()
        seen_title_hashes: set[str] = set()
        batch: list[dict[str, Any]] = []
        inserted_total = 0
        kept_dlt = 0
        kept_btc = 0

        # 1) ExponentialScience/DLT-Sentiment-News (multi-coin, 2021-2025)
        log.info("loading ExponentialScience/DLT-Sentiment-News")
        ds_dlt = load_dataset("ExponentialScience/DLT-Sentiment-News", split="train")
        for row in ds_dlt:
            ts = _parse_ts(row.get("timestamp"))
            if ts is None or ts < start_dt or ts >= end_dt:
                continue
            title = _clean(row.get("title"), max_chars=500)
            body = _clean(row.get("text") or row.get("description") or title, max_chars=8000)
            if not title or len(body.split()) < 8:
                continue
            raw_url = _clean(row.get("source_url") or row.get("url"), max_chars=1000)
            if not raw_url:
                raw_url = f"https://dlt-sentiment.local/{_title_hash(title)[:24]}"
            uh = url_hash(raw_url)
            th = _title_hash(title)
            if uh in seen_url_hashes or th in seen_title_hashes:
                continue
            tickers = tagger.tag(f"{title} {body[:2000]}", ts.date())
            if not tickers:
                tickers = ["BTC/USD"]
            seen_url_hashes.add(uh)
            seen_title_hashes.add(th)
            batch.append(
                {
                    "url": canonical_url(raw_url),
                    "url_hash": uh,
                    "source": SOURCE,
                    "published_at": ts,
                    "released_at": ts,
                    "title": title,
                    "body": body,
                    "tickers": tickers,
                    "word_count": len(body.split()),
                    "extract_status": "ok",
                    "title_hash": th,
                }
            )
            kept_dlt += 1
            if len(batch) >= FLUSH_BATCH:
                inserted_total += _flush(conn, batch)
        inserted_total += _flush(conn, batch)
        log.info("dlt_done kept=%d inserted_so_far=%d", kept_dlt, inserted_total)

        # 2) edaschau/bitcoin_news (2018-2025, title-matched crypto articles)
        log.info("loading edaschau/bitcoin_news (streaming, cap=%d)", args.max_bitcoin_news)
        ds_btc = load_dataset("edaschau/bitcoin_news", split="train", streaming=True)
        for row in ds_btc:
            if kept_btc >= args.max_bitcoin_news:
                break
            ts = _parse_ts(row.get("date_time") or row.get("time_unix"))
            if ts is None or ts < start_dt or ts >= end_dt:
                continue
            title_matches = str(row.get("title_matches") or "").strip()
            if not title_matches or title_matches == "{}":
                continue
            title = _clean(row.get("title"), max_chars=500)
            body = _clean(row.get("article_text") or title, max_chars=8000)
            if not title or len(body.split()) < 20:
                continue
            raw_url = _clean(row.get("url"), max_chars=1000)
            if not raw_url:
                raw_url = f"https://bitcoin-news.local/{_title_hash(title)[:24]}"
            uh = url_hash(raw_url)
            th = _title_hash(title)
            if uh in seen_url_hashes or th in seen_title_hashes:
                continue
            tickers = tagger.tag(f"{title} {body[:2000]}", ts.date())
            if not tickers:
                tickers = ["BTC/USD"]
            seen_url_hashes.add(uh)
            seen_title_hashes.add(th)
            batch.append(
                {
                    "url": canonical_url(raw_url),
                    "url_hash": uh,
                    "source": SOURCE,
                    "published_at": ts,
                    "released_at": ts,
                    "title": title,
                    "body": body,
                    "tickers": tickers,
                    "word_count": len(body.split()),
                    "extract_status": "ok",
                    "title_hash": th,
                }
            )
            kept_btc += 1
            if len(batch) >= FLUSH_BATCH:
                inserted_total += _flush(conn, batch)
        inserted_total += _flush(conn, batch)
        log.info(
            "crypto_backfill_complete kept_dlt=%d kept_btc=%d inserted_total=%d",
            kept_dlt,
            kept_btc,
            inserted_total,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
