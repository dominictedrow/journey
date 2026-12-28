"""News collector: the 5 RSS feeds every 15 min (component doc 6.7, D-008, D-022).

Per new entry (canonical URL not in ``article_seen``):
fetch page -> archive raw HTML -> trafilatura -> word count -> dedup -> tag -> insert
``articles`` + ``article_seen`` together. ``released_at`` is first-seen (our insert time).
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import time
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from qt.collect import pit
from qt.collect.base import CollectResult, InsertStats, RunCtx, insert_rows
from qt.collect.http import HttpError
from qt.collect.news.dedup import (
    find_near_dup,
    find_title_dup,
    simhash64,
    title_hash,
    to_signed,
)
from qt.collect.news.extract import Extracted, HtmlArchive, extract, strip_nul
from qt.collect.news.feeds import FeedEntry, fetch_feed, track_feed
from qt.collect.news.tag import Tagger, cached_tagger, load_aliases
from qt.common.paths import repo_path

log = logging.getLogger("qt.collect.news")

MAX_PAGE_BYTES = 2 * 1024 * 1024  # 2 MB cap per fetched article page
DEFAULT_MAX_RUN_S = 600.0  # exit cleanly before overlapping the next 15-min tick
ARCHIVE_RETENTION_DAYS = 14

ARTICLE_COLS = [
    "url", "url_hash", "simhash", "source", "published_at", "released_at", "title", "body",
    "tickers", "word_count", "extract_status", "guid", "title_hash", "near_dup_of",
]  # fmt: skip


def _now() -> datetime:
    return datetime.now(UTC)


@contextlib.contextmanager
def _savepoint(conn: Any) -> Iterator[None]:
    """Use a Postgres SAVEPOINT when supported by ``conn``, else a no-op for mocks."""
    tx = getattr(conn, "transaction", None)
    if callable(tx):
        with tx():
            yield
    else:
        yield


def prune_archive(root: Path, today: date, retention_days: int = ARCHIVE_RETENTION_DAYS) -> int:
    """Delete ``<root>/YYYY/MM/DD`` daily archive folders older than ``retention_days``."""
    if not root.exists():
        return 0
    cutoff = today - timedelta(days=retention_days)
    removed = 0
    for y_dir in sorted(root.iterdir()):
        if not y_dir.is_dir() or not y_dir.name.isdigit() or len(y_dir.name) != 4:
            continue
        for m_dir in sorted(y_dir.iterdir()):
            if not m_dir.is_dir() or not m_dir.name.isdigit() or len(m_dir.name) != 2:
                continue
            for d_dir in sorted(m_dir.iterdir()):
                if not d_dir.is_dir() or not d_dir.name.isdigit() or len(d_dir.name) != 2:
                    continue
                try:
                    folder_date = date(int(y_dir.name), int(m_dir.name), int(d_dir.name))
                except ValueError:
                    continue
                if folder_date < cutoff:
                    try:
                        shutil.rmtree(d_dir)
                        removed += 1
                    except OSError:
                        log.warning("news_archive_prune_failed", extra={"path": str(d_dir)})
            with contextlib.suppress(OSError):
                if not any(m_dir.iterdir()):
                    m_dir.rmdir()
        with contextlib.suppress(OSError):
            if not any(y_dir.iterdir()):
                y_dir.rmdir()
    return removed


class NewsCollector:
    name = "news"
    required_secrets: tuple[str, ...] = ()

    def __init__(
        self,
        clock: Callable[[], datetime] = _now,
        archive: HtmlArchive | None = None,
        *,
        max_run_s: float = DEFAULT_MAX_RUN_S,
        monotonic: Callable[[], float] = time.monotonic,
        archive_retention_days: int = ARCHIVE_RETENTION_DAYS,
    ):
        self.clock = clock
        self.archive = archive
        self.max_run_s = max_run_s
        self.monotonic = monotonic
        self.archive_retention_days = archive_retention_days

    def collect(self, ctx: RunCtx, *, since: datetime | None, until: datetime) -> CollectResult:
        cfg = ctx.settings.config.collect.news
        archive = self.archive or HtmlArchive(repo_path(cfg.archive_dir))
        tagger: Tagger | None = None
        cursor = ctx.cursor  # mutate in-place so base.py persists feed_failures on exception
        res = CollectResult(cursor=cursor)
        failed: dict[str, str] = {}
        deadline = self.monotonic() + self.max_run_s
        deadline_hit = False

        for source, url in cfg.feeds.items():
            if self.monotonic() >= deadline:
                deadline_hit = True
                log.warning("news_run_deadline_reached", extra={"before_feed": source})
                break
            try:
                entries = fetch_feed(ctx.http, source, url)
            except Exception as e:  # noqa: BLE001  (one feed down never stops the others)
                failed[source] = f"{type(e).__name__}: {e}"
                track_feed(cursor, source, False, cfg.feed_fail_alert_after, failed[source])
                continue
            track_feed(cursor, source, True, cfg.feed_fail_alert_after)
            new = self._unseen(ctx, entries)[: cfg.max_new_per_feed]
            if new and tagger is None:
                tagger = cached_tagger(
                    load_aliases(ctx.conn), ctx.settings.config.aliases.finance_cues
                )
            for e in new:
                if self.monotonic() >= deadline:
                    deadline_hit = True
                    log.warning("news_run_deadline_reached", extra={"feed": source})
                    break
                assert tagger is not None
                try:
                    with _savepoint(ctx.conn):
                        res.add("articles", self._ingest(ctx, e, archive, tagger))
                except Exception as err:  # noqa: BLE001  (one poison article never breaks the loop)
                    log.warning(
                        "article_ingest_failed",
                        extra={"feed": e.source, "url": e.canonical_url, "error": repr(err)},
                    )
                    self._mark_seen(ctx, e)
            ctx.conn.commit()  # each feed's articles are durable before the next feed
            if deadline_hit:
                break

        if cfg.feeds and len(failed) == len(cfg.feeds):
            log.warning(
                "all_news_feeds_failed",
                extra={"count": len(failed), "feeds": sorted(failed)},
            )
            raise RuntimeError(f"all {len(failed)} news feeds failed: {sorted(failed)}")

        today_utc = self.clock().astimezone(UTC).date()
        if cursor.get("last_archive_prune") != today_utc.isoformat():
            prune_archive(archive.root, today_utc, self.archive_retention_days)
            cursor["last_archive_prune"] = today_utc.isoformat()
        return res

    def _mark_seen(self, ctx: RunCtx, e: FeedEntry) -> None:
        try:
            with _savepoint(ctx.conn):
                insert_rows(
                    ctx.conn,
                    "article_seen",
                    ["url_hash", "simhash", "first_seen"],
                    [(e.url_hash, None, pit.first_seen(self.clock()))],
                )
        except Exception as err:  # noqa: BLE001
            log.warning(
                "article_seen_mark_failed",
                extra={"feed": e.source, "url": e.canonical_url, "error": repr(err)},
            )

    # ------------------------------------------------------------ internals
    @staticmethod
    def _unseen(ctx: RunCtx, entries: list[FeedEntry]) -> list[FeedEntry]:
        uniq: dict[str, FeedEntry] = {}
        for e in entries:
            uniq.setdefault(e.url_hash, e)
        if not uniq:
            return []
        seen = {
            r[0]
            for r in ctx.conn.execute(
                "SELECT url_hash FROM article_seen WHERE url_hash = ANY(%s)", (list(uniq),)
            ).fetchall()
        }
        return [e for h, e in uniq.items() if h not in seen]

    def _fetch_page(self, ctx: RunCtx, e: FeedEntry) -> tuple[str | None, int | None]:
        try:
            r = ctx.http.get(e.url)
            ct = (r.headers.get("content-type") or "").lower()
            if ct and "html" not in ct and "text/" not in ct:
                log.warning(
                    "article_non_html_skipped",
                    extra={"feed": e.source, "content_type": ct[:100]},
                )
                return None, r.status_code
            cl = r.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > MAX_PAGE_BYTES:
                log.warning(
                    "article_page_too_large",
                    extra={"feed": e.source, "bytes": int(cl)},
                )
                return None, r.status_code
            if len(r.content) > MAX_PAGE_BYTES:
                log.warning(
                    "article_page_too_large",
                    extra={"feed": e.source, "bytes": len(r.content)},
                )
                return None, r.status_code
            return r.text, r.status_code
        except HttpError as err:
            log.warning("article_fetch_failed", extra={"feed": e.source, "status": err.status})
            return None, err.status
        except Exception as err:  # noqa: BLE001
            log.warning("article_fetch_failed", extra={"feed": e.source, "error": repr(err)})
            return None, None

    def _ingest(
        self, ctx: RunCtx, e: FeedEntry, archive: HtmlArchive, tagger: Tagger
    ) -> InsertStats:
        cfg = ctx.settings.config.collect.news
        html, status = self._fetch_page(ctx, e)
        fetched_at = self.clock()
        archive.write(e.source, fetched_at, e.url, status, html)
        ex: Extracted = extract(html, e.url, cfg.min_words)

        title = strip_nul(e.title)
        summary = strip_nul(e.summary)
        guid = strip_nul(e.guid) if isinstance(e.guid, str) else e.guid
        text = ex.body or f"{title}\n{summary}"
        sh = simhash64(text, cfg.simhash.shingle)
        sh_signed = to_signed(sh) if sh is not None else None
        th = title_hash(title)
        released = pit.first_seen(self.clock())
        dup = find_title_dup(ctx.conn, th) or find_near_dup(
            ctx.conn, sh_signed, released, cfg.simhash.window_days, cfg.simhash.max_hamming
        )
        tickers = tagger.tag(f"{title}\n{ex.body or summary}", released.date())
        row = (
            e.canonical_url, e.url_hash, sh_signed, e.source, e.published_at, released, title,
            ex.body, tickers, ex.word_count, ex.status, guid, th, dup,
        )  # fmt: skip
        stats = insert_rows(ctx.conn, "articles", ARTICLE_COLS, [row])
        # Always mark seen (ON CONFLICT DO NOTHING) even when articles returned 0 inserted rows,
        # preventing infinite 15-min re-fetches of URLs already present in articles.
        insert_rows(
            ctx.conn,
            "article_seen",
            ["url_hash", "simhash", "first_seen"],
            [(e.url_hash, sh_signed, released)],
        )
        return stats
