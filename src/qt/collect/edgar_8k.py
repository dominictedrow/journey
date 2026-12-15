"""EDGAR 8-K text -> ``articles`` (source ``edgar_8k``), the deep training text for the news
models (Phase 8 step 1b, D-072, D-078). Weekly, after ``edgar_facts``; the first runs backfill
from ``edgar.eight_k.start`` in slices of ``max_filings_per_run``.

Per filer (the same CIK set as ``edgar_facts``): the 8-Ks in ``submissions`` (plus the older,
cached pages that reach back to ``start``) -> skip those already stored -> fetch the primary
document and up to ``max_exhibits`` EX-99.x exhibits (earnings 8-Ks are a cover page, and the
press release is EX-99.1) -> drop inline-XBRL headers and hidden text -> visible text -> one row.

- ``released_at`` = the acceptance time (true UTC); ``guid`` = the accession number; ``title`` =
  "<company> 8-K items <items>" (the items are the event label source, D-072 (c)); tickers = every
  asset mapped to the CIK.
- **Only filings older than ``models.news.window_hours`` are stored**, so an 8-K never enters a live
  news window (the live quota reads ``released_at`` in (T - window, T]). 8-Ks are training text
  until the SVM's 6-feed one-hot goes live.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

import lxml.html

from qt.collect.aliases import edgar_ua
from qt.collect.base import CollectResult, RunCtx, insert_rows
from qt.collect.edgar import EdgarFactsCollector, _utc
from qt.collect.news.feeds import canonical_url, url_hash

log = logging.getLogger("qt.collect.edgar_8k")

SOURCE = "edgar_8k"
FLUSH_BATCH = 50
COLS = [
    "url", "url_hash", "source", "published_at", "released_at", "title", "body", "tickers",
    "word_count", "extract_status", "guid",
]  # fmt: skip
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)


def _now() -> datetime:
    return datetime.now(UTC)


def visible_text(html: bytes | str) -> str:
    """The visible text of a filing document, whitespace collapsed. The inline-XBRL header and
    anything styled ``display:none`` are dropped (doc 08 §6.6: hidden text never reaches a model).
    Bytes are parsed as served, so the page's own charset wins (SEC pages are often cp1252).
    Not trafilatura: it is tuned for news pages and drops the tables of a press release."""
    if isinstance(html, str):
        cleaned: bytes | str = html.replace("\x00", "")
    elif not html.startswith((b"\xff\xfe", b"\xfe\xff")):
        cleaned = html.replace(b"\x00", b"")
    else:
        cleaned = html
    try:
        root = lxml.html.fromstring(cleaned)
    except (ValueError, lxml.etree.ParserError):
        return ""
    hidden = [
        el
        for el in root.iter()
        if isinstance(el.tag, str)
        and (el.tag.lower() == "ix:header" or _HIDDEN.search(el.get("style") or ""))
    ]
    for el in hidden:
        if el.getparent() is not None:  # an ancestor may already be gone
            el.drop_tree()
    # ponytail: one line of text, no paragraph breaks; keep block breaks if the LLM wants them
    return " ".join(" ".join(root.itertext()).split()).replace("\x00", "")


def exhibits(index_html: bytes | str, type_pattern: re.Pattern) -> list[str]:
    """File names of the documents whose Type (4th column of the filing index table) matches."""
    root = lxml.html.fromstring(index_html)
    out = []
    for tr in root.xpath("//table[contains(@class, 'tableFile')]//tr[td]"):
        tds, href = tr.xpath("./td"), tr.xpath(".//a/@href")
        if len(tds) >= 4 and href and type_pattern.search(tds[3].text_content().strip()):
            out.append(href[0].rsplit("/", 1)[-1])
    return out


def eight_ks(pages: list[dict[str, Any]], start: date, until: datetime) -> list[dict[str, Any]]:
    """The 8-Ks accepted in [start, until], from the ``recent`` block and older pages."""
    out = []
    for p in pages:
        cols = zip(p.get("accessionNumber", []), p.get("form", []),
                   p.get("acceptanceDateTime", []), p.get("primaryDocument", []),
                   p.get("items", []), strict=False)  # fmt: skip
        for acc, form, t, doc, items in cols:
            if form != "8-K" or not t or not doc:
                continue
            at = _utc(t)
            if at.date() >= start and at <= until:
                out.append({"acc": acc, "accepted": at, "doc": doc, "items": items or ""})
    return out


class Edgar8kCollector(EdgarFactsCollector):
    """Reuses the facts collector's UA guard, ``_get`` and the cached submissions pages."""

    name = SOURCE

    def __init__(self, clock: Callable[[], datetime] = _now) -> None:
        super().__init__(clock)

    def _bytes(self, ctx: RunCtx, url: str) -> bytes:
        return ctx.http.get(url, headers={"User-Agent": self._ua}).content

    def collect(self, ctx: RunCtx, *, since: datetime | None, until: datetime) -> CollectResult:
        self._ua = edgar_ua(ctx.settings)
        cfg = ctx.settings.config.collect.edgar
        k = cfg.eight_k
        min_words = ctx.settings.config.collect.news.min_words
        # an 8-K must be older than the live news window when stored (module docstring)
        window = timedelta(hours=ctx.settings.config.models.news.window_hours)
        cap = min(until, self.clock()) - window
        exhibit = re.compile(k.exhibit_pattern, re.I)
        cursor = dict(ctx.cursor)
        res = CollectResult(cursor=cursor)
        rows = ctx.conn.execute(
            "SELECT cik, array_agg(ticker ORDER BY ticker) FROM assets "
            "WHERE cik IS NOT NULL AND security_key IS NOT NULL GROUP BY cik ORDER BY cik"
        ).fetchall()
        if not rows:
            raise RuntimeError("no CIKs mapped: run aliases first")
        budget, stored, failed_docs, failed = k.max_filings_per_run, 0, 0, {}
        pending = 0
        for cik, tickers in rows:
            if budget <= 0:
                break
            cik10 = str(cik).zfill(10)
            try:
                sub = self._get(ctx, cfg.submissions_url.format(cik=cik10))
                pages = [sub["filings"]["recent"]] + [
                    self._page(ctx, f["name"]) for f in sub["filings"].get("files", [])
                    if (f.get("filingTo") or "9999") >= k.start.isoformat()
                ]  # fmt: skip
                found = eight_ks(pages, k.start, cap)
                urls = {
                    f["acc"]: canonical_url(
                        k.archive_url.format(
                            cik=int(cik10), acc=f["acc"].replace("-", ""), doc=f["doc"]
                        )
                    )
                    for f in found
                }
                have = {r[0] for r in ctx.conn.execute(
                    "SELECT url_hash FROM articles WHERE url_hash = ANY(%s)",
                    ([url_hash(u) for u in urls.values()],))}  # fmt: skip
                todo = [f for f in found if url_hash(urls[f["acc"]]) not in have]
                pending += max(0, len(todo) - budget)
                batch_todo = todo[:budget]
                budget -= len(batch_todo)
                new: list[tuple] = []
                for f in batch_todo:
                    try:
                        new.append(self._row(ctx, cik10, sub.get("name") or cik10, tickers, f,
                                             urls[f["acc"]], exhibit, min_words))  # fmt: skip
                    except Exception as e:  # noqa: BLE001  (one bad document never stops a filer)
                        failed_docs += 1
                        log.warning("edgar_8k_doc_failed",
                                    extra={"acc": f["acc"], "error": repr(e)})  # fmt: skip
                    if len(new) >= FLUSH_BATCH:
                        ins, errs = self._flush_batch(ctx, cik10, new, res)
                        stored += ins
                        failed_docs += errs
                        new.clear()
                if new:
                    ins, errs = self._flush_batch(ctx, cik10, new, res)
                    stored += ins
                    failed_docs += errs
            except Exception as e:  # noqa: BLE001  (one filer failing never stops the rest)
                ctx.conn.rollback()
                failed[cik10] = f"{type(e).__name__}: {e}"
                log.warning("edgar_8k_filer_failed", extra={"cik": cik10, "error": failed[cik10]})
        cursor.update(filers=len(rows), stored=stored, pending=pending, failed_docs=failed_docs,
                      failed=len(failed))  # fmt: skip
        if len(failed) > max(5, len(rows) // 20):
            raise RuntimeError(f"{len(failed)} EDGAR filers failed: "
                               f"{dict(list(failed.items())[:10])}")  # fmt: skip
        return res

    @staticmethod
    def _flush_batch(
        ctx: RunCtx, cik10: str, batch: list[tuple], res: CollectResult
    ) -> tuple[int, int]:
        """Insert and commit a batch of filings, falling back to per-filing on error."""
        try:
            stats = insert_rows(ctx.conn, "articles", COLS, batch)
            ctx.conn.commit()
            res.add("articles", stats)
            return stats.inserted, 0
        except Exception as e:  # noqa: BLE001
            ctx.conn.rollback()
            log.warning(
                "edgar_8k_batch_insert_failed",
                extra={"cik": cik10, "size": len(batch), "error": repr(e)},
            )
            inserted, failed_docs = 0, 0
            for row in batch:
                try:
                    stats = insert_rows(ctx.conn, "articles", COLS, [row])
                    ctx.conn.commit()
                    res.add("articles", stats)
                    inserted += stats.inserted
                except Exception as row_err:  # noqa: BLE001
                    ctx.conn.rollback()
                    failed_docs += 1
                    log.warning(
                        "edgar_8k_row_insert_failed",
                        extra={"cik": cik10, "acc": row[10], "error": repr(row_err)},
                    )
            return inserted, failed_docs

    def _row(self, ctx: RunCtx, cik10: str, company: str, tickers: list[str], f: dict,
             url: str, exhibit: re.Pattern, min_words: int) -> tuple:  # fmt: skip
        k = ctx.settings.config.collect.edgar.eight_k
        acc = f["acc"].replace("-", "")
        parts = [visible_text(self._bytes(ctx, url))]
        if k.max_exhibits:
            index = self._bytes(ctx, k.index_url.format(cik=int(cik10), acc=acc, accd=f["acc"]))
            for n in exhibits(index, exhibit)[: k.max_exhibits]:
                doc = k.archive_url.format(cik=int(cik10), acc=acc, doc=n)
                parts.append(visible_text(self._bytes(ctx, doc)))
        body = "\n\n".join(p for p in parts if p) or None
        n = len(body.split()) if body else 0
        status = "failed" if not body else ("ok" if n >= min_words else "short")
        title = f"{company} 8-K items {f['items']}".replace("\x00", "").strip()
        return (url, url_hash(url), SOURCE, f["accepted"], f["accepted"], title, body,
                list(tickers), n, status, f["acc"])  # fmt: skip
