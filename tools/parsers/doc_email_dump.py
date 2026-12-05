#!/usr/bin/env python3
"""Compact parser for engineering email threads (.eml, .mbox) and Word specs (.docx).

Designed for the PLE Agent Harness container (2 CPU / 4 GB RAM, offline):
  - .eml / .mbox: Parses RFC-5322 headers (normalized ISO-8601 dates), sorts
    threads chronologically, strips duplicated `>` and Outlook quoted reply
    chains (while preserving inline point-by-point context and math `> 10 MW`),
    inventories attachments (filename, MIME, byte size), and flags late-breaking
    constraint overrides (`supersede`, `revised`, `ignore previous`,
    `updated limit`, `addendum`, etc.).
  - .docx: Extracts core document properties, deduplicated section headers and
    footers (including header/footer title-block tables where revision tags
    hide), body heading hierarchy + paragraphs + aligned Markdown tables in
    document order, AND directly inspects OOXML (`word/document.xml`,
    `word/comments.xml`, `word/header*.xml`, `word/footer*.xml`) to recover
    Tracked Changes (`w:ins` / `w:del` — both of which naive `paragraph.text`
    silently drops in python-docx!) and anchored Reviewer Comments (`w:comment`).

CLI usage:
    python doc_email_dump.py <file.eml|file.mbox|file.docx> [--json]

Library usage:
    from doc_email_dump import dump_document, format_compact
    data = dump_document("spec.docx")
    text = format_compact(data)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import email
from email import policy
from email.message import EmailMessage, Message
from email.utils import getaddresses, parsedate_to_datetime
import html
from html.parser import HTMLParser
import json
import mailbox
from pathlib import Path
import re
import sys
from typing import Any
import zipfile

try:
    import docx  # type: ignore
except ImportError:  # pragma: no cover
    docx = None

try:
    from lxml import etree as ET  # type: ignore
except ImportError:  # pragma: no cover
    import xml.etree.ElementTree as ET  # type: ignore


# ---------------------------------------------------------------------------
# Constants & XML Namespaces
# ---------------------------------------------------------------------------

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
CP_NS = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
DC_NS = "http://purl.org/dc/elements/1.1/"
DCTERMS_NS = "http://purl.org/dc/terms/"

W = f"{{{W_NS}}}"
MC = f"{{{MC_NS}}}"

# Late-breaking engineering constraint override triggers
OVERRIDE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("supersede", re.compile(r"\bsupersed(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("revised", re.compile(r"\brevis(?:ed|ion)\b|\brev\.?\s*[0-9a-z]+\b", re.IGNORECASE)),
    (
        "ignore previous",
        re.compile(
            r"\b(?:ignore|disregard)\s+(?:all\s+)?(?:previous|prior|earlier)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "updated limit",
        re.compile(
            r"\b(?:updated|revised|new|reduced|derated|governing)\s+"
            r"(?:limit|capacity|rating|cap|threshold|ceiling|export|setpoint)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "addendum",
        re.compile(
            r"\b(?:addendum|addenda|errata|corrigendum|amendment|override|overrides)\b",
            re.IGNORECASE,
        ),
    ),
]

# Attribution lines immediately preceding quoted email blocks
_ON_WROTE_SINGLE_RE = re.compile(r"^\s*On\s+.+?\bwrote:\s*$", re.IGNORECASE)
_ON_START_RE = re.compile(r"^\s*On\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun|\d{1,4}|\w+\s+\d{1,2})\b", re.IGNORECASE)
_WROTE_END_RE = re.compile(r"\bwrote:\s*$", re.IGNORECASE)
_ORIGINAL_MSG_SEP_RE = re.compile(
    r"^\s*(?:-{3,}\s*(?:Original Message|Forwarded [Mm]essage)\s*-{3,}|_{8,})\s*$"
)
_OUTLOOK_HEADER_BLOCK_RE = re.compile(
    r"^\s*From:\s+.+\n\s*(?:Sent|Date):\s+.+\n\s*To:\s+.+\n(?:\s*Cc:\s+.+\n)?\s*Subject:\s+.+",
    re.IGNORECASE | re.MULTILINE,
)
_QUOTE_LINE_RE = re.compile(r"^\s*(>+)(.*)$")
# Guard against stripping standalone mathematical inequalities like `> 10 MW` or `>= 95%`
_MATH_INEQUALITY_RE = re.compile(r"^\s*>\s*=?\s*[$+-]?\d+(?:[.,]\d+)?\s*(?:%|kW|MW|MVA|kV|V|A|Hz|mm|cm|m|ft|in|psi|kPa|MPa|kip|psf|ksf|°C|°F|s|ms|h)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# HTML Fallback Stripper (for HTML-only emails)
# ---------------------------------------------------------------------------

class _HTMLToTextParser(HTMLParser):
    """Lightweight stdlib HTML-to-text converter that drops quoted blockquotes."""

    _BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "hr"}
    _SKIP_TAGS = {"style", "script", "head"}

    def __init__(self, strip_blockquotes: bool = True) -> None:
        super().__init__()
        self.strip_blockquotes = strip_blockquotes
        self._chunks: list[str] = []
        self._skip_depth = 0
        self._quote_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self.strip_blockquotes:
            if t == "blockquote" or attr_map.get("id") == "divRplyFwdMsg" or "gmail_quote" in attr_map.get("class", ""):
                self._quote_depth += 1
                return
        if self._skip_depth == 0 and self._quote_depth == 0:
            if t in self._BLOCK_TAGS:
                self._chunks.append("\n")
            elif t in {"td", "th"}:
                self._chunks.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self.strip_blockquotes and t in {"blockquote", "div"} and self._quote_depth > 0:
            if t == "blockquote":
                self._quote_depth -= 1
        elif self._skip_depth == 0 and self._quote_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._quote_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = html.unescape("".join(self._chunks))
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


# ---------------------------------------------------------------------------
# Override Detection Helpers
# ---------------------------------------------------------------------------

def detect_override_signals(text: str) -> list[dict[str, Any]]:
    """Scan text line-by-line / sentence-by-sentence for late-breaking constraint overrides."""
    if not text or not text.strip():
        return []
    signals: list[dict[str, Any]] = []
    seen_excerpts: set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        matched = [label for label, pat in OVERRIDE_PATTERNS if pat.search(line)]
        if matched:
            excerpt = line if len(line) <= 240 else line[:237] + "..."
            norm_key = re.sub(r"\s+", " ", excerpt.lower())
            if norm_key not in seen_excerpts:
                seen_excerpts.add(norm_key)
                signals.append({"matched_terms": matched, "excerpt": excerpt})
    return signals


def _human_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes / (1024 * 1024):.2f} MiB"


# ---------------------------------------------------------------------------
# Email (.eml / .mbox) Parsing & Quote-Chain Deduplication
# ---------------------------------------------------------------------------

def _decode_header_str(msg: Message, name: str) -> str:
    val = msg.get(name)
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def _parse_address_list(msg: Message, header_name: str) -> list[str]:
    values = msg.get_all(header_name, [])
    if not values:
        return []
    parsed = getaddresses([str(v) for v in values])
    formatted: list[str] = []
    for realname, addr in parsed:
        realname = re.sub(r"\s+", " ", realname).strip()
        addr = addr.strip()
        if realname and addr:
            formatted.append(f"{realname} <{addr}>")
        elif addr:
            formatted.append(addr)
        elif realname:
            formatted.append(realname)
    return formatted


def _normalize_email_date(raw_date: str) -> tuple[str | None, str | None, float]:
    """Return (iso_local_or_offset, iso_utc, epoch_seconds)."""
    if not raw_date:
        return None, None, float("inf")
    try:
        dt = parsedate_to_datetime(raw_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        iso_orig = dt.isoformat()
        dt_utc = dt.astimezone(timezone.utc)
        iso_utc = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        return iso_orig, iso_utc, dt_utc.timestamp()
    except Exception:
        return raw_date.strip(), None, float("inf")


def _extract_email_body_and_attachments(
    msg: Message,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract preferred plain-text body (with HTML fallback) and attachment inventory."""
    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[dict[str, Any]] = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition", "")).lower()
            filename = part.get_filename()
            payload_bytes = part.get_payload(decode=True) or b""

            is_attachment = (
                "attachment" in disp
                or bool(filename)
                or (ctype not in {"text/plain", "text/html"} and len(payload_bytes) > 0)
            )
            if is_attachment:
                attachments.append(
                    {
                        "filename": str(filename) if filename else f"unnamed_{len(attachments) + 1}.bin",
                        "mime_type": ctype,
                        "size_bytes": len(payload_bytes),
                    }
                )
                continue

            charset = part.get_content_charset() or "utf-8"
            text = payload_bytes.decode(charset, errors="replace")
            if ctype == "text/plain":
                plain_parts.append(text)
            elif ctype == "text/html":
                html_parts.append(text)
    else:
        ctype = msg.get_content_type()
        payload_bytes = msg.get_payload(decode=True)
        if payload_bytes is None:
            raw_payload = msg.get_payload()
            text = raw_payload if isinstance(raw_payload, str) else ""
        else:
            charset = msg.get_content_charset() or "utf-8"
            text = payload_bytes.decode(charset, errors="replace")
        if ctype == "text/html":
            html_parts.append(text)
        else:
            plain_parts.append(text)

    if plain_parts:
        body = "\n\n".join(p.strip("\r\n") for p in plain_parts if p.strip())
    elif html_parts:
        parser = _HTMLToTextParser(strip_blockquotes=True)
        parser.feed("\n".join(html_parts))
        body = parser.get_text()
    else:
        body = ""

    body = body.replace("\r\n", "\n").replace("\r", "\n")
    return body, attachments


def _norm_line_fingerprint(line: str) -> str:
    s = re.sub(r"^\s*>+\s*", "", line).strip().lower()
    return re.sub(r"\s+", " ", s)


def _is_attribution_block(lines: list[str], end_idx: int) -> int:
    """Return number of trailing attribution lines ending at `end_idx` (`On ... wrote:`)."""
    if end_idx < 0:
        return 0
    ln = lines[end_idx].strip()
    if not ln:
        return 0
    if _ON_WROTE_SINGLE_RE.match(ln):
        return 1
    if _WROTE_END_RE.search(ln):
        for lookback in (1, 2):
            start = end_idx - lookback
            if start >= 0 and _ON_START_RE.match(lines[start].strip()):
                return lookback + 1
    return 0


def strip_quoted_replies(
    raw_body: str,
    seen_line_fingerprints: set[str] | None = None,
) -> tuple[str, int, int]:
    """Strip duplicated `>` reply chains and Outlook trailing history blocks.

    Preserves:
      - Standalone mathematical inequalities (`> 10 MW`, `>= 98%`)
      - Short 1-2 line inline quotes when directly answered below by unquoted prose
      - Forwarded blocks whose content has NOT appeared earlier in the thread

    Returns `(clean_body, stripped_line_count, stripped_char_count)`.
    """
    if not raw_body:
        return "", 0, 0

    seen = seen_line_fingerprints if seen_line_fingerprints is not None else set()
    working = raw_body

    # 1. Check Outlook-style trailing separator (`-----Original Message-----` or `From:/Sent:/To:/Subject:`)
    sep_match = _ORIGINAL_MSG_SEP_RE.search(working)
    outlook_match = _OUTLOOK_HEADER_BLOCK_RE.search(working)
    cut_pos: int | None = None

    candidates = [m.start() for m in (sep_match, outlook_match) if m is not None]
    if candidates:
        pos = min(candidates)
        tail = working[pos:]
        tail_content_lines = [
            _norm_line_fingerprint(ln)
            for ln in tail.splitlines()
            if len(_norm_line_fingerprint(ln)) >= 18
            and not ln.strip().lower().startswith(("from:", "sent:", "date:", "to:", "cc:", "subject:", "---", "___"))
        ]
        if tail_content_lines:
            overlap = sum(1 for fp in tail_content_lines if fp in seen) / len(tail_content_lines)
            # Strip if duplicated from earlier messages OR if preceded by non-empty reply text and separator is Original Message
            is_orig_reply = bool(sep_match and "original message" in sep_match.group(0).lower() and working[:pos].strip())
            if overlap >= 0.45 or is_orig_reply:
                cut_pos = pos

    stripped_lines = 0
    stripped_chars = 0
    if cut_pos is not None:
        tail_removed = working[cut_pos:]
        stripped_lines += sum(1 for ln in tail_removed.splitlines() if ln.strip())
        stripped_chars += len(tail_removed)
        working = working[:cut_pos].rstrip()

    lines = working.splitlines()
    n = len(lines)

    # Classify each line as quote vs non-quote (protecting standalone math inequalities like `> 10 MW`)
    is_quote = [False] * n
    quote_depth = [0] * n
    for i, ln in enumerate(lines):
        m = _QUOTE_LINE_RE.match(ln)
        if not m:
            continue
        depth = len(m.group(1))
        fp = _norm_line_fingerprint(ln)
        prev_is_q_or_attr = (i > 0 and (is_quote[i - 1] or _is_attribution_block(lines, i - 1) > 0))
        next_looks_q = (i + 1 < n and bool(_QUOTE_LINE_RE.match(lines[i + 1])))
        if depth == 1 and _MATH_INEQUALITY_RE.match(ln) and not prev_is_q_or_attr and not next_looks_q and fp not in seen:
            continue
        is_quote[i] = True
        quote_depth[i] = depth

    # Identify contiguous quote spans (allowing blank lines strictly inside quote blocks)
    keep = [True] * n
    i = 0
    while i < n:
        if not is_quote[i]:
            i += 1
            continue
        start = i
        end = i
        while end + 1 < n:
            if is_quote[end + 1]:
                end += 1
            elif not lines[end + 1].strip() and end + 2 < n and is_quote[end + 2]:
                end += 1
            else:
                break

        # Check whether any meaningful unquoted prose appears AFTER this quote block
        has_following_unquoted = any(
            lines[k].strip() and not is_quote[k] and _is_attribution_block(lines, k) == 0
            for k in range(end + 1, n)
        )

        # Also check attribution header right above `start`
        attr_check_idx = start - 1
        while attr_check_idx >= 0 and not lines[attr_check_idx].strip():
            attr_check_idx -= 1
        attr_len = _is_attribution_block(lines, attr_check_idx)

        if not has_following_unquoted:
            # Trailing quote chain: strip entire quote block + attribution header
            if attr_len > 0:
                for k in range(attr_check_idx - attr_len + 1, start):
                    if keep[k]:
                        keep[k] = False
                        if lines[k].strip():
                            stripped_lines += 1
                        stripped_chars += len(lines[k]) + 1
            for k in range(start, end + 1):
                keep[k] = False
                if lines[k].strip():
                    stripped_lines += 1
                stripped_chars += len(lines[k]) + 1
        else:
            # Inline reply block: drop nested history (`>>`) and attribution noise,
            # keep at most the last 2 single-level `>` context lines right above the answer
            single_level_indices = [
                k for k in range(start, end + 1) if is_quote[k] and quote_depth[k] == 1 and lines[k].strip()
            ]
            preserve_set = set(single_level_indices[-2:])
            if attr_len > 0:
                for k in range(attr_check_idx - attr_len + 1, start):
                    if keep[k]:
                        keep[k] = False
                        if lines[k].strip():
                            stripped_lines += 1
                        stripped_chars += len(lines[k]) + 1
            for k in range(start, end + 1):
                if k not in preserve_set:
                    keep[k] = False
                    if lines[k].strip():
                        stripped_lines += 1
                    stripped_chars += len(lines[k]) + 1

        i = end + 1

    kept_lines = [lines[idx] for idx in range(n) if keep[idx]]
    clean = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    return clean, stripped_lines, stripped_chars


def _load_email_messages(path: Path) -> list[Message]:
    suffix = path.suffix.lower()
    if suffix == ".mbox":
        mbox_obj = mailbox.mbox(str(path), factory=lambda f: email.message_from_binary_file(f, policy=policy.default))
        try:
            return list(mbox_obj)
        finally:
            mbox_obj.close()
    else:
        raw_bytes = path.read_bytes()
        # Support single .eml or concatenated From_ mbox-like files renamed .eml
        if raw_bytes.startswith(b"From ") and b"\nFrom " in raw_bytes:
            mbox_obj = mailbox.mbox(str(path), factory=lambda f: email.message_from_binary_file(f, policy=policy.default))
            try:
                msgs = list(mbox_obj)
                if len(msgs) > 1:
                    return msgs
            finally:
                mbox_obj.close()
        return [email.message_from_bytes(raw_bytes, policy=policy.default)]


def dump_email(path: Path) -> dict[str, Any]:
    """Parse `.eml` or `.mbox` into chronological, quote-deduplicated dictionary."""
    raw_msgs = _load_email_messages(path)
    prelim: list[dict[str, Any]] = []

    for orig_idx, msg in enumerate(raw_msgs, start=1):
        from_list = _parse_address_list(msg, "From")
        from_str = from_list[0] if from_list else _decode_header_str(msg, "From")
        to_list = _parse_address_list(msg, "To")
        cc_list = _parse_address_list(msg, "Cc")
        raw_date = _decode_header_str(msg, "Date")
        date_iso, date_utc, epoch = _normalize_email_date(raw_date)
        subject = _decode_header_str(msg, "Subject")
        msg_id = _decode_header_str(msg, "Message-ID") or f"<synthetic-idx-{orig_idx}>"
        in_reply_to = _decode_header_str(msg, "In-Reply-To") or None
        refs_raw = _decode_header_str(msg, "References")
        references = re.findall(r"<[^>]+>", refs_raw) if refs_raw else []

        raw_body, attachments = _extract_email_body_and_attachments(msg)
        prelim.append(
            {
                "original_index": orig_idx,
                "epoch": epoch,
                "date": date_iso,
                "date_utc": date_utc,
                "from": from_str,
                "to": to_list,
                "cc": cc_list,
                "subject": subject,
                "message_id": msg_id,
                "in_reply_to": in_reply_to,
                "references": references,
                "raw_body": raw_body,
                "attachments": attachments,
            }
        )

    # Sort chronologically by UTC epoch, preserving original_index on ties
    prelim.sort(key=lambda item: (item["epoch"], item["original_index"]))

    # Compute thread depth & reply target message numbers
    id_to_chrono_idx: dict[str, int] = {}
    id_to_depth: dict[str, int] = {}
    for chrono_idx, item in enumerate(prelim, start=1):
        id_to_chrono_idx[item["message_id"]] = chrono_idx

    seen_fingerprints: set[str] = set()
    messages_out: list[dict[str, Any]] = []
    all_overrides: list[dict[str, Any]] = []
    participants_seen: dict[str, None] = {}
    subjects_seen: dict[str, None] = {}

    for chrono_idx, item in enumerate(prelim, start=1):
        parent_id = item["in_reply_to"]
        if parent_id and parent_id in id_to_depth:
            depth = id_to_depth[parent_id] + 1
        elif item["references"]:
            known_depths = [id_to_depth[r] for r in item["references"] if r in id_to_depth]
            depth = (max(known_depths) + 1) if known_depths else 0
        else:
            depth = 0
        id_to_depth[item["message_id"]] = depth

        clean_body, stripped_lines, stripped_chars = strip_quoted_replies(
            item["raw_body"], seen_fingerprints
        )

        # Register clean lines into seen_fingerprints for downstream quote deduplication
        for ln in clean_body.splitlines():
            fp = _norm_line_fingerprint(ln)
            if len(fp) >= 12:
                seen_fingerprints.add(fp)

        # Detect late-breaking constraint overrides ONLY in new unquoted content + subject
        subj_clean = re.sub(r"^(?:\s*(?:re|fw|fwd)\s*:\s*)+", "", item["subject"], flags=re.IGNORECASE)
        scan_text = f"{subj_clean}\n{clean_body}".strip()
        signals = detect_override_signals(scan_text)

        for sig in signals:
            all_overrides.append(
                {
                    "source_location": f"Message #{chrono_idx} ({item['message_id']})",
                    "date": item["date"],
                    "author_or_sender": item["from"],
                    "matched_terms": sig["matched_terms"],
                    "excerpt": sig["excerpt"],
                }
            )

        for addr in [item["from"], *item["to"], *item["cc"]]:
            if addr:
                participants_seen[addr] = None
        if subj_clean:
            subjects_seen[subj_clean] = None

        reply_to_index = id_to_chrono_idx.get(parent_id) if parent_id else None
        messages_out.append(
            {
                "index": chrono_idx,
                "original_index": item["original_index"],
                "message_id": item["message_id"],
                "in_reply_to": parent_id,
                "reply_to_index": reply_to_index,
                "references": item["references"],
                "thread_depth": depth,
                "date": item["date"],
                "date_utc": item["date_utc"],
                "from": item["from"],
                "to": item["to"],
                "cc": item["cc"],
                "subject": item["subject"],
                "body": clean_body,
                "raw_body_chars": len(item["raw_body"]),
                "clean_body_chars": len(clean_body),
                "stripped_quote_lines": stripped_lines,
                "stripped_quote_chars": stripped_chars,
                "attachments": item["attachments"],
                "override_signals": signals,
            }
        )

    dates_valid = [m["date"] for m in messages_out if m["date"]]
    total_raw_chars = sum(m["raw_body_chars"] for m in messages_out)
    total_clean_chars = sum(m["clean_body_chars"] for m in messages_out)
    total_stripped_chars = sum(m["stripped_quote_chars"] for m in messages_out)
    total_attachments = sum(len(m["attachments"]) for m in messages_out)

    return {
        "path": str(path),
        "format": "mbox" if path.suffix.lower() == ".mbox" else "eml",
        "file_size_bytes": path.stat().st_size,
        "message_count": len(messages_out),
        "thread_subjects": list(subjects_seen.keys()),
        "participants": list(participants_seen.keys()),
        "date_range": {
            "earliest": dates_valid[0] if dates_valid else None,
            "latest": dates_valid[-1] if dates_valid else None,
        },
        "constraint_overrides": all_overrides,
        "messages": messages_out,
        "stats": {
            "total_raw_body_chars": total_raw_chars,
            "total_clean_body_chars": total_clean_chars,
            "total_stripped_quote_chars": total_stripped_chars,
            "body_char_reduction_pct": round(
                100.0 * (1.0 - total_clean_chars / max(total_raw_chars, 1)), 1
            ),
            "total_attachments": total_attachments,
            "override_signal_count": len(all_overrides),
        },
    }


# ---------------------------------------------------------------------------
# DOCX Parsing (Properties, Headers/Footers, Tables, Tracked Changes, Comments)
# ---------------------------------------------------------------------------

def _local_tag(elem: Any) -> str:
    tag = elem.tag
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _w_attr(elem: Any, name: str) -> str:
    return elem.get(f"{W}{name}") or elem.get(name) or ""


def _parse_docx_comments_xml(zf: zipfile.ZipFile) -> dict[str, dict[str, Any]]:
    """Parse `word/comments.xml` into `{comment_id: {id, author, initials, date, text}}`."""
    comments: dict[str, dict[str, Any]] = {}
    if "word/comments.xml" not in zf.namelist():
        return comments

    root = ET.fromstring(zf.read("word/comments.xml"))
    for c_elem in root.iter(f"{W}comment"):
        cid = _w_attr(c_elem, "id")
        author = _w_attr(c_elem, "author") or "Unknown"
        initials = _w_attr(c_elem, "initials") or None
        date = _w_attr(c_elem, "date") or None
        para_texts: list[str] = []
        for p_elem in c_elem.findall(f".//{W}p"):
            chunks: list[str] = []
            for node in p_elem.iter():
                lt = _local_tag(node)
                if lt in {"t", "delText"} and node.text:
                    chunks.append(node.text)
                elif lt == "tab":
                    chunks.append("\t")
                elif lt in {"br", "cr"}:
                    chunks.append("\n")
            pt = "".join(chunks).strip()
            if pt:
                para_texts.append(pt)
        comments[cid] = {
            "id": cid,
            "author": author,
            "initials": initials,
            "date": date,
            "anchored_text": "",
            "location": "",
            "text": " ".join(para_texts).strip(),
        }
    return comments


def _collect_run_subtree_text(elem: Any, include_del: bool = False) -> str:
    """Collect text inside an `<w:ins>` or `<w:del>` subtree."""
    parts: list[str] = []
    for node in elem.iter():
        lt = _local_tag(node)
        if lt == "t" and not include_del and node.text:
            parts.append(node.text)
        elif lt == "delText" and include_del and node.text:
            parts.append(node.text)
        elif lt == "t" and include_del and node.text:
            parts.append(node.text)
        elif lt == "tab":
            parts.append("\t")
        elif lt in {"br", "cr"}:
            parts.append("\n")
    return "".join(parts)


class _DocxXMLWalker:
    """Stateful OOXML walker capturing effective text, diff markup, tracked changes, and comment anchors."""

    def __init__(
        self,
        comments_map: dict[str, dict[str, Any]],
        style_map: dict[str, tuple[str, int | None]],
    ) -> None:
        self.comments_map = comments_map
        self.style_map = style_map  # styleId -> (style_name, heading_level)
        self.active_comments: list[str] = []
        self.comment_anchor_buffers: dict[str, list[str]] = {cid: [] for cid in comments_map}
        self.tracked_changes: list[dict[str, Any]] = []

    def _record_anchor_text(self, token: str, location: str) -> None:
        if not token:
            return
        for cid in self.active_comments:
            self.comment_anchor_buffers.setdefault(cid, []).append(token)
            if cid in self.comments_map and not self.comments_map[cid]["location"]:
                self.comments_map[cid]["location"] = location

    def walk_paragraph(
        self,
        p_elem: Any,
        location: str,
    ) -> dict[str, Any]:
        eff_parts: list[str] = []
        ann_parts: list[str] = []
        para_comment_ids: list[str] = []
        local_changes_start = len(self.tracked_changes)
        textbox_paras: list[str] = []

        # Detect paragraph style & heading level
        style_id = ""
        outline_lvl: int | None = None
        is_list_item = False
        p_pr = p_elem.find(f"{W}pPr")
        if p_pr is not None:
            p_style = p_pr.find(f"{W}pStyle")
            if p_style is not None:
                style_id = _w_attr(p_style, "val")
            out_el = p_pr.find(f"{W}outlineLvl")
            if out_el is not None:
                val = _w_attr(out_el, "val")
                if val.isdigit() and int(val) < 9:
                    outline_lvl = int(val) + 1
            if p_pr.find(f"{W}numPr") is not None:
                is_list_item = True

        style_name, mapped_heading = self.style_map.get(style_id, (style_id or "Normal", None))
        heading_level = mapped_heading
        if heading_level is None:
            m_head = re.match(r"^heading\s*(\d+)$", style_name.strip(), re.IGNORECASE)
            if m_head:
                heading_level = int(m_head.group(1))
            elif outline_lvl is not None:
                heading_level = outline_lvl

        def _visit(node: Any) -> None:
            lt = _local_tag(node)

            # Skip VML fallback inside <mc:AlternateContent> to prevent duplicate textboxes
            if node.tag == f"{MC}Fallback":
                return

            # Extract floating textboxes separately so they don't splice mid-word
            if lt == "txbxContent":
                for sub_p in node.findall(f".//{W}p"):
                    sub_res = self.walk_paragraph(sub_p, f"{location} [Textbox]")
                    if sub_res["annotated_text"].strip():
                        textbox_paras.append(sub_res["annotated_text"].strip())
                return

            if lt == "commentRangeStart":
                cid = _w_attr(node, "id")
                if cid and cid not in self.active_comments:
                    self.active_comments.append(cid)
                if cid and cid not in para_comment_ids:
                    para_comment_ids.append(cid)
                if cid in self.comments_map and not self.comments_map[cid]["location"]:
                    self.comments_map[cid]["location"] = location
                return

            if lt == "commentRangeEnd":
                cid = _w_attr(node, "id")
                if cid in self.active_comments:
                    self.active_comments.remove(cid)
                return

            if lt == "commentReference":
                cid = _w_attr(node, "id")
                if cid:
                    if cid not in para_comment_ids:
                        para_comment_ids.append(cid)
                    ann_parts.append(f" [Comment #{cid}]")
                    if cid in self.comments_map and not self.comments_map[cid]["location"]:
                        self.comments_map[cid]["location"] = location
                return

            if lt in {"ins", "moveTo"}:
                ins_text = _collect_run_subtree_text(node, include_del=False)
                # Also check comment markers nested inside <w:ins>
                for cm_ref in node.findall(f".//{W}commentReference"):
                    cid = _w_attr(cm_ref, "id")
                    if cid and cid not in para_comment_ids:
                        para_comment_ids.append(cid)
                if ins_text:
                    eff_parts.append(ins_text)
                    ann_parts.append(f"{{+{ins_text}+}}")
                    self._record_anchor_text(ins_text, location)
                    self.tracked_changes.append(
                        {
                            "id": _w_attr(node, "id"),
                            "change_type": "ins",
                            "author": _w_attr(node, "author") or "Unknown",
                            "date": _w_attr(node, "date") or None,
                            "text": ins_text,
                            "location": location,
                            "context": "",  # populated once full paragraph is built
                        }
                    )
                return

            if lt in {"del", "moveFrom"}:
                del_text = _collect_run_subtree_text(node, include_del=True)
                if del_text:
                    ann_parts.append(f"[-{del_text}-]")
                    self._record_anchor_text(del_text, location)
                    self.tracked_changes.append(
                        {
                            "id": _w_attr(node, "id"),
                            "change_type": "del",
                            "author": _w_attr(node, "author") or "Unknown",
                            "date": _w_attr(node, "date") or None,
                            "text": del_text,
                            "location": location,
                            "context": "",
                        }
                    )
                return

            # Skip field instruction syntax (`PAGE`, `MERGEFORMAT`) while keeping cached field display value `w:t`
            if lt in {"instrText", "delInstrText"}:
                return

            if lt == "t":
                txt = node.text or ""
                if txt:
                    eff_parts.append(txt)
                    ann_parts.append(txt)
                    self._record_anchor_text(txt, location)
                return

            if lt == "tab":
                eff_parts.append("\t")
                ann_parts.append("\t")
                return

            if lt in {"br", "cr"}:
                eff_parts.append("\n")
                ann_parts.append("\n")
                return

            for child in node:
                _visit(child)

        for child in p_elem:
            _visit(child)

        eff_text = "".join(eff_parts).strip()
        ann_text = "".join(ann_parts).strip()
        if is_list_item and heading_level is None and eff_text and not eff_text.startswith(("-", "*", "•")):
            eff_text = f"- {eff_text}"
            ann_text = f"- {ann_text}"

        # Backfill context on tracked changes recorded inside this paragraph
        has_changes = len(self.tracked_changes) > local_changes_start
        for idx in range(local_changes_start, len(self.tracked_changes)):
            self.tracked_changes[idx]["context"] = ann_text

        # Backfill point comments that had no rangeStart..rangeEnd text
        for cid in para_comment_ids:
            if cid in self.comments_map and not self.comment_anchor_buffers.get(cid):
                self.comment_anchor_buffers[cid] = [eff_text or ann_text]

        return {
            "style": style_name,
            "heading_level": heading_level,
            "text": eff_text,
            "annotated_text": ann_text,
            "comment_ids": para_comment_ids,
            "has_tracked_changes": has_changes,
            "textbox_paragraphs": textbox_paras,
        }

    def walk_table(
        self,
        tbl_elem: Any,
        table_idx: int,
        section_heading: str | None,
        location_prefix: str = "",
    ) -> dict[str, Any]:
        rows_eff: list[list[str]] = []
        rows_ann: list[list[str]] = []
        tbl_comments: list[str] = []
        has_changes = False
        header_labels: list[str] = []

        for r_idx, tr in enumerate(tbl_elem.findall(f"{W}tr"), start=1):
            row_eff: list[str] = []
            row_ann: list[str] = []
            col_cursor = 1
            for tc in tr.findall(f"{W}tc"):
                col_name = (
                    header_labels[col_cursor - 1]
                    if r_idx > 1 and (col_cursor - 1) < len(header_labels) and header_labels[col_cursor - 1]
                    else f"Col {col_cursor}"
                )
                loc = f"{location_prefix}Table #{table_idx}, Row {r_idx}, {col_name}".strip()
                cell_eff_parts: list[str] = []
                cell_ann_parts: list[str] = []

                for p_elem in tc.findall(f"{W}p"):
                    p_res = self.walk_paragraph(p_elem, loc)
                    if p_res["text"]:
                        cell_eff_parts.append(p_res["text"])
                    if p_res["annotated_text"]:
                        cell_ann_parts.append(p_res["annotated_text"])
                    if p_res["has_tracked_changes"]:
                        has_changes = True
                    for cid in p_res["comment_ids"]:
                        if cid not in tbl_comments:
                            tbl_comments.append(cid)

                c_eff = " / ".join(s.replace("\n", " ").strip() for s in cell_eff_parts if s.strip())
                c_ann = " / ".join(s.replace("\n", " ").strip() for s in cell_ann_parts if s.strip())

                # Respect horizontal gridSpan without repeating merged text
                span = 1
                tc_pr = tc.find(f"{W}tcPr")
                if tc_pr is not None:
                    gs = tc_pr.find(f"{W}gridSpan")
                    if gs is not None:
                        val = _w_attr(gs, "val")
                        if val.isdigit() and int(val) > 1:
                            span = int(val)

                row_eff.append(c_eff)
                row_ann.append(c_ann)
                for _ in range(span - 1):
                    row_eff.append("")
                    row_ann.append("")
                col_cursor += span

            if r_idx == 1:
                header_labels = [h.strip() for h in row_eff]
            if any(cell.strip() for cell in row_ann) or any(cell.strip() for cell in row_eff):
                rows_eff.append(row_eff)
                rows_ann.append(row_ann)

        md_table = _render_markdown_table(rows_ann if has_changes or tbl_comments else rows_eff)
        return {
            "type": "table",
            "index": table_idx,
            "section_heading": section_heading,
            "rows": rows_eff,
            "annotated_rows": rows_ann,
            "markdown": md_table,
            "has_tracked_changes": has_changes,
            "comment_ids": tbl_comments,
        }


def _render_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    num_cols = max(len(r) for r in rows)
    norm_rows = [
        [
            (r[c] if c < len(r) else "").replace("|", "\\|").replace("\n", " ").strip()
            for c in range(num_cols)
        ]
        for r in rows
    ]
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * num_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep, *body])


def _build_style_map_from_zip(zf: zipfile.ZipFile) -> dict[str, tuple[str, int | None]]:
    """Map OOXML `styleId -> (style_name, heading_level)` from `word/styles.xml`."""
    style_map: dict[str, tuple[str, int | None]] = {}
    if "word/styles.xml" not in zf.namelist():
        return style_map
    root = ET.fromstring(zf.read("word/styles.xml"))
    for st in root.findall(f"{W}style"):
        sid = _w_attr(st, "styleId")
        name_el = st.find(f"{W}name")
        sname = _w_attr(name_el, "val") if name_el is not None else sid
        lvl: int | None = None
        m = re.match(r"^heading\s*(\d+)$", sname.strip(), re.IGNORECASE)
        if m:
            lvl = int(m.group(1))
        elif sname.strip().lower() == "title":
            lvl = 1
        elif sname.strip().lower() == "subtitle":
            lvl = 2
        if sid:
            style_map[sid] = (sname, lvl)
    return style_map


def _extract_docx_properties(path: Path, zf: zipfile.ZipFile) -> dict[str, Any]:
    """Extract document metadata via python-docx `core_properties` with XML fallback."""
    if docx is not None:
        d = docx.Document(str(path))
        cp = d.core_properties
        return {
            "title": cp.title or None,
            "subject": cp.subject or None,
            "author": cp.author or None,
            "last_modified_by": cp.last_modified_by or None,
            "revision": cp.revision,
            "created": cp.created.isoformat() if cp.created else None,
            "modified": cp.modified.isoformat() if cp.modified else None,
            "keywords": cp.keywords or None,
            "category": cp.category or None,
            "comments": cp.comments or None,
        }

    props: dict[str, Any] = {
        "title": None,
        "subject": None,
        "author": None,
        "last_modified_by": None,
        "revision": None,
        "created": None,
        "modified": None,
        "keywords": None,
        "category": None,
        "comments": None,
    }
    if "docProps/core.xml" in zf.namelist():
        root = ET.fromstring(zf.read("docProps/core.xml"))
        tag_map = {
            f"{{{DC_NS}}}title": "title",
            f"{{{DC_NS}}}subject": "subject",
            f"{{{DC_NS}}}creator": "author",
            f"{{{DC_NS}}}description": "comments",
            f"{{{CP_NS}}}lastModifiedBy": "last_modified_by",
            f"{{{CP_NS}}}revision": "revision",
            f"{{{CP_NS}}}keywords": "keywords",
            f"{{{CP_NS}}}category": "category",
            f"{{{DCTERMS_NS}}}created": "created",
            f"{{{DCTERMS_NS}}}modified": "modified",
        }
        for child in root:
            key = tag_map.get(child.tag)
            if key and child.text and child.text.strip():
                val: Any = child.text.strip()
                if key == "revision" and str(val).isdigit():
                    val = int(val)
                props[key] = val
    return props


def _extract_part_summary(
    xml_bytes: bytes,
    walker: _DocxXMLWalker,
    part_label: str,
) -> str:
    """Extract paragraphs AND title-block tables from a header or footer XML part."""
    root = ET.fromstring(xml_bytes)
    pieces: list[str] = []
    tbl_i = 0
    for child in root:
        lt = _local_tag(child)
        if lt == "p":
            res = walker.walk_paragraph(child, part_label)
            if res["annotated_text"]:
                pieces.append(res["annotated_text"])
            for tb in res["textbox_paragraphs"]:
                pieces.append(f"[Textbox: {tb}]")
        elif lt == "tbl":
            tbl_i += 1
            t_res = walker.walk_table(child, tbl_i, None, location_prefix=f"{part_label} ")
            for row in t_res["annotated_rows"]:
                non_empty = [c for c in row if c.strip()]
                if non_empty:
                    pieces.append(" | ".join(non_empty))
    return " // ".join(pieces).strip()


def dump_docx(path: Path) -> dict[str, Any]:
    """Parse `.docx` including properties, headers/footers, Markdown tables, tracked changes, and comments."""
    with zipfile.ZipFile(path, "r") as zf:
        raw_xml_bytes = sum(
            zf.getinfo(name).file_size for name in zf.namelist() if name.endswith(".xml")
        )
        properties = _extract_docx_properties(path, zf)
        comments_map = _parse_docx_comments_xml(zf)
        style_map = _build_style_map_from_zip(zf)
        walker = _DocxXMLWalker(comments_map=comments_map, style_map=style_map)

        # 1. Extract deduplicated headers & footers (via XML parts so tables + tracked changes in headers are caught!)
        headers_out: list[dict[str, Any]] = []
        footers_out: list[dict[str, Any]] = []
        seen_hf: set[tuple[str, str]] = set()

        header_parts = sorted(n for n in zf.namelist() if re.match(r"^word/header\d*\.xml$", n))
        footer_parts = sorted(n for n in zf.namelist() if re.match(r"^word/footer\d*\.xml$", n))

        for idx, h_name in enumerate(header_parts, start=1):
            txt = _extract_part_summary(zf.read(h_name), walker, f"Header ({Path(h_name).name})")
            if txt and ("header", txt) not in seen_hf:
                seen_hf.add(("header", txt))
                headers_out.append({"part": h_name, "index": idx, "text": txt})

        for idx, f_name in enumerate(footer_parts, start=1):
            txt = _extract_part_summary(zf.read(f_name), walker, f"Footer ({Path(f_name).name})")
            if txt and ("footer", txt) not in seen_hf:
                seen_hf.add(("footer", txt))
                footers_out.append({"part": f_name, "index": idx, "text": txt})

        # 2. Walk `word/document.xml` body in exact document order
        blocks: list[dict[str, Any]] = []
        current_heading: str | None = None
        para_counter = 0
        table_counter = 0

        if "word/document.xml" in zf.namelist():
            doc_root = ET.fromstring(zf.read("word/document.xml"))
            body_el = doc_root.find(f"{W}body")
            container = body_el if body_el is not None else doc_root

            def _iter_body_elements(parent: Any) -> list[Any]:
                items: list[Any] = []
                for ch in parent:
                    lt = _local_tag(ch)
                    if lt in {"p", "tbl"}:
                        items.append(ch)
                    elif lt == "sdt":
                        sdt_content = ch.find(f"{W}sdtContent")
                        if sdt_content is not None:
                            items.extend(_iter_body_elements(sdt_content))
                return items

            for elem in _iter_body_elements(container):
                lt = _local_tag(elem)
                if lt == "p":
                    para_counter += 1
                    loc = (
                        f"Section '{current_heading}', Paragraph #{para_counter}"
                        if current_heading
                        else f"Paragraph #{para_counter}"
                    )
                    p_res = walker.walk_paragraph(elem, loc)
                    if p_res["heading_level"] is not None and (p_res["text"] or p_res["annotated_text"]):
                        current_heading = p_res["text"] or p_res["annotated_text"]
                        blocks.append(
                            {
                                "type": "heading",
                                "level": p_res["heading_level"],
                                "style": p_res["style"],
                                "text": p_res["text"],
                                "annotated_text": p_res["annotated_text"],
                                "comment_ids": p_res["comment_ids"],
                                "has_tracked_changes": p_res["has_tracked_changes"],
                            }
                        )
                    elif p_res["annotated_text"] or p_res["text"]:
                        blocks.append(
                            {
                                "type": "paragraph",
                                "level": None,
                                "style": p_res["style"],
                                "text": p_res["text"],
                                "annotated_text": p_res["annotated_text"],
                                "comment_ids": p_res["comment_ids"],
                                "has_tracked_changes": p_res["has_tracked_changes"],
                            }
                        )
                    for tb_txt in p_res["textbox_paragraphs"]:
                        blocks.append(
                            {
                                "type": "textbox",
                                "level": None,
                                "style": "Textbox",
                                "text": tb_txt,
                                "annotated_text": tb_txt,
                                "comment_ids": [],
                                "has_tracked_changes": "{+" in tb_txt or "[-" in tb_txt,
                            }
                        )
                elif lt == "tbl":
                    table_counter += 1
                    blocks.append(walker.walk_table(elem, table_counter, current_heading))

        # Finalize anchored comment text
        comments_out: list[dict[str, Any]] = []
        for cid, cinfo in comments_map.items():
            anchored = "".join(walker.comment_anchor_buffers.get(cid, [])).strip()
            cinfo["anchored_text"] = re.sub(r"\s+", " ", anchored)
            comments_out.append(cinfo)

        # Collect constraint override signals across headers, body, tracked changes, and comments
        overrides: list[dict[str, Any]] = []
        for h in headers_out:
            for sig in detect_override_signals(h["text"]):
                overrides.append(
                    {
                        "source_location": f"Header ({h['part']})",
                        "date": properties.get("modified"),
                        "author_or_sender": properties.get("last_modified_by") or properties.get("author"),
                        "matched_terms": sig["matched_terms"],
                        "excerpt": sig["excerpt"],
                    }
                )
        for f in footers_out:
            for sig in detect_override_signals(f["text"]):
                overrides.append(
                    {
                        "source_location": f"Footer ({f['part']})",
                        "date": properties.get("modified"),
                        "author_or_sender": properties.get("last_modified_by") or properties.get("author"),
                        "matched_terms": sig["matched_terms"],
                        "excerpt": sig["excerpt"],
                    }
                )
        for blk in blocks:
            scan_str = blk["markdown"] if blk["type"] == "table" else blk["annotated_text"]
            loc_label = f"Table #{blk['index']}" if blk["type"] == "table" else f"{blk['type'].title()}: {blk['text'][:48]}"
            for sig in detect_override_signals(scan_str):
                overrides.append(
                    {
                        "source_location": loc_label,
                        "date": properties.get("modified"),
                        "author_or_sender": properties.get("last_modified_by") or properties.get("author"),
                        "matched_terms": sig["matched_terms"],
                        "excerpt": sig["excerpt"],
                    }
                )
        for cm in comments_out:
            for sig in detect_override_signals(cm["text"]):
                overrides.append(
                    {
                        "source_location": f"Comment #{cm['id']} on '{cm['anchored_text'][:40]}'",
                        "date": cm["date"],
                        "author_or_sender": cm["author"],
                        "matched_terms": sig["matched_terms"],
                        "excerpt": sig["excerpt"],
                    }
                )

        ins_count = sum(1 for tc in walker.tracked_changes if tc["change_type"] == "ins")
        del_count = sum(1 for tc in walker.tracked_changes if tc["change_type"] == "del")

        return {
            "path": str(path),
            "format": "docx",
            "file_size_bytes": path.stat().st_size,
            "properties": properties,
            "headers": headers_out,
            "footers": footers_out,
            "blocks": blocks,
            "tracked_changes": walker.tracked_changes,
            "comments": comments_out,
            "constraint_overrides": overrides,
            "stats": {
                "uncompressed_xml_bytes": raw_xml_bytes,
                "heading_count": sum(1 for b in blocks if b["type"] == "heading"),
                "paragraph_count": sum(1 for b in blocks if b["type"] == "paragraph"),
                "table_count": sum(1 for b in blocks if b["type"] == "table"),
                "tracked_insertions": ins_count,
                "tracked_deletions": del_count,
                "comment_count": len(comments_out),
                "override_signal_count": len(overrides),
            },
        }


# ---------------------------------------------------------------------------
# Unified Public Entry Points (`dump_document` & `format_compact`)
# ---------------------------------------------------------------------------

def dump_document(path: str | Path) -> dict[str, Any]:
    """Parse `.eml`, `.mbox`, or `.docx` into a normalized dictionary."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    suffix = p.suffix.lower()
    if suffix in {".eml", ".mbox"}:
        return dump_email(p)
    if suffix == ".docx":
        return dump_docx(p)
    # Fallback magic-byte check for extensionless files
    head = p.read_bytes()[:4]
    if head == b"PK\x03\x04":
        return dump_docx(p)
    return dump_email(p)


def format_compact(data: dict[str, Any]) -> str:
    """Format `dump_document()` output into a token-lean, constraint-safe Markdown digest."""
    fmt = data.get("format")
    if fmt in {"eml", "mbox"}:
        return _format_compact_email(data)
    if fmt == "docx":
        return _format_compact_docx(data)
    raise ValueError(f"Unsupported document format: {fmt!r}")


def _format_compact_email(data: dict[str, Any]) -> str:
    lines: list[str] = []
    fname = Path(data["path"]).name
    stats = data["stats"]
    dr = data["date_range"]

    lines.append(
        f"# EMAIL THREAD: {fname} ({data['message_count']} msgs | "
        f"{dr['earliest'] or '?'} -> {dr['latest'] or '?'} | "
        f"quotes stripped: -{stats['body_char_reduction_pct']}%)"
    )

    overrides = data.get("constraint_overrides", [])
    if overrides:
        lines.append("\n## [!] LATE-BREAKING CONSTRAINT OVERRIDES (chronological; last governs)")
        for idx, ov in enumerate(overrides, start=1):
            latest_tag = " [LATEST]" if idx == len(overrides) else ""
            terms = ", ".join(ov["matched_terms"])
            lines.append(
                f"- {ov['source_location']} | {ov['date'] or 'no-date'} | {ov['author_or_sender']}{latest_tag} "
                f"[{terms}]: \"{ov['excerpt']}\""
            )

    lines.append("\n## CHRONOLOGICAL MESSAGES")
    total = data["message_count"]
    for m in data["messages"]:
        reply_note = (
            f" (in-reply-to Msg #{m['reply_to_index']}: {m['in_reply_to']})"
            if m.get("reply_to_index")
            else (f" (in-reply-to {m['in_reply_to']})" if m.get("in_reply_to") else "")
        )
        lines.append(
            f"\n### [Msg {m['index']}/{total}] {m['date'] or 'Unknown-Date'} | Subject: {m['subject']}"
        )
        addr_parts = [f"From: {m['from']}"]
        if m["to"]:
            addr_parts.append(f"To: {', '.join(m['to'])}")
        if m["cc"]:
            addr_parts.append(f"Cc: {', '.join(m['cc'])}")
        lines.append(" | ".join(addr_parts))
        lines.append(f"Message-ID: {m['message_id']}{reply_note}")

        if m["attachments"]:
            att_strs = [
                f"{a['filename']} ({a['mime_type']}, {_human_bytes(a['size_bytes'])})"
                for a in m["attachments"]
            ]
            lines.append(f"Attachments: {', '.join(att_strs)}")

        if m["override_signals"]:
            tags = sorted({t for s in m["override_signals"] for t in s["matched_terms"]})
            lines.append(f"[OVERRIDE ALERT: {', '.join(tags)}]")

        if m["body"]:
            lines.append("")
            lines.append(m["body"])
        if m["stripped_quote_lines"] > 0:
            lines.append(
                f"\n_[Stripped {m['stripped_quote_lines']} duplicated quoted lines "
                f"({m['stripped_quote_chars']} chars)]_"
            )

    return "\n".join(lines).strip() + "\n"


def _format_compact_docx(data: dict[str, Any]) -> str:
    lines: list[str] = []
    fname = Path(data["path"]).name
    props = data["properties"]
    stats = data["stats"]

    lines.append(
        f"# DOCX SPEC: {fname} "
        f"(tables={stats['table_count']}, ins={stats['tracked_insertions']}, "
        f"del={stats['tracked_deletions']}, comments={stats['comment_count']})"
    )

    prop_items = [
        f"{k}={v}"
        for k, v in props.items()
        if v is not None and str(v).strip() != ""
    ]
    if prop_items:
        lines.append("Metadata: " + " | ".join(prop_items))

    if data["headers"] or data["footers"]:
        lines.append("\n## HEADERS & FOOTERS")
        for h in data["headers"]:
            lines.append(f"- [Header {h['index']}] {h['text']}")
        for f in data["footers"]:
            lines.append(f"- [Footer {f['index']}] {f['text']}")

    if data["tracked_changes"]:
        lines.append(f"\n## [!] TRACKED CHANGES ({len(data['tracked_changes'])} XML edits)")
        for tc in data["tracked_changes"]:
            op = "INSERT" if tc["change_type"] == "ins" else "DELETE"
            dt = f" @ {tc['date']}" if tc["date"] else ""
            lines.append(
                f"- [{op}] by {tc['author']}{dt} in {tc['location']}: "
                f"\"{tc['text']}\" (context: {tc['context']})"
            )

    if data["comments"]:
        lines.append(f"\n## [!] REVIEWER COMMENTS ({len(data['comments'])})")
        for cm in data["comments"]:
            dt = f" @ {cm['date']}" if cm["date"] else ""
            anchor = f" on \"{cm['anchored_text']}\"" if cm["anchored_text"] else ""
            loc = f" ({cm['location']})" if cm["location"] else ""
            lines.append(
                f"- [Comment #{cm['id']}] {cm['author']}{dt}{loc}{anchor}: \"{cm['text']}\""
            )

    if data["constraint_overrides"]:
        lines.append("\n## [!] CONSTRAINT OVERRIDE SIGNALS")
        for ov in data["constraint_overrides"]:
            terms = ", ".join(ov["matched_terms"])
            lines.append(f"- {ov['source_location']} [{terms}]: \"{ov['excerpt']}\"")

    lines.append("\n## DOCUMENT BODY")
    for blk in data["blocks"]:
        btype = blk["type"]
        if btype == "heading":
            hashes = "#" * max(1, min(int(blk["level"] or 2) + 1, 6))
            lines.append(f"\n{hashes} {blk['annotated_text']}")
        elif btype == "paragraph":
            lines.append(blk["annotated_text"])
        elif btype == "textbox":
            lines.append(f"> [Textbox] {blk['annotated_text']}")
        elif btype == "table":
            lines.append("")
            lines.append(blk["markdown"])
            lines.append("")

    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compact parser for engineering .eml, .mbox, and .docx files."
    )
    parser.add_argument("path", type=Path, help="Input .eml, .mbox, or .docx path")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON instead of compact Markdown text",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation level when --json is set (default: 2)",
    )
    args = parser.parse_args(argv)

    data = dump_document(args.path)
    if args.json:
        sys.stdout.write(json.dumps(data, indent=args.indent, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(format_compact(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
