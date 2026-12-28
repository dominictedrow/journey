from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from qt.common.config import TokenizerCfg
from qt.models import tokenizer as tk

CUTOFF = datetime(2026, 11, 20, tzinfo=UTC)
CFG = TokenizerCfg(vocab=400, min_frequency=1,
                   special=["<pad>", "<bos>", "<eos>", "<num>", "<mask>", "<sep>"])  # fmt: skip
TEXTS = [
    "Apple beats earnings estimates as iPhone revenue rises",
    "Federal Reserve holds rates steady; Powell signals patience",
    "Nvidia shares jump after data center revenue beat",
    "Bitcoin climbs as ETF inflows accelerate",
] * 5


def test_specials_first_and_roundtrip(tmp_path):
    tok = tk.train(TEXTS, CFG)
    assert [tok.token_to_id(s) for s in CFG.special] == list(range(len(CFG.special)))
    tk.save(tok, tmp_path / "llm" / "1")
    again = tk.load(tmp_path / "llm" / "1")
    s = "Ünïcode ✓ and $NVDA +3.2% — never seen"  # byte-level: unseen text still round-trips
    assert again.decode(again.encode(s).ids) == s
    assert again.get_vocab() == tok.get_vocab()


def test_vocab_capped():
    assert tk.train(TEXTS, CFG).get_vocab_size() <= CFG.vocab


def test_deterministic():
    assert tk.train(TEXTS, CFG).get_vocab() == tk.train(TEXTS, CFG).get_vocab()


@pytest.mark.db
def test_no_lookahead(db_conn):
    """One article released after the cutoff must not change the tokenizer."""
    def add(text, released):
        db_conn.execute("INSERT INTO articles (url, url_hash, source, released_at, title, body) "
                        "VALUES (%s, %s, 's', %s, %s, NULL)",
                        (f"http://x/{add.n}", f"h{add.n}", released, text))  # fmt: skip
        add.n += 1
    add.n = 0
    for i, t in enumerate(TEXTS):
        add(t, CUTOFF - timedelta(hours=i + 1))
    before = tk.train(tk.article_texts(db_conn, CUTOFF), CFG).get_vocab()
    add("zyxqwv zyxqwv zyxqwv zyxqwv leak leak leak " * 20, CUTOFF + timedelta(seconds=1))
    after = tk.train(tk.article_texts(db_conn, CUTOFF), CFG).get_vocab()
    assert after == before
    # and the same article at the cutoff does count (the filter is <=, not <)
    add("zyxqwv zyxqwv zyxqwv zyxqwv leak leak leak " * 20, CUTOFF)
    assert tk.train(tk.article_texts(db_conn, CUTOFF), CFG).get_vocab() != before
