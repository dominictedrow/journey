"""Database connectivity, schema migrations, and PIT bridge to portfolio_manager."""

from dt.db.conn import build_conninfo, connect, connect_readonly, is_db_reachable
from dt.db.migrate import apply_migrations
from dt.db.pm_bridge import (
    encode_news_digest_embedding,
    fetch_news_digests_pit,
    fetch_polymarket_pit,
    fetch_regime_and_macro_pit,
    fetch_sp500_priors_pit,
)

__all__ = [
    "apply_migrations",
    "build_conninfo",
    "connect",
    "connect_readonly",
    "encode_news_digest_embedding",
    "fetch_news_digests_pit",
    "fetch_polymarket_pit",
    "fetch_regime_and_macro_pit",
    "fetch_sp500_priors_pit",
    "is_db_reachable",
]
