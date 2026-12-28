"""Price-blind article relevance rubric and 5,000-article label builder (Wave 2 Task C7).

CRITICAL INVARIANT:
This module MUST remain strictly price-blind. It judges article relevance ONLY from:
- headline
- body
- symbols
- source
- published_time / known_time

It NEVER imports, reads, or references price, return, bar, or market-data tables.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from contracts.schemas import read_parquet, write_parquet
from contracts.validators import validate_labels

RelevanceTier = Literal["high", "medium", "low", "noise"]

# Static reference sets (aligned with configs/assets.yaml + major S&P 500 names; zero price data).
FAT_CAP_TICKERS: frozenset[str] = frozenset(
    {"NVDA", "GOOGL", "GOOG", "META", "AVGO", "AMZN", "MSFT", "TSLA", "AAPL", "MU", "AMD"}
)
DAT_TICKERS: frozenset[str] = frozenset({"MSTR", "COIN", "MARA", "RIOT", "CLSK"})
MAJOR_INDEX_AND_SECTOR_ETFS: frozenset[str] = frozenset(
    {
        "SPY",
        "QQQ",
        "IWM",
        "DIA",
        "VOO",
        "IVV",
        "XLK",
        "XLF",
        "XLV",
        "XLY",
        "XLC",
        "XLI",
        "XLP",
        "XLE",
        "XLU",
        "XLRE",
        "XLB",
        "MCHI",
        "EWJ",
        "VGK",
        "EWU",
        "EWG",
        "INDA",
        "EWY",
        "EWC",
        "EWT",
    }
)
MAJOR_SP500_TICKERS: frozenset[str] = (
    FAT_CAP_TICKERS
    | DAT_TICKERS
    | MAJOR_INDEX_AND_SECTOR_ETFS
    | frozenset(
        {
            "BRK.B",
            "JPM",
            "V",
            "MA",
            "UNH",
            "LLY",
            "XOM",
            "CVX",
            "JNJ",
            "WMT",
            "PG",
            "HD",
            "ORCL",
            "CRM",
            "BAC",
            "WFC",
            "GS",
            "MS",
            "C",
            "BLK",
            "SPGI",
            "COST",
            "ABBV",
            "MRK",
            "PFE",
            "TMO",
            "ABT",
            "KO",
            "PEP",
            "MCD",
            "DIS",
            "NFLX",
            "CSCO",
            "ADBE",
            "ACN",
            "INTC",
            "QCOM",
            "TXN",
            "IBM",
            "NOW",
            "INTU",
            "AMAT",
            "LRCX",
            "KLAC",
            "PLTR",
            "UBER",
            "CAT",
            "BA",
            "GE",
            "HON",
            "RTX",
            "LMT",
            "UNP",
            "NSC",
            "UPS",
            "FDX",
            "DAL",
            "UAL",
            "AAL",
            "NEE",
            "LIN",
            "PM",
            "MO",
            "T",
            "VZ",
            "TMUS",
            "AXP",
            "SCHW",
            "PYPL",
            "SQ",
            "SHOP",
            "PANW",
            "CRWD",
            "SNOW",
            "ELV",
            "CVS",
            "BMY",
            "GILD",
            "AMGN",
            "ISRG",
            "SYK",
            "LOW",
            "TJX",
            "NKE",
            "SBUX",
            "BKNG",
            "MAR",
            "TGT",
            "DE",
            "SLB",
            "COP",
            "EOG",
            "OXY",
            "FCX",
            "NEM",
            "HOOD",
            "CRCL",
        }
    )
)

EXPLICIT_CRYPTO_SYMBOLS: frozenset[str] = frozenset(
    {
        "BTC/USD",
        "ETH/USD",
        "SOL/USD",
        "AVAX/USD",
        "LINK/USD",
        "UNI/USD",
        "AAVE/USD",
        "LTC/USD",
        "BCH/USD",
        "DOGE/USD",
        "DOT/USD",
        "XRP/USD",
        "ADA/USD",
        "BTC",
        "ETH",
    }
)
COMMODITY_SYMBOLS: frozenset[str] = frozenset(
    {"XAUUSD", "XAGUSD", "USOIL", "COPPER", "COFFEE", "SUGAR"}
)

# --- Compiled regex patterns (price-blind text signals, non-capturing groups) ---
_RE_CRYPTO_TEXT = re.compile(
    r"\b(?:bitcoin|btc|ethereum|eth|solana|crypto(?:currency|currencies)?|blockchain|"
    r"stablecoin|usdc|usdt|tether|binance|coinbase|spot\s+bitcoin\s+etf|spot\s+eth|"
    r"digital\s+asset|defi|clarity\s+act|crypto\s+etf)\b",
    re.IGNORECASE,
)
_RE_CRYPTO_HIGH = re.compile(
    r"\b(?:spot\s+(?:bitcoin|btc|eth|ethereum|solana)\s+etf|bitcoin\s+etf|sec\s+.*crypto|"
    r"clarity\s+act|stablecoin\s+(?:bill|act|regulation)|protocol\s+(?:upgrade|halt|exploit)|"
    r"(?:purchases?|acquires?|buys?|holdings?\s+by)\s+[\d,]+\s*(?:btc|bitcoin|eth)|"
    r"launches\s+.*spot\s+bitcoin|crypto\s+etf\s+(?:approval|inflow|outflow|launch)|"
    r"bitcoin\s+acquisition|bitcoin\s+treasury)\b",
    re.IGNORECASE,
)
_RE_CRYPTO_FALSE_SOL = re.compile(r"\b(?:sol\s+s\.p\.a\.|shinhan\s+sol)\b", re.IGNORECASE)

_RE_MACRO_HIGH = re.compile(
    r"\b(?:fomc|federal\s+reserve\s+(?:issues|raises|cuts|holds|keeps|signals)|"
    r"fed\s+(?:raises|raised|cuts|cut|hikes|hiked|holds|pauses|rate\s+(?:hike|cut|decision))|"
    r"(?:cpi|pce|ppi|core\s+inflation|consumer\s+price|producer\s+prices?)\b|"
    r"(?:us|u\.s\.|nonfarm|non-farm)\s+(?:jobs\s+report|payrolls?|unemployment\s+rate)|"
    r"\bgdp\s+(?:grows?|contracts?|shrinks?|rises?|falls?|rebounds?|slows?|growth|report|data)|"
    r"(?:ecb|boj|boe|rbi|pboc|riksbank|central\s+bank)\s+.*(?:rate|hike|cut|policy|repo\s+rate)|"
    r"oat-bund\s+spread|treasury\s+yields?\s+(?:surge|plunge|spike|jump)|"
    r"bond\s+sell\s*-?\s*off|interest\s+rate\s+(?:hike|cut|decision)|sovereign\s+debt\s+crisis)\b",
    re.IGNORECASE,
)
_RE_MACRO_MED = re.compile(
    r"\b(?:inflation|recession|monetary\s+policy|rate\s+expectations?|jobs\s+data|"
    r"yields?\s+(?:rise|fall|steady)|dollar\s+(?:rises|falls|strengthens|weakens)|"
    r"central\s+bank|economic\s+(?:outlook|pressure|slowdown|scenarios?)|consumer\s+spending|"
    r"housing\s+market|mortgage\s+(?:rate|rates)|s\s*&\s*p\s*500|wall\s+street|world\s+shares|"
    r"stock\s+market\s+(?:rally|rallies|drops|falls|slumps|edges)|gold\s+(?:dips|rises|steadies|hits)|"
    r"oil\s+(?:prices?|jumps?|drops?|surges?)|energy\s+(?:prices?|demand)|gas\s+demand|"
    r"shipping\s+rate\s+hikes?|supply\s+chain)\b",
    re.IGNORECASE,
)
_RE_GEOPOL_SHOCK = re.compile(
    r"\b(?:tariff|tariffs|trade\s+(?:deal|pact|war|dispute|agreement)|"
    r"(?<!criminal\s)(?<!disciplinary\s)sanctions?|export\s+controls?|"
    r"import\s+(?:duties|tariff)|hormuz|oil\s+(?:shock|embargo|supply)|energy\s+shock|"
    r"opec\+?\s+(?:cut|output|supply)|diesel\s+stock|pipeline\s+(?:attack|halt|shutdown)|"
    r"shipping\s+(?:disruption|blockade|tankers?)|war\s+.*(?:energy|oil|market|supply)|"
    r"retaliatory\s+duties)\b",
    re.IGNORECASE,
)

_RE_SCHEDULE_NOTICE = re.compile(
    r"\b(?:announces?\s+(?:date|release\s+date|timing|schedule|invitation)|"
    r"announces?\s+.*(?:earnings|results)\s+release\s+date|"
    r"schedules?\s+.*(?:earnings|results|conference\s+call|webcast)|"
    r"invitation\s+to\s+.*(?:presentation|results|call)|"
    r"to\s+(?:release|report|announce)\s+.*(?:results|earnings)\s+on\b|"
    r"investor\s+conference\s+schedule|presents?\s+at\s+.*conference|"
    r"announces?\s+participation\s+in\s+upcoming)\b",
    re.IGNORECASE,
)
_RE_EARNINGS_GUIDANCE = re.compile(
    r"\b(?:reports?\s+(?:[\w-]+\s+){0,3}"
    r"(?:(?:first|second|third|fourth)[- ]quarter|q[1-4][- ]|full[- ]year|annual|20\d\d)[- ]*"
    r".*(?:results|earnings|revenue|profit|sales|eps)|"
    r"publishes?\s+(?:q[1-4][- ]20\d\d|20\d\d\s+q[1-4])\s+interim\s+report|"
    r"financial\s+results\s+for\s+(?:the\s+)?(?:quarter|q[1-4]|year|period)|"
    r"(?:raises?|cuts?|lowers?|reaffirms?|issues?|updates?)\s+(?:full[- ]year|q[1-4]|20\d\d)?\s*"
    r"(?:guidance|outlook|forecast)|"
    r"earnings\s+(?:beat|miss|surprise)|profit\s+warning|cost\s+impact\s+from|"
    r"trading\s+update\s+for|preliminary\s+(?:q[1-4]|20\d\d|full[- ]year)\s+results|"
    r"boosts?\s+margins?)\b",
    re.IGNORECASE,
)
_RE_MA_ACTION = re.compile(
    r"\b(?:acquires?|to\s+acquire|completes?\s+acquisition\s+of|agrees?\s+to\s+(?:acquire|buy|merge)|"
    r"merger\s+agreement|merger\s+control|takeover\s+(?:bid|offer)|buyout|spin[- ]?off|"
    r"divests?|finalizes?\s+(?:sale|acquisition|merger)|sale\s+of\s+[\d.]+%\s+stake|"
    r"competing\s+for\s+.*stake|\$[\d.,]+\s*billion\s+.*deal|acquisition\s+of\s+(?!corp|inc))\b",
    re.IGNORECASE,
)
_RE_REGULATORY_LEGAL = re.compile(
    r"\b(?:fda\s+(?:clears?|approves?|approval|rejects?|grants?|warning|crl)|"
    r"(?:sec|doj|ftc|bafin|cma|eu|ec|antitrust|regulator)\s+"
    r"(?:charges?|fines?|imposes?|probes?|investigates?|sues?|blocks?|clears?|approves?|welcomes?)|"
    r"regulatory\s+(?:ban|approval|fine|investigation)|patent\s+lawsuit|supreme\s+court|"
    r"(?:proposed|million|billion)\s+(?:fine|verdict|settlement)|"
    r"lawsuit\s+against|criminal\s+proceeds|recalls?\s+[\d,]+\s+|"
    r"bankruptcy|chapter\s+11|layoffs|workforce\s+reductions?|restructuring\s+plan)\b",
    re.IGNORECASE,
)
_RE_CAPITAL_OR_CONTRACT = re.compile(
    r"\b(?:securities\s+offering|public\s+offering|convertible\s+(?:note|notes|bond)|"
    r"(?:senior|subordinated)\s+(?:notes?|debenture|bond)|capital\s+increase|share\s+buyback|"
    r"repurchase\s+program|revolving\s+credit\s+facility|"
    r"(?:awards?|secures?|wins?|receives?|announces?)\s+.*(?:\$[\d.,]+\s*(?:million|billion)|contract|order)|"
    r"first\s+major\s+.*customer|selects?\s+.*for\s+.*data\s+center|"
    r"expands?\s+ai\s+model\s+access)\b",
    re.IGNORECASE,
)
_RE_ANALYST_RATING = re.compile(
    r"\b(?:upgrades?|downgrades?|initiates?\s+coverage|resumes?\s+coverage|"
    r"analysts?\s+(?:update|adjust|raise|cut|maintain)\s+coverage|"
    r"names?\s+.*as\s+top\s+picks?|"
    r"(?:raises?|cuts?|lowers?|adjusts?|maintains?|reaffirms?|reiterates?)\s+.*price\s+target|"
    r"(?:maintains?|reaffirms?|reiterates?)\s+(?:buy|sell|hold|neutral|overweight|underweight|outperform|underperform)\s+rating)\b",
    re.IGNORECASE,
)
_RE_SECONDARY_CORP = re.compile(
    r"\b(?:discloses?\s+[\d.]+%\s+stake|reports?\s+[\d.]+%\s+stake|reduces?\s+stake|"
    r"insider\s+(?:share\s+)?(?:sale|purchase|buy|sold|bought|buys|sells)|"
    r"strategic\s+(?:collaboration|partnership|alliance)|"
    r"(?:increases?|raises?|cuts?|suspends?)\s+.*dividend|special\s+dividend|"
    r"ceo\s+(?:to\s+step\s+down|resigns?|appointed|retires?)|"
    r"cfo\s+(?:to\s+step\s+down|resigns?|appointed|retires?)|"
    r"train\s+derails?|service\s+outage|technical\s+outage)\b",
    re.IGNORECASE,
)

# Routine boilerplate -> Low tier [0.20, 0.39]
_RE_ROUTINE_BOILERPLATE = re.compile(
    r"\b(?:annual\s+general\s+meeting|(?:20\d\d\s+)?annual\s+(?:meeting\s+of\s+)?(?:shareholder|stockholder)s?\s*(?:meeting)?|"
    r"publishes?\s+20\d\d\s+annual\s+report|files?\s+(?:amended\s+)?(?:20\d\d\s+)?annual\s+report|"
    r"form\s+20-f|form\s+8-k\s+regarding\s+annual\s+meeting|schedule\s+13g|"
    r"notification\s+of\s+major\s+holdings|routine\s+dealing\s+disclosure|"
    r"g-sib\s+indicator\s+disclosure|employee\s+stock\s+option|"
    r"trades?\s+ex-dividend|dividend\s+ex-date|"
    r"declares?\s+(?:regular\s+)?quarterly\s+(?:cash\s+)?dividend|"
    r"announces?\s+(?:annual\s+)?dividend\b|commences?\s+dividend\s+payments|"
    r"appoints?\s+.*to\s+board\s+of\s+directors|retirement\s+of\s+(?:director|board\s+member)|"
    r"hires?\s+.*managing\s+director|non-executive\s+director|"
    r"extends?\s+trading\s+hours\s+for\s+.*cfds?|merger\s+status\s+update)\b",
    re.IGNORECASE,
)

# Clickbait & PR fluff -> Noise tier [0.00, 0.19]
_RE_CLICKBAIT_NOISE = re.compile(
    r"\b(?:stocks?\s+to\s+(?:buy|retire|own|watch)|retire\s+rich|millionaire|"
    r"which\s+.*stock\s+is\s+a\s+better\s+buy|here'?s\s+why\s+.*stock|"
    r"how\s+much\s+money\s+would\s+you\s+need|never\s+worry\s+about\s+an\s+unexpected\s+bill|"
    r"dave\s+ramsey|jim\s+cramer|meme\s+stock|short\s+squeeze\s+alert|"
    r"philanthropic\s+funding|probiotic\s+for\s+dairy\s+cows|pouter\s+pigeon|"
    r"box\s+office|forfeit\s+\d+\s+games|letter\s+to\s+the\s+editor|"
    r"podcast\s*:|ap\s+news\s+in\s+brief|home\s*\|\s*|horoscope|celebrity|marvel\s*&\s*navi|"
    r"brand\s+ambassador|world\s+football\s+giving\s+day|great\s+place\s+to\s+work|"
    r"environmental\s+initiatives\s+fund\s+grants?)\b",
    re.IGNORECASE,
)

_RE_US_CLEAN_TICKER = re.compile(r"^[A-Z]{1,5}$")
_RE_FOREIGN_MICRO_TICKER = re.compile(r"(?:\.[A-Z0-9]+$|^\d{3,}|^[A-Z0-9]{6,}$)")


@dataclass(frozen=True)
class RelevanceResult:
    """Structured price-blind relevance judgment for a single article."""

    score: float
    tier: RelevanceTier
    rationale_tags: tuple[str, ...]


def _normalize_symbols_list(symbols: Sequence[str] | Iterable[str] | None) -> list[str]:
    if symbols is None:
        return []
    if isinstance(symbols, str):
        return [symbols.strip()] if symbols.strip() else []
    out: list[str] = []
    for item in symbols:
        s = str(item).strip()
        if s:
            out.append(s)
    return out


def _score_to_tier(score: float) -> RelevanceTier:
    if score >= 0.75:
        return "high"
    if score >= 0.40:
        return "medium"
    if score >= 0.20:
        return "low"
    return "noise"


def _classify_asset_tier(
    sym_list: list[str],
    headline: str,
    body: str,
) -> tuple[str, float, list[str]]:
    """Classify asset universe importance strictly from symbol names and text."""
    sym_set = {s.upper() for s in sym_list}
    tags: list[str] = []
    combined = f"{headline} {body[:600]}"

    has_false_sol = bool(_RE_CRYPTO_FALSE_SOL.search(combined))
    is_crypto_sym = bool(sym_set & EXPLICIT_CRYPTO_SYMBOLS) or (
        "SOL" in sym_set and not has_false_sol and bool(_RE_CRYPTO_TEXT.search(combined))
    )
    is_crypto_text = (not has_false_sol) and bool(_RE_CRYPTO_TEXT.search(combined))
    if is_crypto_sym or is_crypto_text:
        tags.append("asset_crypto")

    if sym_set & MAJOR_SP500_TICKERS:
        tags.append("asset_sp500_core")
        return "core_sp500", 0.16, tags

    if is_crypto_sym:
        return "core_crypto", 0.16, tags

    if sym_set & COMMODITY_SYMBOLS:
        tags.append("asset_commodity")
        return "commodity", 0.12, tags

    non_macro = [s for s in sym_set if s != "MACRO"]
    if non_macro:
        if any(_RE_FOREIGN_MICRO_TICKER.match(s) for s in non_macro):
            tags.append("asset_foreign_or_micro")
            return "foreign_micro", -0.06, tags
        if any(_RE_US_CLEAN_TICKER.match(s) for s in non_macro):
            tags.append("asset_us_equity")
            return "us_equity", 0.05, tags

    if "MACRO" in sym_set:
        tags.append("asset_macro")
        return "macro", 0.0, tags

    return "other", 0.0, tags


def score_article(
    headline: str,
    body: str | None,
    symbols: Sequence[str] | Iterable[str] | None,
    source: str,
    published_time: object = None,
) -> RelevanceResult:
    """Score an article's financial-market relevance strictly in [0.0, 1.0].

    Takes ONLY ``(headline, body, symbols, source, published_time)`` — zero price,
    return, bar, or market-data inputs.
    """
    _ = published_time  # Accepted by price-blind API contract; never used for market-data lookup.
    hl = str(headline or "").strip()
    bd = str(body or "").strip()
    src = str(source or "").strip().lower()
    sym_list = _normalize_symbols_list(symbols)

    tags: list[str] = []

    # 1. Official FOMC statements: highest-tier macro policy signal [0.92, 0.99]
    if src == "fed_fomc":
        score = 0.92
        tags.append("fomc_statement")
        if re.search(r"\b(?:raise|raises|lower|lowers|cut|cuts|increase|decrease)\b", bd, re.I):
            score += 0.04
            tags.append("rate_policy_action")
        if re.search(r"\b(?:balance\s+sheet|securities\s+holdings|treasury\s+securities|mortgage-backed)\b", bd, re.I):
            score += 0.02
        if len(bd) >= 2200:
            score += 0.01
        score = float(np.clip(round(score, 4), 0.0, 1.0))
        return RelevanceResult(score=score, tier=_score_to_tier(score), rationale_tags=tuple(tags))

    # 2. Asset tier context (purely from symbols & text)
    asset_kind, asset_boost, asset_tags = _classify_asset_tier(sym_list, hl, bd)
    tags.extend(asset_tags)

    text_hl = hl
    text_both = f"{hl}\n{bd[:1000]}"

    has_clickbait = bool(_RE_CLICKBAIT_NOISE.search(text_hl))
    has_routine = bool(_RE_ROUTINE_BOILERPLATE.search(text_hl))
    has_schedule = bool(_RE_SCHEDULE_NOTICE.search(text_hl))

    is_macro_high = bool(_RE_MACRO_HIGH.search(text_hl))
    is_macro_med = bool(_RE_MACRO_MED.search(text_hl))
    is_geopol_shock = bool(_RE_GEOPOL_SHOCK.search(text_hl))
    is_crypto_high = (not _RE_CRYPTO_FALSE_SOL.search(text_both)) and bool(
        _RE_CRYPTO_HIGH.search(text_both)
    )
    is_crypto_any = (asset_kind == "core_crypto") or (
        "asset_crypto" in tags and bool(_RE_CRYPTO_TEXT.search(text_hl))
    )

    is_earnings = (not has_schedule) and bool(_RE_EARNINGS_GUIDANCE.search(text_hl))
    is_ma = bool(_RE_MA_ACTION.search(text_hl))
    is_regulatory = bool(_RE_REGULATORY_LEGAL.search(text_hl))
    is_capital_contract = bool(_RE_CAPITAL_OR_CONTRACT.search(text_hl))
    is_analyst = bool(_RE_ANALYST_RATING.search(text_hl))
    is_secondary = bool(_RE_SECONDARY_CORP.search(text_hl))

    has_dollar_magnitude = bool(
        re.search(r"(?:\$[\d.,]+\s*(?:million|billion)|€[\d.,]+\s*(?:million|billion)|[\d.,]+%)", text_both, re.I)
    )
    body_bonus = 0.04 if (len(bd) >= 250 and has_dollar_magnitude) else 0.0

    # --- Base score determination ---
    if has_clickbait and not (is_macro_high or is_geopol_shock or is_crypto_high):
        base = 0.14 if src == "alpaca_news" else 0.08
        tags.append("clickbait_or_fluff")
    elif is_macro_high:
        base = 0.85
        tags.append("macro_release_or_cb_policy")
        if is_geopol_shock:
            base += 0.06
            tags.append("geopol_supply_tariff_shock")
    elif is_geopol_shock:
        base = 0.78
        tags.append("geopol_supply_tariff_shock")
        if is_macro_med:
            base += 0.05
    elif is_crypto_high:
        base = 0.82
        tags.append("crypto_etf_reg_protocol_dat")
    elif has_schedule and not (is_earnings or is_ma or is_regulatory):
        base = 0.24 + max(0.0, asset_boost * 0.35)
        tags.append("earnings_schedule_notice")
    elif has_routine and not (is_earnings or is_ma or is_regulatory or is_analyst):
        base = 0.24 + max(-0.04, asset_boost * 0.30)
        tags.append("routine_boilerplate")
    elif is_earnings or is_ma or is_regulatory:
        base = 0.64 + asset_boost + body_bonus
        if is_earnings:
            tags.append("earnings_or_guidance")
        if is_ma:
            tags.append("ma_transaction")
        if is_regulatory:
            tags.append("regulatory_or_legal")
        if asset_kind in {"core_sp500", "core_crypto"}:
            base = max(base, 0.80)
        elif has_dollar_magnitude and asset_kind == "us_equity":
            base = max(base, 0.76)
    elif is_crypto_any:
        base = 0.56 + body_bonus
        if asset_kind == "core_crypto":
            base += 0.14
        tags.append("crypto_market_update")
    elif is_capital_contract:
        base = 0.54 + asset_boost + body_bonus
        tags.append("capital_or_contract")
    elif is_analyst:
        base = 0.48 + asset_boost
        if re.search(r"\b(?:upgrades?|downgrades?|initiates?|top\s+picks?)\b", text_hl, re.I):
            base += 0.07
            tags.append("analyst_rating_change")
        else:
            tags.append("analyst_price_target")
    elif is_macro_med:
        base = 0.52 + max(0.0, asset_boost * 0.5)
        tags.append("macro_or_market_commentary")
        if re.search(r"\b(?:s\s*&\s*p\s*500|nasdaq|dow|treasury|yields?|cpi|fed)\b", text_hl, re.I):
            base += 0.08
    elif is_secondary:
        base = 0.46 + asset_boost + (0.03 if has_dollar_magnitude else 0.0)
        tags.append("secondary_corporate_update")
    else:
        if src == "gdelt":
            if len(sym_list) > 1 or any(s != "MACRO" for s in sym_list):
                base = 0.34
                tags.append("gdelt_market_mention")
            else:
                base = 0.14
                tags.append("gdelt_off_topic_or_general")
        else:
            # Corporate misc press release: distinguish core S&P 500 vs general vs micro/foreign
            base = 0.30 + asset_boost * 0.45
            tags.append("corporate_minor_update")

    if len(bd) == 0 and src == "alpaca_news":
        base -= 0.04
        tags.append("missing_body")
    if len(sym_list) >= 2 and src == "gdelt" and base >= 0.40:
        base += 0.03

    score = float(np.clip(round(base, 4), 0.0, 1.0))
    tier = _score_to_tier(score)
    dedup_tags = tuple(dict.fromkeys(tags))
    return RelevanceResult(score=score, tier=tier, rationale_tags=dedup_tags)


def load_source_articles(data_root: Path | str = "data/clean") -> pd.DataFrame:
    """Load D6 Alpaca news and D7 GDELT/Fed articles strictly without reading price data."""
    root = Path(data_root)
    d6_path = root / "d6_alpaca_news" / "articles.parquet"
    d7_path = root / "d7_gdelt_fed" / "articles.parquet"
    d6 = read_parquet(d6_path, table_name="articles")
    d7 = read_parquet(d7_path, table_name="articles")
    return pd.concat([d6, d7], ignore_index=True)


def _is_crypto_article(row: pd.Series) -> bool:
    syms = {str(s).upper() for s in row["symbols"]}
    hl = str(row["headline"] or "")
    bd = str(row["body"] or "")
    combined = f"{hl} {bd[:600]}"
    if _RE_CRYPTO_FALSE_SOL.search(combined):
        return False
    if syms & EXPLICIT_CRYPTO_SYMBOLS:
        return True
    return bool(_RE_CRYPTO_TEXT.search(combined))


def _is_major_equity_article(row: pd.Series) -> bool:
    syms = {str(s).upper() for s in row["symbols"]}
    return bool(syms & MAJOR_SP500_TICKERS)


def stratified_sample_articles(
    articles_df: pd.DataFrame,
    *,
    total_n: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Draw a deterministic stratified sample of ``total_n`` unique real articles.

    Includes ALL ``fed_fomc`` statements, a rich crypto + major-equity + general-equity mix
    from ``alpaca_news``, and unique-headline geopolitical/macro/general articles from ``gdelt``.
    """
    if len(articles_df) < total_n:
        raise ValueError(f"Need at least {total_n} articles, got {len(articles_df)}.")

    df = articles_df.copy()
    df["_norm_hl"] = (
        df["headline"].fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    df = df.sort_values(["source", "known_time", "article_id"], kind="mergesort")
    dedup = df.drop_duplicates(subset=["source", "_norm_hl"], keep="first").copy()

    fomc = dedup[dedup["source"] == "fed_fomc"]
    gdelt = dedup[dedup["source"] == "gdelt"]
    alpaca = dedup[dedup["source"] == "alpaca_news"]

    n_fomc = len(fomc)
    if n_fomc >= total_n:
        raise ValueError(f"FOMC count ({n_fomc}) exceeds total_n ({total_n}).")

    rng = np.random.default_rng(seed)

    target_gdelt = min(len(gdelt), max(1, int(round(total_n * 0.20))))
    gdelt_has_macro = (
        gdelt["headline"].str.contains(_RE_MACRO_HIGH, regex=True)
        | gdelt["headline"].str.contains(_RE_GEOPOL_SHOCK, regex=True)
        | gdelt["symbols"].apply(lambda s: any(str(x) != "MACRO" for x in s))
    )
    g_macro = gdelt[gdelt_has_macro]
    g_other = gdelt[~gdelt_has_macro]
    n_g_macro = min(len(g_macro), target_gdelt // 2)
    n_g_other = min(len(g_other), target_gdelt - n_g_macro)
    if n_g_macro + n_g_other < target_gdelt:
        n_g_macro = min(len(g_macro), target_gdelt - n_g_other)

    g_macro_idx = rng.choice(g_macro.index.to_numpy(), size=n_g_macro, replace=False)
    g_other_idx = rng.choice(g_other.index.to_numpy(), size=n_g_other, replace=False)
    gdelt_sample = gdelt.loc[np.concatenate([g_macro_idx, g_other_idx])]

    rem_alpaca = total_n - n_fomc - len(gdelt_sample)
    is_crypto = alpaca.apply(_is_crypto_article, axis=1)
    is_major = alpaca.apply(_is_major_equity_article, axis=1) & (~is_crypto)

    a_crypto = alpaca[is_crypto]
    a_major = alpaca[is_major]
    a_rest = alpaca[(~is_crypto) & (~is_major)]

    n_crypto = min(len(a_crypto), rem_alpaca)
    a_crypto_idx = rng.choice(a_crypto.index.to_numpy(), size=n_crypto, replace=False)

    rem_after_crypto = rem_alpaca - n_crypto
    n_major = min(len(a_major), rem_after_crypto)
    a_major_idx = rng.choice(a_major.index.to_numpy(), size=n_major, replace=False)

    n_rest = rem_after_crypto - n_major
    if n_rest > len(a_rest):
        raise ValueError(f"Insufficient alpaca_news unique articles ({len(a_rest)} < {n_rest}).")
    a_rest_idx = rng.choice(a_rest.index.to_numpy(), size=n_rest, replace=False)

    alpaca_sample = alpaca.loc[np.concatenate([a_crypto_idx, a_major_idx, a_rest_idx])]

    sampled = pd.concat([fomc, gdelt_sample, alpaca_sample], ignore_index=True)
    sampled = sampled.drop(columns=["_norm_hl"]).sort_values(
        ["known_time", "article_id"], kind="mergesort"
    )
    sampled = sampled.reset_index(drop=True)
    if len(sampled) != total_n or sampled["article_id"].duplicated().any():
        raise AssertionError("Stratified sample failed uniqueness or exact size invariant.")
    return sampled


def label_articles_df(articles_df: pd.DataFrame) -> pd.DataFrame:
    """Apply the price-blind rubric to every row in ``articles_df``."""
    out = articles_df.copy()
    scores: list[float] = []
    tiers: list[str] = []
    tags_list: list[str] = []
    for row in out.itertuples(index=False):
        res = score_article(
            headline=row.headline,
            body=row.body,
            symbols=row.symbols,
            source=row.source,
            published_time=row.published_time,
        )
        scores.append(res.score)
        tiers.append(res.tier)
        tags_list.append(",".join(res.rationale_tags))
    out["rater1_score"] = np.asarray(scores, dtype=np.float64)
    out["rater1_tier"] = tiers
    out["rater1_tags"] = tags_list
    return out


def build_audit_sample(
    labeled_df: pd.DataFrame,
    *,
    sample_n: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Draw a deterministic 500-article stratified audit sample across source and tier."""
    if len(labeled_df) < sample_n:
        raise ValueError(f"Need at least {sample_n} labeled articles, got {len(labeled_df)}.")

    rng = np.random.default_rng(seed + 100)
    df = labeled_df.sort_values(["source", "rater1_tier", "article_id"], kind="mergesort").copy()

    groups = df.groupby(["source", "rater1_tier"], sort=True)
    counts: dict[tuple[str, str], int] = {}
    for key, grp in groups:
        prop = int(round(len(grp) * sample_n / len(df)))
        counts[key] = max(1, min(len(grp), prop))

    diff = sum(counts.values()) - sample_n
    adjustable_keys = sorted(counts.keys(), key=lambda k: len(groups.get_group(k)), reverse=True)
    idx_ptr = 0
    while diff != 0:
        key = adjustable_keys[idx_ptr % len(adjustable_keys)]
        grp_len = len(groups.get_group(key))
        if diff > 0 and counts[key] > 1:
            counts[key] -= 1
            diff -= 1
        elif diff < 0 and counts[key] < grp_len:
            counts[key] += 1
            diff += 1
        idx_ptr += 1

    chosen_indices: list[int] = []
    for key, k_n in counts.items():
        grp_idx = groups.get_group(key).index.to_numpy()
        chosen = rng.choice(grp_idx, size=k_n, replace=False)
        chosen_indices.extend(chosen.tolist())

    audit = df.loc[chosen_indices].copy()
    audit["body_snippet"] = audit["body"].fillna("").astype(str).str.slice(0, 600)
    audit = audit.sort_values(["known_time", "article_id"], kind="mergesort").reset_index(drop=True)
    cols = [
        "article_id",
        "headline",
        "body_snippet",
        "symbols",
        "source",
        "published_time",
        "known_time",
        "rater1_score",
        "rater1_tier",
        "rater1_tags",
    ]
    return audit.loc[:, cols]


def to_labels_schema_df(labeled_df: pd.DataFrame) -> pd.DataFrame:
    """Convert labeled articles into strict ``contracts.schemas.LABELS_SCHEMA`` format."""
    known = pd.to_datetime(labeled_df["known_time"], utc=True)
    labels_df = pd.DataFrame(
        {
            "asset_id": labeled_df["article_id"].astype(str),
            "run_time": known,
            "label_name": "article_relevance",
            "value": labeled_df["rater1_score"].astype(np.float64),
            "label_end_time": known + pd.Timedelta(seconds=1),
        }
    )
    validate_labels(labels_df)
    return labels_df


def build_relevance_labels_outputs(
    *,
    data_clean_root: Path | str = "data/clean",
    labels_out_path: Path | str = "data/labels/relevance_labels.parquet",
    audit_out_path: Path | str = "data/labels/relevance_audit_sample_500.parquet",
    total_n: int = 5000,
    audit_n: int = 500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end deterministic build of 5,000 relevance labels + 500-article audit sample."""
    raw_articles = load_source_articles(data_clean_root)
    sampled = stratified_sample_articles(raw_articles, total_n=total_n, seed=seed)
    labeled = label_articles_df(sampled)

    labels_df = to_labels_schema_df(labeled)
    write_parquet(labels_df, labels_out_path, table_name="labels")

    audit_df = build_audit_sample(labeled, sample_n=audit_n, seed=seed)
    audit_path = Path(audit_out_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_parquet(audit_path, index=False, compression="zstd")

    return labeled, audit_df


def main() -> None:
    """CLI entry point for building Wave 2 C7 relevance labels."""
    base = Path(__file__).resolve().parents[2]
    labeled, audit = build_relevance_labels_outputs(
        data_clean_root=base / "data" / "clean",
        labels_out_path=base / "data" / "labels" / "relevance_labels.parquet",
        audit_out_path=base / "data" / "labels" / "relevance_audit_sample_500.parquet",
    )
    print(f"Labeled {len(labeled)} articles; audit sample {len(audit)} rows.")
    print("Tier counts:\n", labeled["rater1_tier"].value_counts().to_dict())
    print("Source counts:\n", labeled["source"].value_counts().to_dict())


if __name__ == "__main__":
    main()
