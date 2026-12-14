"""Clean, fast, deterministic, PIT-safe article-text keyword extractor for CNN #2.

Replaces noisy LLM keyword dumps and SEC 8-K cover-page boilerplate with structured
8-K item codes, event tags, cleaned financial/crypto unigrams, and high-signal bigrams.
"""

from __future__ import annotations

import re
from collections import Counter

from qt.models.llm.infer import sanitize_article_text

# Fast-path invisible/whitespace regexes matching qt.models.llm.infer.sanitize_article_text.
_INVISIBLE_RE = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_WS_RE = re.compile(r"\s+")

# Tokenization: lowercase alphanumeric/underscore tokens starting with a letter.
_TOKEN_RE = re.compile(r"[a-z][a-z0-9_]{1,24}")

# Structured SEC Form 8-K item codes.
_TITLE_8K_ITEM_RE = re.compile(r"\b([1-9]\.\d{2})\b")
_BODY_8K_ITEM_RE = re.compile(r"\bitem\s+([1-9]\.\d{2})\b", re.IGNORECASE)
_SIGNATURES_RE = re.compile(
    r"\b(?:signatures|pursuant\s+to\s+the\s+requirements\s+of\s+the\s+securities\s+exchange\s+act)\b",
    re.IGNORECASE,
)

# Short 2-character financial/crypto acronyms allowed through the length >= 3 filter.
_SHORT_ALLOWLIST: frozenset[str] = frozenset(
    {"ai", "q1", "q2", "q3", "q4", "m2", "ip", "fx"}
)

# Comprehensive English stopwords (function words & generic filler, preserving financial verbs).
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "according", "across", "after", "afterwards", "again",
        "against", "ago", "all", "almost", "alone", "along", "already", "also",
        "although", "always", "am", "among", "amongst", "an", "and", "another", "any",
        "anybody", "anyhow", "anyone", "anything", "anyway", "anywhere", "are", "aren",
        "arent", "around", "as", "at", "back", "be", "became", "because", "become",
        "becomes", "becoming", "been", "before", "beforehand", "behind", "being",
        "below", "beside", "besides", "between", "beyond", "both", "but", "by",
        "came", "can", "cannot", "cant", "could", "couldn", "couldnt", "did", "didn",
        "didnt", "do", "does", "doesn", "doesnt", "doing", "don", "done", "dont",
        "during", "each", "eg", "either", "else", "elsewhere", "enough", "etc", "even",
        "ever", "every", "everyone", "everything", "everywhere", "except", "few",
        "first", "for", "former", "formerly", "from", "further", "get", "gets", "got",
        "had", "hadn", "hadnt", "has", "hasn", "hasnt", "have", "haven", "havent",
        "having", "he", "hence", "her", "here", "hereafter", "hereby", "herein",
        "hereupon", "hers", "herself", "him", "himself", "his", "how", "however",
        "ie", "if", "in", "indeed", "into", "is", "isn", "isnt", "it", "its", "itself",
        "just", "know", "last", "latter", "least", "less", "let", "like", "likely",
        "made", "make", "makes", "many", "may", "maybe", "me", "meanwhile", "might",
        "more", "moreover", "most", "mostly", "much", "must", "mustn", "mustnt", "my",
        "myself", "namely", "neither", "never", "nevertheless", "new", "next", "no",
        "nobody", "none", "noone", "nor", "not", "nothing", "now", "nowhere", "of",
        "off", "often", "on", "once", "one", "only", "onto", "or", "other", "others",
        "otherwise", "our", "ours", "ourselves", "out", "outside", "over", "own",
        "part", "per", "perhaps", "please", "put", "quite", "rather", "really", "re",
        "said", "same", "say", "says", "second", "see", "seem", "seemed", "seeming",
        "seems", "several", "shall", "she", "should", "shouldn", "shouldnt", "show",
        "since", "so", "some", "somebody", "somehow", "someone", "something",
        "sometime", "sometimes", "somewhere", "still", "such", "take", "taken", "than",
        "that", "thats", "the", "their", "theirs", "them", "themselves", "then",
        "thence", "there", "thereafter", "thereby", "therefore", "therein", "thereupon",
        "these", "they", "thing", "things", "think", "third", "this", "those", "though",
        "through", "throughout", "thru", "thus", "till", "time", "times", "to", "today",
        "together", "tomorrow", "too", "toward", "towards", "two", "under", "unless",
        "until", "unto", "upon", "us", "use", "used", "using", "usually", "ve", "very",
        "via", "want", "was", "wasn", "wasnt", "way", "we", "well", "were", "weren",
        "werent", "what", "whatever", "when", "whence", "whenever", "where",
        "whereafter", "whereas", "whereby", "wherein", "whereupon", "wherever",
        "whether", "which", "while", "whither", "who", "whoever", "whole", "whom",
        "whose", "why", "will", "with", "within", "without", "won", "wont", "would",
        "wouldn", "wouldnt", "year", "years", "yesterday", "yet", "you", "your",
        "yours", "yourself", "yourselves", "month", "months", "day", "days", "week",
        "weeks", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
        "sunday", "january", "february", "march", "april", "june", "july", "august",
        "september", "october", "november", "december",
    }
)

# SEC 8-K cover-page / legal / filing boilerplate terms.
_SEC_BOILERPLATE: frozenset[str] = frozenset(
    {
        "exchange", "act", "1934", "securities", "commission", "washington",
        "registrant", "pursuant", "section", "form", "current", "report", "date",
        "earliest", "reported", "filing", "filed", "exhibit", "exhibits",
        "signatures", "undersigned", "duly", "authorized", "hereby", "thereof",
        "herein", "hereto", "whereas", "incorporated", "reference", "table",
        "contents", "check", "box", "emerging", "growth", "company", "companies",
        "corporation", "corp", "inc", "llc", "ltd", "item", "items", "page",
        "forward", "looking", "statements", "safe", "harbor", "exact", "name",
        "charter", "state", "jurisdiction", "zip", "code", "telephone", "number",
        "address", "principal", "executive", "offices", "street", "suite", "floor",
        "avenue", "road", "drive", "united", "states", "file", "irs", "employer",
        "identification", "rule", "rules", "regulation", "regulations", "general",
        "instruction", "instructions", "checkbox", "indicate", "mark", "written",
        "communications", "soliciting", "material", "commencement", "tender",
        "title", "class", "trading", "symbol", "symbols", "registered", "national",
        "press", "release", "furnished", "deemed", "purposes", "liability",
        "expressly", "set", "forth", "specific", "foregoing", "summary", "qualified",
        "entirety", "copy", "attached", "respectively", "certain", "respect",
        "connection", "relating", "related", "including", "includes", "included",
        "regard", "regarding", "accordance", "applicable", "provisions", "amended",
        "amendment", "subject", "terms", "conditions", "dated", "effective",
        "entered", "information", "contained", "website", "disclaims", "obligation",
        "update", "revise", "actual", "results", "differ", "materially", "factors",
        "described", "edgar", "cik", "cusip", "http", "https", "www", "com", "org",
        "net", "html", "htm", "pdf",
    }
)

_EXCLUDED_TOKENS: frozenset[str] = _STOPWORDS | _SEC_BOILERPLATE

# High-signal financial and crypto bigrams always prioritized when present.
_HIGH_SIGNAL_BIGRAMS: frozenset[str] = frozenset(
    {
        "rate_cut", "rate_cuts", "rate_hike", "rate_hikes", "interest_rate",
        "interest_rates", "fed_rate", "central_bank", "monetary_policy",
        "earnings_beat", "earnings_miss", "revenue_beat", "revenue_miss",
        "eps_beat", "eps_miss", "price_target", "short_squeeze", "spot_etf",
        "bitcoin_etf", "ethereum_etf", "crypto_etf", "etf_inflow", "etf_inflows",
        "etf_outflow", "etf_outflows", "etf_approval", "sec_approval",
        "sec_lawsuit", "sec_settlement", "debt_offering", "share_repurchase",
        "stock_buyback", "share_buyback", "dividend_increase", "dividend_cut",
        "guidance_raised", "guidance_cut", "guidance_lowered", "margin_expansion",
        "margin_compression", "supply_chain", "credit_rating", "rating_downgrade",
        "rating_upgrade", "stock_split", "reverse_split", "merger_agreement",
        "acquisition_agreement", "tender_offer", "class_action", "insider_buying",
        "insider_selling", "capital_raise", "secondary_offering", "convertible_notes",
        "senior_notes", "credit_facility", "going_concern", "material_weakness",
        "chief_executive", "chief_financial", "board_directors", "open_interest",
        "funding_rate", "liquidation_cascade", "flash_crash", "all_time",
        "bull_market", "bear_market", "market_cap", "trading_volume",
        "whale_alert", "stablecoin_depeg", "network_upgrade", "smart_contract",
        "layer_two", "yield_curve", "trade_war", "export_controls",
    }
)

_SEC_COVER_MARKERS: tuple[str, ...] = (
    "securities and exchange commission",
    "securities exchange act of 1934",
    "form 8-k",
    "commission file number",
    "exact name of registrant",
)


def _fast_sanitize(text: str) -> str:
    """Fast-path equivalent of ``sanitize_article_text`` avoiding HTML regexes on plain text."""
    if not text:
        return ""
    if "<" in text or "&" in text:
        return sanitize_article_text(text)
    s = _INVISIBLE_RE.sub("", text)
    return _WS_RE.sub(" ", s).strip()


def _strip_8k_cover_and_footer(body: str) -> str:
    """Strip SEC Form 8-K cover page before the first Item X.XX heading and trailing signatures."""
    if not body:
        return ""
    match = _BODY_8K_ITEM_RE.search(body)
    if match is not None:
        cleaned = body[match.end() :]
    else:
        head_lower = body[:900].lower()
        if any(marker in head_lower for marker in _SEC_COVER_MARKERS):
            cleaned = body[600:] if len(body) > 600 else ""
        else:
            cleaned = body

    sig_match = _SIGNATURES_RE.search(cleaned, pos=min(200, len(cleaned)))
    if sig_match is not None:
        cleaned = cleaned[: sig_match.start()]
    return cleaned


def _tokenize_filtered(text: str) -> list[str]:
    """Extract lowercase financial/crypto tokens, filtering stopwords and SEC boilerplate."""
    if not text:
        return []
    out: list[str] = []
    excluded = _EXCLUDED_TOKENS
    short_ok = _SHORT_ALLOWLIST
    for tok in _TOKEN_RE.findall(text.lower()):
        if len(tok) < 3 and tok not in short_ok:
            continue
        if tok in excluded:
            continue
        out.append(tok)
    return out


def _extract_bigrams(tokens: list[str]) -> list[str]:
    """Build adjacent ``a_b`` bigrams from consecutive kept tokens."""
    n = len(tokens)
    if n < 2:
        return []
    out: list[str] = []
    for i in range(n - 1):
        a = tokens[i]
        b = tokens[i + 1]
        if a != b:
            out.append(f"{a}_{b}")
    return out


def extract_8k_item_codes(
    title: str,
    body: str,
    source: str,
    *,
    max_body_chars: int = 6000,
) -> tuple[str, ...]:
    """Extract canonical SEC Form 8-K item codes (e.g. ``'2.02'``, ``'5.02'``) from an article."""
    if not source or source.strip().lower() != "edgar_8k":
        return ()
    seen: list[str] = []
    seen_set: set[str] = set()
    for code in _TITLE_8K_ITEM_RE.findall(title or ""):
        if code not in seen_set:
            seen_set.add(code)
            seen.append(code)
    body_head = (body or "")[: max(max_body_chars, 6000)]
    for code in _BODY_8K_ITEM_RE.findall(body_head):
        if code not in seen_set:
            seen_set.add(code)
            seen.append(code)
    return tuple(seen)


def extract_article_keywords(
    title: str,
    body: str,
    source: str,
    event_type: str | None = None,
    *,
    max_body_chars: int = 6000,
    max_terms: int = 40,
) -> tuple[str, ...]:
    """Extract up to ``max_terms`` clean, deterministic, PIT-safe keywords from an article.

    Priority order:
      1. Structured event token (``event_<type>`` when ``event_type`` is not ``"other"``).
      2. Structured SEC 8-K item codes (``item_2_02``, ``item_5_02``, ...) for ``edgar_8k``.
      3. Title unigrams and title bigrams (preserving order).
      4. High-signal body bigrams and frequency-ranked body unigrams/repeated bigrams.
    """
    if max_terms <= 0:
        return ()

    clean_title = _fast_sanitize(title)
    clean_body = _fast_sanitize(body)
    is_8k = source.strip().lower() == "edgar_8k" if source else False

    priority_terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> bool:
        if term in seen:
            return False
        seen.add(term)
        priority_terms.append(term)
        return len(priority_terms) >= max_terms

    # 1. Event type token.
    if event_type:
        ev = event_type.strip().lower()
        if ev and ev != "other":
            if _add(f"event_{ev}"):
                return tuple(priority_terms)

    # 2. Structured 8-K item tokens (extracted before stripping the cover page).
    if is_8k:
        for code in _TITLE_8K_ITEM_RE.findall(clean_title):
            if _add(f"item_{code.replace('.', '_')}"):
                return tuple(priority_terms)
        for code in _BODY_8K_ITEM_RE.findall(clean_body[: max(max_body_chars, 6000)]):
            if _add(f"item_{code.replace('.', '_')}"):
                return tuple(priority_terms)
        clean_body = _strip_8k_cover_and_footer(clean_body)

    # 3. Title unigrams and bigrams.
    title_tokens = _tokenize_filtered(clean_title)
    title_bigrams = _extract_bigrams(title_tokens)
    for tok in title_tokens:
        if _add(tok):
            return tuple(priority_terms)
    for bg in title_bigrams:
        if _add(bg):
            return tuple(priority_terms)

    # 4. Body unigrams (up to max_body_chars) and bigrams (first 1500 chars).
    body_slice = clean_body[:max_body_chars] if max_body_chars > 0 else ""
    if not body_slice:
        return tuple(priority_terms)

    body_tokens = _tokenize_filtered(body_slice)
    if not body_tokens:
        return tuple(priority_terms)

    bigram_slice = body_slice[:1500]
    bigram_tokens = body_tokens if len(body_slice) <= 1500 else _tokenize_filtered(bigram_slice)
    body_bigrams = _extract_bigrams(bigram_tokens)

    # Prioritize curated high-signal financial/crypto bigrams found in the body lead.
    for bg in body_bigrams:
        if bg in _HIGH_SIGNAL_BIGRAMS:
            if _add(bg):
                return tuple(priority_terms)

    # Rank remaining body unigrams and repeated body bigrams by frequency, ties by first occurrence.
    counts: Counter[str] = Counter(body_tokens)
    first_pos: dict[str, int] = {}
    for pos, tok in enumerate(body_tokens):
        if tok not in first_pos:
            first_pos[tok] = pos

    bg_counts = Counter(body_bigrams)
    base_pos = len(body_tokens)
    for pos, bg in enumerate(body_bigrams):
        if bg_counts[bg] >= 2:
            counts[bg] = bg_counts[bg]
            if bg not in first_pos:
                first_pos[bg] = base_pos + pos

    remaining = [t for t in counts if t not in seen]
    remaining.sort(key=lambda t: (-counts[t], first_pos[t]))

    slots_left = max_terms - len(priority_terms)
    if slots_left > 0:
        priority_terms.extend(remaining[:slots_left])

    return tuple(priority_terms[:max_terms])


__all__ = ["extract_8k_item_codes", "extract_article_keywords"]
