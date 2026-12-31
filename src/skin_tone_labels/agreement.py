"""How much the four skin-tone labels disagree, measured with ordinal statistics.

Skin-tone scales are ordinal: the distance from Fitzpatrick II to III is not the distance
from II to VI, and an exact-match percentage throws that away. So every headline figure here
is quadratic-weighted Cohen's kappa or Krippendorff's alpha with an ordinal difference
function. Exact and within-one rates are computed because `docs/RESEARCH.md` section 3 is
stated in them, but they are never the basis of a claim.

Fitzpatrick (1-6) and Monk (1-10) measure different things on different scales and are never
mapped onto each other (D-014). Cross-scale relationships are reported as Spearman rank
correlation, which needs no mapping, and nothing else.

Every statistic carries a bootstrap confidence interval resampled over **cases** (D-004). A
case is the unit of resampling, never an image, because a case can carry up to three images.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .harmonize import LABEL_SCALE

#: Full value range per scale, passed explicitly everywhere.
#:
#: This is not defensive boilerplate. Quadratic kappa weights pairs by their distance in
#: *index* position, so when the values actually observed are non-contiguous -- which is the
#: normal situation at the sparse dark end of either scale -- inferring the categories from
#: the data closes the gaps and inflates agreement. On one 3-value example kappa reads 0.420
#: inferred against 0.347 declared (``test_kappa_needs_the_declared_category_range``).
#: Krippendorff's alpha is invariant to this, since unobserved categories get zero
#: marginals; the asymmetry is itself a reason to report both.
SCALE_CATEGORIES: dict[str, tuple[int, ...]] = {
    "fitzpatrick": tuple(range(1, 7)),
    "monk": tuple(range(1, 11)),
}

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261231


def categories_for(*labels: str) -> tuple[int, ...]:
    """Category range shared by ``labels``, or raise if they are not on one scale."""
    scales = {LABEL_SCALE[label] for label in labels}
    if len(scales) != 1:
        raise ValueError(
            f"{labels} span scales {sorted(scales)}. Fitzpatrick and Monk are not "
            "interconvertible (D-014); use spearman() for a cross-scale comparison."
        )
    return SCALE_CATEGORIES[scales.pop()]


# --------------------------------------------------------------------------------------
# Krippendorff's alpha
# --------------------------------------------------------------------------------------


def _counts_per_unit(ratings: np.ndarray, categories: tuple[int, ...]) -> np.ndarray:
    """(n_units, n_categories) tally of how many raters gave each value to each unit."""
    lookup = {value: i for i, value in enumerate(categories)}
    counts = np.zeros((ratings.shape[0], len(categories)), dtype=float)
    for column in ratings.T:
        present = ~np.isnan(column)
        if not present.any():
            continue
        values = column[present].astype(int)
        unknown = {int(v) for v in values} - lookup.keys()
        if unknown:
            raise ValueError(f"values {sorted(unknown)} are outside the scale {categories}")
        np.add.at(counts, (np.flatnonzero(present), [lookup[int(v)] for v in values]), 1.0)
    return counts


def coincidence_matrix(ratings: np.ndarray, categories: tuple[int, ...]) -> np.ndarray:
    """Krippendorff's coincidence matrix over units rated at least twice.

    Vectorised: ``sum_u (outer(n_u, n_u) - diag(n_u)) / (m_u - 1)``.
    """
    counts = _counts_per_unit(np.asarray(ratings, dtype=float), categories)
    raters_per_unit = counts.sum(axis=1)
    usable = raters_per_unit >= 2
    if not usable.any():
        return np.zeros((len(categories), len(categories)))
    counts = counts[usable]
    weighted = counts / (raters_per_unit[usable] - 1.0)[:, None]
    matrix = counts.T @ weighted
    return matrix - np.diag(weighted.sum(axis=0))


def _difference_matrix(
    level: str, categories: tuple[int, ...], marginals: np.ndarray
) -> np.ndarray:
    """Krippendorff's squared difference function for the requested measurement level."""
    size = len(categories)
    if level == "nominal":
        return 1.0 - np.eye(size)
    if level == "interval":
        values = np.asarray(categories, dtype=float)
        return (values[:, None] - values[None, :]) ** 2
    if level != "ordinal":
        raise ValueError(f"level must be nominal, ordinal or interval, not {level!r}")
    # Ordinal: the distance between two ranks is how much of the sample lies between them,
    # so a step across a crowded part of the scale counts for more than a step across a
    # sparse one. This is why alpha is reported alongside kappa rather than instead of it.
    cumulative = np.concatenate([[0.0], np.cumsum(marginals)])
    lower = np.minimum.outer(np.arange(size), np.arange(size))
    upper = np.maximum.outer(np.arange(size), np.arange(size))
    spanned = cumulative[upper + 1] - cumulative[lower]
    endpoints = (marginals[:, None] + marginals[None, :]) / 2.0
    return (spanned - endpoints) ** 2


def krippendorff_alpha(
    ratings: np.ndarray, categories: tuple[int, ...], level: str = "ordinal"
) -> float:
    """Krippendorff's alpha over a ``(n_units, n_raters)`` array, NaN for missing.

    Validated against Krippendorff's canonical 4-observer example, which this reproduces as
    0.7434 nominal, 0.8154 ordinal, 0.8491 interval against the published 0.743 / 0.815 /
    0.849 (``tests/test_agreement.py``).

    Handles the unequal rater counts this dataset has: a case graded by one dermatologist
    contributes nothing, a case graded by three contributes all three ratings.

    Returns NaN when there is no measurable disagreement to scale against, rather than a
    confident-looking number computed from nothing.
    """
    matrix = coincidence_matrix(ratings, categories)
    marginals = matrix.sum(axis=1)
    total = marginals.sum()
    if total <= 1:
        return float("nan")
    differences = _difference_matrix(level, categories, marginals)
    observed = float((matrix * differences).sum())
    expected_counts = np.outer(marginals, marginals) - np.diag(marginals)
    expected = float((expected_counts * differences).sum()) / (total - 1.0)
    if expected == 0:
        # No variance at all, so there is no expected disagreement to scale against and
        # alpha is undefined. See the note in quadratic_weighted_kappa.
        return float("nan")
    return 1.0 - observed / expected


# --------------------------------------------------------------------------------------
# Cohen's kappa, Bland-Altman, match rates
# --------------------------------------------------------------------------------------


def quadratic_weighted_kappa(
    a: np.ndarray, b: np.ndarray, categories: tuple[int, ...]
) -> float:
    """Cohen's kappa with quadratic weights, over the full declared category range.

    Disagreeing by four Fitzpatrick types is penalised sixteen times as heavily as
    disagreeing by one, which is the point of using it on an ordinal scale.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    both = ~(np.isnan(a) | np.isnan(b))
    if both.sum() < 2:
        return float("nan")
    size = len(categories)
    lookup = {value: i for i, value in enumerate(categories)}
    rows = np.array([lookup[int(v)] for v in a[both]])
    cols = np.array([lookup[int(v)] for v in b[both]])

    observed = np.zeros((size, size))
    np.add.at(observed, (rows, cols), 1.0)
    n = observed.sum()
    observed /= n

    row_marginal = observed.sum(axis=1)
    col_marginal = observed.sum(axis=0)
    expected = np.outer(row_marginal, col_marginal)

    index = np.arange(size)
    weights = ((index[:, None] - index[None, :]) ** 2) / ((size - 1) ** 2)

    denominator = float((weights * expected).sum())
    if denominator == 0:
        # Every case got the same value from both raters. Chance agreement is also total,
        # so kappa is 0/0: undefined, not perfect. Returning 1.0 here would hand a tiny
        # constant stratum a flawless reliability score, which is the exact failure this
        # study is about. sklearn returns NaN too.
        return float("nan")
    return 1.0 - float((weights * observed).sum()) / denominator


@dataclass(frozen=True)
class BlandAltman:
    """Signed difference ``a - b``: systematic bias and the spread around it."""

    n: int
    bias: float
    sd_difference: float
    loa_lower: float
    loa_upper: float

    @property
    def width(self) -> float:
        return self.loa_upper - self.loa_lower


def bland_altman(a: np.ndarray, b: np.ndarray) -> BlandAltman:
    """Bias and 95% limits of agreement for ``a - b``, on cases scored by both."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    both = ~(np.isnan(a) | np.isnan(b))
    differences = a[both] - b[both]
    if differences.size < 2:
        return BlandAltman(int(differences.size), float("nan"), float("nan"),
                           float("nan"), float("nan"))
    bias = float(differences.mean())
    sd = float(differences.std(ddof=1))
    return BlandAltman(int(differences.size), bias, sd, bias - 1.96 * sd, bias + 1.96 * sd)


def match_rates(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Exact-match and within-one rates. Reported for continuity with section 3 only.

    These ignore the ordering of the scale, which is why they are never used alone: a label
    pair can post a respectable within-one rate while disagreeing badly at the dark end,
    where the fairness conclusion is actually decided.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    both = ~(np.isnan(a) | np.isnan(b))
    if not both.any():
        return (float("nan"), float("nan"))
    gap = np.abs(a[both] - b[both])
    return (float((gap == 0).mean()), float((gap <= 1).mean()))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation, the only cross-scale comparison this module makes (D-014)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    both = ~(np.isnan(a) | np.isnan(b))
    if both.sum() < 3:
        return float("nan")
    from scipy.stats import spearmanr

    return float(spearmanr(a[both], b[both]).statistic)


# --------------------------------------------------------------------------------------
# Pairwise comparison with bootstrap intervals
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AgreementResult:
    """One pair of labels, every statistic with a case-bootstrapped 95% interval."""

    label_a: str
    label_b: str
    scale: str
    n_pairs: int
    kappa: float
    kappa_ci: tuple[float, float]
    alpha_ordinal: float
    alpha_ordinal_ci: tuple[float, float]
    alpha_interval: float
    bias: float
    bias_ci: tuple[float, float]
    loa_lower: float
    loa_upper: float
    exact_match: float
    within_one: float

    def as_row(self) -> dict[str, object]:
        return asdict(self)


def _percentile_ci(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return (float("nan"), float("nan"))
    low, high = np.percentile(finite, [2.5, 97.5])
    return (float(low), float(high))


def compare(
    tidy: pd.DataFrame,
    label_a: str,
    label_b: str,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> AgreementResult:
    """Agreement between two labels on the same scale, over cases carrying both."""
    categories = categories_for(label_a, label_b)
    pair = tidy[[label_a, label_b]].dropna()
    a = pair[label_a].to_numpy(dtype=float)
    b = pair[label_b].to_numpy(dtype=float)
    stacked = np.column_stack([a, b])

    kappa = quadratic_weighted_kappa(a, b, categories)
    alpha_ord = krippendorff_alpha(stacked, categories, "ordinal")
    alpha_int = krippendorff_alpha(stacked, categories, "interval")
    limits = bland_altman(a, b)
    exact, within_one = match_rates(a, b)

    rng = np.random.default_rng(seed)
    n = len(a)
    boot = np.empty((draws, 3), dtype=float)
    if n >= 2:
        for i in range(draws):
            pick = rng.integers(0, n, size=n)
            boot[i] = (
                quadratic_weighted_kappa(a[pick], b[pick], categories),
                krippendorff_alpha(stacked[pick], categories, "ordinal"),
                float(np.mean(a[pick] - b[pick])),
            )
    else:
        boot[:] = np.nan

    return AgreementResult(
        label_a=label_a,
        label_b=label_b,
        scale=LABEL_SCALE[label_a],
        n_pairs=n,
        kappa=kappa,
        kappa_ci=_percentile_ci(boot[:, 0]),
        alpha_ordinal=alpha_ord,
        alpha_ordinal_ci=_percentile_ci(boot[:, 1]),
        alpha_interval=alpha_int,
        bias=limits.bias,
        bias_ci=_percentile_ci(boot[:, 2]),
        loa_lower=limits.loa_lower,
        loa_upper=limits.loa_upper,
        exact_match=exact,
        within_one=within_one,
    )


#: The pairs `docs/RESEARCH.md` section 3 reports, plus the two that matter most: the
#: primary Fitzpatrick pair and the Monk rater-geography pair.
WITHIN_SCALE_PAIRS: tuple[tuple[str, str], ...] = (
    ("fst_self", "fst_derm_modal"),
    ("fst_self", "fst_derm_1"),
    ("fst_self", "fst_derm_2"),
    ("fst_self", "fst_derm_3"),
    ("fst_derm_1", "fst_derm_2"),
    ("fst_derm_1", "fst_derm_3"),
    ("fst_derm_2", "fst_derm_3"),
    ("monk_us", "monk_india"),
)

#: Reported as Spearman only. No mapping between the two scales exists here (D-014).
CROSS_SCALE_PAIRS: tuple[tuple[str, str], ...] = (
    ("fst_self", "monk_us"),
    ("fst_self", "monk_india"),
    ("fst_derm_modal", "monk_us"),
    ("fst_derm_modal", "monk_india"),
)


def agreement_table(
    tidy: pd.DataFrame,
    pairs: tuple[tuple[str, str], ...] = WITHIN_SCALE_PAIRS,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """One row per within-scale pair. This is the table that replaces section 3."""
    rows = [compare(tidy, a, b, draws=draws, seed=seed).as_row() for a, b in pairs]
    return pd.DataFrame(rows)


def cross_scale_table(
    tidy: pd.DataFrame, pairs: tuple[tuple[str, str], ...] = CROSS_SCALE_PAIRS
) -> pd.DataFrame:
    """Spearman only, because Fitzpatrick and Monk are not the same measurement (D-014)."""
    rows = []
    for a, b in pairs:
        pair = tidy[[a, b]].dropna()
        rows.append(
            {
                "label_a": a,
                "label_b": b,
                "n_pairs": len(pair),
                "spearman": spearman(pair[a].to_numpy(float), pair[b].to_numpy(float)),
            }
        )
    return pd.DataFrame(rows)


def dermatologist_panel_alpha(tidy: pd.DataFrame, level: str = "ordinal") -> float:
    """Alpha over all three dermatologist raters at once, not just pairwise.

    Pairwise kappa discards the cases where raters 2 and 3 both graded; alpha uses every
    rating, which is what it is for.
    """
    ratings = tidy[["fst_derm_1", "fst_derm_2", "fst_derm_3"]].to_numpy(dtype=float)
    return krippendorff_alpha(ratings, SCALE_CATEGORIES["fitzpatrick"], level)


# --------------------------------------------------------------------------------------
# Where the fairness verdict is actually decided: the darkest subgroup
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SubgroupOverlap:
    """Who lands in the darkest stratum, according to each of two labels.

    An audit stratifying by ``label_a`` evaluates ``n_a`` cases as its darkest subgroup; one
    stratifying by ``label_b`` evaluates ``n_b``. ``jaccard`` is how much those two subgroups
    are even the same people. This needs no model and assumes nothing about the scale, which
    is why it carries more weight here than the agreement coefficients do.
    """

    label_a: str
    label_b: str
    threshold: int
    n_compared: int
    n_a: int
    n_b: int
    n_both: int
    n_either: int

    @property
    def jaccard(self) -> float:
        return self.n_both / self.n_either if self.n_either else float("nan")

    @property
    def size_ratio(self) -> float:
        return self.n_a / self.n_b if self.n_b else float("inf")


def subgroup_overlap(
    tidy: pd.DataFrame, label_a: str, label_b: str, threshold: int
) -> SubgroupOverlap:
    """How far two labels disagree about *membership* of the stratum at or above ``threshold``."""
    categories_for(label_a, label_b)  # refuse cross-scale comparisons (D-014)
    pair = tidy[[label_a, label_b]].dropna()
    dark_a = pair[label_a] >= threshold
    dark_b = pair[label_b] >= threshold
    return SubgroupOverlap(
        label_a=label_a,
        label_b=label_b,
        threshold=threshold,
        n_compared=len(pair),
        n_a=int(dark_a.sum()),
        n_b=int(dark_b.sum()),
        n_both=int((dark_a & dark_b).sum()),
        n_either=int((dark_a | dark_b).sum()),
    )


def agreement_by_band(
    tidy: pd.DataFrame, label_a: str, label_b: str, bands: tuple[tuple[int, int], ...]
) -> pd.DataFrame:
    """Agreement within slices of the scale, for cases either label puts in each slice.

    **Read the kappa column with the light-end row beside it.** Restricting to any narrow
    band shrinks the marginal variance kappa is normalised against, so kappa falls in every
    band, light included; on SCIN's Monk pair it drops from 0.632 overall to 0.309 in the
    lightest band. The dark-end kappa therefore cannot be quoted as evidence on its own.

    The ``bias`` column is the one to read. A shift in central tendency is not produced by
    range restriction, and it grows monotonically from the light band to the dark one.
    """
    rows = []
    for low, high in bands:
        pair = tidy[[label_a, label_b]].dropna()
        in_band = pair[label_a].between(low, high) | pair[label_b].between(low, high)
        selected = pair[in_band]
        a = selected[label_a].to_numpy(dtype=float)
        b = selected[label_b].to_numpy(dtype=float)
        limits = bland_altman(a, b)
        exact, within_one = match_rates(a, b)
        rows.append(
            {
                "band": f"{low}-{high}",
                "n": len(selected),
                "kappa": quadratic_weighted_kappa(a, b, categories_for(label_a, label_b)),
                "bias": limits.bias,
                "sd_difference": limits.sd_difference,
                "exact_match": exact,
                "within_one": within_one,
            }
        )
    return pd.DataFrame(rows)
