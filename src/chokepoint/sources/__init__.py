"""The covariate sources, one module per family (S03).

Each module exposes ``SOURCE``, an object satisfying
:class:`chokepoint.features.CovariateSource`: a ``meta`` describing where the data comes
from and when it is published, a network ``fetch``, and a pure ``to_features``.

**The registry is lazy, deliberately.** Six builders write these modules in parallel, so
for most of a session some of them do not exist yet. Importing all six here would make the
whole package unimportable until the last one landed, and every other test in the project
would fail for a reason that has nothing to do with it. :func:`load` imports one module on
demand and :func:`available` reports which ones are importable right now, so an unfinished
fleet costs exactly the sources it has not written and nothing else.

Nothing here fetches at import time either. A module-level fetch would turn ``import
chokepoint`` into an HTTP request against someone else's service.
"""

from __future__ import annotations

import importlib
from types import ModuleType

from chokepoint.features import CovariateSource

__all__ = ["SOURCE_MODULES", "available", "load", "load_all", "metadata_table"]

#: Every planned source module, with one line on what it carries. Present here before the
#: module exists: this tuple is the plan, ``available()`` is the state.
SOURCE_MODULES: dict[str, str] = {
    "gatun": "Gatun Lake daily level and the ACP water-level projection (Panama).",
    "enso": "CPC ENSO Diagnostic Discussion archive: point-in-time alert status and the "
    "Synopsis probability, plus observed ONI and weekly SST for contrast.",
    "openmeteo": "Precipitation, wind and gusts from the archive API; waves from the "
    "marine API with models=era5_ocean.",
    "cds_seasonal": "ECMWF SEAS5 seasonal forecasts, leadtime_month 1-6 — the only "
    "covariate family with multi-month lead on the Panama drought chain.",
    "economic": "EIA spot prices and STEO, NY Fed GSCPI, Caldara-Iacoviello GPR, TPU, "
    "OECD CLI.",
    "calendar_features": "China State Council holidays including make-up working "
    "weekends, Ramadan via Hijri conversion, USDA FAS marketing-year windows.",
    "acp_advisories": "ACP advisories to shipping parsed into announced draft, booking-slot "
    "and lane-outage schedules, resolved point-in-time at fixed lead (S04).",
    "sca_circulars": "SCA navigation circulars parsed into announced dues changes, "
    "surcharges and rebates, resolved point-in-time at fixed lead (S04).",
}


def load(name: str) -> ModuleType:
    """Import one source module by name, with a message that says what is missing."""
    if name not in SOURCE_MODULES:
        raise KeyError(
            f"{name!r} is not a planned source. Known: {sorted(SOURCE_MODULES)}. "
            "A new covariate family is a docs/PLAN.md session or a DECISIONS.md row first."
        )
    try:
        return importlib.import_module(f"chokepoint.sources.{name}")
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised by availability
        if exc.name and exc.name.endswith(name):
            raise ModuleNotFoundError(
                f"chokepoint.sources.{name} has not been written yet. "
                f"It should carry: {SOURCE_MODULES[name]}"
            ) from exc
        raise


def available() -> dict[str, bool]:
    """Which planned source modules import cleanly right now."""
    state: dict[str, bool] = {}
    for name in SOURCE_MODULES:
        try:
            load(name)
        except Exception:  # noqa: BLE001 - a broken module is an unavailable module
            state[name] = False
        else:
            state[name] = True
    return state


def load_all() -> dict[str, CovariateSource]:
    """``{name: SOURCE}`` for every module that exists and exposes one."""
    sources: dict[str, CovariateSource] = {}
    for name, ready in available().items():
        if not ready:
            continue
        module = load(name)
        source = getattr(module, "SOURCE", None)
        if source is not None:
            sources[name] = source
    return sources


def metadata_table() -> list[dict[str, str]]:
    """One row per available source: where it comes from, when it publishes, what lead.

    This is what the README's covariate table and the Streamlit app's provenance panel are
    built from, so the publication story is generated from the code that applies the lag
    rather than retyped beside it.
    """
    rows: list[dict[str, str]] = []
    for name, source in sorted(load_all().items()):
        meta = source.meta
        rows.append(
            {
                "source": name,
                "url": meta.url,
                "licence": meta.licence,
                "cadence": meta.cadence,
                "publication": meta.publication,
                "lead": meta.lead,
                "geographies": ", ".join(meta.geographies),
                "variables": ", ".join(meta.variables),
            }
        )
    return rows
