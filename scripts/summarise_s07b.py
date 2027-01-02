"""S07b's reading across series: BH over the 20 headline cells, and the verdict.

    conda run --no-capture-output -n ceo_stim python scripts/summarise_s07b.py

Reads ``results/s07_<place>.json`` for the five headline series (run_s07.py ... report must
have written them) and writes ``results/s07b_summary.json`` and ``results/s07b_summary.md``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from chokepoint import crossseries as cs

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    paths = {p: ROOT / "results" / f"s07_{p}.json" for p in cs.HEADLINE_S07B}
    missing = [str(p.relative_to(ROOT)) for p in paths.values() if not p.is_file()]
    if missing:
        print(f"missing reports: {missing}")
        return 1
    blobs = {place: json.loads(p.read_text(encoding="utf-8")) for place, p in paths.items()}
    out = cs.summary(blobs)
    (ROOT / "results" / "s07b_summary.json").write_text(
        json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [f"**Verdict (pre-registered reading):** {out['verdict']}", "",
             ("The DM test is two-sided: a small BH p with a negative improvement means the "
              "model is significantly *worse* than the bar, and it does not count (D-051)."),
             "",
             ("| series | h | model | WAPE model | WAPE bar | improvement % | 90% CI % "
              "| BH p (family) | SPA p | placebo p | skill |"),
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in out["cells"]:
        lines.append(
            f"| {c['series']} | {c['horizon']} | {c['model']} | {c['wape_model']:.2f} "
            f"| {c['wape_bench']:.2f} | {100 * c['rel_improvement']:.1f} "
            f"| [{100 * c['ci90_low']:.1f}, {100 * c['ci90_high']:.1f}] "
            f"| {c['dm_pvalue_bh_family']:.3f} | {c['spa_p']:.3f} "
            f"| {c['placebo_p'] if c['placebo_p'] is not None else 'n/a'} "
            f"| {'**yes**' if c['skill'] else 'no'} |")
    (ROOT / "results" / "s07b_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
