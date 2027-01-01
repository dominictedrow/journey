# Handoff S04: announced policy as data, and what a held-out check found

**Date:** 2026-12-31 | **Session:** S04 | **Commits:** `18bb33c`, `c69f2c7`, `c167603`, and this one | **Pushed:** yes

## Done

**The session's question was whether an ACP advisory and an SCA circular can become a
feature that knows what was *announced* without knowing what *happened*. They can.** One
table and one rule carry both archives.

**Lead-owned, frozen before the builders started (`18bb33c`, D-035):**
- `src/chokepoint/announcements.py`. Both parsers emit `ANNOUNCEMENT_COLUMNS`: one row per
  (document, measure, effective range), with `announced_on`, `effective_from` and
  `effective_to` as three separate fields (D-014). `resolve(as_of=...)` computes what was in
  force on each day **as known at any date** by one rule: *the most recently announced
  document covering a day wins that day.* Postponements, brought-forward steps, reversals,
  corrections, renewals and suspensions all follow from that rule with no special case. The
  realised schedule is `resolve(as_of=None)`, so it is never stored and cannot leak.
  `weekly_at_lead` gives gatun-style `_lead2w` / `_lead4w` rows stamped with the latest
  winning `announced_on`, which is provably the earliest date the same value was knowable.
  `outcomes` judges each row **by value**; the first draft judged by winning document, and
  the real ground truth showed that was wrong (A-12 restating A-10's 24 slots does not make
  A-10 wrong).
- `src/chokepoint/data/{acp,sca}_ground_truth.csv`, hand-coded from the documents: **88 ACP
  rows from 34 advisories** (2023 drought, 2024 recovery, 2026 episode) and **34 SCA rows
  from 21 circulars**. They include the A-48-2023 row (18 slots from February 2024) that was
  announced and never realised, a correction that replaces its predecessor the next day
  (A-26 ← A-25-2023), an *implied* postponement row (A-29-2026), and the SCA 15% rebate that
  was renewed twice and then suspended. Outcomes are pinned by a test.
- The closed vocabularies (`ACP_MEASURES`, `SCA_SEGMENTS`, `SCA_KINDS`, `SCA_MEASURE_PATTERN`)
  and `score_against_ground_truth`, which reports field-level precision and recall with every
  miss listed.
- `pypdf` added (D-035).

**Two builders, in parallel:**

| module | features | in-sample | held-out |
|---|---|---|---|
| `sources/acp_advisories.py` | drafts, slots (total / per lock set), transit capacity, lane outages, `_lead2w` and `_lead4w` | P 1.0 / R 0.989 (86/87) | set 1: P 1.0 / R 0.86 (fixed against it, so now in-sample). **Set 2, fresh: P 1.0 / R 0.90 (9/10)** |
| `sources/sca_circulars.py` | dues change, surcharge and rebate by segment; route rebates as max and active count by segment | P 1.0 / R 1.0 (33/33) | **P 1.0 / R 1.0 (4/4), plus a trap it passed** |

## Verified

```
conda run -n ceo_stim python -m pytest -m "not slow and not network" -q
                                          -> 448 passed, 75 deselected in ~30s
conda run -n ceo_stim ruff check .        -> All checks passed!
sources.available()                       -> all eight True
```

Checked by me rather than taken from the builders' reports: I re-ran both builders' tests
and both in-sample scores, grepped for rules keyed to document numbers (none; those numbers
appear only in docstrings), confirmed no `._*` file is staged, and scored both parsers on
documents they had never seen.

### The finding: in-sample scores overstated the ACP parser, and the held-out check is what caught it
On its 34 documents the ACP parser scored 0.99. On **five unseen 2019-20 advisories** it
scored **recall 0.57 and produced a wrong number**: in A-26-2019 it assigned the Panamax
39.5 ft to the Neopanamax locks, because the sentence names both lock sets. It also missed
"will remain at X until D" and the misprinted date "May, 1, 2020". The builder got the
failing sentences, **not the answers**, and fixed the rules in general form. A **second,
fresh** set of six advisories then scored precision 1.0 and recall 0.90. The miss is A-13-2019's
Panamax value, which sits in a separate "Similarly, …" sentence. The fix cost one row on
the first set (A-18-2020's "effective immediately", now missed), which is recorded here
rather than chased.

**Precision held at 1.0 on every set after the fix**, and precision is the property that
matters: a missing row is a gap the harness reads as "not known", while a wrong row is a
feature that lies. Both held-out sets are committed as `src/chokepoint/data/*_holdout.csv`
and **must never go into a builder's brief**.

### Other things the primary documents corrected (RESEARCH §2 and §11.2 updated)
- The ACP index has **1,136 rows**, not 1,006, and its labels are unreliable: the row A-22-2024
  serves A-43-2024's PDF, and A-43-2024 serves A-11-2026. The parser takes the number and
  date from the document header, never the index. Page footers carry wrong years.
- RESEARCH §2's 2026 list missed **A-25-2026's 47.5 ft step from 3 Sep**, which A-29 postponed
  to 1 Oct and A-33 postponed indefinitely. A-29 also cut slots to 9 Neopanamax and 25, then
  23, Panamax.
- **SCA item pages carry no text.** They are AngularJS shells; the article text and the
  amendment graph come from a public JSON GET (`/SCAAPI/api/values/GetUpdatedCircularsAndArticles`).
  The graph is incomplete on the site itself, so renewals are read from the text. Index
  paging is a plain pager postback, 54 pages, 322 unique IDs.

## Broken or unfinished

- **Neither full archive has been fetched.** Every score above comes from ~60 documents
  cached by hand during the session. The `network`/`slow` ground-truth tests read
  `data/cache/{acp,sca}/` and **skip until `SOURCE.fetch` has run**. That means ~400 PDFs at
  ≥1 s each and 322 JSON calls at ≥2 s each, about 20 minutes, polite, cached and one-time.
- **The assembled feature frame still has never existed**, and no backtest has run with
  covariates.
- **Known parser limits:**
  - ACP misses a value given in a second sentence ("Similarly, the … Panamax locks will
    be …").
  - ACP skips a sentence that names both lock sets for one value, which is a deliberate
    choice of precision.
  - ACP does not synthesise derived totals (the ground truth's 26 slots for 18-24 March 2024).
  - SCA skips route-rebate documents that name several segments, and leaves Rate (11)
    unmapped.
  - SCA renewals need their lineage's earlier documents, so `fetch` must start from 2016
    or earlier.
- **SCA's single-value measures carry no lineage**: renewals find theirs through a
  `lineage=` convention in `note`. Builder B flagged that the contract is thin here. A
  `lineage` column would be cleaner and is a contract change for the lead, not a builder.
- The SCA fixture is 16 KB of **trimmed real circular payloads** (public government
  circulars). That follows the S03 precedent of committing response shapes, but it is closer
  to the line than hand-written text. **Dom: say if you want it replaced with paraphrase.**
- Still blocked on Dom, unchanged from S03: the CDS account and GRIB decoder, the EIA key,
  `truststore` as an undeclared dependency, activating the idea scout, and the
  `connect-chrome` session.
- `tests/test_parsers.py` from the plan was not created. Scoring lives in each source's own
  test file, and the scorer itself in `test_announcements.py`.

## Learned the hard way

- **A builder's score on the documents it read while writing the rules is a training
  score.** Both builders reported 0.99-1.0 honestly and in good faith. One held-out check of
  five documents found a wrong number. Score a parser on documents its author never saw,
  give failures back as sentences rather than answers, and keep the second held-out set
  untouched until the end.
- **The ground truth is a specification, and specifications have bugs.** Builder A found a
  reinstatement sentence I had coded in one advisory and missed in another. It was fixed in
  the ground truth with the sentence quoted, which is a correction to the spec and not
  tuning to the parser. The test is whether the document text supports the change.
- **"Judged by which document won" and "judged by whether it came true" differ**, and only
  real sequences showed it. The synthetic tests passed under both.
- **A primary source beats the research note about it, every time.** Three claims in
  RESEARCH (the 1,006 count, the 2026 step list, SCA text in item HTML) were wrong or
  incomplete, and each surfaced only when a document was opened.

**Fleet conduct.** Two `general-purpose` builders, spawned in one message, no `master` at
two. Neither touched git, spawned an agent, edited outside its paths or installed anything.
Builder A was sent back once, with failing held-out sentences, and stayed inside its files.

## Addendum, same session: the full archives, and the first real feature frame

Run after the handoff above, at Dom's "continue":

- **Both archives fetched**, polite and cached: 629 ACP advisories (three categories,
  2002-2026) in 925 s and all 322 SCA circulars in 928 s. The `network`/`slow`
  ground-truth tests **pass on the live cache** once two bugs were fixed (`61efcae`):
  - The FAT drive's `._*` sidecars were globbed as data.
  - **SCA's fetch honoured `start`**, and `build_features.py` passes `start=2018`. Every
    renewal of a pre-2018 lineage would have parsed to nothing, with no error. The fetch now
    reads the whole history up to `end`, and a test that fails on the old code pins this.
- **The first assembled frame exists**: `data/snapshots/2027-01-01/features.parquet`,
  `sha256 fca06357…`, 46,403 rows, 129 features from `acp_advisories`, `sca_circulars` and
  `gatun`. The other five sources were not run (ENSO's ~600 requests and Open-Meteo's
  multi-year pull are their own politeness decision; CDS and EIA are still blocked). The
  gatun projection features are refused at build time, as D-032 predicts, and **this fetch
  archived their first vintage** (2027-01-01), so the accumulation S03 asked for has started.
- **Checked by hand against the record:**
  - Slots at lead 2 read 24 for February 2024, not A-48's 18, which shows only at leads of
    seven weeks or more.
  - The week of 14 Jan 2024 is the exact daily mean of 20 and 24.
  - The Neopanamax draft at lead 2 reads **43.5 for the week of 25 June 2023**: A-22 had
    announced it and A-30 later postponed it. The series records what was believed, not
    what happened, which is the property the features exist for.
- **Two things S05 must decide, not fill silently:**
  - **There are no slot rows before November 2023**, because normal capacity is never
    announced. Whether "nothing announced" means normal capacity is a modelling choice
    with a leakage angle, and it needs a decision row.
  - **3 of 259 advisories since 2018 have no parseable header**, all 2026, including two
    lane-outage notices (ADV-06-2026 and ADV-15-26). They are skipped with a warning.
- **`arch` is not installed.** S05's Hansen SPA and Model Confidence Set need it, and
  adding it is a dependency decision. statsmodels 0.15 has Diebold-Mariano.
- **`docs/PLAN.md` S05's headline sentence still says "beat the 4-week mean at Panama's
  4.9% / 5.6%".** D-023 moved Panama's bar to the **52-week mean** (4.8 / 4.9). S05 must
  use the 52-week mean.

## Next exact step

Done in the addendum: the fetches, the live tests and the first frame. Start **S05**,
the Panama models, oracle and placebos. The announced-policy features now exist, and they
are the only Panama covariates with point-in-time lead. The oracle should be run on them
first.
