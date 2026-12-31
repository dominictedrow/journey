# Ideas

Two halves, deliberately. `docs/ideas/inbox/` is machine-written — one file per scout tick, see
`scripts/scout_prompt.md` — and gitignored, so nothing an agent wrote on its own reaches the
repository's history. This file is hand-curated and committed, so the selections are part of
that history, and the record shows what was rejected as well as what was built.

## Status vocabulary

| Status | Meaning |
|---|---|
| `new` | Merged from the inbox, not yet judged. |
| `accepted` | Will be built. Must already have a `DECISIONS.md` row or a `docs/PLAN.md` session. |
| `parked` | Plausible, not now. Carries a reason and, where there is one, the condition that would revive it. |
| `rejected` | Will not be built. The reason is the point of the row — it stops the scout re-proposing it. |

An `accepted` idea is not a licence to code. It becomes **either** a row in `DECISIONS.md`
**or** a session in `docs/PLAN.md`, and then that row or session is what gets built. Nothing is
built straight from the inbox — an inbox file is one stateless run's guess, scored against
nothing.

## Merge ritual

At the start of each session, before any other work:

1. Read every file in `docs/ideas/inbox/`.
2. Fold each surviving idea into the table below as one row, status `new`. Drop anything whose
   slug is already in the table under any status, and anything that breaks a constraint in
   `CLAUDE.md`.
3. Delete the inbox files. The inbox is a queue, not an archive — this table is the archive,
   and an inbox that is never cleared makes the scout's dedupe step read stale duplicates.
4. Dom marks the `new` rows `accepted` / `parked` / `rejected`.

## The board

| Slug | Idea | Status | Note |
|---|---|---|---|
| `example-row-not-a-real-idea` | **EXAMPLE ROW — delete when the first real idea lands.** Shows the shape: slug, one clause of what it is, status, and a note that carries the reason. | `rejected` | Example only. A real `rejected` note says *why* — "no publication-date archive, so it cannot be keyed honestly", not "no". |
