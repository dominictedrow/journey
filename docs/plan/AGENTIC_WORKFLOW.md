# Agentic workflow (Dom's process)

> Source: Dom's Lucidchart "Agentic Workflow"
> (https://lucid.app/lucidchart/ae21082e-f629-41f8-96c7-154435888334/edit). Transcribed in S15, 2026-11-29.
> Follow this for every phase build. If the chart changes, re-read it and update this file.

**Models:** the main agent is always Opus. Smaller subagents are always Sonnet (`model: "sonnet"`).
**Colours in the chart:** blue = Dom's part, orange = Claude Code's part.

## Flow
```
DESIGN (Dom + Claude)
 1. Dom writes the detailed design, including experiments          (docs/spec, MASTER_PLAN)
 2. Claude questions Dom about the gaps                             (docs/interrogation/<c>.md)
 3. Can Dom explain the gap?
      yes -> describe the solution, add it to the spec
      no  -> Claude finds sources on the topic, Dom reads them, back to 3
 4. Give the spec to the AI                                         (docs/components/<c>.md)

PLAN (Claude)
 5. Research Agent 1 -> Research Agent 2   (Sonnet; external facts + codebase reuse, 2 reviews/extends 1)
 6. Main writes the plan                   (Opus)
 7. Dom approves the plan and clarifies    <-- HUMAN GATE, stop and wait

BUILD LOOP (per plan step)
 8. Is the step easy or parallelizable?
      yes -> Main evaluates and instructs -> Workers 1..3 in parallel (Sonnet, disjoint files)
      no  -> Main codes it, with a Helper subagent (Sonnet) for side tasks
 9. Human test / overlook (Dom)
10. Plan finished?  no -> next step, back to 8

VERIFY (Claude)
11. Main evaluates and instructs, in parallel:
      Code Review 1 -> Debugger 1
      Code Review 2 -> Debugger 2           (Sonnet; two independent reviews, each with its own fixer)
      QA tester or inference run            (tests / a live run)
    -> results back to Main, which loops until clean
12. Human test / scoring (Dom)
13. Satisfied?  yes -> publish to GitHub with a short README  (push needs Dom's OK)
                no  -> back to 1 (design)
```

## How it maps onto this repo
| Chart box | Here |
|---|---|
| Detailed design | `docs/spec/system_spec_v2.md`, `docs/plan/MASTER_PLAN.md` |
| Interrogation | `docs/interrogation/<component>.md`, one question at a time |
| Spec given to AI | `docs/components/<component>.md` + `DECISIONS.md` entry |
| Plan | a plan section in the session handoff (or `docs/plan/<phase>_build_plan.md`), approved by Dom before code |
| Workers | `slave` / `general-purpose` subagents with `model: "sonnet"`, each owning separate files |
| Code Review / Debugger | `general-purpose` Sonnet reviewers, then a Sonnet fixer per review |
| QA / inference run | `pytest`, `ruff`, the live smoke test or an experiment run |
| Human scoring | Dom's score recorded in `DECISIONS.md` (as EXP-001 was in D-061) |
| Publish | commit + push on `vibe/quant_trader` after Dom's OK |

The main agent never hands off repo mutations: commits and pushes stay with the main agent, as CLAUDE.md requires.
