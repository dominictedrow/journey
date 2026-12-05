# Stage 1 Kaggle Writeup Outline (2,000 Words Max, 100 Pts)

Map every validated finding, failure case, ablation delta, and figure here as soon as it lands.

**Header metadata (required at top of final writeup):**
- Cover image: `writeup/figures/cover.png` *(TBD)*
- Repo URL: *TBD*
- 40-char Commit SHA: *TBD*
- Headline result: *TBD*
- Local judge used for dev runs: *TBD*

---

## 1. Insight & Failure Analysis (25 pts)
*Target: real dev-set failures, controlled ablations ("added X, A → B"), and failed ideas that taught us something.*
- Baseline failure taxonomy from `recon/failure_breakdown.md` (feeds **Figure 3**)
- Controlled ablation table sourced from `notes/EXPERIMENTS.md`
- Negative results / cut ideas from `notes/IDEA_LOG.md`

## 2. Engineering Reasoning (25 pts)
*Target: deep walkthrough of one representative dev task comparing the harness's path to a licensed engineer's workflow.*
- Candidate walkthrough task: *TBD after Track A/D*
- Comparison steps: document/revision control → constraint ledger → deterministic code checks → feasibility-first sizing (`G = 1`) → sensitivity study & cost optimization (`O'`) → deliverable QA

## 3. Cross-Model Generalizability (15 pts)
*Target: ≥ 2 models evaluated on all 29 dev tasks; what helps all models vs one; accuracy and token cost.*
- Primary model: *TBD*
- Secondary model: *TBD*
- Per-component transferability analysis (e.g., parser dumps + constraint ledger vs skeptical evaluator)

## 4. Efficiency & Scaling (20 pts)
*Target: dev score vs compute (calls, cached/uncached tokens, wall time, dollars) and where scaling plateaus.*
- Feeds **Figure 2 (Score vs Cost Pareto plot)**
- Prompt caching impact + iteration budget / learning-rate plateau analysis

## 5. Clarity & Visuals (15 pts)
*Target: readable by a non-engineer ML researcher; headline takeaway near the top.*
- **Required Figure 1:** Architecture diagram (`writeup/figures/fig1_architecture.png`)
- **Required Figure 2:** Score-vs-cost Pareto plot (`writeup/figures/fig2_score_vs_cost.png`)
- **Required Figure 3:** Failure breakdown across the 29 dev tasks (`writeup/figures/fig3_failure_breakdown.png`)
