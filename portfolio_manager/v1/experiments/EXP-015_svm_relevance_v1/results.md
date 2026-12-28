# EXP-015: Phase 8a SVM relevance v1 (EDGAR 8-K)

**Date:** 2026-12-02  
**Phase:** 8 (step 2, D-079, D-080)  
**Model:** `svm_relevance` v1 (2 × 256 ReLU MLP, Kaiming normal, sigmoid + MSE, 5,000 chi² 1–3-grams + 6-feed one-hot)  
**Device:** `cuda:0` (RTX 5070)

## Metrics
| Metric | Value |
| :--- | :--- |
| Fit rows (pre-holdout closed labels) | 53,919 |
| Val rows | 8,851 |
| Fit positive rate (`|r_excess| > 1.5σ`) | 30.07% |
| Vocab terms | 5,000 |
| Best epoch | 1 |
| **Val log loss** | **0.5596** |
| **Val AUC** | **0.7875** |

## Decision
**RETAIN** — Registered as `svm_relevance v1` and activated on the `svm` slot per D-080. Next 18:30 ET `rules_daily` run will score live RSS articles into `article_relevance` through the trained SVM.
