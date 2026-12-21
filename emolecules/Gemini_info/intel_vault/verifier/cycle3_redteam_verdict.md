# Cycle 3 Adversarial Red-Team Verdict: Regulatory Verification, Static Code Review & `FRN-ML-07`..`12` Scoring

**Agent:** `@verifier` (Red-Team Comp-Chem Critic & Quality Gatekeeper)  
**Date:** 2026-12-19  
**Gate Verdict:** **`CONDITIONAL_PASS_TO_CYCLE3_APPEND`** (Approve appending Cycle 3 research, Blueprints #17–#22 `FRN-ML-07`..`12`, and `exp11`–`exp12` + `playground/emolecules_ml_sandbox.py` as **`READY_TO_RUN_PENDING_USER_APPROVAL`** to `FINAL_DOSSIER_FOR_FOUNDER.md`, with **ZERO fabricated metrics**).

---

## 1. Cycle 3 Research & Regulatory Spot-Check Audit

| Deliverable | Verdict | Independent Web Verification (`search_web`) |
| :--- | :---: | :--- |
| **`@surface_cartographer`** ([cycle3_green_chem_hazmat_and_modalities.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/surface_cartographer/cycle3_green_chem_hazmat_and_modalities.md)) | **PASS** | **100% VERIFIED:** (1) EPA TSCA Methylene Chloride (DCM) 18-month non-federal lab extension (effective Dec 15, 2025) sets exact WCPP deadlines: **Nov 9, 2026** (initial monitoring), **Feb 8, 2027** (regulated areas + **2 ppm ECEL** / **16 ppm STEL**), **May 10, 2027** (exposure control plan). (2) **Commission Regulation (EU) 2025/1090** restricts **DMAC** (13 mg/m³ inhalation, 1.8 mg/kg/d dermal) and **NEP** (4.0 mg/m³ inhalation, 2.4 mg/kg/d dermal) >=0.3% w/w effective **Dec 23, 2026** alongside DMF Entry 76. |
| **`@ops_profiler`** ([cycle3_pe_exit_regulatory_and_tariffs.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/ops_profiler/cycle3_pe_exit_regulatory_and_tariffs.md)) | **PASS** | **100% VERIFIED:** **BIOSECURE Act** enacted **Dec 18, 2025** as **Section 851 of FY 2026 NDAA** (P.L. 119-60), shifting to dual-pathway DoD 1260H + OMB BCC designation without hard-coding WuXi by name. Avista Fund V 2021 investment hits Year 5 in 2026; distributor vs. TechBio multiple framing and DG/EQ surcharge analysis are commercially grounded. |

---

## 2. Static Code Audit (`run_exp11.py`, `run_exp12.py`, `playground/emolecules_ml_sandbox.py`)

* **Zero Fabricated Metrics Confirmed:** All three scripts are honestly marked **`READY_TO_RUN_PENDING_USER_APPROVAL`** due to the overnight AFK sandbox permission timeout. No metrics were mocked or guessed.
* **Static Code Findings:**
  1. [run_exp11.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp11_solid_state_oil_vs_crystal/run_exp11.py): Clean syntax; loads real Bradley Open Melting Point `.dat`/`.xlsx` via `openpyxl`; strict Bemis-Murcko scaffold split (65/15/20); zero circular feature leakage (Morgan ECFP4 + 10 standard descriptors predicting experimental $T_m$); Split CQR ($\alpha=0.10$) + prospective 5,000-BB Frontier Newark screen.
  2. [run_exp12.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp12_hazmat_warhead_and_green_solvent/run_exp12.py): Clean syntax; Part A implements exact Bretherick/ASTM E1231 oxygen balance ($OB\%$), Smith's azide rule, polynitro, moisture-sensitive acid/sulfonyl chlorides & isocyanates, covalent warheads, and $\ge 12$-ring macrocycles across 15,000 real eMolecules structures; Part B uses exact published Hansen Solubility Parameters + transparently disclosed Stefanis-Panayiotou/Beerbower RDKit substrate HSP proxy (`L222`).
  3. [emolecules_ml_sandbox.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/emolecules_ml_sandbox.py): Clean syntax, self-contained 6-engine CLI (`--demo`, `--smiles`, interactive). *Minor disclosures to preserve in Dossier:* Engine 4 (`PlateShield`) filters by `MW/LogP/TPSA` + ECFP4 Tanimoto (does not yet enforce exact reactive-handle SMARTS preservation like `exp04`), and Engine 5 uses an explicitly labeled physical-state heuristic (`L13`/`L162`) until `exp11` trains the Bradley LightGBM model.

---

## 3. Red-Team Verdicts & Ranking for Cycle 3 Moonshot Blueprints (`FRN-ML-07`..`12`)

Cross-checked against Blueprints #1–#16 and all 2026 competitors: **ZERO redundancy and ZERO Kill Criteria `K1–K7` violations.**

| Global # | Blueprint ID & Name | Verdict | Score (/100) | Anti-Redundancy & Strategic Moat | Empirical Status |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **#17** | **`FRN-ML-07` GreenCapsule-ML** | **PASS** | **94** | **Highest regulatory urgency in the entire dossier:** Directly neutralizes the verified Nov 2026–May 2027 EPA DCM 2 ppm ECEL cliff & Dec 23, 2026 EU REACH Reg. 2025/1090 DMAC/NEP + DMF lockdown threatening `Synple 2` external solvent bottles. | `exp12` Part B written & `READY_TO_RUN_PENDING_USER_APPROVAL`. |
| **#18** | **`FRN-ML-08` SolidState-MPNN** | **PASS** | **90** | Directly attacks Frontier Newark DE's 15M+ tube glove-box weigh-out SLA bottleneck (unpredicted oils/gums jamming powder dispensers); zero LIMS/incumbent coverage. | `exp11` (real Bradley Open Melting Point + CQR) written & `READY_TO_RUN_PENDING_USER_APPROVAL`. |
| **#19** | **`FRN-ML-09` HazGuard-GNN** | **PASS** | **89** | Cleanly separated from Scitegrity `CS2`/`ExpediChem` via quantitative DSC thermal onset ($T_d$, $-\Delta H_d$), Yoshida shock sensitivity, oxygen balance, and IATA EQ vs. Air DG (~$150+/pkg savings). | `exp12` Part A (15,000 real eMolecules audit) written & `READY_TO_RUN_PENDING_USER_APPROVAL`. |
| **#20** | **`FRN-ML-10` MacroCov-EGNN** | **CONDITIONAL_PASS** | **84** | Targets high-growth 2026 emerging modalities (oral macrocycles + tunable covalent warhead GSH $t_{1/2}$); conditional on `exp12` execution + CovalentInDB 2.0 / CycPeptMPDB POC. | `exp12` Part A warhead/macrocycle audit `READY_TO_RUN_PENDING_USER_APPROVAL`. |
| **#21** | **`FRN-ML-11` MakeTestLoop-BO** | **CONDITIONAL_PASS** | **83** | Distinct from Schrödinger `AL-FEP+` / OpenEye `ROCS X` via asynchronous pending-order fantasy conditioning over real Tier 1 / Synple / Tier 4 latency & survival; conditional on BO simulation POC. | No Cycle 3 simulation yet (deferred to POC). |
| **#22** | **`FRN-ML-12` PunchOutShield-ML** | **CONDITIONAL_PASS** | **80** | Directly addresses 5 verified Ariba/Coupa/JAGGAER cXML failure modes (1,000x UOM typos, split-ASN freezes, missing TSCA 40 CFR § 720.36 declarations) with zero LLM wrappers; conditional on BPI-2019 empirical run. | No Cycle 3 simulation yet (deferred to POC). |
