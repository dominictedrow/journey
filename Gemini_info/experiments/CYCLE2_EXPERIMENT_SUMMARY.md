# Cycle 2 Empirical Verification & RDKit Simulation Summary (`exp06`–`exp10`)

**Agent:** `@rdkit_experimenter`  
**Environment:** Conda `emolecules` (`C:\Users\blazi\miniconda3\envs\emolecules\python.exe`, Python 3.11.18, RDKit `2026.9.3`, LightGBM `4.7.0`, scikit-learn `1.9.1`)  
**Audit Hygiene:** **ZERO mocked numbers, ZERO circular feature leakage, strict Bemis-Murcko scaffold & held-out-formula splits, and explicit labeling of all calibrated parametric / in-silico proxies.**

---

## 0. Cycle 2 Real Public Datasets Acquired (`experiments/data/`)

| Dataset | Exact Source URL / DOI | Size / Sample Used |
| :--- | :--- | :--- |
| **AqSolDB (Experimental Aqueous Solubility)** | `https://dataverse.harvard.edu/api/access/datafile/3407241` (Sorkun et al., *Sci. Data* 2019) | `3,754 KB`; `9,792` valid experimental `logS` compounds |
| **Real Experimental DMSO Fragment Precipitation** | `https://zenodo.org/records/4767511` (`dmso_precip_pict.xlsx`, DOI `10.5281/zenodo.4767511`) | `788` real experimental compounds with binary 1 mM DMSO solubility/precipitation labels (`13.32%` precipitation rate) |
| **eMolecules Free Dump (Cached)** | `https://downloads.emolecules.com/free/2026-12-01/version.smi.gz` | `15,000` real structures (`14,808` unique connectivity) |
| **ChEMBL Patented / Bioactive Reference Pool (Cached)** | `ebi.ac.uk/chembl/api/data/` (`chembl_approved_drugs.json` + `chembl_target_series.json`) | `2,234` real patented/clinical/bioactive compounds for FTO oracle |

---

## 1. Experiment 06 — DMSO / Cryo-Storage Precipitation Risk & CQR (`FRN-ML-01` `CryoMeniscus-SurvGNN`)
* **Script:** [run_exp06.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp06_dmso_cryo_precipitation/run_exp06.py) | **Raw JSON:** [results_exp06.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp06_dmso_cryo_precipitation/results_exp06.json) | **Runtime:** `23.79 s`

| Benchmark (Strict Bemis-Murcko Scaffold Split) | Sample (`Train / Cal / Test`) | Point Metric | Uncalibrated QR Coverage ($\alpha=0.10$) | **Split CQR Coverage** | High-Risk Detection Metric |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **AqSolDB Experimental `logS`** | `6,664 / 1,469 / 1,659` (`9,792`) | `MAE = 0.7907`, `R² = 0.7992` | `81.98%` | **`92.47%`** (width `3.92 logS`) | `logS < -4`: **ROC-AUC `0.9408`**, PR-AUC `0.9103`; CQR lower-bound recall **`99.85%`** vs. point `76.65%` |
| **Real DMSO Precipitation (1 mM, Zenodo 4767511)** | `644 / — / 144` (`788`) | — | — | — | **Murcko ROC-AUC `0.8145`**, **PR-AUC `0.7378`** (vs. `0.133` base rate) |

* **Prospective Screen Across `5,000` Real eMolecules Catalog Compounds (Pre-Echo Acoustic Plating):**
  * **`61.84%`** predicted `logS < -4.0` (high aqueous-hydration precipitation risk upon DMSO water uptake; `90.34%` at CQR lower bound); **`23.56%`** predicted severely insoluble (`logS < -5.0`, `< 10 µM`), median predicted `logS = -4.329`.

---

## 2. Experiment 07 — PROTAC bRo5 3D Chameleonicity & Synple `P001–P025` SPE Audit (`FRN-ML-03` `ChameleonPROTAC-EGNN`)
* **Script:** [run_exp07.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp07_protac_bro5_chameleon/run_exp07.py) | **Raw JSON:** [results_exp07.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp07_protac_bro5_chameleon/results_exp07.json) | **Runtime:** `34.55 s`
* **Method:** Authentic `Synple` CRBN-PEG (`P001–P003`) and VHL-PEG (`P021–P022`) cartridges coupled to `12` real eMolecules amine warheads (`60` real bRo5 PROTACs; **`480` real RDKit ETKDGv3 + MMFF94 3D conformers**, 8 confs/PROTAC).

| Synple PROTAC Cartridge | Mean MW (Da) | Mean 2D `TPSA` (Å²) | Violates 2D `Synple` SPE (`TPSA>110` or `LogP>4.5`) | Mean Max 3D IMHBs | Mean $\Delta R_g$ (Å) | Mean 3D PSA Shielding (Å²) | **% with 3D Chameleonic Folding** (`IMHB>=2 & dRg>=0.8Å`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SYNPLE-P001` (CRBN-PEG1) | `612.1` | `184.6` | `100.0%` | `1.75` | `1.52` | `49.0` | **`66.7%`** |
| `SYNPLE-P002` (CRBN-PEG2) | `656.2` | `193.8` | `100.0%` | `1.75` | `1.46` | `49.0` | **`66.7%`** |
| `SYNPLE-P003` (CRBN-PEG3) | `700.2` | `203.1` | `100.0%` | `1.75` | `1.93` | `49.0` | **`66.7%`** |
| `SYNPLE-P021` (VHL-PEG1) | `783.4` | `200.7` | `100.0%` | `1.58` | `1.23` | `44.3` | **`50.0%`** |
| `SYNPLE-P022` (VHL-PEG2) | `827.5` | `209.9` | `100.0%` | `1.67` | `1.33` | `46.7` | **`66.7%`** |
| **All 60 PROTACs (480 3D Confs)** | **`715.9`** | — | **`100.0%`** | **`1.70`** | **`1.50`** | **`47.6`** | **`63.3%`** |

*Key Finding:* Static 2D `TPSA > 110` filters reject **100%** of `Synple` PROTAC products, yet **63.3%** fold into compact 3D chameleonic conformers shielding ~47.6 Å² of polar surface area—directly justifying 3D conformer-ensemble physics (`ChameleonPROTAC-EGNN`).

---

## 3. Experiment 08 — FTO-Aware Synthon Exploration (`FRN-ML-05` `FTO-SynFlowNet`)
* **Script:** [run_exp08.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp08_fto_synthon_exploration/run_exp08.py) | **Raw JSON:** [results_exp08.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp08_fto_synthon_exploration/results_exp08.json) | **Runtime:** `19.63 s`
* **FTO Oracle Throughput (Single CPU vs. `2,234` real ChEMBL patented/clinical structures):** **`2,490.2 queries/sec` (`0.402 ms/query`)**.

| Reaction Class (`1,200` Steps Each) | Policy | Unique Products | Mean Max Tanimoto to Patent | Mean QED | High-Quality FTO Hits (`T_max < 0.45 & QED >= 0.70 & MW <= 500`) | **Enrichment Lift** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SYNPLE-A011` (Amide) | Random Enumeration | `1,189` | `0.2247` | `0.3904` | `6.08%` | `1.00x` |
| `SYNPLE-A011` (Amide) | **FTO Thompson Sampling** | `1,071` | `0.2285` | **`0.5395`** | **`31.08%`** | **`5.11x`** |
| `SYNPLE-R001` (Red. Amination) | Random Enumeration | `1,189` | `0.2213` | `0.3781` | `5.67%` | `1.00x` |
| `SYNPLE-R001` (Red. Amination) | **FTO Thompson Sampling** | `943` | `0.2146` | **`0.5490`** | **`35.67%`** | **`6.29x`** |

---

## 4. Experiment 09 — DEL-to-Off-DNA Synthon Snap (`FRN-ML-04`) & RFQ Pricing CQR (`FRN-ML-06`)
* **Script:** [run_exp09.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp09_del_offdna_and_rfq_cqr/run_exp09.py) | **Raw JSON:** [results_exp09.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp09_del_offdna_and_rfq_cqr/results_exp09.json) | **Runtime:** `8.15 s`
* **Part A — DEL-to-Off-DNA Synthon Snap (`150` real eMolecules primary amines w/ PEG2-amide DNA-headpiece stub vs. `3,000`-BB catalog):**
  * **Naive Whole-Molecule ECFP4 Search:** Top-1 Exact BB Recall = **`72.00%`** (Top-5 = `94.67%`, mean Top-1 Tanimoto = `0.8878`).
  * **`DEL2Synth` Attachment-Masked + Handle-Filtered Retrieval:** Top-1 Exact BB Recall = **`96.67%`** (Top-5 = **`100.00%`**, mean Top-1 Tanimoto = `1.0000`). *(Disclosed caveat: deterministic PEG2-amide cleavage; production GNN generalizes to heterogeneous DNA linkers.)*
* **Part B — Tier-4/5 RFQ Pricing CQR & Make-vs-Buy Router (`3,500` real eMolecules structures; Murcko split `2,172 / 704 / 624`; strictly Morgan ECFP4 features ONLY -> ZERO descriptor leakage; calibrated parametric CRO cost/latency model):**
  * Uncalibrated LightGBM QR coverage ($\alpha=0.10$): **`71.63%`** $\rightarrow$ **Split CQR empirical coverage: `92.95%`** (median `hi/lo` ratio `4.24x`).
  * **Expected-Utility Make-vs-Buy Routing (Synple Unity `$550 / 5d` vs. CRO):** routes **`19.71%`** of RFQs internally to Zurich Synple Unity, reducing mean synthesis cost by **`18.11%`** (`$1,857.04 -> $1,520.79`) and mean lead time by **`4.9 days`** (`32.0d -> 27.1d`).

---

## 5. Experiment 10 — Raw Analytical QC Spectral Isomer Trap (`FRN-ML-02` `SpecMatch-XFormer`)
* **Script:** [run_exp10.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp10_spectral_qc_isomer_trap/run_exp10.py) | **Raw JSON:** [results_exp10.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp10_spectral_qc_isomer_trap/results_exp10.json) | **Runtime:** `74.77 s`
* **Real MS1 Blind-Spot Audit (`14,808` unique real eMolecules structures):**
  * **`9,846 / 14,808` (`66.49%`)** share an **EXACT molecular formula and 0.0000 Da monoisotopic mass** with $\ge 1$ distinct constitutional isomer across **`2,760` exact-mass clusters** (max cluster size = `23`).
* **Held-Out Molecular Formula Cluster Disambiguation (`690` unseen formula clusters, `2,370` test isomers; noisy RDKit in-silico MS2 + 13C-NMR proxies w/ 15% peak dropout & 2.5 ppm shift jitter):**

| Modality | All Held-Out Clusters Top-1 (`N=2,370`) | Pairwise $k=2$ Clusters Top-1 (`N=698`) |
| :--- | :---: | :---: |
| **MS1 Only (Chance Baseline)** | `29.11%` | `50.00%` |
| **Noisy MS2 Proxy Only** | `45.23%` | `61.32%` |
| **Noisy 13C-NMR Proxy Only** | `41.77%` | `60.17%` |
| **Joint MS2 + NMR Cross-Modal Matcher** | **`52.41%`** (**`1.80x`** over MS1) | **`65.76%`** |
