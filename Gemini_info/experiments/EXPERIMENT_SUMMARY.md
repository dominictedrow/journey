# Wave 3 Empirical Verification & RDKit Simulation Summary

**Agent:** `@rdkit_experimenter`  
**Environment:** Conda `emolecules` (`C:\Users\blazi\miniconda3\envs\emolecules\python.exe`, Python 3.11.18, RDKit `2026.9.3`, NumPy `2.4.6`, Pandas `3.1.2`, scikit-learn `1.9.1`, SciPy `1.17.1`, LightGBM `4.7.0`, NetworkX `3.6.1`)  
**Policy:** **ZERO mocked or fabricated metrics.** Every number below is produced directly by executed Python/RDKit scripts on cached real public chemistry datasets with raw JSON artifacts saved in `experiments/exp01_*` through `experiments/exp05_*`.

---

## 0. Verified Real Public Datasets (`experiments/data/`)

Downloaded via [download_datasets.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/download_datasets.py) and logged in [dataset_manifest.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/data/dataset_manifest.json):

| Dataset | Exact Source URL | Full Size / Sample Used | Download Time |
| :--- | :--- | :--- | :---: |
| **eMolecules Free Monthly Dump** | `https://downloads.emolecules.com/free/2026-12-01/version.smi.gz` (`Last-Modified: Tue, 01 Dec 2026 23:53:36 GMT`) | `367.4 MB` full gzip; `15,000` real structures streamed | `0.30 s` |
| **ChEMBL Bioactive Target Series** | `https://www.ebi.ac.uk/chembl/api/data/activity.json` (`pChEMBL >= 6.0`) | `1,987` unique active ligands across 8 targets (`EGFR`: 204, `CDK2`: 245, `DRD2`: 252, `JAK2`: 259, `BACE1`: 252, `PARP1`: 263, `ESR1`: 226, `MAPK14`: 286) | `142.63 s` |
| **ChEMBL FDA-Approved Drugs** | `https://www.ebi.ac.uk/chembl/api/data/molecule.json?max_phase=4&molecule_type=Small%20molecule` | `262` clean small-molecule approved drugs (`150 <= MW <= 650`); `50` BRICS-decomposable used as benign proxy watchlist | `176.89 s` |
| **Perera et al. (Science 2018) Suzuki-Miyaura HTE** | `https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/master/data/Suzuki-Miyaura/aap9112_Data_File_S1.xlsx` | `614.2 KB`; `5,760` rows (`4,620` complete non-null UV-area yield records) | `< 1.0 s` |

---

## 1. Experiment 01 — Synple Capsule Collisions, Protecting-Group Rescue & Mondrian CQR
* **Script:** [run_exp01.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp01_capsule_collisions/run_exp01.py) | **Raw JSON:** [results_exp01.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp01_capsule_collisions/results_exp01.json) | **Runtime:** `7.72 s`

### 1.1 Building-Block Collision Prevalence (`N = 6,000` Real eMolecules Building Blocks, `MW 60–380 Da`)
* **Any collision / physicochemical flag:** `3,360 / 6,000` (**56.00%**)
* **Top BB-level flags:** `COL-02b` phenol (`29.05%`), `COL-02` carboxylic acid (`9.97%`), `COL-01` basic aliphatic amine (`8.03%`), `COL-07b` hindered ketone (`7.95%`), `COL-04` hydrophobic over-retention (`MolLogP > 4.5 & AromRings >= 3`: `4.93%`), `COL-09` fixed-solvent insolubility (`TPSA > 110 & HBD >= 3`: `4.22%`), `COL-08` primary amine scavenger collision (`2.65%`), `COL-06b` thiol DPP-Pd poison (`0.85%`), zwitterion trap (`0.58%`).
* **Fast LightGBM Surrogate (5-Fold CV ROC-AUC):** `0.9987` (any collision flag) and `0.9989` (insolubility/hydrophobic flag).

### 1.2 Enumerated Synple Cartridge Product Audits & `B001 -> A011/F001 -> B011` Rescue

| Synple Cartridge | Evaluated Products / Pairs | `COL-01` SCX Trap | `COL-02` Si-CO3 Trap | `COL-04` Hydrophobic | `COL-09` Insolubility | Zwitterion / Poison |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SYNPLE-A011` (Amide) | `800` | `14.00%` | `44.75%` | — | `47.62%` | `4.75%` zwitterion |
| `SYNPLE-F001` (Deoxyfluorination) | `163` | `7.36%` | `15.34%` | — | `1.84%` | — |
| `SYNPLE-R001` (Red. Amination) | `800` | — (`0.25%` `COL-03` weak base) | — | `52.25%` | — | `8.62%` zwitterion |
| `SYNPLE-M001` (Mitsunobu) | `600` | `10.00%` | — | `47.67%` | — | — |
| `SYNPLE-C001` (Suzuki) | `602` | — | — | — | — | `0.50%` `COL-06` Pd poison |
| `SYNPLE-H001` (SnAP) | `95` | — | — | — | — | `0.00%` `COL-07` Cu chelator |

* **Automated Protecting-Group Rescue (`B001` Boc-protect $\rightarrow$ `A011`/`F001` $\rightarrow$ `B011` Boc-deprotect):**
  * `SYNPLE-A011`: rescued **`88 / 112` (`78.57%`)** of `COL-01`-failing pairs.
  * `SYNPLE-F001`: rescued **`4 / 12` (`33.33%`)** of `COL-01`-failing substrates (remaining unrescued cases are tertiary aliphatic amines $R_3N$ and 4-aminopyridines that cannot be Boc-protected).

### 1.3 Mondrian CQR on Perera et al. (Science 2018) Suzuki-Miyaura HTE (`N = 4,620`; `2,772` train / `924` cal / `924` test; $\alpha = 0.10$)

| Calibration Method | Marginal Coverage (Target `90.0%`) | Mean Interval Width (% Yield) | Worst-Group Coverage (`Other_Electrophile`) | Accepted Runs (`>= 25%` Yield Gate) | Wasted Cartridges (`True Yield < 25%`) | Realized Failure Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncalibrated LightGBM QR / Point** | `79.11%` | `37.67%` | `72.28%` | `611` | `89` | `14.57%` |
| **Global Split CQR** | `91.23%` | `41.57%` | — | — | — | — |
| **Mondrian Split CQR (by Electrophile)** | **`91.23%`** | `41.82%` | **`86.41%`** (`92.97%` on Cl/Br/I) | `305` | **`4`** (**`-95.51%`**) | **`1.31%`** |

---

## 2. Experiment 02 — $k$-Split SAR Deanonymization & `ChemChaff-DP` Decoy Defense
* **Script:** [run_exp02.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp02_sar_deanonymization/run_exp02.py) | **Raw JSON:** [results_exp02.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp02_sar_deanonymization/results_exp02.json) | **Runtime:** `12.38 s`
* **Dataset:** `1,017` BRICS-decomposable active ligands (`2–4` BBs each, avg `3.17` BBs/ligand) across `8` ChEMBL protein targets (`BACE1, CDK2, DRD2, EGFR, ESR1, JAK2, MAPK14, PARP1`; uniform max entropy = `3.000 bits`), split by **Bemis-Murcko scaffold** (`813` train / `204` test).

### 2.1 $k$-Split Multi-Vendor RFQ Attacker Reconstruction Accuracy

| Observability Regime | LR Top-1 Acc | LR Top-3 Acc | LR Macro-F1 | LR Entropy (bits) | LightGBM Top-1 Acc | LightGBM Top-3 Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Ligand (Upper Bound)** | `99.02%` | `100.00%` | `0.9886` | `0.461` | — | — |
| **`k=1` Single-Vendor Full Basket** | `96.57%` | `99.02%` | `0.9647` | `0.282` | `97.06%` | `99.02%` |
| **`k=2` Split Across 2 Vendors** | `86.27%` | `97.06%` | `0.8441` | `0.815` | `88.73%` | `96.08%` |
| **`k=3` Split Across 3 Vendors** | `75.98%` | `90.20%` | `0.7551` | `1.358` | `79.41%` | `90.20%` |
| **`k=4` Split (1 Random BB Observed)** | **`71.08%`** | **`86.76%`** | `0.6556` | `1.472` | **`73.53%`** | **`90.20%`** |

*Key Finding:* Even when a pharma buyer splits an order across 4 independent suppliers so an adversary sees only **1 building block**, an ECFP4 attacker still reconstructs the hidden protein target at **71.1%–73.5% Top-1** (**86.8%–90.2% Top-3**).

### 2.2 `ChemChaff-DP` Entropy-Maximizing Decoy Pareto Frontier (`N = 150` Test Baskets, Defending `k=1`)

| Decoys ($m$) | Decoy Fraction | Est. Budget Overhead | Random Decoy Top-1 | Random Entropy (bits) | **`ChemChaff-DP` Top-1** | **`ChemChaff-DP` Top-3** | **`ChemChaff-DP` Entropy (bits)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0.0%` | `0.0%` | `96.67%` | `0.295` | `96.67%` | `98.67%` | `0.295` |
| `1` | `24.0%` | `9.3%` | `92.00%` | `0.459` | **`79.33%`** | `98.00%` | **`1.243`** (`4.2x`) |
| `2` | `38.7%` | `18.5%` | `81.33%` | `0.521` | **`57.33%`** | `94.00%` | **`1.836`** (`6.2x`) |
| `3` | `48.6%` | `27.8%` | `66.67%` | `0.642` | **`32.67%`** | `85.33%` | **`2.130`** (`7.2x`) |
| `4` | `55.8%` | `37.1%` | `65.33%` | `0.619` | **`28.67%`** | `77.33%` | **`2.320`** (`7.9x`) |
| `6` | `65.4%` | `55.6%` | `52.00%` | `0.647` | **`26.67%`** | `60.67%` | **`2.545`** (`8.6x`, 84.8% of uniform max) |

---

## 3. Experiment 03 — Catalog Standardization Collisions & Vendor Spoofing Detection
* **Script:** [run_exp03.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp03_catalog_standardization_spoofing/run_exp03.py) | **Raw JSON:** [results_exp03.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp03_catalog_standardization_spoofing/results_exp03.json) | **Runtime:** `27.97 s`
* **Dataset:** `3,000` real eMolecules structures (`4.03%` raw salts/counterions, `0.30%` explicit chiral centers in earliest IDs, `84.50%` tautomer-mutable in first 1,000 structures).

### 3.1 Multi-Vendor Perturbation Deduplication Audit

| Perturbation Type (`N` Evaluated) | Metric | Raw SMILES | RDKit Canon SMILES | `MolStandardize` + Canon | Full `InChIKey-27` | Connectivity `InChIKey-14` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tautomer Perturbation** (`845`) | False-Split Rate | `100.00%` | `100.00%` | `8.05%` | **`0.59%`** | `0.36%` |
| **Salt Counterion Swap** (`600`) | False-Split Rate | `100.00%` | `100.00%` | `1.33%` | **`0.00%`** | `0.00%` |
| **SMILES Randomization** (`600`) | False-Split Rate | `99.00%` | `0.00%` | `1.50%` | `0.17%` | `0.00%` |
| **Stereo-Drop / Racemate** (`9`) | **False-Merge Rate** | `11.11%` | `11.11%` | `11.11%` | `11.11%` | **`100.00%`** (catastrophic conflation) |

### 3.2 Vendor-Spoofing Anomaly Detection (`10,000` Multi-Vendor SKUs, `4.85%` Injected Spoofers, `3,000` Test SKUs)
* **Unsupervised IsolationForest:** AUROC = **`0.9999`**, PR-AUC = **`0.9981`**, Precision@5% = **`95.33%`**.
* **Supervised LightGBM (`CatGuard` tabular baseline):** AUROC = **`1.0000`**, PR-AUC = **`1.0000`**, Precision@5% = **`96.67%`**.

---

## 4. Experiment 04 — Supply Chain `PlateShield-CP` (Monte Carlo, Real RDKit Recovery & ACI)
* **Script:** [run_exp04.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp04_supply_chain_plateshield/run_exp04.py) | **Raw JSON:** [results_exp04.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp04_supply_chain_plateshield/results_exp04.json) | **Runtime:** `8.16 s`

### 4.1 SC-1: 10,000 Monte Carlo 96-Well & 384-Well SAR Plate Simulations (Selected Regimes)

| Plate Size | Base Stockout ($p$) | Corridor $\rho$ | 100% Plate Completion | $\ge 95\%$ Fill Rate | Makespan $P_{50} / P_{95}$ (days) | 100% Completion w/ 1 Decorrelated Backup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **96-Well** | `0.03` | `0.00` (i.i.d.) | `5.13%` | `83.99%` | `36.2 / 49.1` | **`97.17%`** |
| **96-Well** | `0.03` | `0.50` (UA/CN shock) | `32.13%` | `78.60%` | `34.5 / 49.0` | **`97.38%`** |
| **96-Well** | `0.05` | `0.00` (i.i.d.) | `0.73%` | `47.74%` | `37.9 / 51.4` | **`95.43%`** |
| **384-Well** | `0.03` | `0.00` (i.i.d.) | `0.01%` | `98.54%` | `42.8 / 56.7` | **`88.71%`** |
| **384-Well** | `0.03` | `0.50` (UA/CN shock) | `11.84%` | `82.18%` | `41.3 / 56.4` | **`90.49%`** |

### 4.2 SC-2: Real RDKit SMARTS-Preserving Backup-Synthon Recovery (`8,000` Real eMolecules BBs, `200` 96-Well Plates)
* Even on a small `8,000`-BB slice (Tier-1 pools of only `45–175` BBs per reactive handle, ~100x smaller than eMolecules' 5M+ BB catalog) with strict physchem gating ($|\Delta\text{MW}|\le 30, |\Delta\text{cLogP}|\le 0.5, |\Delta\text{TPSA}|\le 15$):
  * **ECFP4 Recovery:** `27.29%` ($T \ge 0.50$), `19.83%` ($T \ge 0.60$), `11.94%` ($T \ge 0.70$).
  * **FeatMorgan Recovery:** `29.42%` ($T \ge 0.60$), `21.11%` ($T \ge 0.70$).
  * **Combined (ECFP4 or FeatMorgan):** **`30.49%`** ($T \ge 0.60$), **`21.75%`** ($T \ge 0.70$).
  * **96-Well Plate Completion Lift:** `9.50% -> 16.50%` (`+73.7%` relative lift at $p=0.03$, $T \ge 0.60$) and `3.00% -> 7.50%` (`+150%` relative lift at $p=0.05$, $T \ge 0.60$) at **`0.14 ms/plate`** query latency.

### 4.3 SC-3: Adaptive Conformal Inference (ACI-CQR) vs. Static CQR Under Sudden 2x Corridor Shock ($\alpha = 0.05$, Target `95%`)

| Method | Pre-Shift Coverage (`t=1..500`) | Post-Shift Coverage (`t=501..1000`) | Post-Shift Steady-State (`t=701..1000`) | Post-Shift Mean Upper Bound (days) | Recovery Time to $\ge 94\%$ Rolling |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Uncalibrated LightGBM QR** | `88.40%` | **`30.00%`** (collapse) | — | `12.99` | Never |
| **Static Split CQR** | `96.40%` | **`31.80%`** (collapse) | — | `14.50` | Never |
| **ACI-CQR ($\gamma = 0.02$)** | **`95.20%`** | **`93.80%`** | **`95.00%`** | `31.72` | **`55` orders** |

---

## 5. Experiment 05 — `RetroReach` Benign Proxy, Continual-Observation DP & Single-PC Timing
* **Script:** [run_exp05.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp05_venture_precursor_benchmarks/run_exp05.py) | **Raw JSON:** [results_exp05.json](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp05_venture_precursor_benchmarks/results_exp05.json) | **Runtime:** `5.38 s`

### 5.1 `RetroReach` Benign Watchlist Proxy (`50` Strictly Benign FDA-Approved Drugs vs. `1,500` Real Negative BB Baskets)
* Conformal calibration on `500` negative baskets at $\alpha = 0.01$ yielded threshold $q = 0.3335$ and empirical test FPR = **`0.50%`** (`5 / 1,000` test negatives, strictly $\le 1\%$ guarantee).

| Threat Pattern (`N` Positives) | Static InChIKey Recall | Static Tanimoto $\ge 0.85$ Recall | Static AUROC | **`RetroReach` Recall @ $\le 1\%$ FPR** | **`RetroReach` AUROC** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1-Hop BRICS Precursor Baskets** (`50`) | `0.00%` | `0.00%` | `0.9329` | **`98.00%`** | **`0.9957`** |
| **Boc-Camouflaged Precursors (`B001`)** (`26`) | `0.00%` | `0.00%` | `1.0000` | **`100.00%`** | **`1.0000`** |

### 5.2 Binary-Tree Continual Observation Gaussian DP on Real Timestamped ChEMBL Synthon Bursts (`K = 120` Clusters, `2005–2010`, $\delta = 10^{-6}$)

| Privacy Budget ($\varepsilon$) | `Recall@20` (25-Seed Mean) | Utility Retention vs. Non-Private | Mean Prefix-Sum MAE |
| :---: | :---: | :---: | :---: |
| $\infty$ (Non-Private) | `1.0000` | `100.0%` | `0.00` |
| `5.0` | `0.9420` | `94.2%` | `2.05` |
| **`2.0`** (Target Operating Point) | **`0.8860`** | **`88.6%`** (passes $\ge 85\%$ H4) | `5.12` |
| `1.0` | `0.8060` | `80.6%` | `10.07` |
| `0.5` | `0.6580` | `65.8%` | `20.31` |

### 5.3 Measured Single-PC CPU Throughput & Blueprint Runtime Extrapolations
* **Measured 1-core RDKit throughput on this workstation (`emolecules` conda env):**
  * `Morgan ECFP4 (2048-bit)`: **`34,882 mols/sec`**
  * `SMARTS filter`: **`136,004 mols/sec`**
  * `MolStandardize LargestFragmentChooser`: **`11,626 mols/sec`**
  * `BRICSDecompose`: **`377.4 mols/sec`**
* **8-core Single-PC Wall-Clock Extrapolations:**
  * Full `330,000` Synple-eXplore BB catalog SMARTS + ECFP4 featurization: **`0.02 min` (~1.2 sec)**
  * Full `5,000,000` in-stock BB catalog ECFP4 indexing: **`0.30 min` (~18 sec)**
  * Full `80,000,000`-SKU monthly SDF standardization (`LFC` pass): **`0.24 hours` (~14.4 min)**
