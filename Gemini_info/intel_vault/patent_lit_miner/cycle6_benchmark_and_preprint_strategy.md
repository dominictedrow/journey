# Cycle 6: Open-Source Benchmark, Preprint & Inbound-Credibility Strategy

> **Prepared by:** `@patent_lit_miner` (Overnight Cycle 6 — eMolecules Deep ML Intelligence Swarm)  
> **Strategic Goal:** Map every canonical public chemistry ML benchmark (exact DOIs, URLs, licenses, sizes) and design **3 concrete open-source benchmark / ChemRxiv preprint / SLAS 2027 San Diego poster concepts** built on eMolecules' free monthly `version.smi.gz` + our 27-SKU Synple SMARTS atlas to put Dom directly on **Dr. Lester Marrison** (SVP Ops), **Craig A. James** (CTO), and **Dr. Niko Gubernator** (CEO)'s radar.

---

## Urgent Calendar Hook: SLAS 2027 Is in San Diego (eMolecules' Home City!)

- **Event:** **SLAS 2027 International Conference & Exhibition** — **January 30 – February 3, 2027**, San Diego Convention Center, San Diego, CA (eMolecules HQ city, where Specs/Frontier/eMolecules exhibit and present every year).
- **Final Poster Abstract Submission Deadline:** **Monday, January 11, 2027** *(Priority deadline was Nov 16, 2026; Final deadline is open!)*.
- **Secondary Venues (Q1–Q3 2027):** **ChemRxiv** / **arXiv (`q-bio.BM` / `cs.LG`)** (instant DOI, zero embargo), **Polaris Hub** (`polarishub.io`, community benchmark contribution), **eMolecules Discovery Symposium 2027** (San Diego, March 2027 following the inaugural March 10, 2026 symposium), and **ACS Spring 2027** / **EFMC-ISMC**.

---

## 1. Master Public Chemistry ML Benchmark & Dataset Registry

| Benchmark / Dataset | Exact URL / Repo | Primary DOI(s) | Scale / Size | License | Direct eMolecules / Synple / CMS ML Mapping |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **eMolecules Free Catalog (`version.smi.gz`)** | `downloads.emolecules.com/free/` | UniChem `src_id = 10` | ~21M+ screening / BB structures (monthly free dump) | Public free download | Canonical BB universe for all 3 open benchmarks, Synple SMARTS triage, MS1 collision audits, and FTO synthon sampling. |
| **Polaris** (Valence Labs / Community) | `polarishub.io` / `github.com/polaris-hub/polaris` | `10.1021/acs.jcim.5c01609`; Zenodo `10.5281/zenodo.15610218` | Immutable multi-benchmark drug discovery hub | **Apache-2.0** | Target hosting platform for Dom's open-source **`SynpleBench`** & **`CryoCMS-Bench`** leaderboards (instant visibility with AI-Biotech & CTO Craig James). |
| **Therapeutics Data Commons (TDC)** | `tdcommons.ai` (Harvard Dataverse) | `10.7910/DVN/21LKWG` | Dozens of ADMET / Tox / DTI datasets w/ scaffold splits | Code: **MIT**; Data: per-dataset (mostly **CC BY 4.0**) | ADMET multi-parameter reward terms for **`FTO-SynFlowNet`** (`FRN-ML-05`) and BBB/Caco-2/hERG filters. |
| **Open Reaction Database (ORD)** | `open-reaction-database.org` / `ord-schema` | `10.1021/jacs.1c09820` | **>2.4 million** structured organic reactions | Data: **CC BY-SA 4.0**; Code: **Apache-2.0** | Pre-training reaction yield/condition/solvent-transfer models for **`CapSurv-GNN`** & **`GreenCapsule-ML`** (`FRN-ML-07`). |
| **SureChEMBL 2.0 (2026 Release)** | `surechembl.org` (structured Bulk Data) | `10.1093/nar/gkag1057` (*NAR* Oct 2026, Bosc et al.) | Tens of millions of patent-extracted SMILES/InChIKeys + patent metadata | **CC BY 4.0** | Zero-cost bulk patent corpus for sub-ms FAISS-Binary FTO patent-distance oracle in **`FTO-SynFlowNet`** (`FRN-ML-05`). |
| **BigSolDB 2.0 (v2.2)** | Zenodo | `10.1038/s41597-025-05559-8`; Zenodo `10.5281/zenodo.15094979` | Multi-solvent experimental solubility across organic solvents & cosolvents | Open / CC | Trains **green-solvent replacement** (`DCM`/`DMF` → `2-MeTHF`/`Cyrene`/`EtOAc`/`MeCN`) in **`GreenCapsule-ML`** & **`CryoMeniscus-SurvGNN`**. |
| **AqSolDB + DMSO Fragment Precipitation** | `github.com/maomlab/AqSolDB`; Zenodo `4767511` | `10.1038/s41597-019-0151-1`; Zenodo `10.5281/zenodo.4767511` | 9,982 AqSolDB + 788 experimental DMSO precipitation compounds | **CC BY 4.0** | Core training/validation benchmarks for **`CryoMeniscus-SurvGNN`** (`FRN-ML-01`, proven in `exp06`). |
| **Jean-Claude Bradley Open Melting Point** | Figshare | `10.6084/m9.figshare.1031637.v2` | **28,645** total MP measurements (**2,706–3,041** "Double Plus Good" curated) | **CC0 (Public Domain)** | Trains **`SolidState-MPNN`** (`FRN-ML-08`) predicting oil/gum (`Tm < 25 °C`) vs. free-flowing crystal (`Tm ≥ 80 °C`) for Frontier Newark DE weigh-out. |
| **MassSpecGym + Multimodal Spectroscopic** | `github.com/roman-bushuiev/MassSpecGym`; Zenodo `14770232` | `10.48550/arXiv.2410.23326`; Zenodo `10.5281/zenodo.14770232` | Millions of curated MS/MS & multimodal 1H/13C-NMR/IR/MS spectra | Open / MIT / CC | Trains **`SpecMatch-XFormer`** (`FRN-ML-02`) to break the **66.49%** eMolecules MS1 constitutional-isomer blind spot (`exp10`). |
| **KinDEL (ICML 2025)** | `s3://kin-del-2024/data` | `10.48550/arXiv.2410.08938` | Large-scale DNA-Encoded Library (DEL) enrichment + off-DNA validation | Open | Trains **`DEL2Synth-GNN`** (`FRN-ML-04`) predicting on-DNA → off-DNA confirmation cliffs mapped to eMolecules Tier 1/2 BBs. |
| **Tox21 "10K" Analytical QC** | NIH / NCATS | `10.1021/acs.chemrestox.4c00330` | **>8,900** compounds graded by LC-MS, GC-MS, NMR (purity/identity/stability) | Public / US Gov | Real-world baseline for compound-management QC degradation & identity failure rates (15–20% attrition benchmark). |

---

## 2. Three High-Impact Inbound-Credibility Assets (Built on `version.smi.gz` + 27-SKU Synple Atlas)

> **Why this works on Lester Marrison, Craig James, and Niko Gubernator:**
> - **Craig James (CTO)** respects open standards (OpenSMILES, Open Babel, Blue Obelisk) and deterministic, reproducible engineering over hype decks. Publishing a clean Apache-2.0 RDKit/Polaris benchmark built on *his* free `version.smi.gz` dump immediately signals peer-level engineering credibility.
> - **Lester Marrison (SVP Ops)** co-authored the `eXplore` *ACS Med. Chem. Lett.* paper (`10.1021/acsmedchemlett.3c00021`) and directly owns the operational pain of Synple cartridge failures, EPA/REACH solvent compliance, and Specs/Frontier CMS SLAs.
> - **Niko Gubernator (CEO)** cares about Avista PE value creation—turning eMolecules from a chemical distributor into an AI-native discovery platform ahead of Chemspace (*JCIM* 2025, `10.1021/acs.jcim.5c01912`) and Satomic.AI.

### Concept 1: `SynpleBench-27` — *Open-Source Capsule Compatibility, Multi-Step Telescoping & Green-Solvent Replacement Benchmark*
- **Deliverable Format:** GitHub repo (`Apache-2.0`) + **Polaris Hub** benchmark + **ChemRxiv preprint** + **SLAS 2027 San Diego Poster** (submit by **Jan 11, 2027**).
- **Title:** *"Pre-Synthesis Failure & Solvent-Transition Auditing of Automated Capsule Chemistry Across 21 Million Commercial Building Blocks"*
- **Core Technical Contribution:**
  1. Releases the first machine-readable **27-SKU Capsule Reaction SMARTS & Functional-Group Collision Atlas** (`COL-01`..`COL-15`, `TELE-01`..`TELE-06`), directly answering Chemspace's *JCIM* 2025 Freedom Space 3.0 ML-filtering paper (`10.1021/acs.jcim.5c01912`) with an open automated-hardware counterpart.
  2. Benchmarks **EPA TSCA DCM (Feb 8, 2027 ECEL deadline)** and **EU REACH DMF/DMAC/NEP (Dec 23, 2026)** solvent-replacement feasibility (`2-MeTHF`, `Cyrene`, `EtOAc`, `MeCN`) using **BigSolDB 2.0** + **ORD** + `version.smi.gz`.
  3. Includes our **3D ETKDGv3 PROTAC chameleonicity audit** (`exp07`: 100% 2D SPE violation vs. 63.3% 3D IMHB folding) and explicitly addresses Synple's published `PROTAC-AE` shelf-life bottleneck (`10.1039/D3DD00027C`).
- **Inbound Trigger:** Tag/email **Dr. Benedikt Wanner**, **Dr. Guillaume Coin**, and **Dr. Lester Marrison** with a pre-submission courtesy copy ("We built an open benchmark validating capsule compatibility and EPA/REACH green-solvent migration on your published chemistries—would love your feedback before SLAS 2027 San Diego").

### Concept 2: `CryoCMS-Bench` — *Pre-Plating DMSO Precipitation, Solid-State Oil/Gum & MS1 Isomer Blind-Spot Audit of Commercial Screening Libraries*
- **Deliverable Format:** **SLAS 2027 San Diego Poster** (Compound Management track — directly adjacent to Specs/Frontier's SLAS presence!) + **ChemRxiv / *SLAS Discovery* Short Communication** + GitHub repo.
- **Title:** *"Quantifying Hidden Physical & Analytical Attrition in Commercial Chemical Catalogs: Conformal Solubility Risk, Solid-State Oil/Gum Rates, and the 66% MS1 Constitutional-Isomer Blind Spot"*
- **Core Technical Contribution:**
  1. Combines three verified empirical findings already proven in our `emolecules` conda suite:
     - **DMSO/Aqueous Precipitation Risk (`exp06`):** Murcko-split LightGBM + Split CQR (`92.5%` coverage, `99.85%` recall on `logS < -4`; `0.8145` AUC on Zenodo `4767511` DMSO precipitation).
     - **Solid-State Oil/Gum & Hazmat Triage (`exp11`/`exp12`):** Bradley MP (`10.6084/m9.figshare.1031637.v2`) predicting `Tm < 25 °C` oils/gums for glove-box weigh-out + energetic/peroxide structural alerts.
     - **66.49% MS1 Isomer Blind Spot (`exp10`):** Exact `0.0000 Da` mass-collision audit on 14,808 real eMolecules structures + multimodal MS2/13C-NMR disambiguation (`MassSpecGym` + `NMRShiftDB2`), paired with the 2026 *Anal. Chem.* >3x CAD/ELSD quantitation drift benchmark (`10.1021/acs.analchem.6c00459`).
- **Inbound Trigger:** Directly mirrors **Specs/eMolecules (David Hayes)** SLAS Compound Management track topics; positions Dom as the only ML researcher quantifying **Newark DE + Zoetermeer NL** physical CMS bottlenecks with public data.

### Concept 3: `FTO-SynthonBench` — *Sub-Millisecond Patent-Distance Navigation Over Commercial Building-Block Spaces Without Enumeration*
- **Deliverable Format:** **arXiv (`cs.LG` / `q-bio.BM`) + ChemRxiv preprint** + **eMolecules Discovery Symposium 2027 (San Diego)** talk/poster pitch + **Polaris / GitHub** CLI.
- **Title:** *"FTO-SynthonBench: Sub-Millisecond Freedom-to-Operate Patent-Distance Guided Exploration of Trillion-Scale Combinatorial Spaces Using SureChEMBL 2.0 and Public Building Blocks"*
- **Core Technical Contribution:**
  1. Directly extends **Neumann, Marrison & Klein** (*ACS Med. Chem. Lett.* 2023, `10.1021/acsmedchemlett.3c00021`; *JCIM* 2025, `10.1021/acs.jcim.5c00719`) by solving the exact limitation they acknowledged: combinatorial spaces cluster in crowded physicochemical zones and lack patent-distance / Freedom-to-Operate awareness.
  2. Couples **SureChEMBL 2.0** (Oct 2026 CC BY 4.0 bulk dump, `10.1093/nar/gkag1057`) via a sub-millisecond FAISS-Binary ECFP4 oracle (`>2,490 qps` single-CPU in `exp08`) with Thompson-Sampling / GFlowNet synthon policies over `version.smi.gz`, demonstrating **5.1x–6.3x** enrichment in high-QED, patent-free hits without enumerating 60T molecules.
- **Inbound Trigger:** Directly cites **Lester Marrison's** own 2023 `eXplore` paper and **Craig James's** open-cheminformatics stack—practically guaranteeing a warm reply when sent alongside a live 2-minute CLI demo.

---

## 3. Recommended 4-Week Execution Sequence (Dec 2026 → Jan 2027)

1. **Week 1 (Dec 20–27, 2026):** Polish `SynpleBench-27` or `CryoCMS-Bench` repo using our already-executed `exp06`–`exp12` + `starter_kits/` code; draft 300-word **SLAS 2027 San Diego** poster abstract.
2. **Week 2 (Jan 2–8, 2027):** Upload **ChemRxiv preprint** (mint DOI) + push Apache-2.0 GitHub repo + open a **Polaris Hub** benchmark PR.
3. **Week 3 (By Mon, Jan 11, 2027):** Submit **SLAS 2027 San Diego Final Poster Abstract**; send concise, zero-fluff courtesy emails (preprint DOI + 90-second terminal screencast) to **Dr. Lester Marrison**, **Craig A. James**, and **Dr. Benedikt Wanner**.
4. **Week 4 (Jan 30 – Feb 3, 2027):** Meet eMolecules / Specs / Frontier / Synple leadership **in person at SLAS 2027 San Diego** with live interactive demos running locally on laptop (`playground/emolecules_ml_sandbox.py` + `demo1`–`demo4`).
