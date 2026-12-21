# GitHub Ecosystem & Public ML Datasets Audit for eMolecules (Cycle 2–3 Readiness)

**Agent:** `@customer_market_intel` (Overnight Cycle 2)  
**Date:** 2026-12-19  
**Purpose:** Actionable, verified catalog of (1) eMolecules' direct open-data feeds & cross-references, (2) open-source GitHub repositories and retrosynthesis benchmarks already consuming eMolecules catalogs, and (3) downloadable public ML datasets (Zenodo, HuggingFace, Figshare, Kaggle, PRIDE, S3) mapped directly to `@frontier_ml_architect`'s 6 untouched frontiers (A–F) for `@rdkit_experimenter` to pull in Cycle 2–3.

> **Verification Status:** All URLs, GitHub repo paths, DOIs, and dataset identifiers below were verified via live web search on 2026-12-19. Every dataset is downloadable for single-PC experimentation under `conda run -n emolecules`.

---

## 1. Direct eMolecules Data Feeds & Cross-Reference IDs

| Resource | Exact URL / Identifier | Contents & Format | Notes for `@rdkit_experimenter` |
| :--- | :--- | :--- | :--- |
| **eMolecules Free Monthly Downloads** | `https://downloads.emolecules.com/free/` and `https://downloads.emolecules.com/free-extended/` | Monthly snapshots of chemical structures as compressed SMILES (`.smi.gz`) and 2D SDF files with eMolecules IDs. | Free tier omits real-time vendor pricing, stock counts, and supplier-tier metadata (reserved for paid `ePlus`). Ideal for RDKit standardization, scaffold analysis, and Bloom-filter stock indexing. |
| **EMBL-EBI UniChem (`eMolecules`)** | `src_id = 10` (`https://www.ebi.ac.uk/unichem/`) | Standard InChIKey cross-reference mapping between eMolecules IDs (`src_id=10`), ChEMBL (`src_id=1`), DrugBank, SureChEMBL (`src_id=15`), and ZINC (`src_id=9`). | Enables instant zero-cost joins between eMolecules buyable BBs and ChEMBL bioactivity or SureChEMBL patent records! |
| **ZINC20 / ZINC22 Commercial Subsets** | `https://zinc20.docking.org/` / `https://cartblanche22.docking.org/` | Ultra-large curated in-stock & make-on-demand libraries indexing eMolecules, Enamine, WuXi, and Mcule subsets. | Useful for negative-control / background chemical space sampling and vendor-overlap baselines. |

---

## 2. GitHub Repositories & Benchmarks Consuming eMolecules Data

These real-world open-source codebases already ingest eMolecules catalogs as building-block inventories, retrosynthesis stopping criteria, or force-field/generative benchmarks:

| Repository / Framework | Exact GitHub / Archive Link | How It Uses eMolecules | Direct Utility for Cycle 2–3 |
| :--- | :--- | :--- | :--- |
| **Retro\* (`origin_dict.csv` Stock)** | Repo: `https://github.com/binghong-ml/retro_star` <br> Mirrored Data DOI: `10.6084/m9.figshare.25376728` (`https://figshare.com/articles/dataset/Syntheseus_retro_star_benchmark_data/25376728`) | Uses **eMolecules (~23–24.7M compounds)** as the canonical "in-stock" termination inventory (`origin_dict.csv`, mirrored cleanly on Figshare as `ORIGINAL-inventory.csv.gz`). | **Fastest clean pull of the benchmark eMolecules building-block stock** without relying on broken Dropbox links. |
| **Syntheseus (Microsoft)** | `https://github.com/microsoft/syntheseus` | Standardized multi-step retrosynthesis evaluation harness (MCTS, Retro\*) using the eMolecules stock inventory from Figshare `25376728`. | Reference benchmark harness for synthon-graph & retrosynthetic reachability experiments. |
| **AiZynthFinder (AstraZeneca)** | `https://github.com/MolecularAI/aizynthfinder` | MCTS retrosynthesis planner supporting custom eMolecules stock files (`smiles2stock` → HDF5/InChIKey) as leaf-node stopping criteria. | Standard open-source CASP baseline; pair with Molbloom for sub-second stock checks. |
| **PaRoutes (AstraZeneca)** | Repo: `https://github.com/MolecularAI/PaRoutes` <br> Zenodo DOI: `10.5281/zenodo.6275421` | Multi-step retrosynthesis route benchmark with curated commercial stock lists and patent-extracted synthetic routes. | Ground-truth multi-step routes for benchmarking Frontier E (synthon-graph exploration) and F (make-vs-buy). |
| **Molbloom** | `https://github.com/whitead/molbloom` | Compresses tens of millions of **eMolecules + ZINC** purchasable SMILES into sub-GB Bloom filters for microsecond `is_buyable()` checks. | Drop-in Python library (`pip install molbloom`) for `@rdkit_experimenter` to test buyability at scale on a single PC! |
| **ASKCOS (MIT MLPDS)** | `https://github.com/ASKCOS/ASKCOS` | Uses commercial buyables databases referencing eMolecules/Sigma-Aldrich with price thresholds (`<$100/g`) for route ranking. | Price-constrained buyability reference model. |
| **Chemformer (Microsoft)** | `https://github.com/microsoft/Chemformer` | Multi-step CASP evaluations benchmarked against the ~24.7M eMolecules building-block stock. | Pretrained sequence-to-sequence reaction baseline. |
| **RxnFlow** | `https://github.com/SeonghwanSeo/RxnFlow` | GFlowNet synthesis-aware generative drug design; `scripts/prepare.py` directly ingests eMolecules `.smi` (`SMILES<TAB>ID`) building-block catalogs. | **Directly applicable to Frontier E** (GFlowNet synthon-graph exploration over unenumerated spaces!). |
| **SynFormer** | `https://github.com/wenhao-gao/synformer` | Generative synthesis-space transformer (`fpindex.pkl`, `matrix.pkl`) over Enamine/commercial building blocks. | Reference architecture for Frontier E synthon-space compression. |
| **SimpRetro** | `https://github.com/catalystforyou/SimpRetro` | Syntheseus-based retrosynthesis pipeline consuming `emolecules.txt` inventory files. | Lightweight stock-file parsing example. |
| **RetroSynthesisAgent** | `https://github.com/QinyuMa316/RetroSynthesisAgent` | Contains ingestion scripts pulling monthly files from `downloads.emolecules.com/free/` into structured JSON. | Reference downloader/parser for eMolecules free monthly drops. |
| **OpenMacromolecularGenome** | `https://github.com/TheJacksonLab/OpenMacromolecularGenome` | Custom Python parsers ingesting eMolecules data downloads for macromolecular/polymer generative training. | Example large-scale SDF/SMILES ETL pipeline. |
| **molecule-signature-paper** | `https://github.com/brsynth/molecule-signature-paper` | `prepare.py --db emolecules` pipeline engineered to process massive eMolecules dumps for enumeration vs. generative comparison. | High-throughput chunked eMolecules parsing reference. |
| **off-ffcompare (Open Force Field)** | `https://github.com/MobleyLab/off-ffcompare` | `filter_molecules.py` filters raw eMolecules and DrugBank downloads by structural/property hygiene rules. | Useful RDKit hygiene filter template to handle eMolecules SDF quirks. |

*Note on KNIME / Enterprise Workflows:* No official standalone eMolecules KNIME API node exists; practitioners combine **RDKit Nodes for KNIME** (`SDF Reader` → salt stripper → Murcko scaffold) with generic REST nodes or ChemAxon/Marvin Live `emolecules-ws` XML/JSON web service connectors.

---

## 3. Public ML Datasets Mapped to Cycle 2 Untouched Frontiers (A–F)

Ready-to-pull datasets for `@frontier_ml_architect` and `@rdkit_experimenter`:

### Frontier A — Compound Management, DMSO Solubility & Precipitation Physics (`Specs` NL + `Frontier` DE)
1. **DMSO Solubility for Fragment-Based Screening (Zenodo):**
   - **DOI:** `10.5281/zenodo.4767511` (`https://zenodo.org/records/4767511`)
   - **Contents:** Experimental DMSO solubility measurements for **939 organic fragments** measured via NMR, including explicit **outlier/precipitation classifications** at screening concentration (~1 mM).
   - **Why it matters:** Directly trains binary/calibrated precipitation-risk models for DMSO tube libraries!
2. **BigSolDB 2.0 (Organic Solvents + Water Solubility):**
   - **Paper DOI:** `10.1038/s41597-025-05559-8` (*Scientific Data*, 2025)
   - **Zenodo (v2.2):** `10.5281/zenodo.15094979` (`https://zenodo.org/records/15094979`)
   - **GitHub:** `https://github.com/Cemich/BigSolDB`
   - **Contents:** Large-scale experimental solubility across diverse organic solvents (including DMSO, MeOH, ACN, EtOH, water) and temperatures—ideal for both **DMSO storage precipitation (Frontier A)** and **Synple SPE/elution solvent modeling**.
3. **AqSolDB (Aqueous Solubility Baseline):**
   - **Paper DOI:** `10.1038/s41597-019-0151-1` (*Scientific Data*)
   - **Harvard Dataverse DOI:** `10.7910/DVN/OVHAW8` | **HuggingFace:** `https://huggingface.co/datasets/maomlab/AqSolDB` | **GitHub:** `https://github.com/auto-mat-dev/AqSolDB`
   - **Contents:** ~9,982 curated unique organic compounds with aqueous LogS values; strong transfer-learning / water-absorption cosolvent baseline.
4. **MixtureSolDB (Zenodo) & Leeds Solubility (`BNNLab/Solubility_data`, Zenodo):**
   - **Contents:** Organic compound solubility in binary solvent mixtures (analogous to DMSO + absorbed atmospheric $\text{H}_2\text{O}$!) across temperatures.
   - *Data Gap Note:* Direct pharma small-molecule **freeze-thaw degradation** datasets are proprietary and scarce publicly; `@rdkit_experimenter` should combine Zenodo `4767511` + BigSolDB 2.0 + MixtureSolDB for real physical solubility/precipitation training and clearly label any synthetic freeze-thaw survival stress simulations as `SIMULATED` (per Kill Gate `K6`).

### Frontier B — Raw Analytical QC Spectral ML (LC-MS/MS & 1H/13C-NMR)
1. **MassSpecGym (NeurIPS 2024 Benchmark):**
   - **GitHub:** `https://github.com/pluskal-lab/MassSpecGym`
   - **HuggingFace:** `https://huggingface.co/datasets/roman-bushuiev/MassSpecGym`
   - **Zenodo (MIST data/weights):** `10.5281/zenodo.11580401` | **arXiv:** `10.48550/arXiv.2410.23326`
   - **Contents:** Standardized tandem MS/MS spectra benchmark for molecule-spectrum matching, isomer retrieval, and de novo spectral QC—zero LLM wrappers required.
2. **NMRShiftDB2 (Open 1H / 13C NMR Shifts):**
   - **Web/API:** `https://nmrshiftdb.nmr.uni-koeln.de`
   - **HuggingFace Parquet Mirror:** `https://huggingface.co/datasets/structure-epflai/nmrshiftdb2`
   - **Zenodo Extract DOI:** `10.5281/zenodo.25025991` (assigned $^{13}\text{C}$ and $^1\text{H}$ chemical shifts)
   - **Contents:** Directly trains GNN/spectral-matching models to detect wrong-isomer or salt-mismatch failures from NMR shifts.
3. **iDIA-QC (LC-MS System Suitability & QC Anomaly Dataset):**
   - **PRIDE / ProteomeXchange Accession:** `PXD055173`
   - **Contents:** 2,638 LC-MS/MS runs across 21 mass spectrometers over 31 months with expert QC annotations across 15 chromatography/MS metrics.
4. **nPYc-Toolbox (Imperial College) & W4M Sacurine (`W4M00001`):**
   - **Contents:** Standardized LC-HRMS & NMR QC injection benchmarks with run-order drift and Hotelling's $T^2$ outlier bounds.

### Frontier C — PROTAC / Molecular Glue & bRo5 Capsule Synthesis (`Synple P001–P025`)
1. **PROTAC-DB 3.0 & ML-Ready Zenodo Splits:**
   - **Official DB:** `http://cadd.zju.edu.cn/protacdb/`
   - **DegradeMaster (`PROTAC-8K`, ~9,380 entries from PROTAC-DB 3.0):** Zenodo DOI `10.5281/zenodo.14728925` (`https://zenodo.org/records/14728925`)
   - **PROTAC-Splitter (Warhead / Linker / E3-Ligand decompositions):** Zenodo DOI `10.5281/zenodo.15797310` (`https://zenodo.org/records/15797310`)
   - **Why it matters:** Gives `@rdkit_experimenter` pre-split warhead + PEG/alkyl linker + CRBN/VHL E3-ligand graphs to model bRo5 (MW 700–1200) exit-vector geometry, solubility, and Synple `P001–P025` capsule compatibility!

### Frontier D — DEL-to-Off-DNA Resynthesis Triage & Warhead Building Blocks
1. **BELKA (Leash Biosciences — NeurIPS 2024):**
   - **Kaggle:** `https://www.kaggle.com/competitions/leash-BELKA` (compressed: `https://www.kaggle.com/datasets/elongm/belka-compressed-dataset`)
   - **Polaris Hub:** `leash-bio/BELKA-v1` (`https://polarishub.io/`)
   - **GitHub:** `https://github.com/Leash-Labs`
   - **Contents:** ~133M+ DEL binding measurements across 3 targets (BRD4, sEH, HSA) with explicit 3-cycle building-block SMILES (`buildingblock1_smiles`, `buildingblock2_smiles`, `buildingblock3_smiles`) and `[Dy]` DNA-attachment-point tags!
2. **KinDEL (ICML 2025 Kinase DEL Dataset):**
   - **Paper:** `https://proceedings.mlr.press/v267/chen25o.html`
   - **Raw S3 / Browser:** `s3://kin-del-2024/data` (previewable at `https://42basepairs.com/browse/s3/kin-del-2024`; includes pre-split 1M-molecule `.parquet` subsets)
   - **Contents:** ~81M DEL compounds against MAPK14 and DDR1 with docking poses and building-block decompositions—ideal for mapping DNA-attachment synthons onto eMolecules Tier 1/2 BBs.

### Frontier E & F — 60T Synthon Compression, FTO Patent-Distance & RFQ Routing
- **Synthon-Graph & Diversity Benchmarks:** `SeonghwanSeo/RxnFlow` (GFlowNet synthon graphs), Figshare `10.6084/m9.figshare.25376728` (eMolecules stock), Zenodo `10.5281/zenodo.6275421` (PaRoutes), UniChem `src_id=10` ↔ `src_id=15` (SureChEMBL patent FTO distance), and Neumann & Klein (*JCIM* 2025, 65(17), 9097–9124) bioactive diversity benchmark.
- **Custom-Synthesis RFQ Latency / Pricing (Frontier F):** No public dataset exposes proprietary CRO RFQ quote-latency or bid-win logs; `@rdkit_experimenter` can pair real **PaRoutes / USPTO reaction step counts + eMolecules Molbloom buyability** with a transparently labeled `SIMULATED` RFQ bid-latency/cost survival generator (per `K6`).

---

## 4. Quick-Start Pull Priority for `@rdkit_experimenter` (Single-PC Friendly)

1. **Instant (<2 min, <100 MB):** `pip install molbloom` (eMolecules/ZINC buyability Bloom filter) + Zenodo `10.5281/zenodo.4767511` (939 DMSO fragment precipitation labels) + Zenodo `10.5281/zenodo.15797310` (PROTAC-Splitter warhead/linker/E3 decompositions).
2. **Medium (5–15 min, 100 MB–1 GB):** BigSolDB v2.2 (`10.5281/zenodo.15094979`), HuggingFace `maomlab/AqSolDB`, HuggingFace `structure-epflai/nmrshiftdb2`, DegradeMaster `PROTAC-8K` (`10.5281/zenodo.14728925`), and Figshare `10.6084/m9.figshare.25376728` (`ORIGINAL-inventory.csv.gz` eMolecules stock).
3. **Streaming / Subsetted (via HuggingFace `datasets` or S3):** `roman-bushuiev/MassSpecGym` (streaming MS/MS spectra) and KinDEL 1M `.parquet` subset (`s3://kin-del-2024/data`).
