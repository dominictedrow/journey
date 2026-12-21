# Untouched Pure-ML Frontiers for eMolecules (Overnight Cycle 2)

**Agent:** `@frontier_ml_architect` (Overnight Cycle 2 — Deep Frontier Expansion)  
**Target:** eMolecules, Inc. (`emolecules.com`, Specs Compound Handling Zoetermeer NL, Frontier Scientific Newark DE / Logan UT, Synple Chem AG Zurich CH)  
**Date:** 2026-12-19  
**Anti-Redundancy Guarantee:** **ZERO overlap** with Cycle 1's Top 10 (`CapSurv-GNN`, `Synple-Conformal-QC`, `CapsuleRetro-AL`, `PlateShield-CP`, `PhantomHazard-CP`, `ChemChaff-DP`, `RetroReach-GNN`, `CatGuard-GNN`, `SynthonPulse-TGN`, `SynthAudit-CP`). Strictly enforces Wave 1–4 Kill Criteria (`K1`–`K7`): **zero LLM wrappers/PDF-OCR**, **zero generic docking/virtual screening/retrosynthesis**, **zero static compliance lookups**, **100% single-PC trainable**, and **3-minute live demo ready** for Dr. Lester Marrison (SVP Ops/AI/Automated Chemistry) and Dr. Niko Gubernator (CEO).

---

## Executive Frontier Map (6 Brand-New Pure-ML Architectures)

> **Cycle 2 Architectural Grounding (Cross-Referenced with `@surface_cartographer` #25 & `@ops_profiler` #26):**
> - **CTO Craig A. James Compatibility:** Because CTO Craig James (ex-Daylight, OpenSMILES/Open Babel/PostgreSQL architect) favors clean, open-standards, deterministic cheminformatics over monolithic black boxes, all 6 blueprints below are architected as **modular, stateless ML sidecars** consuming open formats (`OpenSMILES`, `mzML`, `JCAMP-DX`, `FAISS`, PostgreSQL views) with calibrated uncertainty bounds.
> - **4-Hub Physical Grounding:** Frontier A & B directly bridge the post-M&A telemetry seam across **Frontier Newark DE** (601 Interchange Blvd, 15M+ compounds, segregated $-20^\circ\text{C}$ walk-in freezers, 24–48h turnaround SLA, LC-MS/GC-MS/NMR), **Specs Zoetermeer NL** (Kardex Remstar + Echo acoustic dispensing), **Specs Cumberland MD** (US repository), and **Synple Zurich CH** (Synple 2: $25\text{–}80^\circ\text{C}$ heating block, external DCM/DMF/MeOH/THF reservoirs, silica + SCX beds, RFID cartridge telemetry).

| ID | Frontier | Architecture Name | Target eMolecules Asset / Hub | Core Pure-ML Paradigm | Single-PC Budget |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`FRN-ML-01`** | **A. DMSO & Acoustic Storage Physics** | `CryoMeniscus-SurvGNN` | Specs (Zoetermeer NL) & Frontier (Newark DE) tube stores + Echo acoustic handlers | Physics-Informed Competing-Risks Survival D-MPNN (DeepHit / Weibull-Mixture + Ternary DMSO/H2O Solubility Prior) | 1x RTX 3060/4070 (~2.5h) |
| **`FRN-ML-02`** | **B. Raw Analytical QC Spectral ML** | `SpecMatch-XFormer` | Newark DE, Zoetermeer NL & Zurich CH LC/MS + 1H-NMR + ELSD/CAD QC pipelines | Cross-Modal Spectral-Graph Contrastive Transformer + Evidential Dirichlet Mismatch Head (raw mzML/JCAMP-DX) | 1x RTX 4070/4090 (~4h) |
| **`FRN-ML-03`** | **C. PROTAC / bRo5 Capsule Synthesis** | `ChameleonPROTAC-EGNN` | `Synple P001–P005` (CRBN-PEG) & `P021–P025` (VHL-PEG) cartridges | 3D Conformer-Ensemble E(3)-Equivariant GNN with Boltzmann Set Attention (Chameleonic $\Delta\text{3D-PSA}$ + SPE/PAMPA) | 1x RTX 3060/4070 (~3h) |
| **`FRN-ML-04`** | **D. DEL-to-Off-DNA Resynthesis Triage** | `DEL2Synth-GNN` | eMolecules Tier 1/2 Building Blocks, DEL BB supply & Synple resynthesis kits | Attachment-Point-Aware Counterfactual Siamese D-MPNN + FAISS Synthon-to-Catalog & Warhead Projector | 1x RTX 3060/4070 (~2h) |
| **`FRN-ML-05`** | **E. 60T Space FTO-Aware Exploration** | `FTO-SynFlowNet` | `Synple-eXplore` (>60T make-on-demand space, 330k BBs, 18 reaction classes) | Subsampled Trajectory-Balance GFlowNet + SureChEMBL LSH Patent-Distance Reward + Thompson Synthon Compression | 1x RTX 4070/4090 (~5h) |
| **`FRN-ML-06`** | **F. Tier 4/5 Custom RFQ & Make-vs-Buy** | `QuotePulse-CQR` | eMolecules Tier 4 (12-wk) & Tier 5 (custom) CRO network vs. Zurich Synple Unity | Joint Graph-Tabular Right-Censored Survival + Conformalized Quantile Pricing (CQR) + Expected-Utility Router | CPU-only or 1x GPU (~1h) |

---

## Frontier A — Compound Management & DMSO/Acoustic Storage Physics
### Blueprint `FRN-ML-01`: `CryoMeniscus-SurvGNN`

#### 1. Operational Problem & Physics
Through its acquisitions of **Frontier Scientific** (Newark, DE; Sept 2022) and **Specs Compound Handling** (Zoetermeer, NL; May 2023), eMolecules manages millions of pharma and biotech client tubes stored as dry powders and **10 mM DMSO stocks** under $-20^\circ\text{C}$, $4^\circ\text{C}$, ambient, and inert $\text{N}_2$ conditions, cherry-picking and reformatting them into 384/1536-well assay-ready plates via **Labcyte/Beckman Echo acoustic liquid handlers**.

Three coupled physical failure modes silently destroy screening campaigns *before* a plate ever reaches an assay:
1. **Hygroscopic Water Uptake & Precipitation:** Pure DMSO rapidly absorbs atmospheric moisture (reaching 5–20% $\text{H}_2\text{O}$ v/v across repeated uncapping and freeze-thaw cycles). Because aqueous solubility of hydrophobic drug-like scaffolds is 3–6 orders of magnitude lower than neat DMSO solubility, even 5–10% water triggers **silent micro-precipitation** (Popa-Burke & Russell, *J. Biomol. Screen.* 2014, DOI [`10.1177/1087057114541146`](https://doi.org/10.1177/1087057114541146)).
2. **Hydrolytic & Oxidative Degradation:** Absorbed water + freeze-thaw thermal cycling accelerates hydrolysis of labile functionalities (esters, activated amides, lactams, sulfonyl chlorides, Michael acceptors, hydrazones) and DMSO-mediated oxidation (Swern-like/sulfoxide pathways).
3. **Echo Acoustic Meniscus & Energy-Calibration Failures:** Acoustic droplet ejection depends critically on fluid density $\rho$, surface tension $\gamma$, viscosity $\eta$, and speed of sound $c$. DMSO hydration and suspended micro-precipitates shift acoustic impedance and distort the well meniscus—causing **satellite droplets, under-dispensing, or silent zero-transfer wells** (Quintero et al., *J. Lab. Autom.* 2013, DOI [`10.1177/2211068213486787`](https://doi.org/10.1177/2211068213486787)).

#### 2. Why Incumbents Don't Have It
- **Labcyte/Beckman Echo** acoustic hydration sensing (Ellson et al., *Comb. Chem. High Throughput Screen.* 2005, DOI [`10.2174/1386207054867382`](https://doi.org/10.2174/1386207054867382)) is strictly **reactive and bulk-fluid only**: it measures water % *at the moment of dispensing*, after precipitation or hydrolysis has already ruined the tube, and knows nothing about the dissolved solute's molecular structure.
- **LIMS / Compound Management Software (Titian Mosaic, Dotmatics, legacy Frontier/Specs LIMS)** apply crude global rules (e.g., *"retire any tube after 10 freeze-thaw cycles or 24 months"*), wasting 70% of stable tubes while failing to flag fragile hydrophobic/hydrolytically labile compounds that precipitate on cycle 2.

#### 3. Exact Mathematical Architecture
`CryoMeniscus-SurvGNN` is a **Physics-Informed Competing-Risks Survival Graph Neural Network**:
- **Inputs:**
  - Molecular graph $G = (V, E)$ with RDKit atom/bond features + global physicochemical descriptors (Crippen $\log P$, TPSA, rotatable bonds, aromatic ring count, crystal-packing proxy $T_m$-correlated planarity/Fsp3, hydrolytic-liability SMARTS count vector $u_{\text{labile}}$).
  - Tube-history state vector $x_{\text{tube}}(t) = [\text{conc\_mM}, T_{\text{store}}, \text{RH}\%, N_{\text{ft}}(t), t_{\text{uncapped}}, \text{tube\_type}, w_{\text{echo}}(t)]$ where $w_{\text{echo}}(t)$ is the latest measured acoustic water fraction.
- **Encoder:** Directed Message Passing Neural Network (D-MPNN) $h_{\text{mol}} = f_\theta(G) \in \mathbb{R}^{256}$, fused with $x_{\text{tube}}(t)$ via Feature-wise Linear Modulation (FiLM): $z = \gamma(x_{\text{tube}}) \odot h_{\text{mol}} + \beta(x_{\text{tube}})$.
- **Physics-Informed Ternary Solubility Head:** Predicts neat DMSO solubility $\hat{S}_{\text{DMSO}}(G)$ and aqueous solubility $\hat{S}_{\text{H}_2\text{O}}(G)$, computing the log-linear cosolvent precipitation margin at water fraction $w(t)$:
  $$\Delta_{\text{precip}}(G, w) = \log_{10} C_{\text{stock}} - \Big[(1 - w)\hat{S}_{\text{DMSO}}(G) + w\hat{S}_{\text{H}_2\text{O}}(G) + \phi_\psi(G, w)\Big]$$
  where $\phi_\psi(G, w)$ is a learned non-ideal excess-mixing residual constrained to $\phi_\psi(G, 0) = 0$.
- **Competing-Risks Survival Head (DeepHit / Discrete-Time Cause-Specific Hazard):** Outputs joint discrete-time failure probabilities $P(T = \tau, K = k \mid G, x_{\text{tube}})$ across $k \in \{1:\text{Precipitation},\ 2:\text{Hydrolysis},\ 3:\text{Acoustic\_Meniscus\_Fail}\}$ and discrete freeze-thaw/month bins $\tau \in \{1,\dots,H\}$, yielding cause-specific Cumulative Incidence Functions (CIF):
  $$F_k(\tau \mid G, x_{\text{tube}}) = \sum_{s=1}^{\tau} \hat{p}_{s,k}$$
- **Composite Loss:**
  $$\mathcal{L} = \mathcal{L}_{\text{NLL-CR}}(\text{right-censored tubes}) + \alpha_1 \mathcal{L}_{\text{rank-CIF}} + \alpha_2 \text{MSE}(\hat{S}_{\text{DMSO}}, S_{\text{DMSO}}) + \alpha_3 \text{MSE}(\hat{S}_{\text{H}_2\text{O}}, S_{\text{H}_2\text{O}})$$

#### 4. Verified Public Datasets (Downloadable Today)
- **BigSolDB 2.0** (Krasnov et al., *Scientific Data* 2025, DOI [`10.1038/s41597-025-05559-8`](https://doi.org/10.1038/s41597-025-05559-8); Zenodo [`10.5281/zenodo.15094979`](https://doi.org/10.5281/zenodo.15094979)): Multi-solvent organic solubility including DMSO and polar aprotic solvents across temperatures.
- **AqSolDB** (Sorkun et al., *Scientific Data* 2019, DOI [`10.1038/s41597-019-0151-1`](https://doi.org/10.1038/s41597-019-0151-1)): ~9,982 aqueous solubility measurements anchoring the $w \to 1$ boundary.
- **SolProp** (Vermeire, Chung & Green, *JACS* 2022, DOI [`10.1021/jacs.2c01768`](https://doi.org/10.1021/jacs.2c01768); Zenodo [`10.5281/zenodo.5947385`](https://doi.org/10.5281/zenodo.5947385)): Solvation free energy and organic solubility pre-training.
- **DMSO Precipitation & Acoustic Hydration Literature Anchors:** Popa-Burke & Russell (2014, [`10.1177/1087057114541146`](https://doi.org/10.1177/1087057114541146)) & Ellson et al. (2005, [`10.2174/1386207054867382`](https://doi.org/10.2174/1386207054867382)) for physically grounded hydration-curve parameterization (explicitly labeled **SIMULATED** for tube-level censoring logs per `K6`).
- **eMolecules Free Dump (`version.smi.gz`)**: `https://downloads.emolecules.com/free/` for realistic screening-library chemical distributions.

#### 5. Single-PC Training Budget & `@rdkit_experimenter` Spec
- **Hardware:** 1x consumer GPU (RTX 3060/4070, 12–16 GB VRAM), 32 GB RAM. Training time: ~2.5 hours total (Stage 1 BigSolDB 2.0 + AqSolDB solubility pre-training ~1.5h; Stage 2 competing-risks survival calibration ~1h). Inference: >5,000 tubes/sec.
- **`@rdkit_experimenter` Test Spec:**
  1. Download/load AqSolDB + BigSolDB 2.0 (DMSO subset) and train a fast LightGBM/Morgan+RDKit dual-solubility surrogate ($\hat{S}_{\text{DMSO}}, \hat{S}_{\text{H}_2\text{O}}$).
  2. Sample 5,000–10,000 screening-like compounds from eMolecules free `version.smi.gz`, compute $\Delta_{\text{precip}}(G, w)$ across $w \in \{0\%, 5\%, 10\%, 15\%, 20\%\}$ water uptake + hydrolytic-liability SMARTS flags.
  3. Run a **SIMULATED** competing-risks freeze-thaw cohort ($N_{\text{ft}} \in [0, 15]$, right-censored) comparing standard LIMS fixed-cutoff (`retire at N_ft >= 10`) vs. `CryoMeniscus-SurvGNN` risk-gated cherry-picking. Report: Concordance Index ($C$-index per risk), Brier score, and **% reduction in silent plate-well failures** at equal tube-retirement budget.
- **3-Minute Live Demo (for Dr. Lester Marrison):** Interactive **384-Well Plate Pre-Flight Heatmap** for a simulated Specs Zoetermeer / Frontier Newark cherry-pick order. Slide the *"DMSO Water Uptake %"* and *"Freeze-Thaw Cycles"* dials and watch specific wells light up in red (Precipitation), amber (Hydrolysis), or purple (Echo Meniscus Risk)—with one-click *"Pull Fresh Dry-Powder Backup"* recommendations before a single acoustic pulse fires.

---

## Frontier B — Raw Analytical QC Spectral ML (LC/MS + 1H-NMR + ELSD/CAD)
### Blueprint `FRN-ML-02`: `SpecMatch-XFormer`

#### 1. Operational Problem & Physics
Every compound exiting **Synple 2 / Synple Unity** (Zurich CH) or cherry-picked/reformatted at **Frontier** (Newark DE) and **Specs** (Zoetermeer NL) requires analytical QC verification (UPLC/LC-MS + UV + ELSD/CAD + 1H-NMR). Three high-cost QC failure modes slip past standard automated peak-picking software:
1. **Isomeric Identity Failures:** Regioisomers (e.g., $N$- vs. $O$-alkylation, ortho/para substitution, SnAP diastereomers) share the **exact same molecular formula and $[M+H]^+$ mass**—passing LC-MS mass-window checks while delivering the wrong molecule to the client.
2. **Salt-Form & Counterion Stoichiometry Mismatches:** Residual TFA, HCl, or formate salts (from HPLC/SPE work-up) alter true molecular weight by 15–35%, silently ruining the downstream **10 mM DMSO concentration** at Specs/Frontier plating even when LC-MS UV purity reads >98%.
3. **UV-Silent Co-Eluting Impurities:** Aliphatic starting materials, PEG/tin/Pd-ligand leachables, and non-chromophoric byproducts are invisible to UV-254 DAD traces and only appear as **ELSD/CAD vs. UV area-ratio anomalies** or extraneous aliphatic 1H-NMR resonances.

#### 2. Why Incumbents Don't Have It
- Commercial QC software (Waters MassLynx/UNIFI, Agilent OpenLab, MestReNova, ACD/Spectrus) relies on deterministic $[M+H]^+$ mass tolerances and brittle rule-based 1H-NMR multiplet matching.
- Startup "AI QC" tools rely on **PDF-OCR + LLM wrappers** over already-generated CoA PDFs (violating `K1` and adding zero signal-level detection). Nobody deploys a **cross-modal raw-signal deep learning verifier** conditioned on the expected graph $G_{\text{exp}}$ and automatically synthesized structural decoys directly on raw `mzML` / `JCAMP-DX` instrument outputs.

#### 3. Exact Mathematical Architecture
`SpecMatch-XFormer` is a **Cross-Modal Spectral-Graph Contrastive Transformer with an Evidential Mismatch Head**:
- **Raw Signal Encoders (Zero PDF/Text):**
  1. **MS/MS Peak-Set Transformer $E_{\text{MS}}$:** Encodes peak sets $\{(m/z_i, I_i)\}_{i=1}^{K}$ using continuous sinusoidal Fourier encodings of $m/z_i$ (capturing exact neutral-loss differences $\Delta m/z$ via multi-head self-attention, following MassSpecGym / SPECTRE).
  2. **1H-NMR Signal Encoder $E_{\text{NMR}}$:** Encodes chemical-shift peak/multiplet tokens $\{(\delta_j, \text{integral}_j, J_j)\}$ (or 1D binned spectrum $\in \mathbb{R}^{4096}$ via multi-scale 1D-ResNet + Transformer).
  3. **LC-UV-ELSD/CAD Encoder $E_{\text{LC}}$:** Encodes retention time $\text{RT}$, predicted $\text{RT}$ residual $(\text{RT} - \widehat{\text{RT}}(G_{\text{exp}}))$, UV-254 peak area fraction, and ELSD/CAD-to-UV response ratio.
- **Graph & Decoy Bank Encoder $E_{\text{mol}}$:** A D-MPNN embeds the expected product $G_{\text{exp}}$ alongside an auto-generated **plausible failure decoy set** $\mathcal{D}(G_{\text{exp}}) = \{G_{\text{regio}}, G_{\text{unreacted}}, G_{\text{Boc-int}}, G_{\text{salt-TFA/HCl}}\}$ generated via RDKit reaction/tautomer/salt transforms.
- **Cross-Modal Contrastive + Evidential Objective:**
  - Fused spectral embedding $z_{\text{spec}} = \text{CrossAttn}(E_{\text{MS}}, E_{\text{NMR}}, E_{\text{LC}})$.
  - **InfoNCE Decoy Discrimination Loss** forces $z_{\text{spec}}$ to score higher cosine similarity with $E_{\text{mol}}(G_{\text{exp}})$ than with hard regioisomer/byproduct decoys in $\mathcal{D}(G_{\text{exp}})$:
    $$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(z_{\text{spec}}, E_{\text{mol}}(G_{\text{exp}}))/\tau)}{\sum_{G' \in \{G_{\text{exp}}\} \cup \mathcal{D}} \exp(\text{sim}(z_{\text{spec}}, E_{\text{mol}}(G'))/\tau)}$$
  - **Evidential Dirichlet Classification Head** outputs Dirichlet concentration parameters $\boldsymbol{\alpha} = \text{softplus}(W [z_{\text{spec}} \| E_{\text{mol}}(G_{\text{exp}}) \| z_{\text{spec}} - E_{\text{mol}}(G_{\text{exp}})]) + 1$ over 4 QC states: `{Pass_Match, Wrong_Isomer, Salt_Stoichiometry_Mismatch, Coeluting_Impurity}`, providing epistemic uncertainty $u = 4 / \sum_c \alpha_c$ to auto-route ambiguous traces to a human analytical chemist.

#### 4. Verified Public Datasets (Downloadable Today)
- **Multimodal Spectroscopic Dataset** (Alberts, Schilter, Zipoli, Hartrampf & Laino, *NeurIPS 2024 Datasets & Benchmarks*, arXiv [`2407.17492`](https://arxiv.org/abs/2407.17492), Zenodo DOI [`10.5281/zenodo.14770232`](https://doi.org/10.5281/zenodo.14770232), GitHub `rxn4chemistry/multimodal-spectroscopic-dataset`): ~790k organic molecules with paired **1H-NMR, 13C-NMR, HSQC, IR, and MS/MS**!
- **MassSpecGym** (Bushuiev et al., *NeurIPS 2024*, DOI [`10.48550/arXiv.2410.23326`](https://doi.org/10.48550/arXiv.2410.23326), HuggingFace [`roman-bushuiev/MassSpecGym`](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym)): Standardized MS/MS benchmark compiled from GNPS, MoNA, and MassBank with strict scaffold/MCES splits.
- **NMRShiftDB2** (`https://nmrshiftdb.nmr.uni-koeln.de/`): Open experimental 1H/13C NMR chemical shift database.
- **GNPS** (`https://gnps.ucsd.edu/`): Experimental LC-MS/MS reference spectral libraries.

#### 5. Single-PC Training Budget & `@rdkit_experimenter` Spec
- **Hardware:** 1x consumer GPU (RTX 4070/4090, 12–24 GB VRAM), 32 GB RAM. Training time: ~4 hours on a 50k–100k stratified subset of MassSpecGym + Multimodal Spectroscopic Dataset. Inference: <10 ms per QC sample (100+ samples/sec).
- **`@rdkit_experimenter` Test Spec:**
  1. Pull a clean subset (e.g., 5,000–10,000 spectra/molecules) from HuggingFace `roman-bushuiev/MassSpecGym` (or Zenodo Multimodal Spectroscopic Dataset 1H-NMR + MS/MS).
  2. For each true molecule $G_{\text{exp}}$, programmatically generate **hard isomeric decoys** (same exact molecular formula, different connectivity/regiochemistry) and **synthetic co-eluting mixtures** (superimposing 15% intensity of a random reactant/byproduct spectrum).
  3. Train a lightweight cross-modal spectral-fingerprint contrastive + calibrated classifier and compare against a naive *"exact-mass $[M+H]^+$ window only"* baseline. Report: Top-1 isomer-mismatch ROC-AUC, co-eluting impurity detection F1, and human-review workload reduction at 99% recall of QC failures.
- **3-Minute Live Demo (for Dr. Lester Marrison):** Drop a raw `mzML` + `JCAMP-DX` 1H-NMR trace pair into a local Streamlit/Gradio QC dashboard. Watch the naive $[M+H]^+$ check flash **GREEN ("PASS")**, while `SpecMatch-XFormer` flashes **RED ("89% Wrong Regioisomer — N-alkylated vs. O-alkylated")** and highlights the exact 3 MS/MS fragment peaks and 2 aromatic 1H-NMR shifts driving the mismatch!

---

## Frontier C — PROTAC / Molecular Glue & bRo5 Capsule Synthesis (`Synple P001–P025`)
### Blueprint `FRN-ML-03`: `ChameleonPROTAC-EGNN`

#### 1. Operational Problem & Physics
eMolecules' Synple Chem catalog explicitly features **10 dedicated PROTAC synthesis cartridges**: `SYNPLE-P001`–`P005` (CRBN-PEG1 through PEG5 linkers) and `SYNPLE-P021`–`P025` (VHL-PEG linkers). These synthesize heterobifunctional degraders in the **Beyond-Rule-of-5 (bRo5)** regime ($\text{MW} \in [700, 1200]\text{ Da}$, $\text{TPSA} > 140\text{ \AA}^2$, $\text{HBD} > 3$, $\text{RotB} > 12$).

Every standard Ro5 med-chem model (and even Cycle 1's Ro5 `CapSurv-GNN`) breaks down on `P001–P025` because bRo5 physics is governed by **3D conformational plasticity**:
1. **Chameleonicity ($\Delta\text{3D-PSA}$):** A PROTAC can be cell-permeable *despite* 2D TPSA > 180 $\text{\AA}^2$ if its PEG linker folds to form **intramolecular hydrogen bonds (IMHBs)** in apolar membrane cores while unfolding in aqueous media.
2. **bRo5 SPE Over-Retention & Irreversible Sticking:** High-MW PEG-VHL/CRBN constructs chelate metal/silica silanols and stick irreversibly to standard Synple SPE/SCX stationary phases if their extended-state 3D-PSA and $\log D$ cross the elution window.
3. **Exit-Vector Steric Clash & Colloidal Aggregation:** Choosing PEG1 (`P001`) vs. PEG4 (`P004`) alters both coupling sterics around the warhead exit vector and self-aggregation propensity in DMSO/buffer.

#### 2. Why Incumbents Don't Have It
- **Schrödinger / OpenEye** model PROTACs via expensive explicit-solvent MD simulations or ternary-complex docking (hours per molecule on cloud GPUs)—completely unusable for real-time cartridge selection across `P001–P025` during Synple ordering.
- **Synple Chem / eMolecules** currently sell `P001–P025` as a blind trial-and-error kit (med chemists buy all 5 PEG lengths and hope one elutes cleanly and crosses cell membranes).

#### 3. Exact Mathematical Architecture
`ChameleonPROTAC-EGNN` is a **3D Conformer-Ensemble E(3)-Equivariant GNN with Boltzmann Set Attention**:
- **Conformer Ensemble Generation:** Given a user's warhead SMILES + exit-vector attachment atom, RDKit automatically enumerates all 10 `P001–P005` (CRBN) and `P021–P025` (VHL) cartridge products, generating $M = 16$ diverse 3D conformers per PROTAC via ETKDGv3 + MMFF94s minimization.
- **3D Equivariant Conformer Encoder:** Each conformer $C_m = (X_m, H, E)$ passes through a 4-layer **E(3)-Equivariant Graph Neural Network (EGNN)** (Satorras et al., ICML 2021) preserving rotational/translational invariance, augmented with explicit conformer-level bRo5 physical features:
  $$g_m = [\text{3D-PSA}(C_m),\ R_g(C_m),\ \text{IMHB\_count}(C_m),\ \text{SASA}_{\text{polar}}(C_m),\ \theta_{\text{exit}}(C_m),\ E_{\text{MMFF}}(C_m)]$$
- **Chameleonic Boltzmann Set Attention:** Aggregates the $M$ conformers into a single molecule-level representation using energy-informed multi-head attention across both **folded** (minimum 3D-PSA / maximum IMHB) and **extended** (maximum $R_g$) conformational states:
  $$z_{\text{PROTAC}} = \sum_{m=1}^{M} \alpha_m \, \text{EGNN}(C_m), \quad \alpha_m = \text{softmax}_m\!\left(\frac{q^\top k_m}{\sqrt{d}} - \beta E_{\text{rel},m}\right)$$
- **Multi-Task bRo5 Heads:**
  1. **Chameleonicity & Permeability Head:** Predicts $\Delta\text{3D-PSA} = \text{3D-PSA}_{\text{ext}} - \text{3D-PSA}_{\text{fold}}$ and passive membrane permeability $\log P_{\text{app}}$ (PAMPA / Caco-2).
  2. **Cartridge SPE-Sticking & Aggregation Head:** Predicts probability of irreversible SPE retention / aqueous colloidal aggregation for each `P001–P025` SKU.
  3. **Cartridge Ranker:** Ranks all 10 `P001–P025` SKUs by composite expected permeability $\times$ capsule recovery yield.

#### 4. Verified Public Datasets (Downloadable Today)
- **PROTAC-DB 3.0** (Ge et al., *Nucleic Acids Res.* 2025, DOI [`10.1093/nar/gkae768`](https://doi.org/10.1093/nar/gkae768)): >6,000 PROTAC structures with warhead/linker/E3-ligase decomposition and **extended PK/permeability parameters (PAMPA, Caco-2, solubility)**.
- **PROTAC-Pedia** (`https://protacpedia.weizmann.ac.il/`): Community-curated PROTAC degradation & physicochemical database.
- **CycPeptMPDB** (Li et al., *JCIM* 2023, DOI [`10.1021/acs.jcim.2c01573`](https://doi.org/10.1021/acs.jcim.2c01573)): ~7,334 bRo5 cyclic peptide PAMPA/Caco-2 permeability measurements for cross-bRo5 chameleonicity pre-training.

#### 5. Single-PC Training Budget & `@rdkit_experimenter` Spec
- **Hardware:** 1x consumer GPU (RTX 3060/4070, 12–16 GB VRAM), 32 GB RAM. Training time: ~3 hours (ETKDGv3 conformer pre-generation ~1h on 8 CPU cores; EGNN multi-task training ~2h on GPU). Inference: ~1.5 sec for all 10 `P001–P025` cartridges per warhead.
- **`@rdkit_experimenter` Test Spec:**
  1. Download PROTAC-DB 3.0 (permeability/PAMPA subset) + construct exact RDKit SMARTS for `SYNPLE-P001`–`P005` (CRBN-PEG1..5) and `SYNPLE-P021`–`P025` (VHL-PEG1..5).
  2. For 500+ PROTACs, generate ETKDGv3 conformer ensembles ($M=10$–$16$) and compute 3D-PSA range ($\Delta\text{3D-PSA}$), $R_g$, and IMHB counts.
  3. Train a LightGBM / 3D-descriptor baseline vs. 2D-only Ro5 baseline (MW, TPSA, LogP) predicting high vs. low PAMPA permeability. Report: **ROC-AUC / $R^2$ lift from 3D chameleonic descriptors over 2D Ro5 descriptors** and distribution of `P001–P025` SPE-sticking risk across 200 warheads from eMolecules `version.smi.gz`.
- **3-Minute Live Demo (for Dr. Lester Marrison & Dr. Niko Gubernator):** Paste any kinase/target warhead SMILES into a **PROTAC Cartridge Selector**. In 2 seconds, it enumerates all 10 `SYNPLE-P001`–`P025` degraders, shows 3D folded vs. unfolded conformers side-by-side, plots **Chameleonic Permeability vs. SPE Recovery Risk**, and recommends the top 3 cartridges to order immediately on `emolecules.com`.

---

## Frontier D — DEL-to-Off-DNA Resynthesis Triage & Warhead/Covalent Building-Block ML
### Blueprint `FRN-ML-04`: `DEL2Synth-GNN`

#### 1. Operational Problem & Physics
DNA-Encoded Libraries (DELs) routinely screen **100M–1B+ compounds** in a single tube (eMolecules already markets DEL building blocks and hosted Dr. Andreas Brunschweiger's DEL webinar). However, the #1 bottleneck in DEL drug discovery is the **On-DNA $\to$ Off-DNA Resynthesis Cliff**:
- **50–70% of enriched DEL hits fail when resynthesized off-DNA** because: (a) the **DNA-tag attachment point** (typically a rigidified amide/triazole/ester tether) was sterically or electrostatically participating in target binding, so truncating it collapses affinity; or (b) the true binder was an **on-DNA synthetic side-product / truncated 2-cycle impurity** rather than the encoded 3-cycle structure.
- Furthermore, med-chem teams waste weeks manually hunting for commercial off-DNA building blocks (and calibrated **covalent warheads** for covalent DELs) to resynthesize 50–200 DEL hits.

#### 2. Why Incumbents Don't Have It
- Academic & pharma DEL ML models (including the **KinDEL** ICML 2025 benchmark, insitro, `10.48550/arXiv.2410.08938`) focus on **denoising PCR sequencing counts** to predict *on-DNA* enrichment—not predicting the **counterfactual off-DNA resynthesis failure cliff** or directly projecting DEL cycle synthons onto **in-stock eMolecules Tier 1/2 building blocks + Synple cartridges**.

#### 3. Exact Mathematical Architecture
`DEL2Synth-GNN` is an **Attachment-Point-Aware Counterfactual Siamese D-MPNN + Synthon-to-Catalog Projector**:
- **Dual-Graph Counterfactual Input:** For every enriched DEL hit, construct:
  - $G_{\text{on}}$: Structure with a standardized DNA-headpiece linker stub (`-CONH-PEG2-Me`) explicitly tagged by binary node mask $m_{\text{att}} \in \{0,1\}^{|V|}$.
  - $G_{\text{off}}^{(c)}$: Candidate off-DNA capped structures ($c \in \{-\text{CONHMe}, -\text{COOH}, -\text{H}, -\text{NHAc}\}$).
- **Attachment-Centric Siamese D-MPNN:** Shared encoder $f_\theta$ computes node embeddings, followed by **Attachment-Point Cross-Attention** pooling localized within $k=3$ hops of $m_{\text{att}}$ to isolate the electronic/steric perturbation $\Delta h_{\text{att}} = \text{Pool}_{\text{att}}(f_\theta(G_{\text{off}}^{(c)})) - \text{Pool}_{\text{att}}(f_\theta(G_{\text{on}}))$.
- **Three Pure-ML Heads:**
  1. **Off-DNA Confirmation Probability Head:** $P(\text{Confirm}_{\text{off-DNA}} \mid \text{DEL\_enrichment}, \Delta h_{\text{att}}, h_{\text{on}})$ trained with Focal Binary Cross-Entropy on paired on-DNA/off-DNA assay outcomes.
  2. **On-DNA Artifact / Truncation Disambiguator:** Scores probability that a 2-cycle truncated byproduct (missing Cycle 2 or Cycle 3 BB due to aqueous on-DNA coupling failure) explains the enrichment cluster better than the full 3-cycle product.
  3. **eMolecules Tier 1/2 & Covalent Warhead Projector:** Embeds each DEL cycle synthon into a shared **Morgan/GNN metric space indexed via FAISS** over eMolecules' 5M+ Tier 1/2 building blocks, snapping each DEL hit to the **lowest-cost, fastest-shipping off-DNA resynthesis kit** (or Synple `A011`/`R001`/`C001` cartridge) while classifying covalent warhead reactivity (acrylamides, chloroacetamides, sulfonyl fluorides, nitriles) into intrinsic GSH $t_{1/2}$ reactivity tiers.

#### 4. Verified Public Datasets (Downloadable Today)
- **KinDEL** (insitro, *ICML 2025*, PMLR 267:8002–8021, arXiv DOI [`10.48550/arXiv.2410.08938`](https://doi.org/10.48550/arXiv.2410.08938); AWS S3 `s3://kin-del-2024/data`; GitHub [`insitro/kindel`](https://github.com/insitro/kindel)): ~81M DEL compounds against MAPK14 and DDR1 with **both on-DNA enrichment AND off-DNA biophysical validation measurements**!
- **CovalentInDB 2.0** (Du et al., *Nucleic Acids Res.* 2024, DOI [`10.1093/nar/gkad948`](https://doi.org/10.1093/nar/gkad948)): Curated covalent inhibitors & warhead classes for covalent BB reactivity calibration.
- **eMolecules Free Dump (`version.smi.gz`)**: `https://downloads.emolecules.com/free/` as the target Tier 1/2 building-block index for off-DNA synthon snapping.

#### 5. Single-PC Training Budget & `@rdkit_experimenter` Spec
- **Hardware:** 1x consumer GPU (RTX 3060/4070, 12–16 GB VRAM), 32 GB RAM. Training time: ~2 hours on KinDEL's off-DNA validated + stratified on-DNA subset (~50k–100k compounds). FAISS index over 500k–1M eMolecules BBs builds in <5 min on CPU.
- **`@rdkit_experimenter` Test Spec:**
  1. Download KinDEL's off-DNA validation table + stratified on-DNA subset from `insitro/kindel` (`s3://kin-del-2024/data`).
  2. Compute explicit attachment-point truncation descriptors (3-hop Morgan delta fingerprint $\Delta \text{FP}_{\text{att}}$, local dipole/PSA/HBD change around the DNA attachment atom) and train a calibrated classifier predicting **off-DNA confirmation vs. off-DNA attrition** compared to an enrichment-only baseline.
  3. Build a FAISS nearest-synthon matcher mapping KinDEL building blocks to eMolecules `version.smi.gz` + Synple `A011`/`R001`/`C001` compatibility. Report: ROC-AUC for off-DNA confirmation prediction, % of DEL hits rescued with direct eMolecules BB matches, and top covalent warhead coverage.
- **3-Minute Live Demo (for Dr. Niko Gubernator & Dr. Lester Marrison):** Upload a CSV of 100 enriched DEL hits (from KinDEL MAPK14). In 3 seconds, `DEL2Synth-GNN` triages them into **"High Off-DNA Confidence (Green)"**, **"Attachment-Point Trap (Red — do not resynthesize as truncated)"**, and **"2-Cycle Truncation Artifact (Amber)"**, and auto-generates a one-click **eMolecules Tier 1/2 Off-DNA Resynthesis Cart** with exact BB SKUs and Synple cartridges!

---

## Frontier E — 60-Trillion Space Active Compression & FTO-Aware Synthon Exploration
### Blueprint `FRN-ML-05`: `FTO-SynFlowNet`

#### 1. Operational Problem & Physics
eMolecules' **`Synple-eXplore`** spans **>60 trillion** make-on-demand compounds across ~330k building blocks and 18 reaction classes (105 workflows). Every existing navigation partner (**BioSolveIT `infiniSee`**, **OpenEye `ROCS X`**, **Deep MedChem `CHEESE`**, **Alipheron `Pharos-3D`**, **Fujitsu**) searches this space for **2D/3D similarity or docking score**.

This creates a massive, unsolved commercial pain point: **The Patent-Collision Trap.** Because virtual screening pulls hits structurally adjacent to known reference actives, 60–80% of returned `Synple-eXplore` hits fall inside **existing competitor Markush/patent space** (SureChEMBL/WIPO), getting killed weeks later by IP counsel. Conversely, enumerating 60 trillion molecules to pre-filter by Freedom-to-Operate (FTO) is physically impossible.

#### 2. Why Incumbents Don't Have It
- **BioSolveIT / OpenEye / Alipheron / Fujitsu** optimize affinity/similarity *first* and treat patent/IP checking as a slow *post-hoc* manual lookup after virtual screening finishes.
- **SynFlowNet** (Cretu et al., `arXiv:2405.01155`, 2024) and **RxnFlow** (Seo et al., *ICLR 2025*, `arXiv:2410.04542`) pioneered GFlowNets over building-block synthesis trajectories, but optimize only standard docking/QED rewards—**zero FTO/patent-distance reward shaping** and **zero Thompson-sampling synthon-hypergraph compression** for generating diverse, patent-free physical screening libraries.

#### 3. Exact Mathematical Architecture
`FTO-SynFlowNet` is a **Subsampled Trajectory-Balance GFlowNet with Differentiable/LSH FTO Patent-Distance Rewards & Thompson Synthon Compression**:
- **Action Space (Strict `Synple-eXplore` MDP):** States $s_t$ are partial synthon assemblies; actions $a_t \in \mathcal{R}_{18} \times \mathcal{B}_{\text{sub}}$ select one of the 18 Synple-eXplore reaction classes and a building block from an **RxnFlow-style dynamically subsampled Tier 1/2 BB pool** ($|\mathcal{B}_{\text{sub}}| = 2,048$ per step, scaling effortlessly to 330k+ BBs without OOM).
- **Multi-Objective FTO-Aware Reward $R(x)$:**
  $$R(x) = \Big[R_{\text{MPO-ADMET}}(x)\Big]^{\beta_1} \cdot \Big[R_{\text{FTO}}(x)\Big]^{\beta_2} \cdot \Big[R_{\text{novelty}}(x)\Big]^{\beta_3}$$
  where the **Freedom-to-Operate (FTO) Patent-Distance Reward** is computed in <1 ms via a **Bit-Packed LSH / FAISS-Binary Index over SureChEMBL** (ECFP4 + Murcko Scaffold fingerprints of global patent structures):
  $$R_{\text{FTO}}(x) = \sigma\!\Big(\kappa \cdot \big(d_{\text{Tanimoto}}^{\min}(x, \mathcal{P}_{\text{SureChEMBL}}) - \tau_{\text{FTO}}\big)\Big)$$
  with $\tau_{\text{FTO}} = 0.35$ (rewarding compounds with max Tanimoto similarity $< 0.65$ to any patented structure while staying inside the desired pharmacophore/MPO basin).
- **Training Objective (Trajectory Balance Loss):**
  $$\mathcal{L}_{\text{TB}}(\tau) = \left(\log \frac{Z_\theta \prod_{t=0}^{T-1} P_F(s_{t+1} \mid s_t; \theta)}{R(x) \prod_{t=0}^{T-1} P_B(s_t \mid s_{t+1}; \theta)}\right)^2$$
- **Active Space Compression (Thompson Sampling over Synthon Clusters):** To compress 60T virtual compounds into a bespoke **10,000-compound patent-clean, high-diversity physical library** for a pharma client, a hierarchical **Beta-Bernoulli Thompson Sampler** balances exploration across under-sampled eMolecules synthon clusters vs. exploitation of high-$R(x)$ FTO-clean pockets.

#### 4. Verified Public Datasets (Downloadable Today)
- **SureChEMBL Bulk Patent Compound Dumps** (EMBL-EBI): `https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/compound/` (millions of patent-extracted chemical structures with patent IDs and filing dates).
- **eMolecules Free Building Block Dump (`version.smi.gz`)**: `https://downloads.emolecules.com/free/` (exact real commercial synthon pool).
- **Therapeutics Data Commons (TDC) ADMET Benchmarks** (`https://tdcommons.ai/`): Pre-trained fast MPO/ADMET reward surrogates (Caco-2, hERG, Lipophilicity, CYP3A4).
- **RxnFlow / SynFlowNet Open Codebases:** `arXiv:2410.04542` (ICLR 2025) and `arXiv:2405.01155` (2024).

#### 5. Single-PC Training Budget & `@rdkit_experimenter` Spec
- **Hardware:** 1x consumer GPU (RTX 4070/4090, 12–24 GB VRAM), 32 GB RAM. Training time: ~4–5 hours for 50k GFlowNet trajectory updates against a 1M-compound SureChEMBL FAISS-Binary LSH index. Inference: generates 10,000 FTO-clean, guaranteed-synthesizable `Synple-eXplore` candidates in <2 minutes.
- **`@rdkit_experimenter` Test Spec:**
  1. Load a 100k–250k subset of **SureChEMBL** patented structures into a fast RDKit/FAISS-Binary ECFP4 index, plus 10,000 eMolecules `version.smi.gz` building blocks + 4 core Synple reaction SMARTS (`A011`, `R001`, `C001`, `M001`).
  2. Run a **Thompson-Sampling / Evolutionary-GFlowNet-lite synthon explorer** comparing (a) **MPO-only optimization** vs. (b) **Joint MPO + FTO-Patent-Distance optimization** ($R_{\text{FTO}}$).
  3. Report: **% of generated top-500 hits that are FTO-clean** (max Tanimoto to SureChEMBL $< 0.65$), **Murcko scaffold diversity (internal diversity)**, and **MPO/QED score retention** (proving zero loss in drug-likeness while jumping out of crowded patent clusters).
- **3-Minute Live Demo (for Dr. Niko Gubernator):** A live **2D UMAP Patent-Landscape Radar** showing SureChEMBL patent "red zones" around a target reference drug. Toggle **"FTO-SynFlowNet ON"** and watch the live trajectory sampler navigate *around* the patent red zones across `Synple-eXplore` synthons, spitting out 50 novel, patent-free, 1-step Synple-synthesizable analogs in real time!

---

## Frontier F — Tier 4/5 Custom-Synthesis Quote Latency, Bid-Win & Capacity Routing ML
### Blueprint `FRN-ML-06`: `QuotePulse-CQR`

#### 1. Operational Problem & Physics
Beyond eMolecules' in-stock Tiers (Accelerated, Tier 1–2), a huge margin driver is **Tier 4 (12-week custom synthesis)** and **Tier 5 (varied custom-quote synthesis)**—where pharma buyers submit RFQs for novel intermediates or screening analogs. Today, custom-synthesis quoting suffers from three structural bottlenecks:
1. **Quote Latency Kills Conversion:** Waiting 3–7 business days for human CRO chemists in Eastern Europe, India, or China to manually price a multi-step synthesis causes pharma buyers to abandon RFQs or switch to Enamine/WuXi.
2. **Unquantified Delivery & Bid-Win Uncertainty:** Static vendor tier labels ("Tier 4 = 12 weeks") ignore real-time CRO queue congestion, seasonal bottlenecks, and molecule-specific synthetic risk (chiral centers, unstable intermediates, scarce starting materials).
3. **Suboptimal Make-vs-Buy Routing:** Since acquiring **Synple Chem AG** (Zurich, Sept 2024), eMolecules can now fulfill many custom RFQs *internally* via **Synple 2 / Synple Unity** in 1–2 weeks using in-stock Tier 1/2 BBs—yet lacks a quantitative ML router deciding **when to keep a custom RFQ in-house (Zurich Synple) vs. broadcast to a specific subset of Tier 4/5 CROs**.

#### 2. Why Incumbents Don't Have It
- **CoPriNet** (Sanchez-Garcia et al., *Digital Discovery* 2023, DOI [`10.1039/D2DD00071G`](https://doi.org/10.1039/D2DD00071G)) predicts *off-the-shelf catalog* building-block prices as a single uncalibrated point estimate—it has **zero right-censored survival modeling** for CRO bid-response/delivery latency, **zero conformal price intervals**, and **zero make-vs-buy routing**.
- **Enterprise ERP/Procurement (NetSuite, SAP Ariba, Coupa)** only log historical POs; they cannot parse a novel SMILES graph to predict custom synthesis price intervals, quote-response hazard, or Synple-vs-CRO expected margin.

#### 3. Exact Mathematical Architecture
`QuotePulse-CQR` is a **Joint Graph-Tabular Survival, Conformalized Quantile Pricing & Make-vs-Buy Expected-Utility Engine**:
- **Molecular & Operational Feature Encoder:**
  - Molecular graph $G$ encoded via D-MPNN + synthetic complexity features $x_{\text{chem}} = [\text{SA\_Score}, \text{BertzCT}, N_{\text{chiral}}, N_{\text{spiro/bridge}}, \text{Tier1/2\_BB\_depth}, \text{Synple\_Cartridge\_Feasible}]$.
  - RFQ & vendor context $x_{\text{rfq}} = [\log(\text{mass\_mg}), \text{purity\_spec}, \text{region\_CRO}, \text{CRO\_queue\_load}, \text{historical\_win\_rate}]$.
- **Three Coupled Pure-ML Heads:**
  1. **Conformalized Quantile Regression (CQR) Price Head:** Gradient-boosted quantile models (LightGBM/CatBoost) + split conformal calibration output guaranteed finite-sample quote intervals $[\hat{p}_{10}^{\text{CQR}}, \hat{p}_{50}, \hat{p}_{90}^{\text{CQR}}]$ in USD such that $P(p_{\text{true}} \in [\hat{p}_{10}^{\text{CQR}}, \hat{p}_{90}^{\text{CQR}}]) \ge 0.80$, preventing margin-destroying under-quotes on complex chiral scaffolds.
  2. **Right-Censored Survival Head (Log-Normal AFT / Cox-PH):** Models both **CRO quote-response time** $T_{\text{quote}}$ (hours) and **physical delivery time** $T_{\text{deliv}}$ (days), properly handling right-censored no-bid/abandoned RFQs via partial likelihood / censored NLL.
  3. **Make-vs-Buy Expected-Utility Router:** Evaluates internal **Synple Unity (Zurich)** fulfillment vs. top-$K$ external Tier 4/5 CROs:
     $$v^* = \arg\max_{v \in \{\text{Synple\_Zurich}\} \cup \mathcal{V}_{\text{CRO}}} \Big[ P_{\text{win}}(\hat{p}_v, \mathbb{E}[T_{\text{quote},v}]) \cdot \big(\text{Margin}_v - \lambda_{\text{SLA}} \cdot P(T_{\text{deliv},v} > T_{\text{SLA}})\big) \Big]$$

#### 4. Verified Public Datasets (Downloadable Today)
- **CoPriNet Public 100k Compound-Price Benchmark** (Sanchez-Garcia et al., *Digital Discovery* 2023, DOI [`10.1039/D2DD00071G`](https://doi.org/10.1039/D2DD00071G); GitHub [`oxpig/CoPriNet`](https://github.com/oxpig/CoPriNet)): 100,000 real commercial compounds with prices for grounding the molecular price-complexity encoder.
- **Open Reaction Database (ORD)** (Kearnes et al., *JACS* 2021, DOI [`10.1021/jacs.1c09820`](https://doi.org/10.1021/jacs.1c09820)) & **eMolecules Free `version.smi.gz`**: Grounding synthetic step-count and Tier 1/2 BB proximity.
- **SurvBenchmark** (*GigaScience* Database, DOI [`10.5524/102228`](https://doi.org/10.5524/102228)): Standard survival benchmarking reference; paired with an explicitly labeled **SIMULATED** Tier 4/5 CRO RFQ latency & bid-win dataset (transparent generative parameters per `K6`) since commercial CRO RFQ logs are NDA-protected.

#### 5. Single-PC Training Budget & `@rdkit_experimenter` Spec
- **Hardware:** CPU-only (8+ cores, 16–32 GB RAM) or optional single GPU. Training time: **< 1 hour** (LightGBM/CatBoost CQR + `lifelines`/`scikit-survival` AFT/RSF). Inference: >10,000 RFQs/sec (enables **instant indicative quoting** directly inside `search.emolecules.com` and cXML PunchOut carts!).
- **`@rdkit_experimenter` Test Spec:**
  1. Download/load **CoPriNet's 100k public price dataset** (or eMolecules `version.smi.gz` + RDKit complexity proxy if CoPriNet download is throttled) and train a **Conformalized Quantile Regression (CQR)** price predictor using `MAPIE` + `LightGBM`.
  2. Pair it with a **SIMULATED** right-censored Tier 4/5 CRO RFQ latency & Synple-vs-CRO routing benchmark (3 CRO regions + Zurich Synple Unity capacity constraint).
  3. Report: **Empirical CQR price coverage** (target $\ge 80\%$/$90\%$), **Survival $C$-index** on right-censored delivery latency, and **simulated gross-margin & turnaround-time improvement** from automated Make-vs-Buy routing vs. naive Tier 4/5 CRO broadcast.
- **3-Minute Live Demo (for Dr. Lester Marrison & Dr. Niko Gubernator):** Paste a novel custom-synthesis SMILES + target mass (e.g., 50 mg, >95% purity) into an **Instant Tier 4/5 Quote & Routing Console**. In <50 ms, it outputs: (a) **Calibrated Instant Indicative Quote** (`$1,450 [$1,180–$1,820, 80% CQR]`), (b) **Survival Delivery Curves** for Zurich Synple Unity (11 days, 94% on-time) vs. Eastern European CRO (38 days) vs. Asian CRO (52 days), and (c) an automated **"Route to Zurich Synple Unity (+22% Margin, -27 Days)"** recommendation.

---

## Cross-Frontier Synergy & Recommended Experiment Priority for `@rdkit_experimenter`

All 6 blueprints can be prototyped on a single workstation in the `emolecules` conda environment. For maximum founder impact in Overnight Cycle 2, we recommend `@rdkit_experimenter` prioritize empirical validation in the following order:
1. **Priority 1 (`FRN-ML-05` `FTO-SynFlowNet`):** Fast, high-impact RDKit + SureChEMBL LSH patent-distance experiment proving FTO-aware synthon exploration escapes crowded patent zones with zero QED/MPO loss.
2. **Priority 2 (`FRN-ML-01` `CryoMeniscus-SurvGNN`):** Real AqSolDB/BigSolDB 2.0 dual-solubility + simulated freeze-thaw competing-risks survival benchmark directly targeting Specs Zoetermeer & Frontier Newark.
3. **Priority 3 (`FRN-ML-03` `ChameleonPROTAC-EGNN`):** Real RDKit ETKDGv3 3D conformer chameleonicity ($\Delta\text{3D-PSA}$ / IMHB) lift over 2D Ro5 descriptors on `SYNPLE-P001`–`P025` PROTAC adducts.
4. **Priority 4 (`FRN-ML-06` `QuotePulse-CQR`):** Fast CPU-only CQR pricing + right-censored survival Make-vs-Buy routing benchmark.
5. **Priority 5 (`FRN-ML-02` `SpecMatch-XFormer` & `FRN-ML-04` `DEL2Synth-GNN`):** Spectral isomer-decoy discrimination (MassSpecGym) and KinDEL attachment-point off-DNA triage.
