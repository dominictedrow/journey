# eMolecules "Picks-and-Shovels" Venture & Chemical-Demand Alpha Engine (Pure-ML Architecture)

**Prepared by:** `@venture_signal_quant` (Wave 2 — eMolecules Deep ML Intelligence Swarm)  
**Target Stakeholders:** Dr. Niko Gubernator (CEO), Dr. Lester Marrison (SVP of Operations), Gorden Cheng (VP of IT & Security), Avista Healthcare Partners (PE sponsor), and eMolecules Global BD / Strategic Alliances  
**Core Mandate:** Design strictly **Pure-ML** (zero LLM-wrapper) architectures that convert public patent/clinical/chemical corpora and **formally privacy-preserving** aggregate marketplace telemetry into (1) an AI-biotech "Wet-Lab Realism" & Synthesis-Hallucination Scorer, (2) a continuous-time chemical-series demand forecaster for Newark (DE) & Zoetermeer (NL) inventory pre-positioning, and (3) a quantitative venture/BD partner scoring engine.

---

## 1. Strategic Premise & The Non-Negotiable Privacy Boundary

### 1.1 The "Picks-and-Shovels" Structural Moat
As documented in Wave 1 ([leadership_and_strategy_profile.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/ops_profiler/leadership_and_strategy_profile.md) and [digital_footprint_and_products.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/surface_cartographer/digital_footprint_and_products.md)), eMolecules has vertically integrated from a chemical search engine into the physical and digital execution layer for AI drug discovery:
* **Upstream AI Ecosystem Embedding:** Embedded directly inside **BioSolveIT** (`infiniSee`), **Optic / BIOPTIC**, **HITS.ai** (`HyperLab` / `Hyper Screening X`), **Pharmacelera** (`ExaScreen`), **Chemical.AI** (`ChemAIRS`), **Deep MedChem** (`CHEESE`), **Alipheron** (`Pharos-3D`), and **Rasayan Labs** (`RasayanDraw`).
* **Midstream Virtual-to-Physical Bridge:** **Synple-eXplore** (>60 trillion make-on-demand compounds across ~330,000 curated Tier 1–2 building blocks, 105 validated workflows, and 18 reaction classes `[SECONDARY/UNVERIFIED per @verifier #10]`) paired with **Synple 2 / Synple Unity** automated capsule synthesis (Zurich, CH).
* **Downstream Physical Fulfillment & Compound Management:** **210–350+ global suppliers** (>5M unique building blocks, >20M screening compounds) routed into physical compound management hubs in **Newark, DE** (ex-Frontier Scientific) and **Zoetermeer, NL** (ex-Specs Compound Handling).

Because hundreds of AI drug discovery startups are competing to discover clinical assets while relying on eMolecules' underlying building-block, virtual-space, and synthesis layers, eMolecules occupies a unique **cross-market vantage point**. As Jayatunga et al. (2024, *Drug Discovery Today*, DOI: [10.1016/j.drudis.2024.104009](https://doi.org/10.1016/j.drudis.2024.104009)) demonstrated, AI-discovered small molecules achieve **80–90% Phase I success** (vs. 40–65% historical) but regress to **~40% Phase II success**—meaning separating *synthesizable, developable chemistry* from *in-silico over-promising* before clinical readouts is the highest-value signal in biotech BD and capital allocation.

### 1.2 Addressing Pharma Confidentiality & IP Segregation Head-On
`@ops_profiler` (Section 2.4) identified eMolecules' single most sensitive trust boundary: enterprise pharma clients and stealth AI biotechs operate under strict bilateral NDAs, dedicated customer procurement portals, physically segregated compound vaults, and oversight by **VP of IT & Security (Gorden Cheng)**. **Any intelligence product that leaks, reverse-engineers, or cross-contaminates an individual client's structure queries, target interests, or PO history is an instant existential disqualifier.**

To guarantee zero IP leakage by construction, our architecture enforces a **Strict Two-Tier Privacy Boundary**:

| Privacy Tier | Permitted Data Sources | Forbidden Data Sources | Mathematical Guarantee | Downstream ML Systems |
| :--- | :--- | :--- | :--- | :--- |
| **Tier A: 100% Public + Proprietary Catalog Physics** | SureChEMBL 2.0 bulk patents, Google Patents Markush/exemplars, ChEMBL, ClinicalTrials.gov, SEC/VC filings, **eMolecules' own catalog** (`ePlus` BB availability, vendor tiers, prices, `Synple-eXplore` reaction rules & cartridge SKUs). | **Zero** client queries, zero client POs, zero private vault inventories. | **Zero client data exposure ($I(\text{Model}; D_{\text{client}}) = 0$).** Fully auditable & externally sellable to VCs/BD/Avista. | **System 1 (`SynthAudit-CP`)** & **System 3 (`BioVenture-Survival`)** |
| **Tier B: Formally Private Aggregate Supply Telemetry** | Tier A sources **plus** tenant-clipped, $k$-anonymous, Differentially Private weekly demand-velocity ticks aggregated strictly at the **BRICS synthon / Bemis-Murcko scaffold class** level (never exact proprietary final compounds). | Raw client SMILES queries, single-tenant orders, rare/custom synthesis RFQs ($k < 5$ tenants), client identities. | **Tenant-Level $(\varepsilon \le 2.0, \delta = 10^{-6})$-DP** via **Binary-Tree Continual Observation** (Dwork et al., 2010; Kairouz et al., 2021) + **$k \ge 5$ Distinct-Tenant Thresholding**. | **System 2 (`SynthonPulse-TGN`)** — internal Newark/Zoetermeer pre-positioning & anonymized macro heatmaps |

---

## 2. Competitive Intelligence Audit: Proving True Pure-ML White Space

To avoid building redundant search, LLM-chat, or single-molecule retrosynthesis tools, we audited the seven dominant biotech/patent/chemistry intelligence platforms in 2026:

| Platform | Primary Domain & Core Capabilities (2026) | Verified Sources | What It Does **NOT** Do (Structural Gap) |
| :--- | :--- | :--- | :--- |
| **PatSnap** (`Patsnap Chemical`, `Eureka`, `Hiro`) | Hundreds of millions of patent structures; exact/substructure/Markush search; OCSR parsing of mega-patents; NER extraction of $\text{IC}_{50}/\text{EC}_{50}$ SAR tables; Markush claim-drafting agent & conversational LLM (`Hiro`). | [patsnap.com](https://www.patsnap.com/) | **No wet-lab synthesizability or supply-chain grounding.** Treats a synthetically impossible AI-hallucinated Markush exemplar identically to a 2-step Tier-1 building-block lead. Zero conformal synthesis-cost prediction or physical BB demand forecasting. |
| **CAS** (`SciFinder`, `CAS IP Finder`, `STN`, `CAS Newton`) | Gold-standard scientist-curated Markush, substance, and reaction indexing across 150+ years of literature/patents; links to commercial suppliers and retrosynthesis; natural-language patent landscape assistant (`CAS Newton`). | [cas.org](https://www.cas.org/) | **Descriptive & retrospective lookup, not predictive portfolio scoring.** Does not score AI-biotech startups on synthesis hallucination divergence, nor forecast continuous-time synthon demand spikes across physical fulfillment tiers. |
| **Reaxys** (Elsevier) | Deeply curated experimental reaction conditions, yields, physical properties, and small-molecule target bioactivity extracted from literature and patents. | [elsevier.com](https://www.elsevier.com/products/reaxys) | **Reaction-centric, not venture/supply-chain predictive.** Lacks real-time multi-vendor fulfillment tiering (1–2 day vs. 12-week lead times), cartridge-automation tractability, and continuous-time demand forecasting. |
| **BenchSci** (`EMET`) | Preclinical biomedical knowledge graph and agentic experimental design platform mapped to millions of papers/patents for target validation, reagents, and disease-model translation. | [benchsci.com](https://www.benchsci.com/) | **Biology-first, chemistry-supply blind.** Evaluates *biological target validity*, not whether a startup's patented small molecules are synthetically tractable, PAINS-free, or reachable via commercial building blocks. |
| **Evaluate** (`Evaluate Pharma`) | Consensus pharmaceutical sales forecasts, asset Net Present Value (NPV), clinical pipeline tracking, and commercial market-share benchmarking. | [evaluate.com](https://www.evaluate.com/) | **Lagging financial consensus.** Operates at the clinical-stage / therapeutic-area dollar level (12–36 months *after* chemistry discovery); completely blind to molecular structure quality, synthetic tractability, or synthon velocity. |
| **PitchBook** | Private-market VC funding rounds, investor syndicates, M&A multiples, and early-stage biotech company tracking. | [pitchbook.com](https://www.pitchbook.com/) | **Zero chemical or structural awareness.** Cannot distinguish an AI startup with $50M raised on un-synthesizable in-silico vaporware from a stealth team filing high-tractability, BB-grounded series. |
| **PostEra** (`Manifold`, `Proton`) | ML retrosynthesis planning coupled to real-time global vendor building-block availability, pricing, and lead times; integrated into StarDrop and CDD Vault for individual-compound Make execution. | [postera.ai](https://postera.ai/) | **Single-compound execution tool, not macro intelligence.** Solves *"how do I make this 1 molecule I designed?"* — does **not** audit external competitor/startup patent portfolios at scale, nor run privacy-preserving Hawkes/TGN demand forecasting for physical vault pre-positioning. |

### The Unclaimed Pure-ML White Space
None of the seven incumbents bridge **chemical patent structure extraction** (SureChEMBL/Markush) + **physical building-block & automated-cartridge reachability** (eMolecules `ePlus` + `Synple-eXplore`) + **conformalized uncertainty quantification & continuous-time point-process demand forecasting**. Every incumbent either (a) stops at patent search/LLM summarization (PatSnap, CAS), (b) stops at biology or lagging financials (BenchSci, Evaluate, PitchBook), or (c) executes single-molecule retrosynthesis for a single user (PostEra, Chemical.AI).

---

## 3. Pure-ML System 1: Generative-AI "Wet-Lab Realism" & Synthesis-Hallucination Scorer (`SynthAudit-CP`)

### 3.1 Scientific Motivation
Gao & Coley (2020, *J. Chem. Inf. Model.*, DOI: [10.1021/acs.jcim.0c00174](https://doi.org/10.1021/acs.jcim.0c00174)) proved that unconstrained molecular generative models routinely optimize proxy scores (docking, QED, logP) by exploiting un-synthesizable structural artifacts—strained fused rings, unstable heteroatom chains, and high-complexity stereocenters. In the 2024–2026 AI-biotech wave, startups routinely file expansive composition-of-matter patents containing hundreds of computationally enumerated "prophetic" claims alongside a handful of actually synthesized leads.

**`SynthAudit-CP`** (Tier A: 100% public patent data + eMolecules catalog physics) scores every patented molecule and aggregates to a patent/assignee-level **Wet-Lab Realism Index (WLRI)** and **Synthesis-Hallucination Divergence Score**, separating genuine wet-lab drug discovery platforms from in-silico vaporware.

### 3.2 Mathematical & Architectural Formulation

#### Step 1: Dual-Stream Molecular & Supply-Reachability Representation
For each canonicalized molecule $m$ extracted from SureChEMBL 2.0 (`compounds.parquet` linked via `patent_compound_map.parquet` with patent section tag $s_m \in \{\text{claims}, \text{examples}, \text{description}, \text{mol\_attachment}\}$):
1. **Graph Encoder ($f_\theta^{\text{GNN}}$):** A 4-layer **Directed Message Passing Neural Network (D-MPNN)** (Yang et al., 2019) over molecular graph $G_m = (V_m, E_m)$ with atom features (atomic number, degree, formal charge, chirality, hybridization, aromaticity, ring membership) and bond features (bond type, conjugation, ring, stereochemistry), producing molecular embedding $\mathbf{z}_m \in \mathbb{R}^{256}$.
2. **eMolecules Physical & Automated-Chemistry Grounding Vector ($\mathbf{x}_m^{\text{phys}} \in \mathbb{R}^{32}$):**
   * **Tier-Weighted Building-Block Reachability ($R_{\text{BB}}$):** Decompose $m$ into retrosynthetic fragments $\mathcal{F}(m) = \{f_1, \dots, f_k\}$ via BRICS (`rdkit.Chem.BRICS.BRICSDecompose`) and/or single-step AiZynthFinder (Genheden et al., 2020, DOI: [10.1186/s13321-020-00472-1](https://doi.org/10.1186/s13321-020-00472-1)) template disconnection. Let $\tau(f_j) \in \{1, 2, 3, 4, 5, \infty\}$ be the best eMolecules Supplier Fulfillment Tier for fragment $f_j$ (exact InChIKey match or Morgan ECFP4 Tanimoto $\ge 0.85$ to eMolecules Tier 1–2 stock / `Synple-eXplore` curated BBs). Define tier-decay weights $w(\tau) = \exp(-\gamma (\tau - 1))$ (with $w(\infty) = 0$):
     $$R_{\text{BB}}(m) = \frac{1}{|\mathcal{F}(m)|} \sum_{j=1}^{|\mathcal{F}(m)|} w\big(\tau(f_j)\big) \cdot \mathbb{I}\!\left[\max_{b \in \mathcal{B}_{\text{eMol}}} \text{Tan}(f_j, b) \ge 0.85\right]$$
   * **Synple Cartridge Tractability ($T_{\text{Synple}}$):** Binary and count indicators over SMARTS reaction-product motifs corresponding to eMolecules' documented `Synple 2` cartridges (`SYNPLE-A011` amide, `R001` reductive amination, `M001` Mitsunobu, `C001` Suzuki-Miyaura, `F001` deoxyfluorination, `H001–H011` SnAP N-heterocycles, `P001–P025` PROTAC CRBN/VHL linkers) and validated `Synple-eXplore` reaction classes.
   * **Classical & Learned Synthesizability / MedChem Covariates (Auxiliaries, not standalone scores):** SAscore (Ertl & Schuffenhauer, 2009), RAscore proxy (Thakkar et al., 2021, DOI: [10.1039/d0sc05401a](https://doi.org/10.1039/d0sc05401a)), Bertz complexity, QED, $\text{Fsp}^3$, chiral-center count, spiro/bridgehead atom ratio, and binary PAINS / Brenk / NIH structural alert flags.

#### Step 2: Multi-Task Head + Distribution-Free Conformalized Quantile Regression (CQR)
Concatenate $\mathbf{h}_m = [\mathbf{z}_m \,\|\, \mathbf{x}_m^{\text{phys}}]$ and predict:
1. **Synthesis-Hallucination / Wet-Lab Failure Probability** $\hat{p}_{\text{halluc}}(m) = \sigma(\mathbf{w}_1^\top \mathbf{h}_m)$, trained on a labeled corpus combining *positive wet-lab examples* (ChEMBL compounds with measured experimental bioactivity + confirmed exemplified patent compounds + FDA/clinical drugs) vs. *negative/hard examples* (unconstrained generative-model outputs failing AiZynthFinder retrosynthesis / Gao & Coley failure modes + prophetic high-SA/unsolved patent structures).
2. **Estimated Synthesis Step-Count & BB Cost Quantiles** $[\hat{q}_{\alpha/2}(m), \hat{q}_{1-\alpha/2}(m)]$ trained with pinball loss $\mathcal{L}_\tau(y, \hat{y}) = \max(\tau(y - \hat{y}), (\tau - 1)(y - \hat{y}))$.
3. **Split-Conformal Calibration (Romano et al., 2019):** On a held-out calibration set $\mathcal{D}_{\text{cal}}$ of size $n_{\text{cal}}$, compute nonconformity scores:
   $$E_i = \max\!\big(\hat{q}_{\alpha/2}(m_i) - y_i,\; y_i - \hat{q}_{1-\alpha/2}(m_i)\big)$$
   Let $Q_{1-\alpha}(E, \mathcal{D}_{\text{cal}})$ be the $\lceil(1-\alpha)(n_{\text{cal}}+1)\rceil / n_{\text{cal}}$ empirical quantile. The conformalized synthesis-cost / step-count interval is:
   $$C_\alpha(m) = \big[\hat{q}_{\alpha/2}(m) - Q_{1-\alpha},\; \hat{q}_{1-\alpha/2}(m) + Q_{1-\alpha}\big]$$
   guaranteeing finite-sample, distribution-free coverage $\mathbb{P}(Y \in C_\alpha(m)) \ge 1 - \alpha$ without Gaussian assumptions.

#### Step 3: Patent- & Startup-Level Aggregation via Gated Attention MIL
A patent $P$ (or startup portfolio) contains $N$ extracted structures $\{m_1, \dots, m_N\}$, many of which are trivial reagents, solvents, or prophetic Markush padding. We aggregate via **Gated Attention Multiple Instance Learning** (Ilse et al., 2018):
$$a_i = \frac{\exp\!\left(\mathbf{w}^\top \big(\tanh(\mathbf{V}\mathbf{h}_{m_i}) \odot \sigma(\mathbf{U}\mathbf{h}_{m_i})\big)\right)}{\sum_{j=1}^N \exp\!\left(\mathbf{w}^\top \big(\tanh(\mathbf{V}\mathbf{h}_{m_j}) \odot \sigma(\mathbf{U}\mathbf{h}_{m_j})\big)\right)}, \qquad \mathbf{H}_P = \sum_{i=1}^N a_i \mathbf{h}_{m_i}$$
From the molecule-level scores, we compute two interpretable executive indices for each AI biotech assignee $A$:
* **Wet-Lab Realism Index ($\text{WLRI}_A \in [0, 1]$):** Attention-weighted mean of $(1 - \hat{p}_{\text{halluc}}(m_i)) \cdot R_{\text{BB}}(m_i)$ across core drug-like exemplified structures ($200 \le \text{MW} \le 900$, excluding solvents/reagents).
* **Vaporware Divergence Score ($\Delta_A^{\text{vapor}}$):** The Wasserstein-1 distance between the synthesizability distribution of the assignee's *claimed/prophetic* structures and its *experimentally exemplified* structures. High $\Delta_A^{\text{vapor}}$ + low $\text{WLRI}_A$ flags in-silico claim inflation; high $\text{WLRI}_A$ + high $T_{\text{Synple}}$ flags a prime **eMolecules / Synple Unity commercial target** and **high-conviction VC/BD partner**.

---

## 4. Pure-ML System 2: Privacy-Preserving Temporal Graph & Multivariate Hawkes Demand Engine (`SynthonPulse-TGN`)

### 4.1 Operational & Venture Motivation
Between eMolecules' monthly 76M–83M SKU catalog refreshes, sudden industry shifts (e.g., a high-profile patent burst on covalent KRAS/TYK2/WRN inhibitors, or a wave of CRBN molecular-glue financings) cause synchronized demand surges for niche building blocks (e.g., spirocyclic amines, difluorinated heteroarenes, CRBN-PEG linkers) 3–9 months before clinical trials register. Pre-positioning top-velocity building blocks in **Newark, DE** and **Zoetermeer, NL** protects Tier 1–2 SLAs, cuts manual NetSuite/Zendesk backorder triage, and gives BD teams an early-warning radar on emerging chemical modalities.

### 4.2 Formal Privacy-Preserving Ingestion Layer (Tier B)
Before any internal marketplace signal touches the ML pipeline, raw tenant events (searches, quote requests, POs) pass through a **zero-trust aggregation enclave**:
1. **Structural Abstraction:** Exact client query SMILES are **never** logged into the analytics stream. Each structure is decomposed in-memory via BRICS/Bemis-Murcko into coarse **Synthon Cluster IDs** $c \in \{1, \dots, K\}$ ($K \approx 5,000$ curated building-block/scaffold classes).
2. **Tenant-Level $\ell_\infty$ Clipping:** In each weekly epoch $t$, each distinct legal entity (tenant $u$) contributes at most $v_{u,c,t} \in \{0, 1\}$ (binary presence of demand for cluster $c$), bounding per-tenant $\ell_2$ sensitivity across $m_{\max}$ active clusters per week to $\Delta_2 = \sqrt{m_{\max}}$.
3. **$k$-Anonymity Suppression Gate:** Raw weekly count $N_{c,t} = \sum_u v_{u,c,t}$ is emitted **only if** $N_{c,t} + \eta_{\text{gate}} \ge k_{\min}$ (with $k_{\min} = 5$ distinct tenants). Clusters below threshold receive zero internal telemetry and rely solely on public Tier A patent/clinical signals.
4. **Binary-Tree Continual Observation Gaussian Mechanism** (Dwork et al., 2010; Kairouz et al., 2021): Rather than adding independent noise to each weekly step (which degrades cumulative accuracy as $O(\sqrt{T})$), weekly synthon counts are aggregated via a dyadic binary tree of depth $D = \lceil \log_2 T \rceil$ over a $T = 52$-week horizon. Adding i.i.d. Gaussian noise $\mathcal{N}(0, \sigma^2)$ to each tree node achieves $(\varepsilon, \delta)$-tenant-level Differential Privacy with noise variance scaling only as $O(\log T)$:
   $$\tilde{S}_c(t) = \sum_{j \in \text{Path}(t)} \left(S_{c,j}^{\text{node}} + \mathcal{N}(0, \sigma^2)\right), \qquad \sigma = \frac{\Delta_2 \sqrt{2 \ln(1.25/\delta) \cdot \lceil \log_2 T \rceil}}{\varepsilon}$$
   For $\varepsilon = 2.0, \delta = 10^{-6}, T = 52$, no adversary observing the model outputs or Newark/Zoetermeer pre-positioning lists can determine whether any single pharma client queried or ordered a synthon cluster.

### 4.3 Continuous-Time Heterogeneous Dynamic Graph (TGN) + Transformer Hawkes Process (THP)

#### Heterogeneous Event Graph $\mathcal{G}(t) = (\mathcal{V}, \mathcal{E}(t))$
* **Node Types:** (1) `Synthon Cluster` ($v_c$), (2) `Patent Scaffold` ($v_s$), (3) `Target / CPC-IPC Class` ($v_g$), (4) `Public Assignee / Sponsor` ($v_a$).
* **Timestamped Event Stream $\mathcal{H}_t = \{(e_i, t_i, \mathbf{x}_i)\}$:**
  * *Public Exogenous Shocks (Tier A):* SureChEMBL patent publication linking `(Assignee -> Scaffold -> Synthon Cluster, Target/CPC)`; ClinicalTrials.gov Phase I/II IND initiation; public VC Series A/B funding announcements.
  * *DP-Protected Endogenous Ticks (Tier B):* Noisy weekly demand velocity $\Delta \tilde{S}_c(t)$ on `Synthon Cluster` nodes.

#### Module A: Temporal Graph Network (TGN — Rossi et al., 2020, arXiv:2006.10637)
Each node $i \in \mathcal{V}$ maintains a continuous-time memory vector $\mathbf{m}_i(t) \in \mathbb{R}^{d}$. When an interaction event $(i, j, t, \mathbf{e}_{ij}(t))$ arrives:
1. **Message Function:** $\mathbf{msg}_i(t) = \text{MLP}_{\text{msg}}\!\big(\mathbf{m}_i(t^-)\,\|\,\mathbf{m}_j(t^-)\,\|\,\Phi(t - t_i^-)\,\|\,\mathbf{e}_{ij}(t)\big)$, where $\Phi(\Delta t)$ is a Bochner/trigonometric continuous-time encoding.
2. **Memory Update:** $\mathbf{m}_i(t) = \text{GRU}\big(\mathbf{m}_i(t^-),\, \overline{\mathbf{msg}}_i(t)\big)$.
3. **Temporal Graph Attention Embedding:** To prevent memory staleness, the live embedding $\mathbf{z}_i^{\text{TGN}}(t)$ aggregates $L$-hop temporal neighbors $\mathcal{N}_i(t)$ via multi-head temporal graph attention, capturing **cross-synthon structural spillover** (e.g., surging patent filings on a new kinase hinge-binder scaffold automatically propagate excitation to its constituent boronic-acid and heteroaryl-halide synthon clusters).

#### Module B: Coupled Multivariate Transformer Hawkes Process (THP — Zuo et al., 2020, ICML 2020)
To forecast the exact arrival rate and timing of demand spikes for each synthon cluster $c \in \{1, \dots, K\}$, we couple the TGN spatial-chemical embedding $\mathbf{z}_c^{\text{TGN}}(t_j)$ into a **Multivariate Transformer Hawkes Process**. Given the sequence of historical events up to $t_j$, the causal self-attention encoder produces hidden history state $\mathbf{h}(t_j)$, and the conditional intensity $\lambda_c(t \mid \mathcal{H}_t)$ for $t \in [t_j, t_{j+1})$ is:
$$\lambda_c(t \mid \mathcal{H}_t) = f_c\!\left(\underbrace{\alpha_c \frac{t - t_j}{t_j}}_{\text{inter-event decay/drift}} + \underbrace{\mathbf{w}_c^\top \mathbf{h}(t_j)}_{\text{temporal self-attention history}} + \underbrace{\mathbf{u}_c^\top \mathbf{z}_c^{\text{TGN}}(t_j)}_{\text{cross-synthon TGN spillover}} + \underbrace{b_c}_{\text{base rate}}\right)$$
where $f_c(x) = \beta_c \log\!\big(1 + \exp(x / \beta_c)\big)$ is the Softplus activation ensuring $\lambda_c(t) > 0$. The model is trained end-to-end by maximizing the exact point-process log-likelihood:
$$\mathcal{L}_{\text{THP}} = \sum_{j=1}^{M} \log \lambda_{c_j}(t_j \mid \mathcal{H}_{t_j}) - \int_{t_1}^{t_M} \sum_{c=1}^{K} \lambda_c(\tau \mid \mathcal{H}_\tau)\, d\tau$$
(with the non-event integral approximated via Monte Carlo / Gauss-Legendre quadrature).

#### Operational & Venture Outputs
1. **30/60/90-Day Inventory Pre-Positioning Signal (Newark DE & Zoetermeer NL):** Expected demand intensity $\hat{\Lambda}_c(t, t+\Delta) = \int_t^{t+\Delta} \lambda_c(\tau \mid \mathcal{H}_\tau)\, d\tau$ plus upper conformal prediction bound—directly feeding `@supply_chain_quant`'s safety-stock and Tier 1–2 vendor re-routing engine.
2. **Emerging Modality Radar:** Ranks top-50 accelerating BRICS synthons and Bemis-Murcko scaffolds 3–6 months ahead of public clinical disclosures, identifying which `Synple` reagent cartridges or bulk building blocks to expand next.

---

## 5. Pure-ML System 3: Patent-to-Clinic & AI-Startup Alpha Survival Ranker (`BioVenture-Survival`)

To directly serve CEO Niko Gubernator's thesis on evaluating, partnering with, or backing emerging AI drug discovery startups (alongside Avista Healthcare Partners), **`BioVenture-Survival`** fuses Tier A outputs from Systems 1 & 2 into a **Competing-Risks Survival / Accelerated Failure Time (XGBoost-AFT / DeepHit)** model:
* **Input Feature Vector ($\mathbf{x}_A(t)$ per AI-biotech assignee $A$):**
  * `WLRI_A`, `Vaporware_Divergence_A`, `Median_Conformal_Synthesis_Cost_A`, `Synple_Cartridge_Coverage_A` (from `SynthAudit-CP`).
  * `Scaffold_Hawkes_Momentum_A`, `Target_CPC_Burst_Velocity_A` (from Tier-A public branch of `SynthonPulse-TGN`).
  * Public patent cadence (filing rate, family size, PCT breadth), ChEMBL target druggability/novelty index, and public funding stage.
* **Target Endpoints (Right-Censored Survival Time $T_A$):**
  1. Time from first composition-of-matter patent publication to **First-in-Human Phase I registration** (ClinicalTrials.gov).
  2. Time to **Phase I -> Phase II transition** (benchmarked against Jayatunga et al. 2024's 80–90% AI-native Phase I baseline) or **Big Pharma licensing / Series B+ milestone**.
* **Output:** Calibrated survival curve $\hat{S}_A(t) = \mathbb{P}(T_A > t \mid \mathbf{x}_A)$ and **Partner Priority Score** for eMolecules Global Accounts (e.g., prioritizing API integrations and Synple Unity placements with startups predicted to enter wet-lab lead-opt / IND-enabling synthesis within 12 months).

---

## 6. Concrete Public Dataset Verification & Experiment Specs for `@rdkit_experimenter`

All experiments below use **100% public, zero-paywall datasets** and are designed to run on a single workstation inside the `emolecules` conda environment.

### Experiment VQ-1: Patent "Wet-Lab Realism" & eMolecules Building-Block Reachability Audit (`SynthAudit-CP` Validation)
* **Goal:** Empirically test whether RDKit BRICS building-block reachability against eMolecules' real catalog + MedChem/SA/Synple-cartridge tractability separates *wet-lab-validated clinical/Big-Pharma patent series* from *high-complexity / prophetic / unconstrained generative molecules*.
* **Public Datasets:**
  1. **eMolecules Free Structural Catalog:** `https://downloads.emolecules.com/free/` (`version.smi.gz` — or ZINC20 in-stock building blocks as a fast local proxy if full `version.smi.gz` exceeds single-run RAM; sample 250k–500k building blocks with MW $\le 300$ Da).
  2. **SureChEMBL 2.0 Bulk Parquet Slice:** `https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/` (`compounds.parquet`, `patents.parquet`, `patent_compound_map.parquet`) — filter to recent pharma/biotech chemistry patents (IPC/CPC `C07D` / `A61K`, 2021–2025) comparing:
     * *Cohort A (AI-Native Biotechs):* Patents assigned to e.g. Insilico Medicine, Exscientia/Recursion, Relay Therapeutics, BenevolentAI, Schrödinger, Atomwise, Nimbus.
     * *Cohort B (Big Pharma Controls):* Patents assigned to e.g. Pfizer, Novartis, Roche, AstraZeneca.
     * *Cohort C (Negative Control — Synthetic Hallucination Proxy):* Unconstrained generative / high-SAscore (>5.5) or ChEMBL/SureChEMBL prophetic-only high-MW outliers.
* **Exact RDKit Computation Pipeline:**
  1. Standardize SMILES, filter drug-like range ($200 \le \text{MW} \le 850$), deduplicate by canonical InChIKey.
  2. Compute **BRICS decomposition** (`rdkit.Chem.BRICS.BRICSDecompose`), strip dummy attachment points (`[*]`), and compute exact InChIKey & Morgan ECFP4 (radius=2, 2048-bit) Tanimoto $\ge 0.85$ match rate ($R_{\text{BB}}$) against the eMolecules/ZINC BB library.
  3. Compute **SAscore** (`rdkit.Contrib.SA_Score.sascorer`), **QED**, **Fsp3**, **PAINS + Brenk alerts** (`rdkit.Chem.FilterCatalog`), and **Synple Cartridge SMARTS Match** across 6 core reaction-product motifs (amide, secondary/tertiary reductive-amination amine, biaryl Suzuki-Miyaura bond, Mitsunobu aryl-ether, morpholine/piperazine SnAP heterocycle, PEG-linker amide).
  4. Fit a fast **LightGBM / Random Forest + Split Conformalized Quantile Regression (CQR)** prototype predicting SAscore/reachability-risk intervals with $\alpha = 0.10$ (90% target coverage).
* **Falsifiable Hypotheses / Pass Criteria:**
  * **H1 (Coverage):** Split-CQR achieves empirical coverage in $[0.88, 0.92]$ on held-out patents (confirming distribution-free calibration).
  * **H2 (Discrimination):** `SynthAudit-CP` achieves $\text{AUROC} \ge 0.80$ separating wet-lab-exemplified ChEMBL/clinical leads from prophetic/hallucinated high-complexity structures, and reveals measurable BB-reachability ($R_{\text{BB}}$) and Synple-cartridge tractability differences across AI-biotech vs. Big Pharma patent cohorts.

### Experiment VQ-2: Privacy-Preserving Synthon Velocity & Hawkes Burst Backtest (`SynthonPulse-TGN` Validation)
* **Goal:** Empirically validate (a) whether Multivariate Hawkes / point-process intensity models outperform static/ARIMA baselines at forecasting 90-day BRICS synthon & Bemis-Murcko scaffold bursts in public patent filings, and (b) the exact **privacy-utility trade-off** under $(\varepsilon \in \{0.5, 1.0, 2.0, 5.0\}, \delta = 10^{-6})$ Binary-Tree Continual Observation DP noise.
* **Public Datasets:**
  1. Timestamped patent-compound pairs from **SureChEMBL 2.0** (or **ChEMBL** patent-linked documents with publication dates, 2018–2025).
* **Exact Computation Pipeline:**
  1. Extract Bemis-Murcko scaffolds (`MurckoScaffoldSmiles`) and BRICS synthons for all compounds, grouping into weekly/monthly arrival time series across the top $K = 500$–$1,000$ synthon clusters.
  2. Build a temporal train/test split (Train: 2018–2023; Validation: 2024 H1; Test: 2024 H2–2025).
  3. Inject **Binary-Tree Continual Observation Gaussian DP noise** (with tenant clipping $C=1$, $k_{\min}=5$ thresholding) at $\varepsilon \in \{0.5, 1.0, 2.0, 5.0, \infty\}$.
  4. Train a lightweight **Multivariate Hawkes / Neural Hawkes (or THP-lite)** model vs. **Poisson EWMA** and **ARIMA** baselines to predict the top-50 synthon clusters experiencing $\ge 2\times$ demand bursts in the next 90 days.
* **Falsifiable Hypotheses / Pass Criteria:**
  * **H3 (Burst Forecasting):** Hawkes/THP improves `Recall@50` and `NDCG@50` on 90-day synthon bursts by $\ge 15\%$ relative to EWMA/ARIMA baselines.
  * **H4 (Privacy-Utility Preservation):** At $\varepsilon = 2.0, \delta = 10^{-6}$ with Binary-Tree aggregation, `Recall@50` retains $\ge 85\%$ of the non-private ($\varepsilon = \infty$) model's performance—proving that Newark/Zoetermeer pre-positioning requires **zero raw client IP exposure**.

---

## 7. Key References & Verified URLs
1. **Gao, W., & Coley, C. W. (2020).** *The Synthesizability of Molecules Proposed by Generative Models.* Journal of Chemical Information and Modeling, 60(12), 5714–5723. DOI: [10.1021/acs.jcim.0c00174](https://doi.org/10.1021/acs.jcim.0c00174)
2. **Jayatunga, M. K. P., et al. (2024).** *How successful are AI-discovered drugs in clinical trials? A first analysis and emerging lessons.* Drug Discovery Today, 29(6), 104009. DOI: [10.1016/j.drudis.2024.104009](https://doi.org/10.1016/j.drudis.2024.104009)
3. **Papadatos, G., et al. (2016).** *SureChEMBL: a large-scale, chemically annotated patent document database.* Nucleic Acids Research, 44(D1), D1220–D1228. DOI: [10.1093/nar/gkv1253](https://doi.org/10.1093/nar/gkv1253) | Bulk Parquet FTP: [https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/](https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/)
4. **Thakkar, A., et al. (2021).** *Retrosynthetic accessibility score (RAscore) – rapid machine learned synthesizability classification from AI driven retrosynthetic planning.* Chemical Science, 12, 3339–3349. DOI: [10.1039/d0sc05401a](https://doi.org/10.1039/d0sc05401a)
5. **Genheden, S., et al. (2020).** *AiZynthFinder: a fast, robust and flexible open-source software for retrosynthetic planning.* Journal of Cheminformatics, 12, 70. DOI: [10.1186/s13321-020-00472-1](https://doi.org/10.1186/s13321-020-00472-1)
6. **Rossi, E., et al. (2020).** *Temporal Graph Networks for Deep Learning on Dynamic Graphs.* ICML 2020 Workshop on Graph Representation Learning. arXiv: [2006.10637](https://arxiv.org/abs/2006.10637)
7. **Zuo, S., et al. (2020).** *Transformer Hawkes Process.* Proceedings of the 37th International Conference on Machine Learning (ICML 2020), PMLR 119:11692–11702. arXiv: [2002.09291](https://arxiv.org/abs/2002.09291)
8. **Dwork, C., Naor, M., Pitassi, T., & Rothblum, G. N. (2010).** *Differential Privacy Under Continual Observation.* STOC 2010.
9. **Kairouz, P., et al. (2021).** *Practical and Private (Deep) Learning Without Sampling or Shuffling (DP-FTRL).* ICML 2021. arXiv: [2103.00039](https://arxiv.org/abs/2103.00039)
10. **Romano, Y., Patterson, E., & Candès, E. (2019).** *Conformalized Quantile Regression.* NeurIPS 2019. arXiv: [1905.03222](https://arxiv.org/abs/1905.03222)
11. **eMolecules Public Resources:** [downloads.emolecules.com](https://downloads.emolecules.com/), [emolecules.com/info/plus](https://www.emolecules.com/info/plus), [emolecules.com/info/sdf-guide](https://www.emolecules.com/info/sdf-guide).
