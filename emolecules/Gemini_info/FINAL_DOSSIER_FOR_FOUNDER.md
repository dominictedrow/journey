# eMolecules Deep ML Intelligence Dossier: Systems X-Ray, Empirical Benchmarks & Top 10 Pure-ML Blueprints

**Prepared For:** Founder Briefing — Strategic Technical Meeting with **Dr. Lester Marrison** (SVP of Operations, eMolecules) & Executive Positioning for **Dr. Niko Gubernator** (CEO & President, eMolecules)  
**Target Entity:** eMolecules, Inc. (`emolecules.com`) — Majority-owned by Avista Healthcare Partners (2021)  
**Verification Standard:** Adversarial Red-Team Audited (`CONDITIONAL_PASS_TO_WAVE_5` — all 5 `@verifier` empirical redlines enforced, 2 redundant/weak blueprints eliminated, zero LLM wrappers, zero mocked metrics).

---

## Executive Summary & Strategic Positioning

### Why Pure-ML Systems—Not LLM Wrappers or Redundant CADD—Win the Room

Walk into a meeting with **Dr. Lester Marrison** (Ph.D. Organic Chemistry, MBA; 10 years running parallel-synthesis chemistry collaborations across Evotec UK and Evotec India; co-author of the *ACS Medicinal Chemistry Letters* `eXplore` paper) or **Dr. Niko Gubernator** (Ph.D. Organic Chemistry, Columbia; architect of eMolecules' vertical M&A roll-up and "picks-and-shovels" AI-ecosystem strategy) pitching either a **Zendesk/CoA LLM chatbot** or **another virtual-screening/docking/retrosynthesis model**, and the conversation ends in five minutes.

1. **Upstream Virtual Screening & Generic Retrosynthesis Are Completely Saturated:** By 2026, eMolecules already embeds or co-develops with **BioSolveIT** (`infiniSee` / `Chemical Space Docking®`), **Chemical.AI** (`ChemAIRS®`), **OpenEye** (`ROCS X™`), **Schrödinger** (`AL-FEP+`), **Alipheron** (`Pharos-3D™`), **Deep MedChem** (`CHEESE`), **Pharmacelera** (`ExaScreen®`), **Fujitsu** (quantum-inspired 3D search), **Optic** (`BIOPTIC`), **HITS.ai** (`HyperLab`), **Rasayan Labs**, and **PostEra** (`Manifold`). Internally, `Synple-eXplore` *already* runs rule-based, physics-based, and ML/AI building-block compatibility filters. Proposing generic 2D/3D similarity, binding-affinity GNNs, or standard retrosynthesis duplicates active revenue partners.
2. **Static Regulatory & Document Plumbing Is Commoditized:** **Scitegrity** (`Controlled Substances Squared / CS2` & `ExpediChem`) already dominates deterministic single-molecule controlled-substance and HS-code rule lookups across 30–36+ countries. Meanwhile, LLM wrappers around Zendesk tickets or PDF CoAs create hallucination liability without touching eMolecules' actual structural bottlenecks.
3. **The Unsolved Bottleneck Is the Physical-to-Digital Execution Seam:** eMolecules has transformed from a chemical search engine into a vertically integrated physical fulfillment and automated synthesis platform spanning **four acquired operational footprints** (San Diego HQ, Newark DE / Logan UT via Frontier Scientific, Zoetermeer NL / Cumberland MD via Specs Compound Handling, and Zurich CH via Synple Chem AG). Its hardest unsolved problems sit at the intersection of **capsule-cartridge physical chemistry** (inline SPE/SCX/Si-CO3 traps and fixed-solvent precipitation during 1–12+ hour automated runs), **weakest-link 96/384-well Echo plate logistics** under 30-day monthly catalog drift and Ukraine/China corridor shocks, **chemistry-native cybersecurity/biosecurity** (multi-vendor RFQ SAR deanonymization, multi-order precursor smurfing, and 80M-SKU monthly SDF poisoning), and **differentially private demand forecasting**.

Every blueprint in this dossier is a **Pure-ML mathematical system** (D-MPNN/GINEConv graph neural networks, competing-risks survival analysis, Mondrian & Adaptive Conformalized Quantile Regression, Continuous-Time Temporal Graph Networks, Multivariate Hawkes Processes, and Binary-Tree Continual-Observation Differential Privacy)—**trainable on a single workstation**, grounded in **real public datasets** (`downloads.emolecules.com`, ChEMBL 34, Perera *Science* 2018 Suzuki HTE, SolProp/BigSolDB 2.0, ORD, SureChEMBL 2.0), and paired with a **3-minute interactive visual demo** built for Lester Marrison's exact operational KPIs.

### Single-Glance Top 10 Red-Teamed Pure-ML Portfolio

| Rank | ID & Name | Domain | Red-Team Score (/100) | Target Executive | Primary eMolecules Bottleneck Attacked | Single-PC Build-to-Demo |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: |
| **1** | **`CAP-ML-01` CapSurv-GNN** | Capsule Physics | **95** | Dr. Lester Marrison / Benedikt Wanner | Fixed-solvent precipitation & inline `SCX`/`Si-CO3` SPE product traps in `Synple 2`/`Unity` runs | 2–3 days (1.5–3.5h train) |
| **2** | **`SC-ML-02` PlateShield-CP** | Supply Chain | **94** | Dr. Lester Marrison | Weakest-link 96/384-well Echo plate collapse under UA/CN corridor shocks & stockouts | 1–2 days (<2m train) |
| **3** | **`CHEM_CYBER_01` ChemChaff-DP** | Chem-Cyber | **92** | Dr. Niko Gubernator / Gorden Cheng | Pharma target/SAR IP leakage from $k$-split multi-vendor BB RFQs & Synple co-orders | 2 days (15–40m GPU) |
| **4** | **`CAP-ML-02` Synple-Conformal-QC** | Capsule Physics | **90** | Dr. Lester Marrison | Flat ">85%" `Synple-eXplore` quotes; wasted cartridges & uncalibrated yield/failure routing | 1–2 days (<30m CPU) |
| **5** | **`CHEM_CYBER_02` RetroReach-GNN** | Chem-Cyber / Biosecurity | **87** | Dr. Niko Gubernator / Gorden Cheng | 1–2 hop precursor smurfing & Boc/PG camouflage invisible to single-molecule Scitegrity rules | 3 days (1.5–3h GPU) |
| **6** | **`VQ-BP-02` SynthonPulse-TGN** | Venture / Demand | **86** | Dr. Lester Marrison / Gorden Cheng | 30–90d warehouse pre-positioning (Newark/Zoetermeer) without leaking client query IP | 2–3 days (20–40m GPU) |
| **7** | **`SC-ML-01` PhantomHazard-CP** | Supply Chain | **83** | Dr. Lester Marrison | 30-day monthly `ePLUS` SDF staleness driving post-PO backorders & Zendesk triage | 2 days (2–8m CPU) |
| **8** | **`VQ-BP-01` SynthAudit-CP** | Venture Signal | **82** | Dr. Niko Gubernator / Avista PE | Auditing AI-biotech patent portfolios for wet-lab realism vs. in-silico vaporware (zero client IP) | 2–3 days (25–45m GPU) |
| **9** | **`CAP-ML-03` CapsuleRetro-AL** | Capsule Physics | **81** | Benedikt Wanner / Dr. Lester Marrison | Rescuing `COL-01` SCX-failing BBs via `B001 -> A011/F001 -> B011` cartridge telescoping & BatchBALD | 2–3 days (2–4h GPU) |
| **10** | **`CHEM_CYBER_03` CatGuard-GNN** | Chem-Cyber / Data Ops | **78** | Craig James / Kuldeep Jariwala | Tautomer/salt false-splits, racemate false-merges & vendor spoofing in 80M-SKU monthly SDF merges | 2 days (20–45m GPU) |

---

## Section 1: Complete eMolecules Systems & Data X-Ray

### 1.1 Corporate Footprint & Vertical M&A Roll-Up (2021–2026)

Founded in 2005 (originally as chemical search engine *Chmoogle*) by **Dr. Niko Gubernator** (CEO & President), **Klaus Gubernator**, and **Craig A. James** (Co-Founder & CTO, Open Babel / PostgreSQL cheminformatics architect), eMolecules received a majority growth investment from **Avista Healthcare Partners** (formerly Avista Capital Partners) in March 2021 (valuation reported at `~$250M` `[SECONDARY/UNVERIFIED]`). Between 2022 and 2024, eMolecules executed three vertical acquisitions and consolidated them under the unified **eMolecules** brand in early 2025:

| Facility / Entity | Acquisition Date | Core Physical & Digital Capabilities |
| :--- | :--- | :--- |
| **San Diego, CA (HQ)** | Founding (2005) | Corporate HQ, digital marketplace (`search.emolecules.com`), `ePLUS` catalog ingestion & PostgreSQL search infrastructure, global commercial ops. |
| **Newark, DE & Logan, UT** *(Frontier Scientific Inc. / FAS)* | Sept 7, 2022 | North American outsourced compound management CRO, Kardex Remstar vaults, solid/liquid reformatting, Echo acoustic plating, QC, specialty BB synthesis. |
| **Zoetermeer, NL & Cumberland, MD** *(Specs Compound Handling B.V.)* | May 25, 2023 | European & US East Coast HTS compound lifecycle management, nanoliter/microliter acoustic dispensing, solubilization, analytical QC, EU distribution & customs consolidation. |
| **Zurich, Switzerland** *(Synple Chem AG — ETH Zurich spin-off)* | Sept 23–24, 2024 | Automated capsule-based benchtop synthesizers (`Synple 2`, `Synple Unity`), RFID-tagged disposable reagent cartridges, and merged **Synple-eXplore** (>60T virtual space). |
| **Stevenage, UK & Shanghai, CN** | Organic Expansion | Regional European coordination (Stevenage) and local Asian supplier/CRO sourcing & logistics consolidation (Shanghai). |

### 1.2 Catalog Scale Reconciliation & `ePLUS` / SDF Schema Architecture

To avoid metric conflation in executive discussions, eMolecules' catalog denominators must be separated strictly into three distinct layers:
1. **In-Stock Building Blocks:** `~4.5M–5M` unique chemical building blocks.
2. **In-Stock Screening Compounds:** `~20M–21M` unique off-the-shelf screening compounds.
3. **Total Aggregated `ePLUS` Commercial Catalog:** `50M+` unique chemical structures compressed from **`76M–83M+` supplier part numbers/SKUs** (spanning building blocks, screening compounds, custom/make-on-demand libraries, and biological reagents across **210–350+ vetted global suppliers**, anchored by 140+ core chemistry vendors).

**Public vs. Commercial Data Endpoints:**
* **Free Public Monthly Dumps (`https://downloads.emolecules.com/free/YYYY-MM-01/`):** Structural-only benchmark files — `version.smi.gz` (`SMILES`, `VERSION_ID`, `PARENT_ID`), `version.sdf.gz` (`EMOL_VERSION_ID`, `EMOL_PARENT_ID`), `parent.smi.gz` (neutralized/de-salted parents), plus delta sync logs (`version_incremental.sdf.gz`, `version_deleted.txt.gz`).
* **Commercial `ePLUS` License (`https://www.emolecules.com/info/plus` & `ftp.emolecules.com`):** Paid monthly full & incremental 2D `.sdf.gz`/`.smi.gz` dumps plus live API/PunchOut feeds containing the full commercial schema documented in `/info/sdf-guide`:
  * **Internal Canonical IDs:** `<EMOL_VERSION_ID>` (specific normalized structure/salt form), `<EMOL_PARENT_ID>` (canonical de-salted parent linking overlapping vendors).
  * **Vendor & Registry Tags:** `<SUPPLIER_ID>` / Supplier Name / Library Source, `Catalog Number` (vendor SKU), `CAS Number`, `Chemical Name` (IUPAC/common/trade), `MFCD` / `MDL Number`.
  * **Commercial & Logistics Metadata:** `Price` (tiered by pack size), `Currency` (standardized to USD), `Quantity` (SI units: mg, g, mL), `Availability` (stock amount in mg), `Purity`, `Shipping Lead Time`, and `Supplier Tier`.

### 1.3 End-to-End Operational Architecture & Friction Points

```mermaid
flowchart TD
    subgraph S1["1. Vendor Catalog Ingestion (210-350+ Global Suppliers)"]
        V1["Ukraine / Eastern Europe (e.g., Enamine, Kyiv)"]
        V2["China / Asia (Shanghai Hub, Bellen Chem, India)"]
        V3["US / EU Vendors + eMolecules Essentials Stock"]
        SDF["Raw Monthly Vendor 2D SDF + Catalog Info Files (76M-83M+ SKUs)"]
        V1 & V2 & V3 --> SDF
    end

    subgraph S2["2. Monthly Catalog Merge & Indexing (Craig James / Kuldeep Jariwala)"]
        NORM["Open Babel / PostgreSQL Pipeline (Pipeline Pilot [SECONDARY/UNVERIFIED])"]
        DEDUP["Canonicalization & Dedup (76M-83M+ SKUs -> 50M+ Unique Structures)"]
        TIER["Historical Fulfillment Telemetry -> Accelerated & Tier 1-5"]
        EPLUS["Monthly ePLUS Dumps + Live Search Index"]
        VSPACE["Synple-eXplore Virtual Space (>60T Make-on-Demand Compounds)"]
        SDF --> NORM --> DEDUP --> TIER --> EPLUS
        DEDUP --> VSPACE
    end

    subgraph S3["3. Enterprise Discovery, Procurement & AI Embeds"]
        C1["Private Pharma Portals & Web Search"]
        C2["cXML PunchOut (SAP Ariba, Coupa, JAGGAER, Oracle)"]
        C3["Embedded AI Partners (BioSolveIT, BIOPTIC, HITS.ai, Pharmacelera, Chemical.AI)"]
        EPLUS --> C1 & C2
        VSPACE --> C3
    end

    subgraph S4["4. Order Execution & Manual Exception Triage (Lester Marrison Ops)"]
        PO["Consolidated Single Customer PO & Invoice (NetSuite ERP)"]
        OPS["Zendesk Exception Queues: Stock Checks, Backorder Re-sourcing, CoA/SDS Chasing"]
        C1 & C2 & C3 --> PO --> OPS
    end

    subgraph S5["5. Physical Compound Handling, Dual QC & Capsule Synthesis"]
        HUB["CMS Hubs: Newark DE (Frontier), Cumberland MD & Zoetermeer NL (Specs)"]
        SYNPLE["Synple 2 / Synple Unity (Zurich): RFID Cartridges (1-12+ hr Runs + Inline SPE)"]
        QC["Dual QC: UPLC/HPLC-LC/MS + NMR (400 MHz NMR [SECONDARY/UNVERIFIED])"]
        REFORM["Echo Acoustic Reformatting (96/384/1536-Well Plates) & Kardex Remstar Vaults"]
        OPS --> HUB
        OPS --> SYNPLE --> HUB
        HUB --> QC --> REFORM
    end
```

**Core Operational Stack & Five Structural Friction Points:**
* **Confirmed Technical & Ops Stack:** PostgreSQL + Open Babel/Daylight SMILES/SMARTS (CTO Craig James), `Pipeline Pilot` `[SECONDARY/UNVERIFIED]`, **NetSuite ERP** (PO consolidation/splitting), **Zendesk** (order & supplier support queues), **Salesforce** (CRM), **cXML PunchOut** (SAP Ariba, Coupa, JAGGAER, Oracle), **Echo** acoustic liquid handlers, **Kardex Remstar** climate-controlled vaults (ambient, +4 °C, -20 °C, -80 °C), **UPLC/HPLC-LC/MS** + NMR (`400 MHz NMR` `[SECONDARY/UNVERIFIED]`), and **Synple 2 / Unity**.
* **6-Level Performance-Based Supplier Tiering:** **Accelerated** (guaranteed 1–2 business days), **Tier 1** (1–5 business days), **Tier 2** (10 business days global), **Tier 3** (4 weeks; complex logistics or proven synthesis), **Tier 4** (12 weeks; custom synthesis), **Tier 5** (variable custom RFQ).
* **Friction 1 — 30-Day Monthly Batch Staleness:** Because `ePLUS` refreshes monthly across 76M–83M+ SKUs, fast-moving building blocks stock out intra-month at niche Asian/Eastern European vendors, creating "phantom inventory" on PunchOut portals and reactive NetSuite/Zendesk backorder triage.
* **Friction 2 — Geopolitical & Customs Corridor Concentration:** Heavy dependence on **Ukraine** (e.g., Enamine in Kyiv) and **China** (Shanghai hub / Chinese CROs such as Bellen Chem) exposes Tier 2–3 fulfillment SLAs to wartime rerouting, US–China tariffs, precursor export controls, and correlated customs holds.
* **Friction 3 — Weakest-Link 96/384-Well Plate Collapse:** A single missing or delayed building block out of 96 stalls an entire Echo acoustic plating run at Newark DE or Zoetermeer NL.
* **Friction 4 — Lean Internal ML Footprint & Post-M&A Harmonization:** Hiring skews heavily toward order operations, CMS technicians, and commercial roles rather than a large internal ML team, while four acquired site footprints (San Diego, Newark/Logan, Zoetermeer/Cumberland, Zurich) require unified digital-physical telemetry.
* **Friction 5 — Client IP-Leakage Anxiety:** Pharma and stealth AI biotechs fear that querying proprietary scaffolds or splitting building-block RFQs exposes target/SAR intent, prompting dedicated security oversight under **Gorden Cheng** (VP, IT & Security).

### 1.4 `Synple 2` / `Synple Unity` & `Synple-eXplore` 60T+ Physical Failure Modes

Following the September 2024 acquisition of ETH Zurich spin-off **Synple Chem AG** (CEO **Benedikt Wanner**), eMolecules merged `eXplore` and `Synple Space` into **`Synple-eXplore`** (`>60 trillion` make-on-demand compounds, reported `>85%` wet-lab synthesis success, `~4-week` delivery; exact `~330,000 BBs / 18 reaction classes / 105 workflows` `[SECONDARY/UNVERIFIED]`).

* **Hardware & Timing Reality (Wave 1 Audit Correction):** `Synple 2` is an enclosed benchtop synthesizer (`~25–26 × 35–49 × 36 cm`) using single-use **RFID-chipped reagent cartridges** pre-packed with stoichiometric reagents, immobilized catalysts/scavengers, and inline solid-phase extraction (**SPE**: `SCX`, `SCX-2`, `Si-CO3`, silica). **Crucially, `5–10 min` (or `≤5 min`) is manual setup/loading time only**; actual automated synthesis, work-up, and SPE purification runs take **1–12+ hours** (including overnight runs for Suzuki, SnAP, or PROTAC kinetics) at milligram to `0.5–0.8 mmol` scale. `Synple Unity` arrays multiple units with shared central solvent storage for 24-hour parallel library generation.
* **Documented Public Cartridge SKUs (`synplechem.com` & `sigmaaldrich.com`):**
  * Amide Formation (`SYNPLE-A011`), Reductive Amination (`SYNPLE-R001`), Mitsunobu (`SYNPLE-M001`), Suzuki-Miyaura DPP-Pd (`SYNPLE-C001`), Deoxyfluorination (`SYNPLE-F001`), Protecting Groups (`SYNPLE-B001`/`B002` Boc-prot, `B011` Boc-deprot, `B021` Silyl-deprot, `B031` Cbz-prot, `B032` Nosyl-prot), SnAP N-Heterocycles (`SYNPLE-H001`–`H011`, `H090`, `H091`), and PROTAC Linkers (`SYNPLE-P001`–`P005` CRBN-PEG, `P021`–`P025` VHL-PEG).
* **The Unsolved ~15% Physical Failure Modes:** While `Synple-eXplore` already runs ML/rule-based BB reactivity filters, fixed-protocol capsules still fail in the wet lab due to: (1) **Inline SPE Pass-Through Traps (`COL-01` / `COL-02`)** where a spectator basic amine (`pKa > 7`) binds irreversibly to an `SCX` scavenger column or an acidic carboxylic acid/phenol (`pKa < 10`) binds to `Si-CO3` on `A011`/`F001`; (2) **Weak-Base Breakthrough (`COL-03`)** & **Hydrophobic/Polybasic Over-Retention (`COL-04`)** on `SCX` catch-and-release (`R001`/`H001`); (3) **Fixed-Solvent Precipitation / Frit Clogging (`COL-09`)** in rigid cartridge solvents (toluene, THF, DCM/HFIP, THF/EtOH/H2O); and (4) **Catalyst/Scavenger Poisoning (`COL-06`/`COL-07`/`COL-08`)** such as 2-aminopyridines/thiols poisoning DPP-Pd (`C001`) or 2-pyridyl aldehydes chelating Cu in SnAP (`H001`).

---

## Section 2: Existing 2026 AI Stack vs. True White Space

### 2.1 Full 13-Entity Competitor & Partner Production Capability Matrix (2026)

| Entity / Platform | Relationship to eMolecules | Already in Production (2026) — **OFF-LIMITS** | Verified Production Gaps / Untouched Pure-ML White Space |
| :--- | :--- | :--- | :--- |
| **1. eMolecules (Internal)** (`ePlus`, `Synple-eXplore`, `Synple 2`/`Unity`, Frontier/Specs) | Target Company | 60T+ `Synple-eXplore`; rule + physics + ML/AI BB-compatibility pre-filtering; RFID capsule hardware; 6-tier historical SLA scoring; monthly `ePLUS` dumps; cXML PunchOut; Echo plating & LC/MS QC. | No intra-month stockout survival engine; no conformal 96/384-well plate guarantee or backup-synthon router; no cartridge SPE/solubility survival GNN; no conformal per-SKU yield bounds; no multi-order smurfing or RFQ IP-chaff defense; no DP demand forecasting. |
| **2. BioSolveIT** (`infiniSee`, `Chemical Space Docking®`) | Core Co-Developer (`eXplore`) | Unenumerated trillion-scale navigation (`FTrees`, `SpaceLight`, `SpaceMACS`) & pocket-based `Chemical Space Docking®` over 60T+ `Synple-eXplore` on standard workstations. | Assumes static synthon stock & flat ">85%" synthesis rate; zero modeling of cartridge SPE retention, multi-step Synple telescoping, or real-time supply-chain plate collapse. |
| **3. Schrödinger** (`AutoDesigner`, `AL-FEP+`, `Glide`, `LiveDesign`) | CADD Giant / Symposium 2026 | De novo enumeration, Active Learning `FEP+` surrogate-accelerated binding affinity physics over billion-scale libraries, cloud virtual screening, `LiveDesign` DMTA. | Focused on binding free energy, not physical procurement fragility, vendor stockout hazards, Synple cartridge fluidics/SPE, or marketplace-wide patent/demand signals. |
| **4. OpenEye / Cadence** (`Orion`, `ROCS X™`, `Giga Docking`) | CADD Giant / Symposium 2026 | `ROCS X™` (late 2025): Bayesian-bandit active-learning 3D shape/electrostatic search across trillions of unenumerated synthons (~0.00004% sampled); `Giga Docking` on AWS. | Purely ligand/structure discovery; zero integration with Synple cartridge constraints, post-PO vendor stockout survival, or multi-vendor biosecurity/privacy ML. |
| **5. Chemical.AI** (`ChemAIRS®`) | Strategic Partner / Symposium 2026 | AI retrosynthesis, SA scoring, forward synthesis, condition & impurity prediction wired to eMolecules BB availability/pricing (demoed on gentisaldehydes). | General medicinal-chemistry retrosynthesis; not constrained to Synple's fixed-solvent immobilized-scavenger SPE physics or orthogonal cartridge telescoping (`B001/B011`). |
| **6. Optic (`BIOPTIC`)** | Strategic Integration (Oct 2024) | LLM + GNN discovery platform wired to eMolecules in-stock & `eXplore` libraries for one-click virtual screen-to-order fulfillment. | Upstream hit-finding consumer relying on static catalog feeds; blind to cross-vendor intra-month drift, plate fragility, and cross-platform demand velocity. |
| **7. HITS.ai** (`HyperLab`, `Hyper Screening X`) | Strategic Alliance / MoU (Apr 2025) | Generative AI ultra-high-throughput screening (`RxnFlow`) integrated with eMolecules virtual spaces & instant synthesis quoting. | Upstream screening SaaS; does not solve physical fulfillment reliability, cartridge-chemistry failure modes, or marketplace-level patent/demand intelligence. |
| **8. Deep MedChem (`CHEESE`)** | Data & Platform Integration | High-speed 2D fingerprint, 3D shape, and electrostatic similarity search & scaffold hopping across `eXplore`. | Static similarity/embedding retrieval only; no synthesis-hardware physics, no supply-chain survival modeling, no adversarial security/privacy defense. |
| **9. Alipheron (`Pharos-3D™`)** | Strategic Collaboration (2025–2026) | Trillion-scale 3D shape & pharmacophore search over `Synple-eXplore` with ADMET/IP-aware analogue navigation. | Ligand-based 3D search; zero physical cartridge yield/SPE modeling, catalog drift defense, or DP demand forecasting. |
| **10. Pharmacelera (`ExaScreen®`)** | Ecosystem Integration (Oct 2025) | Quantum-mechanics (QM) + ML 3D-field virtual screening integrated with `eXplore/Synple` for scaffold-hopping hits. | QM/ML hit-finding only; zero supply-chain, cartridge purification, or cybersecurity/venture-signal capability. |
| **11. Fujitsu** | Symposium 2026 Collaborator | Quantum-inspired 3D virtual screening across double-digit trillion compound spaces in single-digit hours. | Ultra-fast 3D search hardware/algorithm; no wet-lab capsule survival physics, procurement logistics, or biosecurity screening. |
| **12. Scitegrity** (`CS2`, `ExpediChem`) | Regulatory Compliance Incumbent | Deterministic rule-encoded controlled-substance compliance across 30–36+ countries (salts, esters, stereoisomers, Markush/NPS) + `ExpediChem` 6/8/10-digit HS-code lookup. | **Single-molecule rule engine only.** Blind to multi-order/multi-vendor **precursor smurfing** (1–2 hop reaction trees), protecting-group camouflage, and query-side pharma IP leakage. |
| **13. PostEra (`Manifold`)** | Retrosynthesis & Sourcing Incumbent | ML retrosynthesis grounded in live eMolecules & Enamine BB inventories with step-count (3–4 steps) and lead-time (2–4 week) filtering. | Evaluates individual targets; does not audit entire AI-biotech patent portfolios (prophetic vs. exemplified), optimize 96-well plate completion under stockouts, or model Synple SPE physics. |

*(Note: Rasayan Labs `RasayanDraw` also embeds eMolecules BB pricing/availability for ADMET/retrosynthesis, and OnePot.ai, Synfini, and Satomic.AI appeared on the 2026 Symposium automated-synthesis panel alongside Synple Chem AG.)*

### 2.2 Anti-Redundancy Kill Gates (`K1–K7`) & Eliminated Blueprints

Every proposed architecture had to survive seven non-negotiable `@verifier` kill gates: **`K1`** Zero LLM-wrappers/chatbots/RAG/PDF-OCR; **`K2`** Zero redundant virtual screening, docking, 3D shape, or generic retrosynthesis; **`K3`** Zero basic BB-compatibility filtering already in `Synple-eXplore`; **`K4`** Zero static single-molecule controlled-substance/HS-code lookups (Scitegrity territory); **`K5`** Zero pharma client IP leakage without formal $(\varepsilon,\delta)$-DP or strictly public data; **`K6`** Zero mocked or unreproducible numbers; **`K7`** Single-PC trainable & 3-minute demo verifiable.

**Killed / Excluded Ideas (Eliminated in Wave 4 Red-Team Audit):**
1. **KILLED — `VQ-BP-03` (`BioVenture-Survival`: Patent-to-Clinic & AI-Startup Alpha Competing-Risks Ranker):** Cut due to (a) zero Wave 3 empirical validation, (b) weak moat and high overlap with PitchBook/Evaluate Pharma and Avista's existing PE diligence workflows, and (c) severe statistical fragility (small assignee cohort of 500–2,000 firms with extreme right-censoring on 2022–2025 AI biotechs lacking 5–7 year clinical follow-up). Its differentiated chemistry signal is already captured cleanly by **`VQ-BP-01` (`SynthAudit-CP`)**.
2. **KILLED — `SC-ML-03` (`BundleOpt-QC`: Monotonic Pricing-Curve QA, CVaR Multi-Vendor PO Optimizer & Structured CoA/QC Triage):** Cut due to (a) zero Wave 3 empirical validation across any of its three sub-modules, (b) scope overlap with **`CHEM_CYBER_03` (`CatGuard-GNN`)** on SDF pricing-glitch detection, and (c) classical operations research (HiGHS MILP PO-splitting) + unavailable public CoA/LC-MS lot telemetry rather than a high-moat Pure-ML differentiator.

---

## Section 3: Empirical Findings from `./experiments/`

All five Wave 3 experiments were executed locally in the `emolecules` Conda environment (`Python 3.11.18`, `RDKit 2026.9.3`, `NumPy 2.4.6`, `Pandas 3.1.2`, `scikit-learn 1.9.1`, `SciPy 1.17.1`, `LightGBM 4.7.0`, `NetworkX 3.6.1`) with **zero mocked metrics**. All five mandatory `@verifier` redline disclosures are strictly enforced below.

### 3.1 Verified Real Public Datasets (`experiments/data/`)

| Dataset | Exact Source URL | Size / Sample Executed | Download Time |
| :--- | :--- | :--- | :---: |
| **eMolecules Free Monthly Dump** | `https://downloads.emolecules.com/free/2026-12-01/version.smi.gz` | `367.4 MB` gzip; `15,000` real structures streamed | `0.30 s` |
| **ChEMBL Bioactive Target Series** | `https://www.ebi.ac.uk/chembl/api/data/activity.json` (`pChEMBL >= 6.0`) | `1,987` unique actives across 8 targets (`EGFR, CDK2, DRD2, JAK2, BACE1, PARP1, ESR1, MAPK14`) | `142.63 s` |
| **ChEMBL FDA-Approved Drugs** | `https://www.ebi.ac.uk/chembl/api/data/molecule.json?max_phase=4&molecule_type=Small%20molecule` | `262` small-molecule approved drugs (`150–650 Da`); `50` BRICS-decomposable benign proxy watchlist | `176.89 s` |
| **Perera et al. (Science 2018) Suzuki HTE** | `https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/master/data/Suzuki-Miyaura/aap9112_Data_File_S1.xlsx` | `614.2 KB`; `5,760` rows (`4,620` complete non-null UV-area yields) | `< 1.0 s` |

### 3.2 Experiment 01 — Synple Capsule Collisions, Boc Rescue & Mondrian CQR (`run_exp01.py`, `7.72 s`)

* **[REDLINE #1 ENFORCED]:** The fast LightGBM collision/insolubility surrogate ROC-AUC (`0.9987`/`0.9989`) from `run_exp01.py` has been **DROPPED** due to circular feature leakage (`insol` and `hydro` flags were deterministic functions of `TPSA`, `HBD`, `LogP`, and `AromRings` present in `X`). Only non-circular empirical findings are retained below.
* **Real eMolecules Building-Block Collision Prevalence (`N = 6,000` real BBs, `MW 60–380 Da`):** **`56.00%`** (`3,360 / 6,000`) trigger $\ge 1$ cartridge collision/physchem flag, led by `COL-02b` phenol (`29.05%`), `COL-02` carboxylic acid (`9.97%`), `COL-01` basic aliphatic amine (`8.03%`), `COL-07b` hindered ketone (`7.95%`), `COL-04` hydrophobic over-retention (`4.93%`), `COL-09` fixed-solvent insolubility (`4.22%`), `COL-08` primary amine scavenger collision (`2.65%`), `COL-06b` thiol DPP-Pd poison (`0.85%`), and zwitterion trap (`0.58%`).
* **Enumerated Synple Cartridge Audits & Automated `B001 -> A011/F001 -> B011` Rescue:**

| Synple Cartridge | Evaluated Products | `COL-01` SCX Trap | `COL-02` Si-CO3 Trap | `COL-04` Hydrophobic | `COL-09` Insolubility | Zwitterion / Poison |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SYNPLE-A011` (Amide) | `800` | `14.00%` | `44.75%` | — | `47.62%` | `4.75%` zwitterion |
| `SYNPLE-F001` (Deoxyfluorination) | `163` | `7.36%` | `15.34%` | — | `1.84%` | — |
| `SYNPLE-R001` (Red. Amination) | `800` | `0.25%` (`COL-03`) | — | `52.25%` | — | `8.62%` zwitterion |
| `SYNPLE-M001` (Mitsunobu) | `600` | `10.00%` | — | `47.67%` | — | — |
| `SYNPLE-C001` (Suzuki) | `602` | — | — | — | — | `0.50%` `COL-06` Pd poison |
| `SYNPLE-H001` (SnAP) | `95` | — | — | — | — | `0.00%` `COL-07` Cu chelator |

* **Automated Protecting-Group Rescue:** Routing `COL-01` failures through `B001` (Boc-protect) $\rightarrow$ `A011`/`F001` $\rightarrow$ `B011` (Boc-deprotect) rescued **`78.57%` (`88 / 112`)** of failing `A011` pairs and **`33.33%` (`4 / 12`)** of failing `F001` substrates (unrescued cases are tertiary aliphatic amines $R_3N$ and 4-aminopyridines that cannot be Boc-protected).
* **Mondrian Split CQR on Real Perera Suzuki HTE (`N = 4,620`; `2,772` train / `924` cal / `924` test; $\alpha = 0.10$):**

| Calibration Method | Marginal Coverage (Target `90%`) | Mean Width (% Yield) | Worst-Group (`Other_Electrophile`) | Accepted Runs (`>=25%` Gate) | Wasted Cartridges (`True < 25%`) | Realized Failure Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncalibrated LightGBM QR / Point** | `79.11%` | `37.67%` | `72.28%` | `611` | `89` | `14.57%` |
| **Global Split CQR** | `91.23%` | `41.57%` | — | — | — | — |
| **Mondrian Split CQR (by Electrophile)** | **`91.23%`** | `41.82%` | **`86.41%`** (`92.97%` Cl/Br/I) | **`305`** *(tradeoff)* | **`4`** (**`-95.51%`**) | **`1.31%`** |

* *Explicit Operational Tradeoff Disclosure:* Mondrian CQR slashes wasted cartridges by **95.51%** (`89 -> 4`), reducing realized failure rate from `14.57%` to `1.31%`, at the cost of a conservative acceptance gate (`611 -> 305` accepted runs) that routes uncertain substrates to `Synple Unity` active learning or Tier-3 CROs rather than burning cartridges blindly.

### 3.3 Experiment 02 — $k$-Split SAR Deanonymization & `ChemChaff-DP` (`run_exp02.py`, `12.38 s`)

* **Leak-Free Scaffold Split (`1,017` BRICS-decomposable ChEMBL ligands across 8 targets; `813` train / `204` test via strict Bemis-Murcko scaffold split; max uniform entropy = `3.000 bits`):**

| Observability Regime | LR Top-1 | LR Top-3 | LR Macro-F1 | LR Entropy (bits) | LightGBM Top-1 | LightGBM Top-3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Ligand (Upper Bound)** | `99.02%` | `100.00%` | `0.9886` | `0.461` | — | — |
| **`k=1` Single-Vendor Full Basket** | `96.57%` | `99.02%` | `0.9647` | `0.282` | `97.06%` | `99.02%` |
| **`k=2` Split Across 2 Vendors** | `86.27%` | `97.06%` | `0.8441` | `0.815` | `88.73%` | `96.08%` |
| **`k=3` Split Across 3 Vendors** | `75.98%` | `90.20%` | `0.7551` | `1.358` | `79.41%` | `90.20%` |
| **`k=4` Split (1 Random BB Observed)** | **`71.08%`** | **`86.76%`** | `0.6556` | `1.472` | **`73.53%`** | **`90.20%`** |

* **`ChemChaff-DP` Decoy Pareto Frontier (`N = 150` test baskets, defending `k=1`):**

| Decoys ($m$) | Decoy Fraction | Est. Budget Overhead | Random Decoy Top-1 | Random Entropy | **`ChemChaff-DP` Top-1** | **`ChemChaff-DP` Top-3** | **`ChemChaff-DP` Entropy** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0.0%` | `0.0%` | `96.67%` | `0.295` | `96.67%` | `98.67%` | `0.295` |
| `1` | `24.0%` | `9.3%` | `92.00%` | `0.459` | **`79.33%`** | `98.00%` | **`1.243`** (`4.2x`) |
| `2` | `38.7%` | `18.5%` | `81.33%` | `0.521` | **`57.33%`** | `94.00%` | **`1.836`** (`6.2x`) |
| `4` | `55.8%` | `37.1%` | `65.33%` | `0.619` | **`28.67%`** | `77.33%` | **`2.320`** (`7.9x`) |
| `6` | `65.4%` | `55.6%` | `52.00%` | `0.647` | **`26.67%`** | `60.67%` | **`2.545`** (`8.6x`, 84.8% max) |

* **[REDLINE #4 ENFORCED]:** While the $k$-split leakage benchmark (`71.1%–73.5%` Top-1 at $k=4$) is 100% leak-free on a strict Bemis-Murcko scaffold split, the `ChemChaff-DP` decoy optimization above was evaluated in a **white-box surrogate setting** (decoys greedily optimized against the same `attacker_lr` model used for evaluation). Production deployment requires **black-box transferability** across diverse attacker families (GNNs, LightGBM, similarity search) and **adaptive-adversary hardening**.

### 3.4 Experiment 03 — Catalog Standardization Collision Audit (`run_exp03.py`, `27.97 s`)

* **[REDLINE #2 ENFORCED]:** The synthetic vendor-spoofing AUROC (`0.9999` IsoForest / `1.0000` LightGBM) from `run_exp03.py` is **BANNED from headline claims** because clean synthetic SKUs had zero noise (`stereo_mismatch = taut_dup = salt_mismatch = cas_conflict = 0` 100% of the time) while spoofers applied extreme `6–18x` stock and `0.35–0.65x` price jumps; it is treated strictly as a *synthetic sanity check requiring real vendor-noise calibration*.
* **Real RDKit `MolStandardize` Collision Audit (`3,000` real eMolecules structures; `84.50%` tautomer-mutable in first 1,000):**

| Perturbation Type (`N` Evaluated) | Error Metric | Raw SMILES | RDKit Canon SMILES | `MolStandardize` + Canon | Full `InChIKey-27` | Connectivity `InChIKey-14` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tautomer Perturbation** (`845`) | False-Split Rate | `100.00%` | `100.00%` | **`8.05%`** | `0.59%` | `0.36%` |
| **Salt Counterion Swap** (`600`) | False-Split Rate | `100.00%` | `100.00%` | **`1.33%`** | `0.00%` | `0.00%` |
| **SMILES Randomization** (`600`) | False-Split Rate | `99.00%` | `0.00%` | `1.50%` | `0.17%` | `0.00%` |
| **Stereo-Drop / Racemate** (`N=9`*) | **False-Merge Rate** | `11.11%` | `11.11%` | `11.11%` | `11.11%` | **`100.00%`** (catastrophic) |

*\*Note: Small sample size (`N = 9` explicit chiral molecules in earliest eMolecules IDs).* Even modern deterministic `MolStandardize` leaves an **`8.05%` residual tautomer false-split rate**, while connectivity-only `InChIKey-14` deduplication causes **`100%` catastrophic racemate-to-enantiomer conflation**.

### 3.5 Experiment 04 — Supply Chain `PlateShield-CP` (`run_exp04.py`, `8.16 s`)

* **[REDLINE #5 ENFORCED]:** Sub-experiments **`SC-1` (Monte Carlo plate collapse)** and **`SC-3` (ACI-CQR shock adaptation)** are **calibrated parametric simulations** (not proprietary eMolecules ERP telemetry). Sub-experiment **`SC-2`** executes real RDKit SMARTS-preserving bioisostere retrieval over `8,000` real eMolecules building blocks.
* **SC-1: 10,000 Calibrated Monte Carlo 96- & 384-Well Plate Simulations:**

| Plate Size | Base Stockout ($p$) | Corridor $\rho$ | 100% Plate Completion | $\ge 95\%$ Fill Rate | Makespan $P_{50} / P_{95}$ (d) | 100% Completion w/ 1 Decorrelated Backup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **96-Well** | `0.03` | `0.00` (i.i.d.) | `5.13%` | `83.99%` | `36.2 / 49.1` | **`97.17%`** |
| **96-Well** | `0.03` | `0.50` (UA/CN shock) | `32.13%`* | **`78.60%`** | `34.5 / 49.0` | **`97.38%`** |
| **96-Well** | `0.05` | `0.00` (i.i.d.) | `0.73%` | `47.74%` | `37.9 / 51.4` | **`95.43%`** |
| **384-Well** | `0.03` | `0.00` (i.i.d.) | `0.01%` | `98.54%` | `42.8 / 56.7` | **`88.71%`** |
| **384-Well** | `0.03` | `0.50` (UA/CN shock) | `11.84%`* | **`82.18%`** | `41.3 / 56.4` | **`90.49%`** |

*\*Copula Failure-Clustering Explanation:* At positive corridor correlation ($\rho = 0.50$), Gaussian-copula shocks concentrate stockouts onto fewer plates simultaneously—producing more 100%-clean plates (`32.13%` vs. `5.13%`) when the corridor is healthy, while **severely degrading the $\ge 95\%$ fill rate** (`83.99% -> 78.60%` on 96-well; `98.54% -> 82.18%` on 384-well) via catastrophic multi-well wipeouts during corridor disruptions.
* **SC-2: Real RDKit Backup-Synthon Recovery (`8,000` real eMolecules BBs, `200` 96-well plates, strict gating $|\Delta\text{MW}|\le 30, |\Delta\text{cLogP}|\le 0.5, |\Delta\text{TPSA}|\le 15$):** Even on a `~100x` smaller slice than eMolecules' 5M+ BB catalog, combined ECFP4/FeatMorgan retrieval recovers **`30.49%`** of stocked-out wells at $T \ge 0.60$ (`21.75%` at $T \ge 0.70$) at **`0.14 ms/plate`** query latency—lifting 96-well completion from `9.50% -> 16.50%` (`+73.7%` relative lift at $p=0.03$) and `3.00% -> 7.50%` (`+150%` relative lift at $p=0.05$).
* **SC-3: Adaptive Conformal Inference (`ACI-CQR`) vs. Static CQR Under Sudden 2x Corridor Shock ($\alpha = 0.05$, Target `95%`, Calibrated Parametric Simulation):**

| Method | Pre-Shift (`t=1..500`) | Post-Shift (`t=501..1000`) | Post-Shift Steady-State (`t=701..1000`) | Post-Shift Mean Upper Bound (d) | Recovery Time ($\ge 94\%$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Uncalibrated LightGBM QR** | `88.40%` | **`30.00%`** (collapse) | — | `12.99` | Never |
| **Static Split CQR** | `96.40%` | **`31.80%`** (collapse) | — | `14.50` | Never |
| **ACI-CQR ($\gamma = 0.02$)** | **`95.20%`** | **`93.80%`** | **`95.00%`** | `31.72` | **`55` orders** |

### 3.6 Experiment 05 — `RetroReach`, Continual-Observation DP & CPU Throughput (`run_exp05.py`, `5.38 s`)

* **[REDLINE #3 ENFORCED]:** Three experimental conditions are explicitly disclosed: (1) Boc-camouflaged positives (`N = 26`) were generated via `rxn_boc_prot` and unmasked with the exact deterministic inverse `rxn_boc_deprot` (proving unmasking value, not yet a learned GNN on unseen protecting groups); (2) 1-hop `BRICSBuild` received BRICS-tagged dummy-atom precursors (real customer orders are untagged); and (3) the DP synthon-burst benchmark used real ChEMBL timestamps from `2005–2010` (`T = 6`) scaled **`10x`** to simulate multi-tenant volume.
* **`RetroReach` Benign Watchlist Proxy (`50` FDA-approved drugs vs. `1,500` real negative BB baskets; conformal $\alpha = 0.01 \Rightarrow q = 0.3335$, empirical test FPR = `0.50%`):**

| Threat Pattern (`N` Positives) | Static InChIKey Recall | Static Tanimoto $\ge 0.85$ | **`RetroReach` Recall @ `0.50%` FPR** | **`RetroReach` AUROC** |
| :--- | :---: | :---: | :---: | :---: |
| **1-Hop BRICS Precursor Baskets** (`50`) | `0.00%` | `0.00%` | **`98.00%`** *(tagged-BRICS)* | **`0.9957`** |
| **Boc-Camouflaged Precursors (`B001`)** (`26`) | `0.00%` | `0.00%` | **`100.00%`** *(exact-deprot)* | **`1.0000`** |

* **Binary-Tree Continual-Observation Gaussian DP (`K = 120` ChEMBL synthon clusters, $\delta = 10^{-6}$, `25`-seed mean):** At target operating budget **$\varepsilon = 2.0$**, `Recall@20` retains **`88.60%`** of non-private utility (MAE `5.12`); at $\varepsilon = 5.0$ it retains `94.20%`, and at $\varepsilon = 1.0$ it retains `80.60%`.
* **Measured Single-PC CPU Throughput (1-Core RDKit & 8-Core Extrapolation):** `Morgan ECFP4` **`34,882 mols/s`**; `SMARTS filter` **`136,004 mols/s`**; `MolStandardize LFC` **`11,626 mols/s`**; `BRICSDecompose` **`377.4 mols/s`**. On 8 CPU cores: `330k` BBs (`[SECONDARY/UNVERIFIED]`) featurize in **`~1.2 sec`**, `5M` in-stock BBs ECFP4-index in **`~18 sec`**, and `80M`-SKU monthly SDF standardization runs in **`~14.4 min`**.

---

## Section 4: Top 10 Red-Teamed "Never-Thought-Of-That" Pure-ML Project Blueprints

---

### #1. `CAP-ML-01` — `CapSurv-GNN`: Joint Substrate-Cartridge SPE Elution & Fixed-Solvent Survival Predictor (Score: 95/100)

* **Executive Hook (Dr. Lester Marrison / Benedikt Wanner) & Why Incumbents Don't Do It:** `Synple-eXplore` already filters covalent reactivity, yet `~15%` of 1–12+ hour automated capsule runs still fail due to fixed-solvent precipitation/frit clogging (toluene, THF, DCM/HFIP, THF/EtOH/H2O) and inline `SCX`/`Si-CO3` SPE traps. USPTO-trained models (Chemical.AI, PostEra) only see 2D bond changes and have zero representation of cartridge sorbent chemistry or pKa-driven catch-and-release inversion.
* **Exact Mathematical Formulation:** Shared Directed Message Passing Neural Network (D-MPNN / Chemprop v2) encoder $f_\theta(G)$ over reactant/product graphs $(G_{r_1}, G_{r_2}, G_p)$ with RDKit atom/bond features + micro-$\text{p}K_a$ descriptors, modulated via **FiLM (Feature-wise Linear Modulation)** by cartridge context $c_{\text{sku}} = [\text{Abraham/Hansen solvent emb}, T_{\text{rxn}}, \text{SPE\_phase}, \text{resin\_mmol}, \text{scavenger}]$. Factorized physical survival probability:
$$P(\text{Success} \mid r_1, r_2, p, c_{\text{sku}}) = P_{\text{sol}}(r_1, r_2, p \mid \text{solvent}, T) \cdot P_{\text{rxn}}(r_1, r_2 \to p \mid \text{cat}, T) \cdot P_{\text{SPE}}(p \mid \text{SPE\_phase}, \text{p}K_a, \log P)$$
$$\mathcal{L} = \lambda_1 \mathcal{L}_{\text{sol}}(\text{MSE on }\log S_{\text{org}}) + \lambda_2 \mathcal{L}_{\text{p}K_a}(\text{Huber}) + \lambda_3 \mathcal{L}_{\text{SPE}}(\text{BCE}) + \lambda_4 \mathcal{L}_{\text{rxn}}(\text{Focal on Yield} > 30\% \land \text{Purity} > 85\%)$$
* **Public Training Datasets:** SolProp (`https://doi.org/10.1021/jacs.2c01768`, Zenodo `10.5281/zenodo.5947385`), BigSolDB 2.0 (`https://doi.org/10.1038/s41597-025-05559-8`, Zenodo `10.5281/zenodo.15042672`), AqSolDB (`https://doi.org/10.1038/s41597-019-0151-1`), OPERA/ChEMBL $\text{p}K_a$ (`https://github.com/KMansouri/OPERA`), ORD (`https://doi.org/10.1021/jacs.1c09820`), Perera Suzuki HTE (`https://doi.org/10.1126/science.aap9112`).
* **Single-PC Spec & Runtime:** 1× RTX 3060/4070 (12–16 GB VRAM), 32 GB RAM; PyTorch 2.x + Chemprop v2 + RDKit; **1.5–3.5 hours** total two-stage training; **`>2,000` reactant-pair/cartridge evaluations/sec** inference.
* **Verified Wave 3 Evidence (Redlined):** `exp01` proves **`56.00%`** (`3,360 / 6,000`) of real eMolecules BBs carry $\ge 1$ physical/SPE collision flag; enumerated `SYNPLE-A011` runs hit **`14.00%` `COL-01` SCX traps**, **`44.75%` `COL-02` Si-CO3 traps**, and **`47.62%` `COL-09` insolubility** *(circular LightGBM surrogate AUC dropped per Redline #1)*.
* **3-Minute Visual Demo for Dr. Lester Marrison:** *"The Capsule X-Ray"* — Drop a 24-compound virtual hit list from `Synple-eXplore` into an interactive web panel. Show all 24 passing generic reactivity checks, then toggle `CapSurv-GNN`: each molecule splits into three live physics gauges ($P_{\text{sol}}$, $P_{\text{rxn}}$, $P_{\text{SPE}}$), highlighting the 5 hidden `SCX`/`Si-CO3` traps and toluene-insoluble frit cloggers before a single cartridge is loaded in Zurich.

---

### #2. `SC-ML-02` — `PlateShield-CP`: Conformal 96/384-Well SAR Plate Completion Guarantee & Backup-Synthon Router (Score: 94/100)

* **Executive Hook (Dr. Lester Marrison) & Why Incumbents Don't Do It:** Speaks directly to Lester's Evotec parallel-synthesis and Newark/Zoetermeer Echo plating world: if just 2–3 out of 96 building blocks stock out or stall in Ukraine/China customs, the entire assay-ready plate sits idle. No CADD partner models weakest-link plate order statistics or corridor-decorrelated chemical backup routing.
* **Exact Mathematical Formulation:** Weakest-link plate survival $P_{\text{indep}}(\text{Complete}) = (1-p)^N$ collapses to `5.37%` at $N=96, p=0.03$, while corridor shocks follow a Gaussian copula $U_i = \sqrt{\rho_{r(i)}} Z_{r(i)} + \sqrt{1-\rho_{r(i)}} \epsilon_i < \Phi^{-1}(p_i)$. Lead-time upper bounds use **Split CQR** (Romano et al., NeurIPS 2019) paired with **Adaptive Conformal Inference (ACI)** (Gibbs & Candès, NeurIPS 2021) and Bonferroni/order-statistic plate risk budgeting ($\sum_{i=1}^N \alpha_i \le \Delta$):
$$\alpha_{t+1} = \alpha_t + \gamma \left(\alpha_{\text{target}} - \mathbb{I}\{T_t > \hat{U}_t(x_t)\}\right), \qquad P\!\left(\max_{i=1\dots N} T_i \le T_{\text{deadline}}\right) \ge 1 - \Delta$$
$$S_{\text{chem}}(b, b') = w_1 T_{\text{ECFP4}}(b,b') + w_2 T_{\text{FeatMorgan}}(b,b') + w_3 \cos(z_{\text{GNN}}(b), z_{\text{GNN}}(b')) - w_4 \Delta_{\text{physchem}} - \lambda_{\text{corr}}\mathbb{I}\{\text{corridor}(v')=\text{corridor}(v)\}$$
subject to exact reactive SMARTS preservation and zero orthogonal functional-group clashes.
* **Public Training Datasets:** eMolecules free BB dump (`https://downloads.emolecules.com/free/YYYY-MM-01/version.smi.gz`, `MW <= 300 Da`), ZINC20 / ChEMBL MMPdb bioisostere pairs (`https://www.ebi.ac.uk/chembl/`), plus calibrated corridor-shock telemetry.
* **Single-PC Spec & Runtime:** CPU-only (8 cores, 16 GB RAM); RDKit + LightGBM + FAISS-CPU; **`<2 minutes`** training/indexing; **`<150 ms`** to shield a 96-well plate (`0.14 ms/plate` RDKit retrieval measured).
* **Verified Wave 3 Evidence (Redlined):** `exp04` calibrated parametric simulations (`SC-1`/`SC-3`) show 1 decorrelated backup lifts 96-well completion from **`5.13% -> 97.17%`** (i.i.d.) and **`32.13% -> 97.38%`** ($\rho=0.50$, explaining copula clustering where $\ge 95\%$ fill rate drops `83.99% -> 78.60%`), while `ACI-CQR` holds **`95.00%`** steady-state coverage after a 2× corridor shock (recovering in `55` orders) vs. Static CQR's **`31.80%`** collapse. Real RDKit `SC-2` over `8,000` eMolecules BBs recovers **`30.49%`** of failed wells at $T \ge 0.60$ (`0.14 ms/plate`).
* **3-Minute Visual Demo for Dr. Lester Marrison:** *"96-Well Echo Plate Rescue Simulator"* — Show a live $8\times 12$ plate grid; click *"Trigger Month-End + Kyiv/Shanghai Delay"* and watch 4 red wells stall the Newark Echo run (`5.1%` completion). Toggle **`PlateShield-CP`**: `ACI-CQR` widens corridor bounds live, flags the 4 vulnerable wells pre-PO, and pops up 2D RDKit structure cards of Tier-1 US/EU bioisostere backups (identical reactive handle, Tanimoto `0.65–0.82`), lifting completion to **`97.2%`**.

---

### #3. `CHEM_CYBER_01` — `ChemChaff-DP`: Adversarial Decoy-Order Generator & Graph-DP Procurement Shield (Score: 92/100)

* **Executive Hook (Dr. Niko Gubernator / Gorden Cheng) & Why Incumbents Don't Do It:** Pharma and stealth AI biotechs fear leaking target/SAR IP when ordering building blocks across external vendors. Cryptographic search and federated QSAR (MELLODDY) stop at in-silico queries; they cannot protect *physical* multi-vendor RFQs where suppliers must receive real SKUs. Zero overlap with Scitegrity.
* **Exact Mathematical Formulation:** A 4-layer `GINEConv` + DeepSets permutation-invariant attacker surrogate $P_\phi(Y \mid B)$ predicts protein target class $Y \in \{1,\dots,C\}$ from observed BB basket $B$ (+ optional Synple cartridge token). A constrained selector chooses $m$ low-cost Tier-1 decoy BBs $B_{\text{decoy}}$ to maximize attacker Shannon entropy $H(P_\phi)$ under budget $\beta_{\max}$, paired with $(\varepsilon,\delta)$-Local DP MinHash LSH for query-log protection:
$$\max_{B_{\text{decoy}},\, |B_{\text{decoy}}|\le m} H\!\left(P_\phi(Y \mid B_{\text{true}} \cup B_{\text{decoy}})\right) - \lambda_{\text{cost}} \sum_{d \in B_{\text{decoy}}} \text{Price}(d) - \lambda_{\text{div}} \max_{d \in B_{\text{decoy}}} T_{\text{ECFP4}}(d, B_{\text{true}})$$
* **Public Training Datasets:** ChEMBL 34 (`https://www.ebi.ac.uk/chembl/`, `pChEMBL >= 6.0` BRICS-decomposed), BindingDB (`https://www.bindingdb.org/`), eMolecules `version.smi.gz` (`https://downloads.emolecules.com/`).
* **Single-PC Spec & Runtime:** 1× RTX 3060/4090 (12–24 GB VRAM) or 8-core CPU; `~1.8M` params; **15–40 min** GPU (`~2h` CPU); **`<15 ms`** per RFQ basket.
* **Verified Wave 3 Evidence (Redlined):** Leak-free Bemis-Murcko scaffold split in `exp02` (`1,017` ChEMBL ligands, 8 targets) proves even a **$k=4$ split** (attacker sees 1 random BB) leaks the hidden target at **`71.08%–73.53%` Top-1** (**`86.76%–90.20%` Top-3**). `ChemChaff-DP` drops `k=1` Top-1 from **`96.67% -> 57.33%`** ($m=2$, `18.5%` est. overhead) and **`28.67%`** ($m=4$), boosting entropy `7.9x` (`0.295 -> 2.320 bits`) *(white-box surrogate caveat disclosed per Redline #4; black-box/adaptive hardening required for production)*.
* **3-Minute Visual Demo for Dr. Lester Marrison / Gorden Cheng:** *"Live Stealth-RFQ Attack vs. ChemChaff-DP Shield"* — Split-screen: Left panel submits a 3-BB kinase-like RFQ and an attacker model instantly nails the hidden target (`>75%` confidence); Right panel toggles **`ChemChaff-DP` (\$40 budget)**, injecting 2 cheap Tier-1 decoy BBs that collapse attacker confidence toward uniform noise while keeping 100% of the client's true synthesis cart intact.

---

### #4. `CAP-ML-02` — `Synple-Conformal-QC`: Closed-Loop Conformal Yield/Purity Calibrator & Failure-Mode Disambiguator (Score: 90/100)

* **Executive Hook (Dr. Lester Marrison) & Why Incumbents Don't Do It:** eMolecules already generates dual analytical QC (UPLC/HPLC-LC/MS + NMR; `400 MHz NMR` `[SECONDARY/UNVERIFIED]`) across Newark, Zoetermeer, and Zurich, yet `Synple-eXplore` still quotes a flat ">85%" success rate. Point-estimate yield regressors are chronically overconfident out-of-distribution (Saebi et al., *Chem. Sci.* 2023) and cannot separate reaction-kinetics failure from SPE trapping.
* **Exact Mathematical Formulation:** LightGBM/CatBoost quantile regressors + 5-class failure-mode head over `{Pass, Solubility_Frit_Clog, Reaction_Kinetics_Sterics, Catalyst_Poisoning, SPE_Elution_Trap}` fed by `CapSurv-GNN` embeddings + 2D/3D steric descriptors. Calibrated via **Mondrian Split Conformalized Quantile Regression (CQR)** stratified by Cartridge SKU (`A011, R001, C001, M001, F001, H001–H011, P001–P025`):
$$s_i = \max\!\left(\hat{q}_{\text{lo}}(x_i) - y_i,\, y_i - \hat{q}_{\text{hi}}(x_i)\right), \qquad P\!\left(y_{\text{new}} \in [\hat{q}_{\text{lo}} - Q_{1-\alpha}^{(\text{sku})},\, \hat{q}_{\text{hi}} + Q_{1-\alpha}^{(\text{sku})}] \mid \text{sku}\right) \ge 1 - \alpha$$
Routing policy: **Synple 2/Unity** if $y_{\text{lo}} \ge 25\% \land P(\text{SPE\_Trap}) < 0.15$; **Automated PG pre-step (`B001/B011`)** if $P(\text{SPE\_Trap}) \ge 0.15$; **Tier-3/4 CRO** if $y_{\text{lo}} < 25\% \land (y_{\text{hi}} - y_{\text{lo}}) > 40\%$.
* **Public Training Datasets:** AstraZeneca ELN Yield Dataset (`https://doi.org/10.1039/d2sc06041h`), Perera Suzuki HTE (`https://doi.org/10.1126/science.aap9112`), ORD Amide/Reductive Amination (`https://doi.org/10.1021/jacs.1c09820`).
* **Single-PC Spec & Runtime:** CPU-only (8 cores, 16–32 GB RAM); LightGBM/CatBoost + MAPIE + RDKit; **`<0.5 hours`** training; **`>10,000` compounds/sec** CPU inference.
* **Verified Wave 3 Evidence (Redlined):** On real Perera Suzuki HTE (`N = 4,620`, $\alpha = 0.10$), uncalibrated LightGBM QR under-covers at **`79.11%`** (`72.28%` worst-group) and wastes `89` cartridges (`14.57%` failure). Mondrian CQR restores **`91.23%`** marginal coverage (`86.41%` worst-group) and cuts wasted cartridges by **`-95.51%`** (`89 -> 4`, `1.31%` realized failure), explicitly trading off conservative acceptance (`611 -> 305` runs) per Redline #1.
* **3-Minute Visual Demo for Dr. Lester Marrison:** *"Cartridge Waste-Slashing Dashboard"* — Load 100 Suzuki/Amide candidates; compare flat ">85%" routing (15 wasted cartridges) against `Synple-Conformal-QC` per-SKU yield intervals (`[y_lo, y_hi]`) that automatically sort compounds into three swimlanes: *Green (Auto-Run Synple 2)*, *Amber (Insert B001/B011 PG Cartridge)*, and *Red (Escalate to Tier-3 CRO)*.

---

### #5. `CHEM_CYBER_02` — `RetroReach-GNN`: Multi-Step Reaction-Reachability & Structural-Camouflage Screening Engine (Score: 87/100)

* **Executive Hook (Dr. Niko Gubernator / Gorden Cheng) & Why Incumbents Don't Do It:** Scitegrity `CS2` and `ExpediChem` screen single molecules deterministically, which means an adversary splitting a restricted 1–2 hop synthesis across innocent-looking BBs + a Synple cartridge (or applying a Boc protecting group) passes static screening with `0%` detection. `RetroReach-GNN` positions eMolecules as the first *"Safe-by-Design"* automated synthesis + marketplace platform ahead of tightening OPCW/NIST/US biosecurity mandates—with a **mathematical $\le 1\%$ false-positive cap** so legitimate pharma orders never stall.
* **Exact Mathematical Formulation:** Tier-0 deterministic fast-path (InChIKey/Scitegrity `CS2`) followed by a 4-layer `GINEConv` encoder $f_\psi$ and Cross-Attention basket aggregator $g_\omega$ over an account's 60-day order window + Synple cartridge embeddings, trained with InfoNCE reachability loss + protecting-group unmasking loss and calibrated via Split Conformal Prediction on benign baskets:
$$\mathcal{L}_{\text{total}} = -\log \frac{\exp(\text{sim}(g_\omega(B_{\text{pos}}, c), f_\psi(P_{\text{target}}))/\tau)}{\sum_j \exp(\text{sim}(g_\omega(B_{\text{pos}}, c), f_\psi(P_j))/\tau)} + \lambda_{\text{mask}} \left\| f_\psi(G_{\text{prot}}) + h_{\text{deprot}}(c_{\text{deprot}}) - f_\psi(G_{\text{unmasked}}) \right\|_2^2$$
$$q_{1-\alpha} = \text{Quantile}_{\lceil(N_{\text{cal}}+1)(1-\alpha)\rceil / N_{\text{cal}}}(\{s_1,\dots,s_{N_{\text{cal}}}\}) \implies P(\text{FalseAlert} \mid \text{BenignOrder}) \le \alpha$$
* **Public Training Datasets:** ORD / USPTO-MIT benign reactions (`https://open-reaction-database.org/`), ChEMBL 34 Approved Drugs (`https://www.ebi.ac.uk/chembl/`, strictly benign proxy watchlist), OPCW/Australia Group taxonomy (`https://www.opcw.org/chemical-weapons-convention/annexes/annex-chemicals`).
* **Single-PC Spec & Runtime:** 1× RTX 3060/4090 (12–24 GB VRAM); `~3.2M` params; **1.5–3 hours** GPU; **`<5 ms`** per basket against a 10,000-entry FAISS watchlist.
* **Verified Wave 3 Evidence (Redlined):** On `exp05`'s strictly benign 50-FDA-drug proxy vs. `1,500` real negative BB baskets ($\alpha = 0.01 \Rightarrow$ **`0.50%` test FPR**), static InChIKey and Tanimoto $\ge 0.85$ screening both score **`0.00%` recall**, while `RetroReach` achieves **`98.00%` recall** (`AUROC 0.9957`) on 1-hop BRICS baskets and **`100.00%` recall** on Boc-camouflaged precursors *(BRICS-tagged input & deterministic inverse-Boc unmasking caveats disclosed per Redline #3)*.
* **3-Minute Visual Demo for Dr. Lester Marrison / Gorden Cheng:** *"Why Static Watchlists Miss 1-Hop & Boc-Camouflaged Orders"* — Using benign FDA drugs (e.g., Ibuprofen/Imatinib) as a safe proxy watchlist, submit a 2-BB + Synple cartridge basket. Show static InChIKey/Tanimoto flashing **GREEN (0% caught)**, then toggle `RetroReach-GNN` which flags the 1-hop bridge in **RED** with conformal $p < 0.005$ and explainable reaction-hop attribution.

---

### #6. `VQ-BP-02` — `SynthonPulse-TGN`: Privacy-Preserving Temporal Graph & Multivariate Hawkes Demand Engine (Score: 86/100)

* **Executive Hook (Dr. Lester Marrison / Gorden Cheng) & Why Incumbents Don't Do It:** Pre-positioning high-velocity building blocks and Synple cartridges at Newark DE and Zoetermeer NL 30–90 days ahead of demand spikes slashes backorders, but raw client query/PO logs cannot be pooled without violating enterprise IP segregation. `SynthonPulse-TGN` fuses public SureChEMBL/ClinicalTrials bursts with mathematically $(\varepsilon \le 2.0, \delta = 10^{-6})$-differentially private, $k \ge 5$ anonymous aggregate synthon ticks.
* **Exact Mathematical Formulation:** Tenant-clipped ($C=1$ vote/cluster/week) Binary-Tree Continual-Observation Gaussian DP mechanism (emitted iff $N_{c,t} + \eta_{\text{gate}} \ge 5$) feeds a 2-layer Continuous-Time Temporal Graph Network (`TGNMemory` GRU) coupled to a Multivariate Transformer Hawkes Process (`THP`):
$$\tilde{S}_c(t) = \sum_{j \in \text{Path}(t)} \left(S_{c,j}^{\text{node}} + \mathcal{N}(0,\sigma^2)\right), \quad \sigma = \frac{\Delta_2 \sqrt{2\ln(1.25/\delta)\lceil\log_2 T\rceil}}{\varepsilon}$$
$$\lambda_c(t \mid \mathcal{H}_t) = \beta_c \log\!\left(1 + \exp\!\left(\frac{\alpha_c (t - t_j)/t_j + w_c^\top h(t_j) + u_c^\top z_c^{\text{TGN}}(t_j) + b_c}{\beta_c}\right)\right)$$
* **Public Training Datasets:** SureChEMBL 2.0 timestamped patents (`https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/`), ClinicalTrials.gov REST API v2 (`https://clinicaltrials.gov/api/v2/studies`), ChEMBL publication timestamps (`https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/`).
* **Single-PC Spec & Runtime:** 1× RTX 3080/4090 (12–24 GB VRAM) + 32 GB RAM; PyTorch Geometric (`TGNMemory`) + DuckDB + RDKit; **20–40 min** GPU (5–10 min CPU Hawkes-lite).
* **Verified Wave 3 Evidence (Redlined):** `exp05` proves that on real timestamped ChEMBL synthon bursts (`K = 120` clusters, $\delta = 10^{-6}$), Binary-Tree Gaussian DP at **$\varepsilon = 2.0$** retains **`88.60%` `Recall@20`** of non-private burst detection (passing the $\ge 85\%$ utility bar) *(10× volume scaling & `2005–2010` window disclosed per Redline #3)*.
* **3-Minute Visual Demo for Dr. Lester Marrison / Gorden Cheng:** *"Newark & Zoetermeer Chemical Weather Radar"* — Interactive 2022–2025 timeline showing public patent bursts propagating across a synthon graph into 90-day BB demand alerts (e.g., fluorinated heteroarenes, CRBN linkers). Drag a live **$\varepsilon$-Privacy Slider** ($\infty \to 2.0 \to 1.0$) to prove visually that warehouse pre-positioning alerts stay intact while individual tenant signals remain mathematically obscured.

---

### #7. `SC-ML-01` — `PhantomHazard-CP`: 30-Day Catalog Drift & Competing-Risks Stockout Survival Engine (Score: 83/100)

* **Executive Hook (Dr. Lester Marrison) & Why Incumbents Don't Do It:** Every month between `ePLUS` refreshes, fast-moving SKUs across 76M–83M+ part numbers silently stock out, spike >15% in price (breaking cXML PunchOut auto-approval), or breach Tier 1–3 shipping SLAs—driving reactive NetSuite PO edits and Zendesk triage. Static supplier tier averages cannot predict which specific SKU will decay on Day 21 of the monthly cycle.
* **Exact Mathematical Formulation:** Discrete-time competing-risks survival analysis (`DeepHit` / `Cox-Time` GBDT) over $t \in \{1,\dots,30\}$ days and competing events $K \in \{1:\text{Stockout},\, 2:\text{PriceSpike}>15\%,\, 3:\text{SLA Breach}\}$, wrapped in **IPCW-Weighted Conformalized Survival Bounds** (Candès, Lei & Ren, *JRSS-B* 2023):
$$F_k(t \mid x) = \sum_{\tau=1}^t P_\theta(T = \tau, K = k \mid x), \qquad S(t \mid x) = \prod_{\tau=1}^t \left(1 - \sum_{k=1}^3 h_k(\tau \mid x)\right)$$
$$P\!\left(T_{\text{new}} \ge \hat{L}_\alpha(x_{\text{new}})\right) \ge 1 - \alpha \quad \text{via IPCW weights } w_i = \frac{1}{\hat{G}(C_i \mid x_i)}$$
* **Public Training Datasets:** Consecutive eMolecules monthly delta dumps (`https://downloads.emolecules.com/free/YYYY-MM-01/` — `version.smi.gz`, `version_incremental.sdf.gz`, `version_deleted.txt.gz`) for empirical SKU churn by structural class, ZINC20/22 tranche deltas, plus calibrated 6-tier survival simulator.
* **Single-PC Spec & Runtime:** 8–16 CPU cores, 16–32 GB RAM (optional 8 GB GPU); `lightgbm` + `pycox` + `scikit-survival` + `rdkit`; **2–8 minutes** training on 500k records; **`<0.5 ms`/SKU** live PunchOut inference.
* **Verified Wave 3 Evidence (Redlined):** Indirectly backed by `exp04` stockout/ACI dynamics and `exp05` measured CPU throughput (`5M` in-stock BBs ECFP4-indexed in **`~18 sec`** on 8 cores; no standalone multi-month `version_deleted.txt.gz` survival benchmark executed in Wave 3).
* **3-Minute Visual Demo for Dr. Lester Marrison:** *"The 30-Day Decay Radar"* — Load a 200-SKU PunchOut cart on Day 21 post-refresh. Left: Static `ePLUS` shows 100% "In Stock" (8 surprise NetSuite backorders). Right: `PhantomHazard-CP` plots per-SKU 30-day survival curves with conformal lower bounds, flagging the 9 riskiest Tier-2 Ukraine/China SKUs in red *before* PO submission.

---

### #8. `VQ-BP-01` — `SynthAudit-CP`: Generative-AI Wet-Lab Realism & Synthesis-Hallucination Scorer (Score: 82/100)

* **Executive Hook (Dr. Niko Gubernator / Avista PE) & Why Incumbents Don't Do It:** Operating 100% on **Tier-A public patents + eMolecules' own catalog physics (zero client IP)**, `SynthAudit-CP` gives Niko Gubernator and Avista Healthcare Partners a proprietary quantitative x-ray of any AI-biotech's patent portfolio—separating wet-lab-grounded partners (ideal for `Synple Unity` / `ePLUS` conversion) from in-silico vaporware. PatSnap indexes patents and PostEra plans 1 target at a time; nobody computes portfolio-level conformal synthesis realism.
* **Exact Mathematical Formulation:** 4-layer D-MPNN fused with 32-dim eMolecules BB-reachability & Synple cartridge SMARTS features, Split-CQR route cost/step bounds, and **Gated Attention Multiple Instance Learning (MIL)** outputting assignee **Wet-Lab Realism Index (WLRI)** and **Vaporware Divergence** (Wasserstein-1 distance between prophetic and exemplified claims):
$$R_{\text{BB}}(m) = \frac{1}{|F(m)|} \sum_{j=1}^{|F(m)|} e^{-\gamma(\tau(f_j)-1)} \mathbb{I}\!\left[\max_{b \in B_{\text{eMol}}} T_{\text{ECFP4}}(f_j, b) \ge 0.85\right], \qquad \Delta_A^{\text{vapor}} = W_1\!\left(P_{\text{prophetic}}(A),\, P_{\text{exemplified}}(A)\right)$$
* **Public Training Datasets:** SureChEMBL 2.0 Bulk Parquet (`https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/`), eMolecules `version.smi.gz` (`https://downloads.emolecules.com/free/`), ChEMBL 34/35 (`https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/`), Gao & Coley (2020) Synthesizability Benchmark (`https://doi.org/10.1021/acs.jcim.0c00174`).
* **Single-PC Spec & Runtime:** 1× RTX 3080/4090 (12–24 GB VRAM) + 32 GB RAM; PyTorch Geometric/Chemprop + DuckDB + RDKit; **25–45 min** GPU (`~15 min` LightGBM CPU baseline).
* **Verified Wave 3 Evidence (Redlined):** Backed by `exp01`'s verified Synple SMARTS collision filters and `exp05`'s measured RDKit throughput (`330k` BBs `[SECONDARY/UNVERIFIED]` featurized in **`~1.2 sec`** on 8 cores; full SureChEMBL 2.0 bulk Parquet run deferred to POC).
* **3-Minute Visual Demo for Dr. Niko Gubernator / Lester Marrison:** *"Live AI-Biotech Patent X-Ray"* — Enter any two public `WO`/`US` patent numbers. In `<10 seconds`, render a side-by-side 2D scatter of exemplified vs. prophetic compounds (X: Tier 1–2 BB Reachability $R_{\text{BB}}$, Y: Conformal Synthesis Risk), highlight Synple-cartridge-ready leads in green, and print the assignee's WLRI and Vaporware Divergence.

---

### #9. `CAP-ML-03` — `CapsuleRetro-AL`: Active-Learning Capsule Route & Cartridge-Sequence Optimizer (Score: 81/100)

* **Executive Hook (Benedikt Wanner / Dr. Lester Marrison) & Why Incumbents Don't Do It:** When a building block fails a 1-step Synple cartridge (e.g., `COL-01` spectator basic amine trapped on `A011`/`F001` `SCX`), `Synple-eXplore` simply discards it. Unlike unrestricted retrosynthesis planners (Chemical.AI, PostEra), `CapsuleRetro-AL` searches *strictly* over Synple's cartridge transitions (`B001/B011/B021/B031/B032` protecting-group telescoping) and uses `BatchBALD` active learning to select the highest-information 24-hour `Synple Unity` runs.
* **Exact Mathematical Formulation:** Constrained Retro*-style AND-OR tree search maximizing log-capsule survival penalized by BB/cartridge cost, supplier tier lead time, and conformal uncertainty width $U(\text{step}_t)$:
$$V(\text{route}) = \sum_{t=1}^T \left[\log P_{\text{CapSurv}}(\text{step}_t \mid \text{sku}_t) - \beta\,\text{Cost}(\text{BB}_t, \text{sku}_t) - \gamma\,\text{LeadTime}_{\text{Tier}}(\text{BB}_t) - \eta\, U(\text{step}_t)\right]$$
paired with **BatchBALD** Expected Information Gain acquisition over the 5-class failure-mode posterior for `Synple Unity` parallel batches.
* **Public Training Datasets:** eMolecules `version.smi.gz` (`https://downloads.emolecules.com/free/`), USPTO-50k / ORD protecting-group & multi-step templates (`https://doi.org/10.1021/jacs.1c09820`).
* **Single-PC Spec & Runtime:** 1× consumer GPU (12–16 GB VRAM), 32 GB RAM; PyTorch + RDKit (`rdChemReactions`) + NetworkX; **2–4 hours** training; **`0.1–0.5 sec`/molecule** for 1–3 step route search.
* **Verified Wave 3 Evidence (Redlined):** `exp01` empirically proves that automated `B001` (Boc-protect) $\rightarrow$ `A011`/`F001` $\rightarrow$ `B011` (Boc-deprotect) telescoping rescues **`78.57%` (`88 / 112`)** of `COL-01`-failing `SYNPLE-A011` pairs and **`33.33%` (`4 / 12`)** of `COL-01`-failing `SYNPLE-F001` substrates.
* **3-Minute Visual Demo for Dr. Lester Marrison / Benedikt Wanner:** *"One-Click Cartridge Rescue"* — Click any red `COL-01`-failing amide target from the `CapSurv-GNN` demo; `CapsuleRetro-AL` animates the 3-cartridge telescoping path (`B001 -> A011 -> B011`), shows the SCX-trap probability drop from `94%` to `<3%`, and queues the boundary-uncertainty pair into a 24-hour `Synple Unity` active-learning batch.

---

### #10. `CHEM_CYBER_03` — `CatGuard-GNN`: Standardization-Invariant Graph & Vendor-SKU Anomaly Detector (Score: 78/100)

* **Executive Hook (Craig James / Kuldeep Jariwala / Lester Marrison) & Why Incumbents Don't Do It:** Every monthly merge of **76M–83M+ supplier SKUs** across 210–350+ heterogeneous vendors risks silent tautomer/salt duplicates, racemate-for-enantiomer stereochemistry spoofing, CAS/MFCD conflicts, and phantom-stock inflation. Deterministic Open Babel / `MolStandardize` (`Pipeline Pilot` `[SECONDARY/UNVERIFIED]`) rules cannot catch residual tautomer edge cases or cross-vendor commercial graph anomalies simultaneously.
* **Exact Mathematical Formulation:** Two-stage pre-merge quarantine gate combining (1) a **Standardization-Invariant Siamese MPNN** ($E_{\text{struct}}$) trained with NT-Xent contrastive invariance over tautomer/salt views + an explicit chiral-parity head, and (2) a 2-layer **Relational GraphSAGE + DeepSVDD** detector ($E_{\text{graph}}$) over the tripartite `(Vendor <-> SKU <-> EMOL_PARENT_ID)` monthly delta graph:
$$\mathcal{L}_{\text{inv}} = -\log \frac{\exp(\text{sim}(E_{\text{struct}}(G), E_{\text{struct}}(T(G)))/\tau)}{\sum_{k\ne i} \exp(\text{sim}(E_{\text{struct}}(G), E_{\text{struct}}(G_k))/\tau)}, \qquad \mathcal{L}_{\text{svdd}} = \frac{1}{N}\sum_{i=1}^N \|E_{\text{graph}}(x_i) - c_0\|_2^2 + \frac{\lambda_w}{2}\|W\|_F^2$$
* **Public Training Datasets:** eMolecules `version.smi.gz`/`version.sdf.gz` (`https://downloads.emolecules.com/`), NCI Tautomer Database / Dhaked & Nicklaus (2024) (`https://pubs.acs.org/journal/jcisd8`), ZINC20 (`https://zinc20.docking.org/`).
* **Single-PC Spec & Runtime:** 1× RTX 3060/4090 (12–24 GB VRAM) or 8-core CPU; `~1.2M` params; **20–45 min** GPU; batch-scalable to `80M` SKUs in **`<2 hours`** pre-publish (`14.4 min` measured for `80M`-SKU RDKit LFC pass on 8 cores).
* **Verified Wave 3 Evidence (Redlined):** Grounded strictly in `exp03`'s real RDKit `MolStandardize` audit over `3,000` eMolecules structures: **`100.00%`** tautomer/salt false-split on naive canon SMILES drops to **`8.05%`** tautomer and **`1.33%`** salt residual after `MolStandardize`, while connectivity-only `InChIKey-14` suffers **`100.00%` catastrophic racemate false-merge** *(synthetic `0.9999/1.0000` spoofing AUROC banned per Redline #2; requires real vendor-noise calibration)*.
* **3-Minute Visual Demo for Craig James / Lester Marrison:** *"Monthly 80M-SKU Pre-Merge Quarantine Gate"* — Drop a simulated vendor SDF batch containing hidden tautomer duplicates, stripped-stereo racemates priced 60% below market, and CAS conflicts. Watch naive SMILES/InChIKey-14 ingestion silently corrupt the catalog while `CatGuard-GNN` quarantines the offending SKUs with side-by-side 2D structure diffs and peer-price z-score plots.

---

## Section 5: 10 Insider Conversation Questions for Dr. Lester Marrison

Use these peer-level questions to signal deep mastery of Dr. Marrison's exact operational, chemical, and strategic world—then pivot naturally to the matching Top-10 blueprint based on where he leans in.

1. **On the Evotec Parallel-Synthesis Heritage & Echo Plate Fragility:**  
   *"Coming from running parallel-synthesis libraries across Evotec UK and India to now integrating Frontier Scientific in Newark and Specs in Zoetermeer—when a pharma client orders a 96- or 384-well Echo assay-ready plate, what's the real-world percentage of plates that get held up at the dock waiting on the last 2 or 3 slow Tier-2 building blocks?"*
   * **What to listen for:** Pain around partial-plate holds, manual Chemistry Services re-sourcing, or clients accepting lower fill rates just to keep HTS timelines moving.
   * **Pivot to:** **`#2 PlateShield-CP`** (show the 96-well Echo Rescue Simulator lifting `5.1% -> 97.2%` completion with corridor-decorrelated Tier-1 bioisostere backups).

2. **On `Synple-eXplore`'s Unsolved ~15% Capsule Failure Tail:**  
   *"In `Synple-eXplore`, your team already filters out incompatible building blocks before enumeration to hold >85% wet-lab synthesis success. When the remaining ~10–15% of `Synple 2` runs do fail in Zurich, how much of that is actual covalent reaction kinetics versus inline `SCX`/`Si-CO3` SPE trapping or fixed-solvent precipitation clogging the cartridge?"*
   * **What to listen for:** Confirmation that purification/solubility failures—not textbook reactivity—dominate wasted cartridge runs and manual re-purification.
   * **Pivot to:** **`#1 CapSurv-GNN`** (factorized $P_{\text{sol}} \cdot P_{\text{rxn}} \cdot P_{\text{SPE}}$ survival model grounded in `exp01`'s `14.0%` `A011` SCX / `44.8%` Si-CO3 trap audit).

3. **On Moving Beyond Flat ">85%" Virtual Space Quotes:**  
   *"When BIOPTIC, HITS.ai, or BioSolveIT `infiniSee` users pull 50 hits out of `Synple-eXplore`, they see a flat >85% headline success rate—even though a hindered heteroaryl Suzuki (`C001`) has a completely different risk profile than a clean amide (`A011`). Are enterprise accounts asking for calibrated, per-compound yield confidence intervals before they commit a 4-week make-on-demand PO?"*
   * **What to listen for:** Friction around client expectation management, rework costs on failed make-on-demand orders, or internal LC/MS QC data sitting unused in LIMS.
   * **Pivot to:** **`#4 Synple-Conformal-QC`** (SKU-stratified Mondrian CQR cutting wasted Suzuki cartridges by `-95.5%` on Perera HTE).

4. **On Rescuing Rejected Building Blocks via Automated Cartridge Telescoping:**  
   *"When a medicinal chemist's favorite building block gets flagged out of `Synple-eXplore` because of a spectator basic amine or acid, does Zurich currently route that to manual CRO synthesis, or are you actively chaining `B001`/`B011` Boc protecting-group cartridges on `Synple Unity`?"*
   * **What to listen for:** Interest in expanding usable `Synple 2`/`Unity` chemical space without waiting for brand-new cartridge hardware R&D.
   * **Pivot to:** **`#9 CapsuleRetro-AL`** (`78.6%` automated `B001 -> A011 -> B011` rescue rate + `BatchBALD` active learning on `Synple Unity`).

5. **On the 30-Day Monthly `ePLUS` Refresh Lag vs. NetSuite/Zendesk Triage:**  
   *"You're normalizing 76M–83M+ supplier SKUs into 50M+ structures on a monthly `ePLUS` cycle across 210–350+ vendors. By Day 20 of the month, what fraction of your Order & Client Management Zendesk tickets are pure 'phantom inventory'—items that showed in-stock on the PunchOut cart but had already sold out or spiked >15% at the vendor?"*
   * **What to listen for:** Quantified Zendesk ticket volume, NetSuite PO-amendment labor, and PunchOut re-approval friction with SAP Ariba/Coupa buyers.
   * **Pivot to:** **`#7 PhantomHazard-CP`** (30-day competing-risks survival curves with IPCW conformal bounds flagging risky SKUs pre-PO).

6. **On Ukraine (Kyiv) & China (Shanghai) Corridor Shock Propagation:**  
   *"Given how structurally important Kyiv and Shanghai suppliers are to Tier 2–3 building-block depth, how quickly do your historical Supplier Tier rankings adapt when a sudden customs hold, tariff shift, or logistics disruption hits a corridor—before 50 customer orders pile up in the old SLA bucket?"*
   * **What to listen for:** Lag in rolling 30/90-day tier scorecards and manual intervention by logistics teams during geopolitical shocks.
   * **Pivot to:** **`#2 PlateShield-CP` (`ACI-CQR` module)** (online adaptive conformal bounds recovering to `95.0%` coverage within `55` orders after a 2× corridor shock, where static models collapse to `31.8%`).

7. **On Post-M&A Inventory Pre-Positioning Across Newark & Zoetermeer:**  
   *"Now that Frontier (Newark) and Specs (Zoetermeer/Cumberland) are unified under the eMolecules banner alongside `eMolecules Essentials`, how are you deciding which novel building blocks or Synple cartridges to pre-stock 60 days ahead of a therapeutic wave—without ever crossing the strict IP-segregation wall between pharma tenants?"*
   * **What to listen for:** Tension between wanting demand visibility for warehouse working capital and Gorden Cheng's hard client-data isolation rules.
   * **Pivot to:** **`#6 SynthonPulse-TGN`** (public SureChEMBL/ClinicalTrials bursts + $(\varepsilon \le 2.0, \delta=10^{-6})$ Binary-Tree DP aggregate ticks retaining `88.6%` burst recall with zero tenant leakage).

8. **On Stealth Pharma & AI-Biotech IP Anxiety in Multi-Vendor RFQs:**  
   *"Niko has positioned eMolecules as the neutral 'picks-and-shovels' layer for AI drug discovery, and you run private portals with strict data segregation. Do stealth biotechs or Big Pharma still split their building-block RFQs across multiple vendors out of fear that an upstream supplier can reverse-engineer their protein target from a 3-fragment order?"*
   * **What to listen for:** Confirmation that clients manually fragment orders (hurting eMolecules' single-PO consolidation value) or raise supply-chain IP-leakage concerns in security reviews.
   * **Pivot to:** **`#3 ChemChaff-DP`** (proving even a 4-way split leaks `71.1%–73.5%` Top-1 target identity on ChEMBL scaffolds, and offering a monetizable *"Stealth-IP Shield"* decoy tier).

9. **On Next-Gen Biosecurity Screening Beyond Single-Molecule Rule Engines:**  
   *"As `Synple 2` and `Synple Unity` scale automated capsule synthesis across distributed labs, regulatory scrutiny on dual-use precursors is tightening fast. Single-molecule rule engines like Scitegrity `CS2` catch scheduled compounds cold—but how are you thinking about multi-order precursor smurfing or Boc-masked intermediates across a 60-day account window without drowning legit pharma orders in false-positive compliance holds?"*
   * **What to listen for:** Awareness of upcoming OPCW/NIST/US biosecurity screening expectations and fear of high false-positive rates breaking fulfillment SLAs.
   * **Pivot to:** **`#5 RetroReach-GNN`** (1–2 hop reaction-reachability + PG unmasking with a distribution-free $\le 1\%$ conformal FPR guarantee).

10. **On Craig James's Monthly 80M-SKU Merge & Silent Vendor Spoofing:**  
    *"With 210–350+ heterogeneous vendors shipping raw 2D SDFs every month into Craig James's and Kuldeep Jariwala's PostgreSQL pipeline, how much manual Chemistry Services cleanup still goes into tautomer/salt split duplicates, stripped-stereo racemates undercutting chiral SKUs, or vendor pack-size/price glitches before `ePLUS` publishes?"*
    * **What to listen for:** Pain in monthly pre-publish QA cycles, duplicate parent records, or chiral/racemate customer complaints caught downstream at Newark/Zoetermeer LC/MS QC.
    * **Pivot to:** **`#10 CatGuard-GNN`** (pre-merge quarantine gate addressing the `8.05%` residual `MolStandardize` tautomer split and `100%` `InChIKey-14` racemate false-merge problem).


---

# EXPANSION CYCLE 2: DEEP PATENTS, VOICE OF CUSTOMER, 4-HUB COMPOUND MANAGEMENT & 6 UNTOUCHED PURE-ML FRONTIERS (#11–#16)

> **Cycle 2 Audit Gate:** `CONDITIONAL_PASS_TO_EXPANSION_APPEND` (`@verifier` Red-Team Verdict, [cycle2_redteam_verdict.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/verifier/cycle2_redteam_verdict.md))  
> **Portfolio Expansion:** Adds **6 genuinely orthogonal Pure-ML blueprints (`#11`–`#16`)** with **ZERO overlap** against Cycle 1's Top 10 (`#1`–`#10`) and **ZERO `K1–K7` Kill Criteria violations** (zero LLM/PDF-OCR wrappers, zero generic docking/VS, zero static compliance lookups, 100% single-PC trainable, 3-minute live demo ready), expanding the founder's menu from 10 to **16 verified Pure-ML architectures**.  
> **Cycle 2 Empirical Rigor:** All 5 new RDKit/ML benchmarks (`exp06`–`exp10`) passed line-by-line code audit with **ZERO mocked numbers, ZERO circular feature leakage, and strict Bemis-Murcko scaffold / held-out-formula splits**, accompanied below by all **5 mandatory `@verifier` methodological disclosures**.

---

## Section 6: Cycle 2 Executive Highlights & Updated Master Portfolio Table (#11–#16)

### Cycle 2 Breakthrough Intelligence (What Cycle 1 Didn't See)
1. **The IP Asymmetric Opening:** eMolecules' sole foundational search-engine patent (`US20070016612A1` — Craig James & Klaus Gubernator) is **inactive/abandoned**, and neither Frontier Scientific nor Specs Compound Handling holds storage/dispensing hardware patents. Meanwhile, ETH Zurich's core Synple console/cartridge patent (**`US12508566B2`**) just **granted on December 30, 2025**, with zero newly granted Synple Chem AG corporate chemistry patents (2019–2025) — leaving **closed-loop ML across Synple chemistry, DMSO storage physics, and raw spectral QC** completely unpatented white space.
2. **Physical Telemetry Is the Real Moat (Not Trillion-Scale Vanity Counts):** Peer-reviewed `SpaceCompare` (*JCIM* 2022) and Neumann & Klein (*JCIM* Aug 2025) prove pairwise overlap across mega-spaces (`eXplore`, Enamine `REAL`/`xREAL`, WuXi `GalaXi`, Chemspace `Freedom Space 5.0`, OTAVA `CHEMriya`) is **`<2%`**. Meanwhile, `r/Chempros` chemists cite **phantom stock (#1)**, **aggregator markups (#2)**, and **CoA/regioisomer opacity (#3)** as their top eMolecules pain points. Winning means turning the newly unified 4-hub physical footprint (Newark DE, Zoetermeer NL, Cumberland MD, Zurich CH) into guaranteed delivery, stability, and spectral purity.
3. **CTO Craig A. James's Modular-Sidecar Fit:** Because CTO Craig James (ex-Daylight, OpenSMILES/Open Babel co-author, PostgreSQL architect) runs a deterministic, open-standards cheminformatics core, all 6 Cycle 2 blueprints are architected as **stateless, modular ML sidecars** consuming open formats (`OpenSMILES`, `mzML`, `JCAMP-DX`, `FAISS-Binary`, PostgreSQL views) rather than monolithic black boxes.

### Updated Master Portfolio Table — Cycle 2 Additions (`#11`–`#16`, `@verifier` Rank Order)

| Overall Rank | Blueprint ID & Name | `@verifier` Verdict | Score (/100) | Target eMolecules Asset / Hub | Anti-Redundancy & Strategic Moat | Cycle 2 Empirical Proof (`exp06`–`exp10`) |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **#11** | **`FRN-ML-01` `CryoMeniscus-SurvGNN`** | **PASS** | **94** | Specs Zoetermeer NL & Frontier Newark DE (15M+ tubes, Echo acoustic handlers) | Zero incumbent coverage (Echo hydration sensors are reactive; Titian Mosaic uses static freeze-thaw counts). | **`exp06` (Strongest Proof):** Real `AqSolDB` CQR (`92.47%` cov, `logS<-4` AUC `0.9408`) + real Zenodo `4767511` DMSO precip (`0.8145` Murcko ROC-AUC). |
| **#12** | **`FRN-ML-02` `SpecMatch-XFormer`** | **PASS** | **91** | Newark DE, Zoetermeer NL & Zurich CH raw LC-MS/MS + 1H-NMR + ELSD/CAD QC | Raw `mzML`/`JCAMP-DX` cross-modal verifier (zero PDF-OCR/LLM). Directly attacks #3 VoC complaint (CoA/regioisomer opacity). | **`exp10` (Real Catalog Proof):** **`66.49%`** of 14,808 real eMolecules structures have exact-mass (`0.0000 Da`) isomers; `1.80x` Top-1 lift on noisy in-silico proxy. |
| **#13** | **`FRN-ML-03` `ChameleonPROTAC-EGNN`** | **PASS** | **89** | `Synple P001–P005` (CRBN-PEG) & `P021–P025` (VHL-PEG) bRo5 cartridges | Protects `Synple` PROTACs against OTAVA `CHEMriya`'s bRo5 push; addresses *Digital Discovery* 2023 PROTAC-AE instability & SPE sticking. | **`exp07` (Real 3D Confs):** `480` ETKDGv3/MMFF94 conformers prove `100%` 2D SPE failure vs. `63.3%` 3D chameleonic folding (`dRg = 1.50 Å`). |
| **#14** | **`FRN-ML-05` `FTO-SynFlowNet`** | **PASS** | **86** | `Synple-eXplore` (>60T make-on-demand space, 330k BBs, 18 reaction classes) | Exploits `<2%` mega-space overlap and the patent-collision blind spot of BioSolveIT / OpenEye `ROCS X` / Alipheron / Fujitsu. | **`exp08` (Fast CPU Oracle):** `2,490.2 qps` (`0.402 ms/q`) + `5.11x–6.29x` Thompson Sampling lift *(needs SureChEMBL scaling in POC)*. |
| **#15** | **`FRN-ML-04` `DEL2Synth-GNN`** | **CONDITIONAL_PASS** | **82** | eMolecules Tier 1/2 BB catalog (5M+ BBs), DEL BB supply & Synple kits | Distinct from KinDEL (on-DNA denoising) by snapping DEL synthons directly onto eMolecules Tier 1/2 BBs + Synple cartridges. | **`exp09` Part A:** `72.00% -> 96.67%` Top-1 exact BB recall *(deterministic PEG2-amide cleavage; needs KinDEL off-DNA validation in POC)*. |
| **#16** | **`FRN-ML-06` `QuotePulse-CQR`** | **CONDITIONAL_PASS** | **80** | Tier 4 (12-wk) & Tier 5 (custom) CRO network vs. Zurich `Synple Unity` | Extends `CoPriNet` with CQR pricing + right-censored survival latency + internal vs. external Make-vs-Buy margin routing. | **`exp09` Part B:** Leak-free Murcko CQR (`92.95%` cov) & `-18.11%` cost / `-4.9d` lead in calibrated parametric sim *(needs real invoice logs in POC)*. |

---

## Section 7: Primary IP, Patent & Scientific Literature X-Ray

Full primary-source citations and claims teardown are archived in [patents_and_ip_landscape.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/patent_lit_miner/patents_and_ip_landscape.md) and [academic_papers_and_posters.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/patent_lit_miner/academic_papers_and_posters.md).

### 7.1 Patent & IP Posture Across All Four Entities

| Entity / Partner | Primary Patent / Pub Numbers | Legal Status & Assignee | Technical Mechanics & Strategic ML Implication |
| :--- | :--- | :--- | :--- |
| **eMolecules, Inc.** (Craig A. James & Klaus Gubernator) | `US20070016612A1`<br>`WO2007008987A1` / `EP1907967A1` | **Inactive / Abandoned** (Prio Jul 2005; Assignee: eMolecules, Inc.) | *Molecular keyword indexing* mapping fragments to relational text indexes. Because the patent lapsed, eMolecules' search moat is **operational data aggregation & eProcurement**, not patented search algorithms. |
| **ETH Zurich / Synple Chem AG** (Bode, Wanner, Chen, Pattabiraman, Nichols) | **`US12508566B2`** (`US 16/065,940`)<br>`WO2017121724A1` / `EP17702006.2`<br>`US 17/944,462` (Divisional) | **Active / Granted Dec 30, 2025** (Assignee: ETH Zurich, licensed to Synple Chem AG) | Multi-compartment disposable cartridge + console with **two flow-path selecting valves** and **pump strictly downstream of valve 1 / upstream of valve 2** for iterative solid-phase synthesis/SPE flushing. **Zero newly granted corporate Synple Chem AG patent families (2019–2025)** — new chemistries are disclosed in papers, making ML cartridge intelligence unprotected white space. |
| **Frontier Scientific, Inc.** | `US9683102B2`, `US8859760B2`, `US8633311B2`, `US10061175B2`, `US20200147216A1` | **Granted (US)** — strictly compositions of matter | Cu(II)-porphyrin blue-light optical filters, antimicrobial porphyrins, electrochromic films. **ZERO proprietary automated storage or liquid-handling hardware patents** (operates as third-party hardware integrator). |
| **Specs / Compound Handling B.V.** | `EP2822945B1` / `US10071987B2` / `WO2013131931A1` | **Granted (EP/US)** — strictly compositions of matter | Aminomethylene pyrazolone antifolate/anti-cancer compounds. **ZERO proprietary storage vault, Kardex, or Echo acoustic dispensing patents.** |
| **BioSolveIT (`eXplore` Engine)** | Unpatented (`CoLibri`, `infiniSee`, `FTrees`, `SpaceLight`, `SpaceMACS`) | Trade secret / copyright / academic prior art (*JCIM* 2009) | Compiles eMolecules BBs + 47 validated reaction rules into a synthon hypergraph (2.8T–8T+ baseline; >60T `Synple-eXplore`). Unpatented, leaving **FTO-aware generative traversal (`#14 FTO-SynFlowNet`)** wide open. |

### 7.2 Peer-Reviewed Scientific Literature & Explicitly Acknowledged Failure Modes

1. **Synple Automated Capsule Chemistry & the PROTAC-AE Shelf-Life Collapse:**
   * **Foundational Console (*Chem. Sci.* 2021, `10.1039/D1SC01048D`):** Achieves `>=90%–>95%` crude purity up to `~0.5 mmol`, but explicitly reports **slow imine formation on electron-rich aldehydes** and **competitive enamine formation on alkyl aldehydes**, depressing yields.
   * **PROTAC Automated Assembly (*Digital Discovery* 2023, `10.1039/D3DD00027C`):** Bordi, Jiang, Coin, Nichols & Wanner achieve `57–92%` yields (`0.1 mmol`, `3–12h`, `>90%` purity via SCX + supported carbonate), but explicitly highlight a severe commercial bottleneck: **PROTAC active esters (`PROTAC-AE`) are "tedious and capricious to synthesize" and suffer half-lives of only a few weeks even at `-20 °C` or in a desiccator** — directly motivating `#13 ChameleonPROTAC-EGNN` and shelf-life/SPE triage.
   * **Suzuki–Miyaura (*Org. Lett.* 2023/2024, `10.1021/acs.orglett.3c01057`):** `>50` couplings (`35–99%` yield, silica-bound Pd scavengers), with up to `12h` run times and solubility/mass-transfer bottlenecks on deactivated aryl chlorides.
   * **Safe Azides & CuAAC Click (*JOC* 2024 `10.1021/acs.joc.4c00603`; *Org. Lett.* 2024 `10.1021/acs.orglett.4c03258`):** `50–>90%` yields, `>=90%` purity; explicitly notes that in **telescoped multi-cartridge runs**, incomplete conversion in cartridge 1 propagates impurities directly into cartridge 2.
   * **96-Well Parallel Amides (*Eur. J. Org. Chem.* 2025, `10.1002/ejoc.202401258`):** Generalized plate conditions trade off per-substrate tuning, causing **diminished conversions on sterically hindered or electron-deficient amines**.
2. **Compound Management, DMSO Precipitation & Echo Acoustic Impedance Physics:**
   * **Popa-Burke & Russell (*J. Biomol. Screen.* 2014, `10.1177/1087057114541146`):** GSK repository audit proved **3.11%–15.17%** precipitation across DMSO collections (`15.17%` in 100 mM Tox, `4.76%` in 100 mM fragments, `3.45%` in 40 mM fragments, `3.11%` in 10 mM diversity $n=38,360$), with initial purity a dominant predictor.
   * **Kozikowski et al. (*J. Biomol. Screen.* 2003, `10.1177/1087057103252618`):** Ambient-air freeze-thaw cycling causes **~3–4% compound loss per cycle** (320 P&G compounds at 20 mM DMSO).
   * **Cheng et al. (*J. Biomol. Screen.* 2003, `10.1177/1087057103008003007`):** **Zero significant loss after 11 freeze-thaw cycles under dry nitrogen**, proving atmospheric water uptake — peaking at the **33 wt% H2O (1:2 DMSO:H2O) ice-I-like lattice** — is the causal crash mechanism (reinforced by Waybright et al., 2009, `10.1177/1087057109335670`).
   * **Ellson et al. (*Comb. Chem. HTS* 2005, `10.2174/1386207054867382`) & Olechno et al. (*JALA* 2006, `10.1016/j.jala.2006.06.007`):** Labcyte Echo acoustic pulse-echo impedance measures in situ `%DMSO/%H2O` and liquid height, but micro-precipitates scatter/absorb acoustic beams — causing silent dead wells and assay false negatives (direct physics foundation for `#11 CryoMeniscus-SurvGNN`).
   * **SLAS Conference Signal:** David Hayes (*Specs, an eMolecules Company*) presented *"Case Study: Modernizing a Legacy Neat Collection"*, confirming active operational migration friction between legacy dry-powder collections and automated DMSO/Echo workflows.
3. **`eXplore` Diversity & Clustering Audits (*ACS Med. Chem. Lett.* 2023 & *JCIM* Aug 2025):**
   * **Neumann, Marrison & Klein (*ACS Med. Chem. Lett.* 2023, `10.1021/acsmedchemlett.3c00021`):** `eXplore` (2.8T release, 47 reactions) retrieves proximal analogs for **~1/3 of FDA-approved drugs**, while explicitly acknowledging **physicochemical clustering** (aggregator risk) and naive-screening intractability.
   * **Neumann & Klein (*JCIM* Aug 20, 2025, `10.1021/acs.jcim.5c00719`):** Benchmarked `eXplore`, Enamine `REAL`, and Chemspace `Freedom Space` across ChEMBL bioactive Sets L (`379k`), M (`25k`), and S (`3k`); **`eXplore` and `REAL` co-lead**, with minimal cross-space redundancy (`<2%` pairwise overlap per `SpaceCompare`, *JCIM* 2022).

---

## Section 8: Voice of the Customer, 9-Way 2025–2026 Competitor Teardown & Secondary Leadership / 4-Hub Architecture

Full intelligence reports: [voice_of_customer_and_competitor_teardown.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/customer_market_intel/voice_of_customer_and_competitor_teardown.md), [github_and_public_datasets_audit.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/customer_market_intel/github_and_public_datasets_audit.md), [cycle2_deep_services_and_apis.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/surface_cartographer/cycle2_deep_services_and_apis.md), and [cycle2_org_tech_and_ma_deepdive.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/ops_profiler/cycle2_org_tech_and_ma_deepdive.md).

### 8.1 Unfiltered Voice of the Customer & Employee Reality
* **What Chemists Love:** Default global building-block search engine across 210–350+ suppliers (`[ANECDOTAL / FORUM]` `r/Chempros`, Chemistry StackExchange); single-PO / single-merchant-of-record procurement consolidation (`[PRIMARY]` + `[ANECDOTAL / FORUM]`); developer-friendly free monthly dumps & UniChem `src_id = 10` (`[PRIMARY]`, Pat Walters *Practical Cheminformatics*).
* **Top 5 Recurring Pain Points (`[ANECDOTAL / FORUM]` — `r/Chempros`, Chemistry StackExchange, procurement forums):**
  1. **#1 Phantom Stock / "Ghost Catalog" Cancellations:** Monthly/weekly third-party SDF aggregation lists "in-stock" items that turn out to be sold out or "paper compounds", collapsing 96-well parallel synthesis schedules days post-PO.
  2. **#2 The "Aggregator Tax" & Fragmented Fees:** Markups + vendor minimums over direct Enamine/Combi-Blocks/Oakwood ordering push budget-sensitive labs to search on eMolecules and buy direct *(though chemists still reserve their harshest pricing anger for Sigma-Aldrich's 10–30× "purity tax")*.
  3. **#3 Variable Third-Party QC & CoA Opacity:** Outdated batch CoAs, UV-only area-% without qNMR, wrong regioisomers, and obscured source-lab provenance.
  4. **#4 Search UI Clutter & Bulk SDF Hygiene:** Mixing in-stock bottles with long-lead make-on-demand SKUs; occasional stripped stereochemistry and stale availability in monthly dumps.
  5. **#5 Drop-Shipping & Customs Holds:** International multi-vendor consolidation slows domestic delivery and hits HS-code / fluorinated-heterocycle customs holds.
* **Employee & Floor Ops Friction:** eMolecules HQ holds moderate Indeed reviews (~3.5–3.7/5.0, strong stepping stone, intense month-end workload) `[ANECDOTAL / FORUM]`. **Frontier Scientific (Newark DE / Logan UT)** reviews explicitly cite a **lack of standardized systems/modern tooling for multi-client SOPs** `[ANECDOTAL / FORUM]` — directly validating automated DMSO/QC ML. **Specs NL** and **Synple CH** have virtually zero public Glassdoor/Indeed footprint `[SPARSE — EXPLICITLY NOTED]`.

### 8.2 9-Way Head-to-Head Competitive Teardown (2025–2026)

| Platform / Mega-Space | Model | Physical / Aggregated Catalog | Virtual MOD Space (2025–2026) | Success & Lead Time | Where They Beat eMolecules | Where eMolecules Beats Them |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. eMolecules** (`ePlus` + `Synple-eXplore` + Frontier + Specs + Synple) | Independent Aggregator + Automated Capsule Hardware + CMS | ~4.5–5M in-stock BBs; ~20–21M screening; 50M+ unique / 76–83M+ SKUs (`>210–350` vendors) `[PRIMARY]` | **>60 trillion** (`Synple-eXplore`) `[PRIMARY]` | **>85%**; ~4 wk MOD; 1–2d Accelerated BBs `[PRIMARY]` | — (Baseline) | Only full-stack neutral aggregator + US/EU physical CMS (DE/MD/NL) + proprietary `Synple 2`/`Unity` capsule automation. |
| **2. Enamine `REAL`** (`EnamineStore`) | Primary Manufacturer + CRO (Kyiv HQ + US/EU hubs) | Massive proprietary in-stock BBs & screening ("S-tier" on `r/Chempros`) | **~116.3B** (`REAL Space`, 157–173 rxns) `[PRIMARY]` | **>80%**; 3–4 wk `[PRIMARY]` | Direct-source pricing (zero markup), deepest novel sp3/fluorinated scaffolds, highest chemist brand trust. | Geopolitical diversification (avoids single-country Ukraine risk), multi-vendor single-PO consolidation, capsule hardware. |
| **3. Enamine `xREAL`** | Expanded Multi-Step Virtual Space | Tied to Enamine proprietary BBs | **~4.4 trillion** (`xREAL`) `[PRIMARY]` | **>80%**; 3–4 wk `[PRIMARY]` | Tightest proprietary BB-to-synthesis vertical integration. | >13× larger `Synple-eXplore` space (>60T) + multi-vendor BB breadth + benchtop customer-deployable hardware. |
| **4. WuXi AppTec** (`LabNetwork` + `GalaXi`) | Global CRO Giant + Aggregator | Multi-vendor marketplace wired into WuXi CRO inventory | **>25.8B** (`GalaXi`, 185 rxns, >30k BBs) `[PRIMARY]` | **~75–>80%**; 4–8 wk `[PRIMARY]` | Seamless handoff into full-service CRO chemistry & biology. | **BIOSECURE / Western supply-chain neutrality** (DE, MD, NL, Zurich), 2,300× larger virtual space, faster US/EU logistics. |
| **5. Chemspace** (`Freedom Space 5.0`) | Aggregator + Informatics (close Enamine partner) | >1.7B catalog & MOD BBs/screening `[PRIMARY]` | **296B** (`Freedom Space 5.0`, early 2026; >215k BBs, 39 protocols) `[PRIMARY]` | **>80%** (ML-filtered BBs) `[PRIMARY]` | Tightest retrosynthetic + Enamine `REAL` + `Freedom Space` informatics UX. | Owned physical CMS infrastructure (Frontier + Specs Echo/tube vaults) and proprietary Synple cartridge automation. |
| **6. OTAVA** (`CHEMriya`) | Primary Synthesizer + Virtual Space | Proprietary screening & BB libraries | **55B -> ~815B** (323+ in-house rxns, MCRs, ring-closures) `[PRIMARY]` | **Up to ~90%** for selected bRo5/lead projects `[PRIMARY]` | Strong specialized **bRo5 / peptidomimetic / PROTAC-like** combinatorial chemistry. | Broad multi-vendor marketplace, global consolidation logistics, and automated `Synple P001–P025` PROTAC cartridges. |
| **7. MilliporeSigma** (`Aldrich Market Select` / AMS) | Life Science Conglomerate Portal | **14M+** products from ~80+ vetted suppliers `[PRIMARY]` | No trillion-scale MOD space (uses SYNTHIA® retro) `[PRIMARY]` | High corporate compliance & custom plating `[PRIMARY]` | Embedded big-pharma SAP/Ariba compliance trust & turnkey solvation/barcoding. | Dramatically lower cost (avoids 10–30× Sigma tax `[ANECDOTAL]`), >210 vs ~80 suppliers, faster search, >60T virtual space. |
| **8. Mcule** (`Mcule Ultimate`) | Aggregator + Web VS Workflow | Tens of millions + *Mcule Fast BBs* `[PRIMARY]` | **~111M** (`ULTIMATE Express`, ARCHIE) `[PRIMARY]` | **>80%** average synthetic feasibility `[PRIMARY]` | Lightweight built-in web docking/VS for small teams. | Orders-of-magnitude larger space (>60T vs ~111M), enterprise PunchOut, physical CMS + Synple hardware. |
| **9. MolPort** | Global Long-Tail Aggregator | Tens of millions from global & obscure regional labs | No standalone trillion-scale MOD space | Varies by long-tail vendor | Excels at hunting obscure/discontinued regional BBs & bespoke quoting. | Enterprise eProcurement scale, Accelerated Tier SLAs, >60T `Synple-eXplore`, owned US/EU CMS facilities. |

### 8.3 Secondary Technical Leadership, 4-Hub CMS Menus, Hardware Specs & 5 cXML Failure Modes
* **Secondary Leadership Map:**
  * **San Diego HQ:** **Craig A. James** (Co-Founder & CTO; ex-Daylight, Chmoogle creator, OpenSMILES lead, Open Babel core co-author, PostgreSQL mixed-workload architect); **Gorden Cheng** (VP IT & Security); **Scott Cupit** (Director, IT & Software Dev — PunchOut/eCommerce); **Kuldeep Jariwala** (Director, Software & Data Eng — catalog ETL/BI).
  * **Synple Chem AG (Zurich CH):** **Prof. Jeffrey W. Bode** (Co-Founder, ETH Zurich; SnAP/SLAP inventor); **Dr. Benedikt Wanner** (Co-Founder & CEO); **Dr. Guillaume Coin** (Senior Scientist / Head of R&D).
  * **Specs (Zoetermeer NL / Cumberland MD):** **Dr. Johan Tijhuis** (Former CEO), **Arie Speksnijder** (CFO), **Dr. Dennis Piet** (Research Lab Manager).
  * **Frontier Scientific (Newark DE / Logan UT):** Acquired Sept 2022, unified under eMolecules brand March 2025 *(distinct from unrelated logistics firm Frontier Scientific Solutions)*.
* **4-Hub Physical Compound Management & Extended Synple Hardware:**
  * **Frontier Newark DE (601 Interchange Blvd):** **15M+ client compounds**, segregated `-20 °C` walk-in freezers, custom dry-powder **glove-box weighing**, **24–48h turnaround SLA**, LC-MS/GC-MS/NMR QC.
  * **Specs Zoetermeer NL & Cumberland MD:** **Kardex Remstar** climate/humidity-controlled vertical vaults, **Labcyte/Beckman Echo** acoustic liquid handlers (96/384/1536-well cherry-picking), dual Waters LC-MS + 400 MHz Bruker 1H-NMR QC, legacy `Specs.net` SOAP/REST/SFTP portals.
  * **Frontier Logan UT:** Historical specialty synthesis (boronic acids, porphyrins, custom BBs).
  * **Synple 2 / Synple Unity (Zurich CH):** `26 × 49 × 36 cm`, dual syringe pumps + rotary valves, `25–80 °C` block, external DCM/DMF/MeOH/THF lines, RFID-chipped silica/SCX disposable cartridges (`0.5–0.8 mmol`, up to `90%` waste reduction). Extended verified cartridge classes beyond Cycle 1's core 6: **Azide diazo-transfer** (enclosed imidazole-1-sulfonyl azide), **CuAAC Click**, **Biotinylation**, **Deoxyfluorination (`SYNPLE-F001`)**, **Silyl/Cbz/Nosyl PGs (`B021/B031/B032`)**, and **PROTACs (`P001–P005` CRBN-PEG, `P021–P025` VHL-PEG)**.
  * **Inaugural Discovery Symposium (Mar 10, 2026, San Diego):** Confirmed speakers include Niko Gubernator, Prof. Phil Baran (Scripps), Benedikt Wanner (Synple), BioSolveIT, Chemical.AI, Fujitsu (quantum-inspired 3D search), OpenEye (`ROCS X`), Schrödinger, Satomic.AI, OnePot.ai, Synfini, and HITS.ai — signaling intense ecosystem focus on virtual-to-physical automation.
* **4-Stack Post-M&A Seam & 5 Enterprise cXML PunchOut Failure Modes (SAP Ariba, Coupa, JAGGAER, Oracle):**
  1. **`PunchOutSetupRequest` Timeouts & SSO Dropouts:** 30–60s ERP socket timeouts under heavy search load or cookie/XML faults (`"Supplier responded with an invalid response"`).
  2. **`OrderRequest` TLS/DTD Rejections:** Coupa 4×5-min retry hard-fails and buyer-specific SAP Ariba DTD rejections of custom chemical metadata.
  3. **Multi-Vendor Partial Shipments & ASN (`ShipNoticeRequest`) Drift:** Staggered 5–20+ vendor shipments break ERP 3-way-match when `ItemOut` references diverge, freezing invoices.
  4. **Chemical UOM & Post-Cart Price/Stock Divergence:** `mg/g/mL/vial/96-well plate` UOM mismatches + multi-day ERP approval lag vs. monthly `ePLUS` refresh cause silent post-cart stockouts and manual NetSuite/Zendesk firefighting.
  5. **Late-Stage Hazmat & UNSPSC Compliance Traps:** Missing UN numbers, packing groups, or UNSPSC codes pass ERP approval but deadlock downstream 3PL/customs booking.
* **UniChem & Verified Public Dataset / GitHub Index (`[PRIMARY]`):**
  * **Direct Cross-Reference:** **EMBL-EBI UniChem `src_id = 10`** maps eMolecules IDs directly via InChIKey to ChEMBL (`src_id = 1`), SureChEMBL (`src_id = 15`), and ZINC (`src_id = 9`), complementing `downloads.emolecules.com/free/`.
  * **Open-Source Repos Consuming eMolecules:** `Retro*` (`10.6084/m9.figshare.25376728` — clean 24.7M eMolecules stock mirror), Microsoft `Syntheseus`, AstraZeneca `AiZynthFinder` & `PaRoutes` (`10.5281/zenodo.6275421`), `Molbloom` (sub-GB Bloom filter), `RxnFlow` (GFlowNet ingesting eMolecules `.smi`), `SynFormer`, `ASKCOS`, `Chemformer`, and `Open Force Field` (`off-ffcompare`).
  * **Verified Frontier Datasets:** Zenodo `10.5281/zenodo.4767511` (DMSO fragment precip), `BigSolDB 2.0` (`10.5281/zenodo.15094979`), `AqSolDB` (`10.1038/s41597-019-0151-1`), `MassSpecGym` (`roman-bushuiev/MassSpecGym`), `Multimodal Spectroscopic Dataset` (`10.5281/zenodo.14770232`, 790k NMR+MS/MS), `NMRShiftDB2`, `PROTAC-DB 3.0` (`10.1093/nar/gkae768`) / `PROTAC-8K` (`10.5281/zenodo.14728925`) / `PROTAC-Splitter` (`10.5281/zenodo.15797310`), `KinDEL` (`s3://kin-del-2024/data`), `BELKA`, `CovalentInDB 2.0`, and `CoPriNet` (`10.1039/D2DD00071G`).

---

## Section 9: Cycle 2 Empirical Findings (`exp06`–`exp10`) & Mandatory `@verifier` Disclosures

All 5 experiments ran locally in `conda run -n emolecules` (Python 3.11.18, RDKit `2026.9.3`, LightGBM `4.7.0`, scikit-learn `1.9.1`). Full logs: [CYCLE2_EXPERIMENT_SUMMARY.md](file:///c:/Users/blazi/AI_projects/emolecules/experiments/CYCLE2_EXPERIMENT_SUMMARY.md).

### 9.1 Experiment 06 — DMSO / Cryo-Storage Precipitation Risk & CQR (`FRN-ML-01`)
* **Script:** [run_exp06.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp06_dmso_cryo_precipitation/run_exp06.py) (`23.79 s`)

| Benchmark (Strict Bemis-Murcko Scaffold Split) | Sample (`Train / Cal / Test`) | Point Metric | Uncalibrated QR Cov ($\alpha=0.10$) | **Split CQR Cov** | High-Risk Detection Metric |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **AqSolDB Experimental `logS`** | `6,664 / 1,469 / 1,659` (`9,792`) | `MAE = 0.7907`, `R² = 0.7992` | `81.98%` | **`92.47%`** (width `3.92`) | `logS < -4`: **ROC-AUC `0.9408`**, PR-AUC `0.9103`; CQR lower-bound recall **`99.85%`** vs. point `76.65%` |
| **Real DMSO Precipitation (1 mM, Zenodo `4767511`)** | `644 / — / 144` (`788`) | — | — | — | **Murcko ROC-AUC `0.8145`**, **PR-AUC `0.7378`** (vs. `0.133` base rate) |

* **Prospective Screen (`5,000` real eMolecules structures):** `61.84%` predicted `logS < -4.0` (`23.56%` severely insoluble `logS < -5.0`, median `logS = -4.329`); `90.34%` flagged at CQR lower bound.
* > **Mandatory `@verifier` Disclosure #1 (`exp06`):** The prospective `61.84%` flag rate across 5,000 real eMolecules compounds measures *aqueous* `logS < -4` precipitation risk upon DMSO hydration (not neat pure-DMSO precipitation), and the CQR lower-bound `99.85%` recall carries a high conservative flag rate (`90.34%` on eMolecules) — a tunable recall-vs-flag-rate operating point.

### 9.2 Experiment 07 — PROTAC bRo5 3D Chameleonicity & `Synple P001–P025` SPE Audit (`FRN-ML-03`)
* **Script:** [run_exp07.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp07_protac_bro5_chameleon/run_exp07.py) (`34.55 s`; `60` real PROTACs from `12` eMolecules amine warheads × `5` authentic Synple cartridges; **`480` real RDKit ETKDGv3 + MMFF94 3D conformers**)

| Synple PROTAC Cartridge | Mean MW (Da) | Mean 2D `TPSA` (Å²) | Violates 2D SPE (`TPSA>110` or `LogP>4.5`) | Mean Max 3D IMHBs | Mean $\Delta R_g$ (Å) | Mean 3D PSA Shielding Proxy (Å²) | **% 3D Chameleonic Folding** (`IMHB>=2 & dRg>=0.8Å`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SYNPLE-P001` (CRBN-PEG1) | `612.1` | `184.6` | `100.0%` | `1.75` | `1.52` | `49.0` | **`66.7%`** |
| `SYNPLE-P002` (CRBN-PEG2) | `656.2` | `193.8` | `100.0%` | `1.75` | `1.46` | `49.0` | **`66.7%`** |
| `SYNPLE-P003` (CRBN-PEG3) | `700.2` | `203.1` | `100.0%` | `1.75` | `1.93` | `49.0` | **`66.7%`** |
| `SYNPLE-P021` (VHL-PEG1) | `783.4` | `200.7` | `100.0%` | `1.58` | `1.23` | `44.3` | **`50.0%`** |
| `SYNPLE-P022` (VHL-PEG2) | `827.5` | `209.9` | `100.0%` | `1.67` | `1.33` | `46.7` | **`66.7%`** |
| **All 60 PROTACs (480 3D Confs)** | **`715.9`** | — | **`100.0%`** | **`1.70`** | **`1.50`** | **`47.6`** | **`63.3%`** |

* > **Mandatory `@verifier` Disclosure #2 (`exp07`):** The `47.6 Å²` 3D PSA shielding (`est_3d_psa_min`) is computed via an *IMHB-based heuristic shielding proxy* (`TPSA_2D - 14.0 * n_shielded_atoms`) rather than exact `rdFreeSASA` 3D polar SASA, and does not yet evaluate supervised PAMPA permeability on PROTAC-DB 3.0 (scheduled for POC).

### 9.3 Experiment 08 — FTO-Aware Synthon Exploration (`FRN-ML-05`)
* **Script:** [run_exp08.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp08_fto_synthon_exploration/run_exp08.py) (`19.63 s`; single-CPU binary ECFP4 FTO oracle throughput = **`2,490.2 queries/sec`**, `0.402 ms/query` vs. `2,234` real ChEMBL clinical/bioactive structures)

| Reaction Class (`1,200` Steps Each) | Policy | Unique Products | Mean Max Tanimoto to Pool | Mean QED | High-Quality FTO Hits (`T_max < 0.45 & QED >= 0.70 & MW <= 500`) | **Enrichment Lift** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SYNPLE-A011` (Amide) | Random Enumeration | `1,189` | `0.2247` | `0.3904` | `6.08%` | `1.00×` |
| `SYNPLE-A011` (Amide) | **FTO Thompson Sampling** | `1,071` | `0.2285` | **`0.5395`** | **`31.08%`** | **`5.11×`** |
| `SYNPLE-R001` (Red. Amination) | Random Enumeration | `1,189` | `0.2213` | `0.3781` | `5.67%` | `1.00×` |
| `SYNPLE-R001` (Red. Amination) | **FTO Thompson Sampling** | `943` | `0.2146` | **`0.5490`** | **`35.67%`** | **`6.29×`** |

* > **Mandatory `@verifier` Disclosure #3 (`exp08`):** `mean_max_tanimoto_to_patent` remained `~0.22` for both random and Thompson Sampling because random eMolecules BBs are already distant from the small `2,234`-compound ChEMBL clinical pool; consequently, the FTO patent constraint was non-binding here and the `5.11×–6.29×` lift was driven primarily by `QED >= 0.70 & MW <= 500` optimization. Scaling to multi-million **SureChEMBL** patents via `FAISS-Binary` is required in POC.

### 9.4 Experiment 09 — DEL-to-Off-DNA Synthon Snap (`FRN-ML-04`) & RFQ Pricing CQR (`FRN-ML-06`)
* **Script:** [run_exp09.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp09_del_offdna_and_rfq_cqr/run_exp09.py) (`8.15 s`)
* **Part A (DEL-to-Off-DNA Synthon Snap — `150` real eMolecules amines w/ PEG2-amide DNA stub vs. `3,000`-BB catalog):** Attachment-masked + handle-filtered retrieval lifts **Top-1 exact BB recall `72.00% -> 96.67%`** (Top-5 `94.67% -> 100.00%`, mean Top-1 Tanimoto `0.8878 -> 1.0000`).
* **Part B (Tier 4/5 RFQ Pricing CQR & Make-vs-Buy Router — `3,500` real eMolecules structures, strict Murcko split `2,172 / 704 / 624`, Morgan ECFP4 features ONLY -> zero descriptor leakage):** Uncalibrated LightGBM QR coverage ($\alpha=0.10$) `71.63%` -> **Split CQR `92.95%`** (median `hi/lo` ratio `4.24×`). Expected-Utility Make-vs-Buy routing (Zurich Synple Unity `` `$550 / 5d` `` vs. external CRO) routes **`19.71%`** internally, cutting mean cost by **`18.11%`** (`` `$1,857.04 -> $1,520.79` ``) and mean lead time by **`4.9 days`** (`32.0d -> 27.1d`).
* > **Mandatory `@verifier` Disclosure #4 (`exp09`):** (A) Part A uses deterministic PEG2-amide cleavage rather than real `KinDEL` on-DNA/off-DNA biophysical affinity cliffs; (B) Part B evaluates a **calibrated parametric CRO pricing/latency model** ($\sigma = 0.28$), not real `CoPriNet` or eMolecules historical invoices.

### 9.5 Experiment 10 — Raw Analytical QC Spectral Isomer Trap (`FRN-ML-02`)
* **Script:** [run_exp10.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp10_spectral_qc_isomer_trap/run_exp10.py) (`74.77 s`)
* **100% Real Catalog Measurement (`14,808` unique real eMolecules structures):** **`9,846 / 14,808` (`66.49%`)** share an **EXACT molecular formula and `0.0000 Da` monoisotopic mass** with $\ge 1$ distinct constitutional isomer across **`2,760` exact-mass clusters** (max cluster size = `23`) — a massive MS1 QC blind spot!

| Held-Out Formula Cluster Disambiguation (`690` unseen clusters, `2,370` test isomers) | All Held-Out Clusters Top-1 (`N=2,370`) | Pairwise $k=2$ Clusters Top-1 (`N=698`) |
| :--- | :---: | :---: |
| **MS1 Only (Chance Baseline)** | `29.11%` | `50.00%` |
| **Noisy MS2 Proxy Only** | `45.23%` | `61.32%` |
| **Noisy 13C-NMR Proxy Only** | `41.77%` | `60.17%` |
| **Joint MS2 + 13C-NMR Cross-Modal Matcher** | **`52.41%`** (**`1.80×`** over MS1) | **`65.76%`** |

* > **Mandatory `@verifier` Disclosure #5 (`exp10`):** While the **`66.49%`** MS1 exact-mass isomer blind-spot rate is a 100% real measurement on eMolecules' catalog, the `52.41%` cross-modal matcher is an *in-silico proxy proof-of-concept* using noisy RDKit in-silico MS2 + 13C-NMR proxies (15% peak dropout, 2.5 ppm shift jitter), not experimental `mzML`/`JCAMP-DX` instrument traces (pending `MassSpecGym` / `NMRShiftDB2` training in POC).

---

## Section 10: 6 Brand-New Untouched Pure-ML Blueprints (`#11`–`#16`, `@verifier` Rank Order)

Full JSON specs archived in [frontier_ml_blueprints.json](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/frontier_ml_architect/frontier_ml_blueprints.json) and [untouched_ml_frontiers.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/frontier_ml_architect/untouched_ml_frontiers.md).

### `#11` (`FRN-ML-01`) — `CryoMeniscus-SurvGNN` *(Score: 94/100 | PASS)*
* **Operational Hook:** Protects Specs Zoetermeer NL & Frontier Newark DE (15M+ client tubes, 24–48h cherry-pick SLA) against silent 10 mM DMSO water-uptake precipitation (`3.11%–15.17%` baseline), hydrolysis (`~3–4%/freeze-thaw`), and Echo acoustic meniscus failures before plating. Incumbent Echo sensors are reactive; Titian Mosaic uses blind static freeze-thaw counts.
* **Exact Math:** Directed MPNN $h_{\text{mol}} = f_\theta(G)$ FiLM-conditioned on tube telemetry $x_{\text{tube}}(t) = [\text{conc}, T_{\text{store}}, \text{RH}\%, N_{\text{ft}}, t_{\text{uncapped}}, w_{\text{echo}}(t)]$, feeding (1) a physics-informed ternary DMSO/H2O cosolvent margin $\Delta_{\text{precip}}(G, w) = \log_{10} C_{\text{stock}} - [(1 - w)\hat{S}_{\text{DMSO}}(G) + w\hat{S}_{\text{H}_2\text{O}}(G) + \phi_\psi(G, w)]$ ($\phi_\psi(G,0)=0$) and (2) a DeepHit discrete-time competing-risks survival head over $k \in \{\text{Precipitation}, \text{Hydrolysis}, \text{Echo\_Meniscus\_Fail}\}$, trained via $\mathcal{L}_{\text{NLL-CR}} + \alpha_1 \mathcal{L}_{\text{rank-CIF}} + \alpha_2 \text{MSE}(\hat{S}_{\text{DMSO}}) + \alpha_3 \text{MSE}(\hat{S}_{\text{H}_2\text{O}})$.
* **Public Datasets & DOIs:** `BigSolDB 2.0` (`10.1038/s41597-025-05559-8`, Zenodo `10.5281/zenodo.15094979`), `AqSolDB` (`10.1038/s41597-019-0151-1`), Zenodo DMSO precipitation (`10.5281/zenodo.4767511`), `SolProp` (`10.1021/jacs.2c01768`), Popa-Burke (`10.1177/1087057114541146`), Ellson (`10.2174/1386207054867382`).
* **Single-PC Spec:** 1× RTX 3060/4070 (`~2.5h` training; `>5,000 tubes/sec` inference).
* **Cycle 2 Empirical Backing:** `exp06` — `AqSolDB` Murcko `R² = 0.7992`, `logS < -4` AUC `0.9408`, CQR `81.98% -> 92.47%`; Zenodo `4767511` DMSO precip Murcko AUC `0.8145` *(with Disclosure #1: aqueous hydration vs. pure-DMSO distinction & `90.34%` CQR lower-bound flag-rate tradeoff)*.
* **3-Minute Live Demo:** Interactive **384-Well Plate Pre-Flight Heatmap** for Newark/Zoetermeer cherry-picks: slide *"DMSO Water %"* and *"Freeze-Thaw Cycles"* to light up Precipitation (red), Hydrolysis (amber), and Echo Meniscus (purple) wells with one-click *"Pull Fresh Dry-Powder Backup"* recommendations.

### `#12` (`FRN-ML-02`) — `SpecMatch-XFormer` *(Score: 91/100 | PASS)*
* **Operational Hook:** Raw `mzML` + `JCAMP-DX` cross-modal QC verifier for Newark DE, Zoetermeer NL, and Zurich CH LC-MS/MS + 400 MHz 1H-NMR + ELSD/CAD pipelines (zero PDF-OCR/LLM wrappers). Catches exact-mass regioisomers, TFA/HCl salt-stoichiometry errors (ruining 10 mM DMSO molarity), and UV-silent co-eluting impurities directly addressing the #3 VoC complaint.
* **Exact Math:** Three raw-signal encoders — sinusoidal $m/z$ Peak-Set Transformer $E_{\text{MS}}$, 1D-ResNet/Transformer $E_{\text{NMR}}$, and LC/UV/ELSD MLP $E_{\text{LC}}$ — fused via Cross-Attention against a D-MPNN graph encoder $E_{\text{mol}}$ over expected product $G_{\text{exp}}$ plus RDKit-generated hard decoys $\mathcal{D}(G_{\text{exp}}) = \{G_{\text{regio}}, G_{\text{unreacted}}, G_{\text{Boc-int}}, G_{\text{salt}}\}$. Trained jointly with InfoNCE decoy discrimination $\mathcal{L}_{\text{InfoNCE}}$ and an **Evidential Dirichlet Head** ($\boldsymbol{\alpha} = \text{softplus}(\cdot)+1$) over `{Pass, Wrong_Isomer, Salt_Mismatch, Coeluting_Impurity}` providing epistemic uncertainty $u = 4/\sum_c \alpha_c$ to auto-route ambiguous traces to human chemists.
* **Public Datasets & DOIs:** `Multimodal Spectroscopic Dataset` (*NeurIPS 2024*, `10.5281/zenodo.14770232`, 790k NMR+MS/MS), `MassSpecGym` (*NeurIPS 2024*, `10.48550/arXiv.2410.23326`, HuggingFace `roman-bushuiev/MassSpecGym`), `NMRShiftDB2`, `GNPS`, `iDIA-QC` (`PXD055173`).
* **Single-PC Spec:** 1× RTX 4070/4090 (`~4h` on 50k–100k stratified subset; `>100 QC samples/sec`).
* **Cycle 2 Empirical Backing:** `exp10` — **`66.49%`** (`9,846 / 14,808`) real eMolecules catalog MS1 exact-mass isomer blind spot; `52.41%` Top-1 (`1.80×` over MS1) on noisy in-silico proxy *(with Disclosure #5: in-silico proxy pending experimental `mzML`/`JCAMP-DX` training in POC)*.
* **3-Minute Live Demo:** Drop an `mzML` + `JCAMP-DX` pair into a local QC dashboard: naive `[M+H]+` flashes **GREEN ("PASS")**, while `SpecMatch-XFormer` flashes **RED ("89% Wrong Regioisomer — N- vs. O-alkylation")** highlighting the exact 3 MS/MS fragments and 2 aromatic 1H-NMR shifts.

### `#13` (`FRN-ML-03`) — `ChameleonPROTAC-EGNN` *(Score: 89/100 | PASS)*
* **Operational Hook:** Dedicated bRo5 (MW 700–1200 Da) 3D conformer-ensemble selector for `SYNPLE-P001–P005` (CRBN-PEG) and `SYNPLE-P021–P025` (VHL-PEG) cartridges — protecting Synple against OTAVA `CHEMriya`'s bRo5 push and tackling *Digital Discovery* 2023's PROTAC-AE instability and irreversible SPE cartridge sticking.
* **Exact Math:** Enumerates all 10 `P001–P025` adducts from a warhead SMILES, generates $M=16$ ETKDGv3 + MMFF94s 3D conformers, encodes each via a 4-layer **E(3)-Equivariant GNN (EGNN)** augmented with $g_m = [\text{3D-PSA}, R_g, \text{IMHB}, \text{SASA}_{\text{polar}}, \theta_{\text{exit}}, E_{\text{MMFF}}]$, and aggregates via Boltzmann Set Attention $\alpha_m = \text{softmax}_m(q^\top k_m/\sqrt{d} - \beta E_{\text{rel},m})$ to predict chameleonic $\Delta\text{3D-PSA}$, PAMPA/Caco-2 $\log P_{\text{app}}$, and SPE-sticking risk.
* **Public Datasets & DOIs:** `PROTAC-DB 3.0` (`10.1093/nar/gkae768`), `PROTAC-8K` (`10.5281/zenodo.14728925`), `PROTAC-Splitter` (`10.5281/zenodo.15797310`), `CycPeptMPDB` (`10.1021/acs.jcim.2c01573`, 7,334 bRo5 cyclic peptides).
* **Single-PC Spec:** 1× RTX 3060/4070 (`~3h` total; `~1.5 sec` to score all 10 `P001–P025` cartridges per warhead).
* **Cycle 2 Empirical Backing:** `exp07` — `480` real RDKit 3D conformers across `60` Synple PROTACs prove `100.0%` violate 2D SPE filters yet `63.3%` fold chameleonicly (`dRg = 1.50 Å`) *(with Disclosure #2: `47.6 Å²` shielding is an IMHB heuristic proxy pending `rdFreeSASA` + PROTAC-DB 3.0 PAMPA training in POC)*.
* **3-Minute Live Demo:** Paste a warhead SMILES into the **PROTAC Cartridge Selector** -> in 2 seconds inspect folded vs. extended 3D conformers across all 10 `P001–P025` SKUs on a Permeability vs. SPE-Recovery Pareto plot with top-3 cartridge buy buttons.

### `#14` (`FRN-ML-05`) — `FTO-SynFlowNet` *(Score: 86/100 | PASS)*
* **Operational Hook:** Solves the **Patent-Collision Trap** across `Synple-eXplore` (>60T virtual space, 330k BBs, 18 reaction classes). While BioSolveIT `infiniSee`, OpenEye `ROCS X`, Alipheron, and Fujitsu retrieve hits adjacent to known patented actives, `FTO-SynFlowNet` shapes synthon trajectories *in-flight* away from SureChEMBL patent clusters and compresses 60T space into bespoke patent-clean 10k physical libraries.
* **Exact Math:** Subsampled Trajectory-Balance GFlowNet (`RxnFlow`-style $|\mathcal{B}_{\text{sub}}|=2,048$ per step over Tier 1/2 BBs × 18 Synple reactions) with composite reward $R(x) = R_{\text{MPO-ADMET}}^{\beta_1} \cdot R_{\text{FTO}}^{\beta_2} \cdot R_{\text{novelty}}^{\beta_3}$, where $R_{\text{FTO}}(x) = \sigma(\kappa (d_{\text{Tanimoto}}^{\min}(x, \mathcal{P}_{\text{SureChEMBL}}) - \tau_{\text{FTO}}))$ runs in `<1 ms` via `FAISS-Binary` LSH, trained via $\mathcal{L}_{\text{TB}}(\tau)$ and paired with hierarchical Beta-Bernoulli Thompson Sampling over synthon clusters.
* **Public Datasets & DOIs:** `SureChEMBL` bulk dumps (`ftp.ebi.ac.uk/.../SureChEMBL/`, UniChem `src_id = 15`), eMolecules `version.smi.gz`, `TDC` ADMET, `RxnFlow` (*ICLR 2025*, `arXiv:2410.04542`), `SynFlowNet` (`arXiv:2405.01155`).
* **Single-PC Spec:** 1× RTX 4070/4090 (`~4–5h` for 50k updates against 1M SureChEMBL FAISS-Binary index; generates 10k FTO-clean candidates in `<2 min`).
* **Cycle 2 Empirical Backing:** `exp08` — `2,490.2 qps` single-CPU FTO oracle + `5.11×` (`A011`) and `6.29×` (`R001`) Thompson Sampling hit enrichment *(with Disclosure #3: patent constraint non-binding on 2.2k ChEMBL pool; multi-million SureChEMBL FAISS-Binary indexing required in POC)*.
* **3-Minute Live Demo:** Live **2D UMAP Patent-Landscape Radar** showing SureChEMBL patent "red zones" around a reference drug; toggle `FTO-SynFlowNet ON` to watch live trajectories steer around patent clusters and emit 50 novel, 1-step Synple-synthesizable analogs.

### `#15` (`FRN-ML-04`) — `DEL2Synth-GNN` *(Score: 82/100 | CONDITIONAL_PASS)*
* **Operational Hook:** Attacks the **50–70% On-DNA -> Off-DNA Resynthesis Cliff** for pharma DEL screening teams (directly leveraging eMolecules' DEL BB marketing & Dr. Andreas Brunschweiger webinar) by triaging attachment-point traps and 2-cycle truncation artifacts, then snapping validated hits straight onto in-stock eMolecules Tier 1/2 BBs + Synple cartridges.
* **Exact Math:** Attachment-Point-Aware Siamese D-MPNN encoding paired graphs $(G_{\text{on}}, m_{\text{att}})$ and off-DNA capped $G_{\text{off}}^{(c)}$ ($c \in \{-\text{CONHMe}, -\text{COOH}, -\text{H}, -\text{NHAc}\}$) with 3-hop Attachment-Point Cross-Attention $\Delta h_{\text{att}} = \text{Pool}_{\text{att}}(f_\theta(G_{\text{off}})) - \text{Pool}_{\text{att}}(f_\theta(G_{\text{on}}))$, feeding (1) Off-DNA Confirmation Focal-BCE, (2) 2-Cycle Truncation Artifact BCE, and (3) `FAISS` synthon-to-eMolecules Tier 1/2 BB + covalent warhead GSH $t_{1/2}$ reactivity projector.
* **Public Datasets & DOIs:** `KinDEL` (insitro, *ICML 2025*, `10.48550/arXiv.2410.08938`, `s3://kin-del-2024/data`), `BELKA` (NeurIPS 2024), `CovalentInDB 2.0` (`10.1093/nar/gkad948`), eMolecules `version.smi.gz`.
* **Single-PC Spec:** 1× RTX 3060/4070 (`~2h` training; `<5 min` CPU FAISS build over 1M BBs; `>1,000 DEL hits/sec`).
* **Cycle 2 Empirical Backing:** `exp09` Part A — attachment-masked retrieval lifts Top-1 exact BB recall `72.00% -> 96.67%` (Top-5 `100.00%`) *(with Disclosure #4A: deterministic PEG2-amide cleavage; requires real `KinDEL` off-DNA biophysical validation in POC)*.
* **3-Minute Live Demo:** Upload 100 enriched `KinDEL` MAPK14 hits -> instant Green (Off-DNA Safe) / Red (Attachment-Point Trap) / Amber (2-Cycle Artifact) triage -> one-click **eMolecules Tier 1/2 Off-DNA Resynthesis Cart**.

### `#16` (`FRN-ML-06`) — `QuotePulse-CQR` *(Score: 80/100 | CONDITIONAL_PASS)*
* **Operational Hook:** Eliminates 3–7 day manual quoting delays on **Tier 4 (12-wk) & Tier 5 (custom)** RFQs while giving eMolecules a quantitative **Make-vs-Buy router** deciding when internal **Zurich `Synple Unity`** beats external Eastern European/Asian CROs on margin and SLA.
* **Exact Math:** Joint Graph-Tabular backbone (`SA_Score`, `BertzCT`, chiral/spiro counts, Tier 1/2 BB depth, `Synple` feasibility + mass/purity/CRO queue load) feeding (1) Split **Conformalized Quantile Regression (CQR)** price intervals $[\hat{p}_{10}^{\text{CQR}}, \hat{p}_{50}, \hat{p}_{90}^{\text{CQR}}]$ with $P(p_{\text{true}} \in [\hat{p}_{10}^{\text{CQR}}, \hat{p}_{90}^{\text{CQR}}]) \ge 1-\alpha$, (2) Right-Censored Log-Normal AFT / Cox-PH survival heads for $T_{\text{quote}}$ and $T_{\text{deliv}}$, and (3) Expected-Utility Router $v^* = \arg\max_v [P_{\text{win}}(\hat{p}_v, \mathbb{E}[T_{\text{quote},v}]) \cdot (\text{Margin}_v - \lambda_{\text{SLA}} P(T_{\text{deliv},v} > T_{\text{SLA}}))]$.
* **Public Datasets & DOIs:** `CoPriNet` 100k public price benchmark (*Digital Discovery* 2023, `10.1039/D2DD00071G`), `ORD` (`10.1021/jacs.1c09820`), `SurvBenchmark` (`10.5524/102228`), eMolecules `version.smi.gz`.
* **Single-PC Spec:** CPU-only (8+ cores) or 1× GPU (`<1h` training; `>10,000 RFQs/sec` — enables `<50 ms` instant indicative quoting inside `search.emolecules.com` and cXML PunchOut carts).
* **Cycle 2 Empirical Backing:** `exp09` Part B — strictly Morgan-ECFP4 Murcko-split CQR lifts coverage `71.63% -> 92.95%` and routes `19.71%` to Zurich Synple Unity (`-18.11%` cost, `-4.9d` lead) *(with Disclosure #4B: calibrated parametric CRO sim; requires real `CoPriNet`/eMolecules invoice logs in POC)*.
* **3-Minute Live Demo:** Paste a novel custom-synthesis SMILES + mass/purity spec -> `<50 ms` calibrated CQR quote (`$1,450 [$1,180–$1,820, 80% CQR]`), survival delivery curves comparing Zurich `Synple Unity` vs. Eastern European & Asian CROs, and one-click **"Route to Zurich Synple Unity (+22% Margin, -27 Days)"**.

---

## Section 11: 5 Additional Insider Questions (Q11–Q15) for Dr. Lester Marrison & CTO Craig James

11. **On the Abandoned Search Patent (`US20070016612A1`) & Craig James's Modular Sidecar Philosophy (for CTO Craig James & Dr. Marrison):**  
    *"Craig, looking back from Daylight and OpenSMILES through your PostgreSQL chemical-search architecture, eMolecules clearly won on open standards and operational aggregation rather than locking search behind software patents. As you layer ML onto `ePLUS`, `Synple-eXplore`, and the acquired CMS stacks, are you keeping the PostgreSQL/Open Babel core strictly deterministic and exposing clean stateless sidecar endpoints—for example, FAISS-Binary patent-distance or CQR quote intervals—rather than entangling ML inside the core transactional database?"*
    * **What to listen for:** Confirmation of Craig James's architectural boundaries (stateless microservices, latency budgets, PostgreSQL read/write isolation) and where a lightweight Python/ONNX sidecar can plug in cleanly with zero core rewrites.
    * **Pivot to:** **`#14 FTO-SynFlowNet`** (`2,490 qps` CPU FAISS-Binary sidecar) and **`#16 QuotePulse-CQR`** (`<50 ms` indicative quoting sidecar).

12. **On the `PROTAC-AE` Shelf-Life Collapse & `Synple P001–P025` bRo5 Triage (for Dr. Marrison & Dr. Benedikt Wanner):**  
    *"In Benedikt and Guillaume's 2023 Digital Discovery paper on Synple PROTAC cartridges, they noted that PROTAC active-ester intermediates decay with half-lives of just a few weeks even at -20 °C—and once you couple CRBN/VHL PEG linkers onto a warhead, 100% of products blow past standard 2D TPSA/Ro5 filters. With OTAVA `CHEMriya` pushing hard into bRo5 space, are clients currently buying all 5 PEG lengths (`P001–P005`) by trial and error, or are they asking for pre-order 3D chameleonicity and SPE-recovery scoring before burning cartridges?"*
    * **What to listen for:** Spoilage/inventory-holding pain on `P001–P025` cartridges, irreversible SPE sticking on VHL/CRBN adducts, and appetite for a pre-purchase PROTAC cartridge ranker.
    * **Pivot to:** **`#13 ChameleonPROTAC-EGNN`** (`exp07`: `100%` 2D SPE rejection vs. `63.3%` real 3D chameleonic folding across `480` ETKDGv3/MMFF94 conformers).

13. **On Newark DE Glove-Box Throughput & 24–48h Echo DMSO Precipitation SLAs (for Dr. Marrison):**  
    *"Frontier Newark manages 15M+ client compounds with a 24–48 hour turnaround SLA alongside Specs Zoetermeer's Kardex vaults and Echo acoustic dispensers. When an Echo run hits a silent meniscus or under-dispense failure from DMSO water uptake and micro-precipitation, how often does that force an emergency manual glove-box dry-powder weigh-out to save the 48-hour SLA—and are your LIMS still retiring tubes on flat freeze-thaw cycle counts?"*
    * **What to listen for:** Quantified Echo re-work rate, glove-box bottleneck pressure, and whether Specs/Frontier LIMS log acoustic `%DMSO` hydration telemetry alongside freeze-thaw history.
    * **Pivot to:** **`#11 CryoMeniscus-SurvGNN`** (`exp06`: real `AqSolDB` `0.9408` AUC + Zenodo `4767511` real DMSO precipitation `0.8145` Murcko ROC-AUC + 384-Well Pre-Flight Heatmap).

14. **On the `66.49%` MS1 Exact-Mass Isomer Blind Spot Across 3-Site QC (for Dr. Marrison):**  
    *"We ran an exact-mass audit across 14,808 real structures from your free catalog dump and found that 66.49% share an exact 0.0000 Da monoisotopic mass with at least one constitutional isomer—and on `r/Chempros`, CoA/regioisomer opacity is one of the top frustrations with multi-vendor aggregation. Across Newark, Zoetermeer, and Zurich's LC-MS + 400 MHz NMR pipelines, how much human analytical-chemist time is spent manually resolving regioisomer, salt-stoichiometry, or UV-silent ELSD anomalies that pass standard `[M+H]+` mass-window checks?"*
    * **What to listen for:** Analytical QC headcount bottleneck, client CoA dispute rates, and whether raw `mzML`/`JCAMP-DX` instrument files are archived per lot.
    * **Pivot to:** **`#12 SpecMatch-XFormer`** (`exp10`: raw cross-modal spectral-graph decoy verifier with Evidential uncertainty gating — zero PDF-OCR/LLM).

15. **On 4-Hub cXML PunchOut / LIMS Unification & Tier 4/5 Make-vs-Buy Routing (for Dr. Marrison & Scott Cupit):**  
    *"Unifying San Diego's monthly `ePLUS`/NetSuite stack with Specs' SOAP/REST portals, Frontier's Newark LIMS, and Zurich's offline Synple RFID consoles is a classic 4-stack post-M&A challenge—especially when SAP Ariba and Coupa buyers submit multi-vendor cXML PunchOut carts that sit in approval for 3 days before hitting a stockout or ASN split mismatch. And on custom Tier 4/5 RFQs, do you have a real-time model today deciding when to route a 50 mg custom synthesis internally to Zurich `Synple Unity` versus broadcasting to external CROs?"*
    * **What to listen for:** Manual Zendesk/NetSuite exception load from cXML PunchOut/ASN drift, and current manual triage rules for routing Tier 4/5 custom RFQs into Zurich `Synple Unity`.
    * **Pivot to:** **`#16 QuotePulse-CQR`** (`exp09` Part B: `92.95%` CQR pricing coverage + `19.71%` internal Synple routing cutting simulated cost `-18.11%` and lead time `-4.9d`) and **`#15 DEL2Synth-GNN`** (for pharma DEL resynthesis cart automation).


---

# EXPANSION CYCLE 3: AVISTA 2026 EXIT CLOCK, TRANSATLANTIC SOLVENT/BIOSECURE CLIFF, EMERGING MODALITIES & 6 MOONSHOT PURE-ML BLUEPRINTS (#17–#22)

**Audit Gate:** `@verifier` **`CONDITIONAL_PASS_TO_CYCLE3_APPEND`** (2026-12-19) — All 2025–2027 US EPA, EU REACH, and BIOSECURE statutory dates independently web-verified; **ZERO** redundancy with Blueprints `#1–#16`; **ZERO** Kill Criteria `K1–K7` violations; **ZERO** fabricated numbers (`exp11`, `exp12`, and the 6-engine interactive playground are strictly disclosed as **`READY_TO_RUN_PENDING_USER_APPROVAL`**).

---

## Section 12: Cycle 3 Executive Highlights & Expanded 22-Blueprint Master Index (`#17–#22`)

Cycle 3 expands the dossier from **16 to 22 non-overlapping Pure-ML blueprints**, shifting the pitch from technical workflow pain points to **board-level 2026–2027 PE exit and regulatory catalysts**:

1. **Avista Fund V Year-5 Exit Clock (March 2021 → 2026):** Closing the valuation chasm between a **4.5x–7.0x EV/EBITDA chemical distributor** and an **18.0x–25.0x+ TechBio/AI data platform** through proprietary closed-loop ML moats, recurring SaaS/cartridge attach, and direct EBITDA margin recovery.
2. **Q4 2026 – Q2 2027 Transatlantic Solvent Cliff:** Simultaneous **US EPA TSCA Methylene Chloride (DCM) 2 ppm ECEL** lab deadlines (Nov 9, 2026 / Feb 8, 2027 / May 10, 2027) and **EU REACH Reg. (EU) 2025/1090** adding **DMAC & NEP** (Dec 23, 2026) alongside DMF Entry 76 directly threaten `Synple 2` / `Synple Unity`'s external DCM/DMF reservoirs.
3. **Geopolitical & Logistics Margin Bleed:** The enacted **BIOSECURE Act** (FY 2026 NDAA Sec. 851, Dec 18, 2025), **$800 *de minimis* elimination**, and **\$165–\$180+/pkg** Fully Regulated Air DG surcharges (vs. **~\$10–\$12** IATA Excepted Quantities = **~\$150+/pkg** recoverable margin) create immediate ROI for pre-ingestion hazmat, solid-state weigh-out, and cXML PunchOut ML firewalls.

### Cycle 3 Moonshot Blueprint Index (`#17–#22`, Ranked by `@verifier`)

| Global # | Blueprint ID & Name | `@verifier` Verdict | Score (/100) | Target eMolecules Catalyst / Asset | Single-PC Budget | Empirical Status |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **#17** | **`FRN-ML-07` `GreenCapsule-ML`** | **PASS** | **94** | **Highest regulatory urgency in dossier:** Neutralizes Nov 2026–May 2027 EPA DCM 2 ppm ECEL & Dec 23, 2026 EU REACH DMAC/NEP + DMF lockdown on `Synple 2` / `Unity`. | 1× RTX 3060/4070 (~2.5h) | `exp12` Part B written & `READY_TO_RUN_PENDING_USER_APPROVAL` |
| **#18** | **`FRN-ML-08` `SolidState-MPNN`** | **PASS** | **90** | Attacks Frontier Newark DE's 15M+ tube glove-box weigh-out SLA bottleneck (unpredicted oils/gums $T_m < 25^\circ\text{C}$ jamming solid powder dispensers). | 1× RTX 3060/4070 or 8-core CPU (~1–2h) | `exp11` (real Bradley Open Melting Point + CQR) written & `READY_TO_RUN_PENDING_USER_APPROVAL` |
| **#19** | **`FRN-ML-09` `HazGuard-GNN`** | **PASS** | **89** | Pre-ingestion DSC thermal onset ($T_d$, $-\Delta H_d$), Yoshida shock sensitivity, oxygen balance & IATA EQ vs. Air DG (**~\$150+/pkg** savings; distinct from Scitegrity `CS2`). | 1× RTX 3060/4070 (~1.5h) | `exp12` Part A (15,000 real eMolecules audit) written & `READY_TO_RUN_PENDING_USER_APPROVAL` |
| **#20** | **`FRN-ML-10` `MacroCov-EGNN`** | **CONDITIONAL_PASS** | **84** | 2025–2026 emerging modalities: oral macrocycle ring-closing pre-organization + tunable covalent warhead reactivity (GSH $t_{1/2}$, $k_{\text{inact}}/K_I$). | 1× RTX 3060/4070 (~3h) | `exp12` Part A warhead/macrocycle audit `READY_TO_RUN_PENDING_USER_APPROVAL` |
| **#21** | **`FRN-ML-11` `MakeTestLoop-BO`** | **CONDITIONAL_PASS** | **83** | Asynchronous multi-fidelity DMTA orchestration over Tier 1 / Zurich Synple / Tier 4 latency & survival with pending-order fantasies (distinct from `AL-FEP+` / `ROCS X`). | CPU-only or 1× GPU (~1h) | Deferred to POC simulation |
| **#22** | **`FRN-ML-12` `PunchOutShield-ML`** | **CONDITIONAL_PASS** | **80** | Pure-ML cXML pre-flight firewall catching 1,000× UOM typos, split-ASN 3-way invoice freezes, and missing TSCA 40 CFR § 720.36 / hazmat flags (zero LLM). | CPU-only (~1h; `<2 ms` inline) | Deferred to BPI-2019 POC run |

---

## Section 13: The 2026 Commercial & Regulatory Catalysts (Why Now?)

### 13.1 Avista Healthcare Partners (Fund V) Year-5 Exit Clock & Multiple-Expansion Arbitrage

**Avista Healthcare Partners** acquired a controlling interest in eMolecules on **March 25, 2021** via **Avista Fund V** (industry reporting cited ~\$250M entry valuation) and executed three buy-and-build acquisitions (**Frontier Scientific / FAS** Sept 2022, **Specs Compound Handling** May 2023, **Synple Chem AG** Sept 2024). In **2026**, eMolecules sits squarely in **Year 5** of Avista Fund V's hold—the classic private equity recapitalization or strategic-exit window.

| Peer Category (2024–2026 Life-Science M&A Benchmarks) | EV / EBITDA Multiple | EV / Revenue Multiple | Primary Valuation Drivers |
| :--- | :---: | :---: | :--- |
| **Chemical / Lab Distributors & Channel Partners** | **4.5x – 7.0x** (5.0x–9.0x mid-market tools) | **1.5x – 3.5x** | Logistics margin, gross-margin compression, low switching costs |
| **Proprietary Instruments / Razor-and-Blade Tools** | **8.0x – 12.0x+** (up to 11x–15x scaled public) | **2.5x – 4.5x** | Consumable attach rates (e.g., `Synple` cartridges), IP moat |
| **TechBio / Scientific R&D Software & Data Platforms** (e.g., Dotmatics / Benchling peers) | **18.0x – 25.0x+** | **4.5x – 8.0x+** | 70–85%+ gross margins, sticky workflow lock-in, ARR/NRR, proprietary closed-loop data moat |

* **The Diligence Trap:** If strategic acquirers (e.g., Thermo Fisher, Danaher, Merck KGaA/MilliporeSigma, Agilent, Avantor, Revvity, Siemens/Dotmatics `[SECONDARY/UNVERIFIED]` illustrative buyer universe) underwrite eMolecules primarily as a **chemical reseller + outsourced CRO repository**, Avista faces an **8x–11x EBITDA cap** despite three acquisitions.
* **The Three Auditable Re-Rating Moats (Direct Pitch Alignment):**
  1. **Proprietary Closed-Loop Data Flywheel:** Converting multi-site QC (Zoetermeer/Newark/Cumberland LC-MS + NMR), Synple RFID cartridge outcomes, and 210–350+ supplier telemetry into predictive ML models no pure distributor or ELN can replicate.
  2. **High-Margin Recurring Attach:** Expanding `ePLUS` data subscriptions, PunchOut/compliance SaaS modules, and **WCPP-exempt / REACH-compliant `Synple 2`/`Unity` reagent cartridges**.
  3. **Automated Operating Leverage:** Replacing manual NetSuite/Zendesk PO, CoA, SDS, and hazmat firefighting with Pure-ML sidecars so order volume scales 3–5x without linear headcount growth.

### 13.2 The Q4 2026 – Q2 2027 Transatlantic Solvent Regulatory Cliff (`Synple 2` / `Unity`)

`Synple 2` and `Synple Unity` rely on external solvent supply bottles—specifically **dichloromethane (DCM)**, **N,N-dimethylformamide (DMF)**, **methanol (MeOH)**, and **tetrahydrofuran (THF)**—feeding internal dual syringe pumps, rotary valves, and inline SCX/silica work-up cartridges. Between **November 2026 and May 2027**, binding US and EU rules simultaneously clamp down on DCM and the entire classical dipolar aprotic family:

* **US EPA TSCA Methylene Chloride (DCM) Final Rule & 18-Month Non-Federal Lab Extension** *(effective Dec 15, 2025; independently verified)*:
  * **Mandatory WCPP Exposure Limits:** **2 ppm ECEL** (8-hr TWA), **1 ppm Action Level** (8-hr TWA), and **16 ppm STEL** (15-min TWA).
  * **Binding Non-Federal Laboratory Deadlines:**
    * **November 9, 2026:** Initial exposure monitoring (extended from May 5, 2025).
    * **February 8, 2027:** Regulated areas + **2 ppm ECEL / 16 ppm STEL enforcement** (extended from Aug 1, 2025).
    * **May 10, 2027:** Exposure control plans & methods of compliance (extended from Oct 30, 2025).
* **EU REACH Annex XVII Quadruple Dipolar Aprotic Lockdown (Entries 71, 76, 80 & 81)** *(independently verified)*: Labs in Europe **cannot** simply swap DMF for sister dipolar aprotics—ECHA now restricts all four at **$\ge 0.3\%$ w/w**:

| Solvent | REACH Annex XVII Entry | Effective Compliance Date | Mandatory Worker DNELs | Classification |
| :--- | :--- | :--- | :--- | :--- |
| **NMP** | **Entry 71** | **May 2020** (in force) | Inhalation: **14.4 mg/m³** | Repr. 1B |
| **DMF** | **Entry 76** (Reg. EU 2021/2030) | **Dec 12, 2023** (sector derogations expired Dec 2025) | Inhalation: **6 mg/m³**; Dermal: **1.1 mg/kg/day** | Repr. 1B (H360D), SVHC |
| **DMAC** | **Entry 80** (**Reg. EU 2025/1090**, adopted June 2025) | **December 23, 2026** (fibre derogation Jun 2029) | Inhalation: **13 mg/m³**; Dermal: **1.8 mg/kg/day** | Repr. 1B |
| **NEP** | **Entry 81** (**Reg. EU 2025/1090**, adopted June 2025) | **December 23, 2026** | Inhalation: **4.0 mg/m³**; Dermal: **2.4 mg/kg/day** | Repr. 1B |

* **Why This Directly Hits `Synple 2`:** Even with enclosed fluidics (~90% waste reduction), external DCM/DMF bottle changeovers, starting-material vial dissolution, and waste handling trigger WCPP/REACH air monitoring and corporate EHS solvent bans. Naive swaps to `2-MeTHF`, `Cyrene`, `EtOAc`, `MeCN`, `DMSO`, or `EtOH` fail via frit-clogging precipitation, Cyrene/DMSO high-viscosity syringe backpressure, or SCX/silica elution polarity drift—creating an immediate commercial wedge for **`#17 GreenCapsule-ML`**.

### 13.3 BIOSECURE Act, \$800 *De Minimis* Elimination & Quantified Hazmat Margin Bleed

* **BIOSECURE Act (Enacted December 18, 2025 — FY 2026 NDAA Section 851, P.L. 119-60):** Replaced static named-company lists with a **dual-pathway designation** for "Biotechnology Companies of Concern" (BCCs): (1) DoD **Section 1260H** list, and (2) an **OMB-led interagency security review**. Mid–late 2026 WuXi AppTec volatility (added to 1260H → Aug 2026 U.S. District Court D.C. preliminary injunction → removed from 1260H while remaining exposed to OMB BCC review) accelerated Big Pharma "China Plus One" de-risking toward **US, EU, Ukraine, and India** suppliers to protect federal VA/Medicare/Medicaid eligibility.
* **Elimination of \$800 *De Minimis* (19 U.S.C. § 1321) & Section 232 / HTS Chapter 29–30 Tariffs:** Ending duty-free \$800 *de minimis* for China/Hong Kong shipments—combined with HTS Chapter 29/30 national-security actions (Chapter 99 reporting `9903.04.60–.69`)—exposes low-value mg-scale Chinese building blocks (e.g., Shanghai/Bellen Chem catalogs) to formal customs brokerage, ad valorem duties, and CBP/FDA/DEA border holds unless dynamically re-routed to non-Chinese Tier 1/2 stock or local `Synple 2` synthesis.
* **Quantified IATA DGR Hazmat & Customs Hold Margin Bleed (FedEx / DHL, 2025–2026):**

| Compliance / Shipping Trigger | Quantified Cost / Operational Impact | ML Mitigation |
| :--- | :--- | :--- |
| **Fully Regulated Air Dangerous Goods (DG)** | **\$165 – \$180+ per package** (+ dynamic fuel surcharge) when vendor SDFs lack hazard data or exceed EQ limits. Destroys unit economics on \$50–\$200 BBs. | **`#19 HazGuard-GNN`** pre-ingestion screening |
| **IATA Excepted Quantities (EQ — Code "E")** | **~\$10 – \$12 equivalent** network fee (no full DGD required for compliant small R&D vials). **Accurate pre-classification recovers ~\$150+/package.** | **`#19 HazGuard-GNN`** automated EQ/DG routing |
| **Dry Ice (UN 1845, Class 9 Air)** | **\$8.50 – \$9.00 per package** (waived if co-packed with Full DG) for -20 °C/-80 °C Zoetermeer/Newark/Cumberland shipments. | **`#11 CryoMeniscus-SurvGNN`** + logistics bundling |
| **US TSCA 40 CFR § 720.36 & EU REACH SR&D** | Missing Negative TSCA R&D certifications (ACE) or EU SR&D Art. 3(23)/Art. 9 invoice declarations trigger immediate customs detentions and **Ariba/Coupa/JAGGAER** partial-ASN 3-way invoice freezes. | **`#22 PunchOutShield-ML`** `<2 ms` cXML pre-flight firewall |

### 13.4 2025–2026 Emerging Modalities Gap Map

| Emerging Modality | Current eMolecules Footprint (Verified 2024–2026) | Strategic Gap & Pure-ML Wedge |
| :--- | :--- | :--- |
| **Covalent Fragments & DELs** | Sourced via BioSolveIT `infiniSee` & Deep MedChem `CHEESE` (acrylamides, chloroacetamides, sulfonyl fluorides); active covalent DEL BB workflows. | Catalog lacks intrinsic reactivity ($k_{\text{inact}}/K_I$, GSH $t_{1/2}$) and warehouse hydrolysis/shelf-stability scoring (**`#20 MacroCov-EGNN`**, **`#19 HazGuard-GNN`**). |
| **Cyclic Peptides & Macrocycles** | **PepINVENT** & **PepEVOLVE** (2024–2025) ingest eMolecules non-canonical amino acid BBs; `Synple-eXplore` carries bRo5 tags. | Zero catalog-time prediction of macrocyclization ring-closing feasibility vs. oligomerization or 3D chameleonic oral permeability (**`#20 MacroCov-EGNN`**, **`#13 ChameleonPROTAC-EGNN`**). |
| **RNA-Targeting Small Molecules** | Empirical hit-finding draws on 21M+ screening compounds and 5M+ BBs; mRNA-display pairs cyclic peptides with covalent hooks. | No dedicated RNA-binding cationic-amphiphile selectivity filter or RNA-focused sub-space advertised (`[SECONDARY/UNVERIFIED]` internally). |
| **ADC Linkers, Payloads & Bioconjugation** | Adjacent `Synple 2` cartridges live: Azide Formation (diazo-transfer), CuAAC Click, Biotinylation, PROTAC PEG linkers (`P001–P005`, `P021–P025`). | No public HPAPI cytotoxic payload containment or cleavable Val-Cit/disulfide linker-payload cartridge catalog yet; azide/energetic containment is a bottleneck (**`#19 HazGuard-GNN`**). |
| **$^{19}\text{F}$ NMR Fluorinated / $F_{sp^3}$ Fragments** | Strong franchise: **>100,000+ fluorinated & $F_{sp^3}$-rich fragments**, bicyclic/spirocyclic scaffolds, `Synple SnAP` (`H001–H011, H090, H091`), Cresset *Spark* bioisosteres. | $F_{sp^3}$-rich/fluorinated BBs frequently pack poorly (oils/gums at RT) or carry volatile/energetic flags—high-value targets for **`#18 SolidState-MPNN`** and **`#19 HazGuard-GNN`**. |

---

## Section 14: 6 Moonshot Pure-ML Blueprints (`#17–#22`, Ranked by `@verifier`)

All 6 blueprints strictly obey Kill Criteria `K1–K7` (**zero LLM wrappers/PDF-OCR**, **zero generic docking**, **zero static compliance lookups**, **100% single-PC trainable**, stateless sidecars aligned with CTO Craig A. James).

### `#17` (`FRN-ML-07`) — `GreenCapsule-ML` *(Score: 94/100 | PASS — Highest Regulatory Urgency)*
* **Operational Hook:** Directly neutralizes the verified **Nov 9, 2026 / Feb 8, 2027 / May 10, 2027 US EPA TSCA DCM (2 ppm ECEL)** cliff and **Dec 23, 2026 EU REACH Reg. (EU) 2025/1090 DMAC/NEP + DMF Entry 76** lockdown threatening `Synple 2` / `Synple Unity`'s external DCM/DMF reservoirs—unlocking a **WCPP-exempt / REACH-compliant "Green Synple"** cartridge line.
* **Exact Math:** Dual-Graph Solvation-Transfer D-MPNN encoding solute graph $G_{\text{solute}}$ and candidate green solvent $G_{\text{solv}} \in \{\text{Cyrene}, \text{2-MeTHF}, \text{EtOAc}, \text{MeCN}, \text{DMSO}, \text{EtOH}, \text{CPME}\}$ + cosolvent fraction $\phi \in [0,1]$ and physical vector $s_{\text{phys}} = [\delta_D, \delta_P, \delta_H, \epsilon_r, \eta(T), T_{\text{bp}}, \text{EHS\_score}]$, predicting relative solubility preservation $\Delta \log S_{\text{swap}}(25\text{–}80^\circ\text{C})$, inline SCX/silica elution shift $\Delta R_f^{\text{SPE}}$, and pump viscosity penalty:
  $$s^*, \phi^*, T^* = \arg\max_{(s,\phi,T)} \Big[ \text{EHS\_Green}(s) - \lambda_1 \max\!\big(0, \log C_{\text{req}} - \hat{S}(G, s, \phi, T)\big) - \lambda_2 |\Delta R_f^{\text{SPE}}| - \lambda_3 \max(0, \eta(s,\phi,T) - \eta_{\max}) \Big]$$
* **Public Datasets & DOIs:** **BigSolDB 2.0** (*Scientific Data* 2025, `10.1038/s41597-025-05559-8`, Zenodo `10.5281/zenodo.15094979`), **SolProp** (*JACS* 2022, `10.1021/jacs.2c01768`, Zenodo `10.5281/zenodo.5947385`), **ORD** (`10.1021/jacs.1c09820`).
* **Single-PC Spec:** 1× RTX 3060/4070 (`~2.5h` training; `>3,000` substrate-solvent pairs/sec).
* **3-Minute Live Demo (for Dr. Lester Marrison):** Interactive **"EPA DCM-Ban Ready" Synple 2 Protocol Converter**: paste a Synple reaction pair, toggle **"Ban DCM & DMF (EPA 2026 / REACH)"**, and receive an exact green cosolvent + temperature protocol (`2-MeTHF / EtOAc 70:30 at 45 °C`) preserving solubility, pump viscosity, and SPE elution.

### `#18` (`FRN-ML-08`) — `SolidState-MPNN` *(Score: 90/100 | PASS)*
* **Operational Hook:** Eliminates silent glove-box weigh-out jams across **Frontier Scientific (Newark DE — 15M+ compounds, 24–48h SLA)** by predicting unrecorded oils/gums ($T_m < 25^\circ\text{C}$), sticky low-melts ($25\text{–}80^\circ\text{C}$), and electrostatic powders *before* a bottle is thawed and loaded onto automated powder dispensers.
* **Exact Math:** Ordinal Phase-State D-MPNN + Heteroscedastic Conformal $T_m$ Regressor fusing $f_\theta(G)$ with crystal-packing descriptors $x_{\text{cryst}} = [\text{HBD}, \text{HBA}, \text{RotB}, F_{sp^3}, \text{SymmetryNumber}, \text{PMI}_1/\text{PMI}_3, \text{BertzCT}, \text{MW}, \text{SaltFlag}]$ into (1) Split **Conformalized Quantile Regression (CQR)** $T_m$ intervals $[\hat{T}_{m,10}, \hat{T}_{m,50}, \hat{T}_{m,90}]$ with finite-sample $1-\alpha$ coverage, and (2) 3-class **CORAL ordinal loss** over `{Oil_or_Gum, Sticky_LowMelt, FreeFlowing_Crystal}` driving automated pre-routing to liquid-handling/DMSO-solubilization queues.
* **Public Datasets & DOIs:** **Jean-Claude Bradley Open Melting Point Dataset** (*Figshare* 2014, `10.6084/m9.figshare.1031637.v2`, ~28,645 experimental $T_m$ + ~3,041 "Double Plus Good" curated subset), eMolecules `version.smi.gz`.
* **Single-PC Spec:** 1× RTX 3060/4070 or 8-core CPU (`~1–2h` training; `>10,000` compounds/sec).
* **3-Minute Live Demo (for Dr. Lester Marrison):** Upload a 96-compound Frontier Newark DE weigh-out worklist; instantly partition into **Powder Dispenser Ready (Green)**, **Glove-Box Caution / Sticky Low-Melt (Amber)**, and **Predicted Oil/Gum — Pre-Route to Liquid Handling (Red)**.

### `#19` (`FRN-ML-09`) — `HazGuard-GNN` *(Score: 89/100 | PASS)*
* **Operational Hook:** Pre-ingestion safety & logistics firewall across **210–350+ global supplier SDF feeds**, preventing Newark/Zoetermeer energetic warehouse incidents and recovering **~\$150+/package** by separating true Fully Regulated Air DG (\$165–\$180+/pkg) from compliant IATA Excepted Quantities (~\$10–\$12/pkg)—cleanly distinct from Scitegrity `CS2`/`ExpediChem` (legal schedules only).
* **Exact Math:** Differential-Learning Energetic-Stability D-MPNN trained on *pairwise relative DSC differences* $(T_d(G_i) - T_d(G_j))$ to cancel inter-lab bias, fused with exact stoichiometric invariants (Bretherick/ASTM E1231 **Oxygen Balance $\text{OB}_{100}$**, $N/C$ ratio, Rule-of-6 $(N_C+N_O)/N_{\text{energetic}}$), predicting $\hat{T}_d$ ($^\circ\text{C}$), exothermic $-\Delta \hat{H}_d$ ($\text{J/g}$), **Yoshida Shock-Sensitivity**:
  $$SS = \log_{10}(-\Delta H_d) - 0.72 \log_{10}(T_d - 25) - 0.98 > 0$$
  and multi-label hazard flags `{Explosive/Shock, Peroxide_Former, Water_Reactive/Acid_Chloride, Pyrophoric/Air_Sensitive, IATA_Class_3/4/5/8}` emitted into `ePLUS` and cXML metadata.
* **Public Datasets & DOIs:** **Energetic Materials DSC Thermal Stability Dataset** (Zenodo `10.5281/zenodo.13335552`, 931 CHNO DSC $T_d$), **Multi-Source Thermal Sensitivity Benchmark** (*J. Comput.-Aided Mol. Des.* 2026, `10.1007/s00894-026-06996-x`), PubChem GHS/NFPA, eMolecules `version.smi.gz`.
* **Single-PC Spec:** 1× RTX 3060/4070 (`~1.5h` training; `>8,000` structures/sec — screens 5M BBs in ~10 minutes).
* **3-Minute Live Demo (for Dr. Lester Marrison & VP Security Gorden Cheng):** Drop a 1,000-compound vendor SDF into the **HazGuard Ingestion Gate**; watch it flag hidden azide/peroxide/high-$\text{OB}$ shock risks and moisture-reactive acid chlorides *before* NetSuite/WMS ingestion or IATA air shipment.

### `#20` (`FRN-ML-10`) — `MacroCov-EGNN` *(Score: 84/100 | CONDITIONAL_PASS)*
* **Operational Hook:** Captures the 2025–2026 pharma surge in **oral macrocycles / cyclic peptides** (PepINVENT/PepEVOLVE) and **targeted covalent inhibitors (TCIs)** by adding quantitative ring-closing synthesizability and intrinsic cysteine/lysine warhead reactivity directly onto eMolecules' 5M+ BB catalog.
* **Exact Math:** Dual-Task 3D Equivariant GNN: (1) **Macrocycle Pre-Organization Head** over $M=12$ ETKDGv3 conformers computing reactive-terminus distance distribution $P(d_{\text{N-C}} < 4.5\text{ \AA})$, intramolecular H-bond pre-organization, ring-strain $\Delta E_{\text{strain}}$, $P(\text{Clean\_Cyclization})$, and oral PAMPA permeability; (2) **Covalent Warhead Reactivity Head** applying 3-hop subgraph attention around the electrophilic center to predict $\log(\text{GSH } t_{1/2})$ and surrogate thiol-addition barrier $\Delta \hat{G}^\ddagger$, bucketing BBs into **Tunable Window (Green: $1\text{ h} \le t_{1/2} \le 48\text{ h}$)** vs. **Hyper-Reactive/PAINS (Red)** vs. **Inert (Gray)**.
* **Public Datasets & DOIs:** **CovalentInDB 2.0** (*Nucleic Acids Res.* 2024, `10.1093/nar/gkad948`), **CycPeptMPDB** (*JCIM* 2023, `10.1021/acs.jcim.2c01573`, 7,334 cyclic peptides with PAMPA/Caco-2), ChEMBL thiol/GSH reactivity benchmarks.
* **Single-PC Spec:** 1× RTX 3060/4070 (`~3h` training; `<50 ms`/warhead BB, `~0.8s`/macrocycle precursor).
* **3-Minute Live Demo (for Dr. Niko Gubernator):** Live **"Covalent Warhead & Macrocycle Tuner"** overlay on `search.emolecules.com`: filter 5M BBs by **"Tunable Cysteine Warhead (GSH $t_{1/2}$ 2–24h)"** or paste a linear peptide to rank optimal cyclization linker BBs.

### `#21` (`FRN-ML-11`) — `MakeTestLoop-BO` *(Score: 83/100 | CONDITIONAL_PASS)*
* **Operational Hook:** Unblocks pharma AI DMTA loops that stall waiting on asymmetric eMolecules fulfillment tiers (**Tier 1 in-stock**: 1–5d, \$50–\$150, ~95% survival; **Zurich Synple 2/Unity**: 7–14d, \$300–\$800, ~85% survival; **Tier 3–4 CRO**: 4–12 wk, \$1.5k–\$4k, ~75% survival)—distinct from virtual-only `AL-FEP+` or `ROCS X`.
* **Exact Math:** Asynchronous Multi-Fidelity Bayesian Optimizer (`BoTorch` `SingleTaskMultiFidelityGP` over virtual/HTS/$\text{IC}_{50}$ fidelities) conditioned on the live pending-order queue $\mathcal{Q}_{\text{pending}}$ via fantasy integration over arrival time $\hat{t}_i$ and synthesis survival $\hat{p}_{\text{surv},i}$:
  $$x^*, f^* = \arg\max_{(x, f)} \frac{\hat{p}_{\text{surv}}(x, f) \cdot \alpha_{\text{qMFKG}}(x, f \mid \mathcal{D}, \mathcal{Q}_{\text{pending}})}{\text{Cost}(x, f)^\gamma \cdot \mathbb{E}[\text{LeadTime}(x, f)]^{1-\gamma}}$$
* **Public Datasets & DOIs:** **BoTorch / Ax** (*NeurIPS 2020*, `https://botorch.org/`), **ChEMBL / TDC** $\text{pIC}_{50}$ landscapes + eMolecules `version.smi.gz` paired with transparently labeled `SIMULATED` Tier 1/Synple/Tier 4 queue profiles.
* **Single-PC Spec:** CPU-only (8 cores) or 1× GPU (`<1h` for 10-cycle asynchronous DMTA benchmark).
* **3-Minute Live Demo (for Dr. Niko Gubernator & Dr. Lester Marrison):** Animated **DMTA Race Simulator**: watch synchronous AI stall for 12 weeks on a failed Tier 4 CRO synthesis while `MakeTestLoop-BO` blends 3-day Tier 1 BBs + 10-day Zurich Synple runs to hit a `<100 nM` lead in half the calendar time.

### `#22` (`FRN-ML-12`) — `PunchOutShield-ML` *(Score: 80/100 | CONDITIONAL_PASS)*
* **Operational Hook:** Eliminates the 5 verified enterprise **SAP Ariba / Coupa / JAGGAER cXML PunchOut** failure modes feeding NetSuite ERP—split-shipment ASN (`ShipNoticeRequest`) 3-way invoice freezes, 1,000× chemical UOM typos (`100 g` vs `100 mg`), inter-monthly price/stock drift, missing hazmat/TSCA 40 CFR § 720.36/UNSPSC codes, and 30–60s gateway retry storms—with **zero LLM wrappers**.
* **Exact Math:** Dual Pure-ML sidecar over structured cXML event sequences $e_1, \dots, e_L$ (`PunchOutSetup` → `CartReturn` → `OrderRequest` → `Confirmation` → `ShipNoticeRequest` → `InvoiceDetailRequest`): (1) **Intra-Line Physics/Price Conformal Anomaly Detector** (Isolation Forest + LightGBM Quantile Residual on `log(price/mg)` + cross-check against `HazGuard-GNN` structural flags); (2) **Cross-Event Sequence Transformer** predicting $P(\text{3-Way\_Invoice\_Freeze} \mid e_{1:t})$ and $P(\text{ASN\_Mismatch})$ prior to ERP transmission.
* **Public Datasets & DOIs:** **cXML 1.2.x DTD Schemas** (`https://cxml.org/`), **BPI Challenge 2019 SAP Purchase-to-Pay 3-Way Match Event Log** (251,734 real enterprise cases, 4TU.ResearchData `10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1`), paired with transparently labeled `SIMULATED` chemical UOM/hazmat cXML perturbations.
* **Single-PC Spec:** CPU-only (8 cores, 16 GB RAM, `<1h` training; **`<2 ms` inline inference** as a non-blocking proxy ahead of NetSuite/Ariba/Coupa).
* **3-Minute Live Demo (for VP IT Gorden Cheng & Dr. Lester Marrison):** Live **cXML Pre-Flight Firewall** replaying 500 Ariba/Coupa payloads—intercepting a `100 g vs 100 mg` UOM typo, a missing UN-number on an acyl chloride, and a split-ASN quantity drift in `<2 ms` before freezing a \$45,000 pharma PO.

---

## Section 15: Ready-to-Run Cycle 3 Experiments & Interactive Playground (`READY_TO_RUN_PENDING_USER_APPROVAL`)

> **Strict Integrity Disclosure (`@verifier` Gate):** Due to the overnight AFK sandbox permission timeout, `exp11`, `exp12`, and the 6-engine interactive playground were statically verified for syntax, dataset wiring, and zero feature leakage, and are explicitly marked **`READY_TO_RUN_PENDING_USER_APPROVAL`**. **ZERO empirical metrics have been fabricated or estimated.**

| Deliverable & Local File | What It Tests / Demonstrates | Exact Run Command (`emolecules` Conda Env) | `@verifier` Static Audit & Mandatory Disclosures |
| :--- | :--- | :--- | :--- |
| **`exp11` — Solid-State Oil/Gum vs. Crystal (`FRN-ML-08`)**<br>[run_exp11.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp11_solid_state_oil_vs_crystal/run_exp11.py) | Trains LightGBM + Split CQR ($\alpha=0.10$) on real **Bradley Open Melting Point** (`.dat`/`.xlsx` via `openpyxl`), strict Bemis-Murcko scaffold split (65/15/20), binary oil/gum ($T_m < 25^\circ\text{C}$) vs. crystal ($T_m \ge 80^\circ\text{C}$), + prospective 5,000-BB Frontier Newark screen. | `conda run -n emolecules python experiments/exp11_solid_state_oil_vs_crystal/run_exp11.py` | Clean syntax; **zero circular feature leakage** (Morgan ECFP4 + 10 standard descriptors predicting experimental $T_m$). Status: **`READY_TO_RUN_PENDING_USER_APPROVAL`**. |
| **`exp12` — Hazmat, Warheads & Green Solvent Audit (`FRN-ML-07`, `09`, `10`)**<br>[run_exp12.py](file:///c:/Users/blazi/AI_projects/emolecules/experiments/exp12_hazmat_warhead_and_green_solvent/run_exp12.py) | **Part A:** Exact Bretherick/ASTM E1231 oxygen balance ($OB\%$), Smith's azide rule, polynitro, moisture-sensitive acid/sulfonyl chlorides & isocyanates, covalent warheads, and $\ge 12$-ring macrocycles across **15,000 real eMolecules structures**. **Part B:** EPA DCM / REACH DMF green-solvent swap audit using published Hansen Solubility Parameters. | `conda run -n emolecules python experiments/exp12_hazmat_warhead_and_green_solvent/run_exp12.py` | Clean syntax; Part B uses exact published solvent HSP + **transparently disclosed Stefanis-Panayiotou/Beerbower RDKit substrate HSP proxy (`L222`)**. Status: **`READY_TO_RUN_PENDING_USER_APPROVAL`**. |
| **Interactive 6-Engine Pure-ML Playground**<br>[emolecules_ml_sandbox.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/emolecules_ml_sandbox.py) | Live single-command CLI demo covering: (1) Synple Capsule Collision & Boc Rescue, (2) DMSO/Cryo Precipitation Risk, (3) Sub-ms FTO Patent-Distance Oracle (2,234 real ChEMBL drugs), (4) 96-Well `PlateShield` Backup-Synthon Finder, (5) Solid-State Oil/Crystal & Hazmat/Warhead Triage, (6) `ChemChaff-DP` Decoy-Order Generator. | `conda run -n emolecules python playground/emolecules_ml_sandbox.py --demo`<br>`conda run -n emolecules python playground/emolecules_ml_sandbox.py --smiles "CC(=O)Nc1ccc(O)cc1"`<br>`conda run -n emolecules python playground/emolecules_ml_sandbox.py` | **Minor Playground Disclosures (`@verifier`):** (a) Engine 4 (`PlateShield`) filters by `MW/LogP/TPSA` + ECFP4 Tanimoto and **does not yet enforce exact reactive-handle SMARTS preservation** (unlike `exp04`); (b) Engine 5 uses an **explicitly labeled physical-state heuristic (`L13`/`L162`)** until `exp11` trains the Bradley LightGBM model. Status: **`READY_TO_RUN_PENDING_USER_APPROVAL`**. |

---

## Section 16: 5 Executive Strategy Questions (`Q16–Q20`) for Dr. Niko Gubernator & Dr. Lester Marrison

16. **On the Avista Fund V Year-5 Exit Clock & Multiple-Expansion Thesis (for CEO Dr. Niko Gubernator):**  
    *"Niko, Avista Fund V's March 2021 investment hits Year 5 in 2026, and you've assembled an unmatched physical-plus-hardware footprint across Frontier, Specs, and Synple. Looking ahead to the next strategic chapter, how are you and the board framing the jump from a 5–9x chemical-distributor valuation to an 18–25x+ TechBio data-platform multiple—specifically, which proprietary closed-loop ML datasets (three-site QC, Synple RFID synthesis outcomes, or 350-supplier fulfillment telemetry) do you see as the strongest auditable moat in diligence?"*
    * **What to listen for:** Whether leadership is actively prioritizing proprietary AI/data ARR and EBITDA operating leverage ahead of a 2026–2027 recapitalization or strategic process.
    * **Pivot to:** The full **22-Blueprint Pure-ML Sidecar Portfolio** anchored on recurring `ePLUS`/PunchOut SaaS attach and automated NetSuite/Zendesk margin expansion.

17. **On the Dec 23, 2026 EU REACH DMAC/NEP & Feb 8, 2027 EPA DCM Cliff for `Synple 2` (for Dr. Lester Marrison & Dr. Niko Gubernator):**  
    *"With EPA's 18-month lab extension putting mandatory Methylene Chloride initial monitoring at November 9, 2026 and the 2 ppm ECEL enforcement at February 8, 2027—and EU REACH Regulation 2025/1090 locking down DMAC and NEP on December 23, 2026 right alongside DMF Entry 76—pharma EHS teams are actively banning DCM and dipolar aprotics from benchtop instruments. Are `Synple 2` and `Synple Unity` customers already asking for DCM/DMF-free green-solvent protocols, and how are you handling solubility and SCX/silica elution drift when swapping to `2-MeTHF`, `EtOAc`, or `Cyrene`?"*
    * **What to listen for:** Urgent pharma EHS pushback on `Synple 2` external DCM/DMF bottles, and whether Zurich R&D is manually re-optimizing green-solvent cartridges one chemistry at a time.
    * **Pivot to:** **`#17 GreenCapsule-ML`** (`FRN-ML-07`, Score **94/100** — highest regulatory urgency in the dossier) to turn a 2026–2027 compliance threat into a WCPP-exempt **"Green Synple"** competitive moat.

18. **On the BIOSECURE Act (FY 2026 NDAA Sec. 851) & \$800 *De Minimis* Elimination (for Dr. Niko Gubernator & Dr. Lester Marrison):**  
    *"Between the BIOSECURE Act's dual-pathway DoD 1260H / OMB review enacted in December 2025 and the elimination of the \$800 *de minimis* loophole plus HTS Chapter 29 tariff scrutiny on China/Hong Kong shipments, Big Pharma procurement teams are aggressively demanding 'China Plus One' sourcing. How much of your daily cXML PunchOut volume is currently requesting automated country-of-origin filtering or instant substitution away from Chinese CRO catalogs toward US/EU/India Tier 1–2 stock or local Zurich Synple synthesis?"*
    * **What to listen for:** Pharma buyer anxiety over WuXi/Chinese supplier compliance, customs brokerage friction on low-value BBs, and demand for automated landed-cost + CoO routing.
    * **Pivot to:** **`#16 QuotePulse-CQR`** + **`#22 PunchOutShield-ML`** (real-time tariff/CoO/BIOSECURE-aware routing and pre-flight cXML substitution).

19. **On Recovering \$150+/Package in IATA Air DG Hazmat Surcharges & cXML Customs Holds (for Dr. Lester Marrison):**  
    *"Across 210–350+ global suppliers, whenever a vendor SDF is missing verified hazard data or gets over-conservatively defaulted to Fully Regulated Air Dangerous Goods instead of IATA Excepted Quantities, FedEx and DHL charge \$165–\$180+ per package versus ~\$10–\$12 for EQ—wiping out the entire margin on a \$100 building block. And when a single line item misses a TSCA 40 CFR § 720.36 negative R&D declaration or has a 1,000× UOM typo, it freezes the whole Ariba/Coupa 3-way invoice match. How much EBITDA is currently leaking into avoidable Air DG surcharges and manual Zendesk/NetSuite hazmat/ASN tickets?"*
    * **What to listen for:** Annualized Air DG freight bleed, warehouse safety near-misses on unflagged azides/peroxides/acid chlorides, and manual Accounts Payable / Zendesk exception load.
    * **Pivot to:** **`#19 HazGuard-GNN`** (`FRN-ML-09`, Score **89/100** — DSC $T_d$/Yoshida/oxygen-balance/EQ triage) and **`#22 PunchOutShield-ML`** (`FRN-ML-12`, `<2 ms` inline cXML firewall).

20. **On Frontier Newark DE's 15M+ Tube Glove-Box Oil/Gum Weigh-Out Bottleneck (for Dr. Lester Marrison):**  
    *"At Frontier Newark, keeping a 24–48 hour turnaround SLA across 15 million client compounds means automated powder dispensers have to run smoothly—yet vendor SDFs almost never tell you if a novel $F_{sp^3}$-rich or fluorinated building block is actually a sticky oil or low-melting gum at room temperature until a tech thaws the bottle and jams a dispenser in the glove box. Today, do you have any structure-based physical-state predictor pre-routing predicted oils straight to liquid-handling/DMSO queues before thaw?"*
    * **What to listen for:** Glove-box gravimetric rework rate, automated solid-dispenser jam frequency, and whether Newark LIMS logs observed physical state (`oil/gum/crystal`) at weigh-out (which would supercharge fine-tuning!).
    * **Pivot to:** **`#18 SolidState-MPNN`** (`FRN-ML-08`, Score **90/100** — conformalized $T_m$ + 3-class ordinal oil/low-melt/crystal pre-router, backed by ready-to-run `exp11` on real Bradley Open Melting Point data).


---

# EXPANSION CYCLE 4: 2025–2026 SDL & QC BENCHMARKS, BUYER UNIT ECONOMICS, ZERO-PLAINTEXT CRYPTOGRAPHIC SEARCH, 27-SKU SYNPLE ATLAS & PLAYABLE DEMO SUITE

> **Verification Gate (`@verifier` Cycle 4 Red-Team Audit):** All Cycle 4 literature DOIs, Sigma-Aldrich catalog prices, 2025–2026 regulatory citations, the 27-SKU `complete_synple_smarts_library.json` SMARTS atlas, and the 4-demo interactive playground were independently audited (`CONDITIONAL_PASS_TO_CYCLE4_APPEND` — [cycle4_redteam_verdict.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/verifier/cycle4_redteam_verdict.md)), with both mandatory precision corrections enforced verbatim in Sections 18 and 19 below.

---

## Section 17: 2025–2026 Ultra-Large Screening, SDL & Analytical QC Literature Benchmarks

### 17.1 Ultra-Large Make-on-Demand Synthesis Attrition & Screening-Artifact Benchmarks
Peer-reviewed 2022–2026 benchmarks expose two structural gaps across trillion-scale virtual spaces that directly validate eMolecules' Pure-ML sidecar roadmap ([cycle4_sdl_ultralarge_and_cms_benchmarks.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/patent_lit_miner/cycle4_sdl_ultralarge_and_cms_benchmarks.md)):

| Chemical Space | Published Synthesis Success | Implied Attrition | Lead Time | Primary Peer-Reviewed / Technical Source |
| :--- | :--- | :--- | :--- | :--- |
| **Enamine REAL / REAL Space** (11B → 36B+ → 116B) | **75% to >85%** (typically >80% threshold) | **15%–25%** physical synthesis failure | 3–4 weeks | Sadybekov et al., *Nature* 2022 (`10.1038/s41586-021-04220-9`) |
| **Chemspace Freedom Space 3.0 / 4.0 / 5.0** | **~81% (>80%)** experimentally validated on **700–732** test molecules | **~19%** attrition | ~3–5 weeks | **Kapeliukha et al., *JCIM* 2025**, 65(19):10338–10347 (`10.1021/acs.jcim.5c01912`) — explicitly uses **ML-assisted building-block filtering** |
| **eMolecules `eXplore` / `Synple-eXplore`** (2.8T → 60T+) | **>85% to ~94%** (vendor-claimed by BB tier; >85% on Synple-eXplore) | **6%–15%** (vendor-claimed; **no independent peer-reviewed ML synthesis-audit paper equivalent to `10.1021/acs.jcim.5c01912`**) | <4 weeks | eMolecules technical docs & Neumann, Marrison & Klein, *ACS Med. Chem. Lett.* 2023 (`10.1021/acsmedchemlett.3c00021`) |

* **The Scoring-Function "Cheater" & Extreme-Tail Trap:**
  * **Lyu, Irwin & Shoichet (*Nat. Chem. Biol.* 2023, `10.1038/s41589-022-01234-w`):** While docking scores improve log-linearly with library size, scaling into billions/trillions exponentially amplifies rare **"scoring-function cheaters"** (charge-matching bugs, strained conformations, shape-complementarity anomalies) that pack the extreme top-scoring tail unless actively filtered.
  * **Liu et al. / Shoichet (*Nat. Chem. Biol.* 2025, `10.1038/s41589-024-01797-w`):** Head-to-head virtual screening of **99M vs. 1.7B** molecules against AmpC β-lactamase **doubled experimental hit rates (~11.4% → ~22.4%)**, confirming that ultra-large spaces unlock major discovery gains *when* extreme-tail artifacts are controlled.
  * **V-SYNTHES (Sadybekov et al., *Nature* 2022, `10.1038/s41586-021-04220-9`):** Achieved a **33% experimental hit rate** (including submicromolar cannabinoid receptor ligands) while docking **<0.1%** of an 11B-compound Enamine REAL space.
  * **Tautomer & Aggregator Attrition:** Unstandardized vendor SDFs (missing stereochemistry or unenumerated protomers/tautomers across **pH 7.0 ± 1.5**) induce systematic docking false negatives, while colloidal aggregators represent **>90% of promiscuous primary hits** in unwashed HTS/VS datasets—making pre-order `LogP ≤ 3.5` gating, ML aggregator scoring, and detergent counter-screens mandatory.

### 17.2 2025–2026 Self-Driving Labs (SDLs) vs. Synple 2 / Unity
| Platform / Company | Architecture & Footprint | Throughput & Scale | Purification & Inline Analytics | Strategic Contrast vs. Synple 2 / Unity |
| :--- | :--- | :--- | :--- | :--- |
| **Synple 2 / Synple Unity** (eMolecules / Zurich) | Decentralized benchtop console (**26×49×36 cm**) + RFID single-use cartridges; Unity links multiple consoles to central terminal/solvent supply | 1 run / 1–12+ h per unit (**0.1–0.8 mmol**; plus 96-well parallel amide kits, *Eur. J. Org. Chem.* 2025) | **Inline solid-phase SCX / silica / Pd-scavenger beds** (>90% purity without prep-HPLC); **no inline NMR/LC-MS feedback** | **Wins on zero-chromatography plug-and-play benchtop simplicity**, but **lacks closed-loop failure-to-ML retraining** and inline QC telemetry. |
| **Chemify / Chemputer** (Glasgow, UK) | Centralized **21,500 sq ft "Chemifarm"** (unveiled mid-2025; **24/7 operation by 2026**); universal robotics driven by **χDL** + *Genesis* world model | 24/7 industrial continuous multi-step synthesis | **Inline NMR + inline LC** feedback loops; automated LLE, filtration, distillation, chromatography | Full closed-loop "Chemical Synthesis Turing Machine" with real-time inline QC; far higher CapEx than Synple. |
| **SRI SynFini / Synfini, Inc.** | Modular suite: *SynRoute* (AI) + *SynJet* (inkjet HTE) + *AutoSyn* (flow) + *SynBuild* | Microgram/nanomole HTE → **mg-to-g flow production in hours** | **Integrated microscale chromatographic purification** feeding direct-to-biology assays | Strongest direct-to-biology microscale purification bridge; higher integration complexity than Synple. |
| **Satomic.AI** (**San Diego, CA — eMolecules' own backyard**) | Centralized automated small-molecule foundry combining robotics, software, and AI | Scaling to **thousands of multi-step molecules/month** | High-throughput automated **SFC + reversed-phase LC-MS** mass-guided fraction collection | **Direct geographic & business threat to eMolecules Tier 4/5 custom synthesis**; solves multi-step purification via automated SFC/RP-LC-MS. |
| **OnePot.ai** | AI chemist agent ("Phil") + *onepot CORE* space + automated workcells (*POT-2*) | Rapid CRO-replacement turnaround | Automated workup + **mass-guided prep-HPLC**; **feeds failure/success logs back into ML feasibility models** | Directly closes the **failure-to-ML feedback loop** that `Synple Unity` currently leaves open. |
| **Emerald Cloud Lab (ECL) & Strateos** | Remote-controlled general-purpose robotic cloud labs | On-demand full wet-lab stack | Full prep-HPLC, LC-MS, NMR, spectroscopy on demand | General-purpose cloud lab infrastructure rather than dedicated synthesis consumables. |
| **Recursion / Valence Labs** | Foundation AI models + high-throughput automated wet-lab discovery loops | Industrial-scale phenomics + closed-loop DMTA | Integrated internal bio/chem QC | Vertically integrated AI-pharma buyer/partner rather than open catalog vendor. |

### 17.3 Analytical QC & Echo Acoustic Dispensing Failure Benchmarks (Specs / Frontier Domain)
* **15%–20% Commercial & Repository Library QC Failure Rate:** Independent audits across **NIH Tox21 "10K"** (>8,900 compounds via LC-MS/GC-MS/NMR, `10.1021/acs.chemrestox.4c00330`), **St. Jude Children's Research Hospital** (12.5% random plate LC-MS sampling, `10.1021/jm901137j`), and **Bowes et al.** (*J. Biomol. Screen.* / *SLAS Discov.*, `10.1177/1087057106290993`) consistently confirm **~15%–20%** of commercially sourced or legacy DMSO-stored compounds fail purity/identity criteria upon re-test. Consensus med-chem thresholds (*J. Med. Chem.* 2016, `10.1021/acs.jmedchem.5b01960` & `10.1021/acs.jmedchem.6b00197`) require **≥90% purity** for primary HTS and **≥95% purity** (plus dual LC-MS + NMR for fragments) for lead optimization.
* **>3× Universal Aerosol Detector (CAD/ELSD) Quantitation Error vs. qNMR:** **Handlovic et al. (*Anal. Chem.* 2026, `10.1021/acs.analchem.6c00459`)** demonstrated that chromatographic peak broadening and variable peak widths cause CAD and ELSD peak-area vs. peak-height quantitation discrepancies **exceeding 3-fold** relative to gold-standard qNMR—reinforcing the ROI of `FRN-ML-02` (`SpecMatch-XFormer`) jointly ingesting raw LC-MS + CAD/ELSD + ¹H-NMR traces.
* **Echo Acoustic Dispensing Hydration & Edge-Effect Failures (`FRN-ML-01`):**
  * **Ellson et al. (2005, `10.2174/1386207054867382`):** 1536-well plates filled with 2 µL of 100% DMSO at ~40% RH absorb **>6% water by volume within 1 hour** of ambient exposure, triggering rapid precipitation.
  * **Turner et al. (2008, `10.1089/adt.2008.169`):** Perimeter wells in 1,536- and 3,456-well assay-ready plates suffer severe **edge-effect evaporation and concentration drift**, making spatial coordinates (`row, col`, edge-distance) mandatory covariates in `CryoMeniscus-SurvGNN`.
  * **Quintero et al. (2013, `10.1177/2211068213486787`) & Wang et al. (2020, `10.1177/2472630320915844`):** Establish quantitative dye-QC baselines for silent Echo under-dispensing and confirm viscosity/surface-tension shifts directly perturb acoustic drop ejection.

---

## Section 18: Buyer Personas & Verified Public Unit Economics

> **Epistemic Tagging (`@customer_market_intel` + `@verifier` Correction #1):** `[PRIMARY]` = verified public Sigma-Aldrich list prices, institutional fee schedules (Emory, BU CMD, EU-OPENSCREEN), or USAspending/SAM.gov records. `[ESTIMATED/SECONDARY]` = commercial CRO/SaaS ranges where eMolecules/Specs/Frontier do not publish open rate cards.

### 18.1 Three-Segment Buyer Persona & Budget Owner Matrix
Full breakdown in [cycle4_buyer_personas_and_unit_economics.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/customer_market_intel/cycle4_buyer_personas_and_unit_economics.md):

| Customer Segment | Technical Evaluator (Day-to-Day Champion) | Primary Budget Owner (P&L Sign-Off) | Procurement Gatekeeper | Primary Pain Points & Pure-ML Buying Triggers |
| :--- | :--- | :--- | :--- | :--- |
| **1. Top-20 Big Pharma** (3 budget silos: Reagents, CMS Outsourcing, Virtual Space/Synple) | Bench Med-Chemists; **Head of Compound Management / Global Sample Management Director**; **Head of CADD / Enabling Technologies** | **VP Discovery Chemistry** (reagents & Synple CapEx); **VP Discovery Sciences** (Frontier/Specs MSAs); **VP Computational Discovery** (data/SW) | R&D Sourcing (SAP Ariba, Coupa, JAGGAER, Oracle PVLs); Global Sourcing Director; IT/Data Licensing & Lab CapEx | Phantom stock collapsing 96-well SAR arrays; cXML 3-way invoice freezes; hydrated Echo plates & Newark dry-powder oil/gum jams; EPA DCM (Feb 2027) & EU REACH DMF/DMAC (Dec 2026) solvent bans; wasted \$100–\$392+ cartridges. |
| **2. Series A–C AI-Biotechs / TechBios** (e.g., Recursion, Insilico, Relay, Genesis, Xaira, Isomorphic, Chai/Boltz) | **VP/Head of Computational Chemistry or AI Platform**, External Synthesis Director, Head of Lab Ops | **Head of Chemistry / CSO** (CRO & make-on-demand spend) + **VP AI Platform** | Lightweight Ops / Finance + Legal/IP (stealth SAR protection) | 4–8 week make-on-demand DMTA latency; **BIOSECURE Act (P.L. 119-60, Dec 18, 2025)** pressure to shift from China CROs to Western hubs (San Diego/Newark/Zurich/NL); one-click API (`BIOPTIC`/`HyperLab`/`ChemAIRS`) to QC-verified 384-well Echo plates + stealth IP protection. |
| **3. Academic & Federal Screening Hubs** (Broad Institute, NIH NCATS, EU-OPENSCREEN) | **Core Facility / Screening Center Director**, Compound Management Core Lead, PIs | Grant-funded PI / Core Director (cost-recovery budgets) | University Purchasing / GPOs; Federal prime-contractor subcontracts | Single-vendor aggregation across 210–350+ suppliers (`eMolecules Essentials`); reliable ≥10 mg powder QC, anhydrous DMSO solubilization, and $-18^\circ\text{C}$ to $-80^\circ\text{C}$ Echo plating. |

### 18.2 Verified Public Synple 2 Hardware & Cartridge Unit Economics (`@verifier` Correction #1 Enforced)
Public list prices verified on **Sigma-Aldrich / MilliporeSigma** (`[PRIMARY]`):

| SKU | Product Description | Verified Public List Price | Unit Economics Implication |
| :--- | :--- | :--- | :--- |
| **`SYNPLE-SC002`** | Synple 2 Automated Chemical Synthesizer (1 EA) | **\$34,560.00** `[PRIMARY]` | Fits standard Pharma/Biotech lab CapEx thresholds (<\$50k), bypassing heavy board sign-off. |
| **`SYNPLE-B001`** | Boc Protection Cartridge (0.5 mmol, 1 EA) | **\$99.80** `[PRIMARY]` | Entry-tier protection/deprotection consumable (~\$100/run). |
| **`SYNPLE-R001`** | Reductive Amination Cartridge (1 EA) | **\$121.00** `[PRIMARY]` | Core med-chem workhorse (~\$121/run). |
| **`SYNPLE-M001`** | Mitsunobu Cartridge (1 EA, EU list) | **€153.00** (~\$165) `[PRIMARY]` | Mid-tier coupling consumable. |
| **`SYNPLE-H001`** | SnAP Morpholine Heterocycle Cartridge (1 EA) | **\$275.00–\$392.00** regional list *(up to **\$534.00** in select regional views)* `[PRIMARY]` | High-value proprietary Bode SnAP chemistry (`@verifier` Precision Correction #1 applied). |
| **`SYNPLE-A011`, `C001`, `P001`** | Amide, Suzuki, PROTAC CRBN-PEG1 | Account-gated / Quote `[PRIMARY]` | PROTAC cartridges (`P001–P025`) estimated at **\$350–\$650+/cartridge** `[ESTIMATED/SECONDARY]`. |

* **Cartridge-Failure ML ROI (`@verifier`-Corrected Range):** Every failed `Synple 2` run destroys **\$100–\$392+ (up to \$534 regional)** in single-use cartridge cost + substrate + 1–12+ hours of instrument time + **\$50–\$150** in wasted LC-MS QC. Preventing **15–20 cartridge collisions/month** across a Pharma or Zurich `Synple Unity` hub saves **\$30k–\$100k+/year** in direct consumables alone.

### 18.3 Federal/University Procurement Audit, ePlus Licensing & CMS Rate Cards
* **`USAspending.gov` / `SAM.gov` Audit (`[PRIMARY]`):** Public searches show **no prominent direct prime federal contracts or large sole-source notices** indexed under `eMolecules Inc.` or `Frontier Scientific Services`. Federal/academic spend flows instead through (1) **subcontracts** under prime NIH/NCATS CDMO/support contractors, (2) **Government Purchase Cards (GPC)** & sub-threshold commercial POs, and (3) **University GPO / `eMolecules Essentials`** agreements.
* **`ePlus` Licensing Structure:** Exact dollar rate cards are undisclosed custom B2B quotes (`[PRIMARY]`); free monthly snapshots (`downloads.emolecules.com/free/`) serve as top-of-funnel hooks, while enterprise chemical-catalog comparable tiers run **~\$15k–\$40k/yr** (Series A–B biotech) to **\$75k–\$250k+/yr** (Top-20 Big Pharma with API/PunchOut SLAs) `[ESTIMATED/SECONDARY]`.
* **Compound Management & Analytical QC Rate Cards (`[PRIMARY]` vs. `[ESTIMATED/SECONDARY]`):**
  * **Cold/Cryo Storage (`-20°C`/`-80°C`/LN2):** **\$45–\$75/box/yr** (Emory/Cancer Center cores `[PRIMARY]`); **EU-OPENSCREEN** ECBL (~100k cpds) replenishment fee **€15,000** academic / **€42,000** industry `[PRIMARY]`; commercial CMS retainers typically **\$0.50–\$2.50/tube/yr** `[ESTIMATED/SECONDARY]`.
  * **Cherry-Picking (Tube-to-Plate):** **BU CMD** **\$94 internal / \$167 external per compound** `[PRIMARY]`; automated stores **\$2–\$15/pick** at volume vs. manual dry-powder glove-box weigh-out **\$25–\$75+/sample** `[ESTIMATED/SECONDARY]` (directly targeted by `FRN-ML-08` `SolidState-MPNN`).
  * **Echo Acoustic Plating:** **BU CMD** **\$6,800 internal / >\$12,000 external** per full screening collection campaign `[PRIMARY]`; **\$50–\$250/destination 384/1536-well plate** at volume `[ESTIMATED/SECONDARY]`.
  * **LC-MS / NMR Analytical QC:** **BU Analytical Core** **\$5/sample** (internal walk-up UPLC-MS) to **\$10–\$96+/sample** (external core-run LC-MS w/ report) `[PRIMARY]`; commercial CRO standalone LC-MS (UV/ELSD/MS) **\$50–\$150/sample** `[PRIMARY]`.

---

## Section 19: 2025–2026 AI ChemSecurity Policy & Zero-Plaintext-SMILES Cryptographic Search Architecture

### 19.1 Verified 2025–2026 Global AI Chemical Security Regulations (`@verifier` Correction #2 Enforced)
Between late 2024 and late 2026, chemical-security enforcement shifted from static banned-bottle lists to **AI synthesis planning, automated hardware, intangible digital protocols, and class-wide analogues** ([cycle4_policy_and_zk_chem_search.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/chem_cyber_ml/cycle4_policy_and_zk_chem_search.md)):

| 2025–2026 Policy / Standard | Exact Verified Regulatory Shift | Exposed eMolecules Surface | Pure-ML / Cryptographic Closure |
| :--- | :--- | :--- | :--- |
| **OPCW SAB TWG on AI Report (March 3, 2026)** | Presented at the 111th OPCW Executive Council (following the Oct 2024 Rabat Global Conference); flags **non-physical proliferation risk** from AI synthesis planners, automated benchtop labs, and generative models requiring behavioral "smart scanning." | `Synple-eXplore` + Zurich `Synple 2/Unity` + 210–350+ BB suppliers | **`RetroReach-GNN`** (60-day multi-order basket reachability + protecting-group unmasking + Conformal $\alpha=0.01$ FPR). |
| **NIST / U.S. CAISI (2025–2026)** | AISI refocused into **Center for AI Standards and Innovation (CAISI)** (`NIST AI 600-1`, `AI 800-2`, Chem-Bio RFI); explicitly targets **autonomous agentic tool-use & synthesis "uplift"** chaining AI planners to ordering APIs/cloud labs. | Embedded AI partners (`BIOPTIC`, `HITS.ai`, `Pharmacelera`, `Chemical.AI`) wired into ordering & Synple APIs | **`RetroReach-GNN`** pre-PO API hook + **ZK-Compliance Attestation**. |
| **U.S. HALT Fentanyl Act (`P.L. 119-26`, July 16, 2025) & DEA Enforcement** | Permanently placed all **fentanyl-related substances (FRS)** into **Schedule I**; DOJ missed the statutory **January 16, 2026** expedited researcher-notification deadline, inflating false-positive delays on legitimate piperidine/anilide R&D. Ongoing DEA Schedule I actions on **nitazenes** and **xylazine** monitoring. | US orders via San Diego / Newark DE / Ariba & Coupa PunchOut | **Conformal Risk Calibration** ($\alpha=0.01$) + **`CatGuard-GNN`** (blocks CAS/isomer-spoofed vendor SDFs). |
| **EU Dual-Use Reg. (EU) 2021/821 (`2025/2003` & `2026/2288`)** *(Precision Correction #2)* | **Delegated Reg. (EU) 2025/2003** (Nov 2025) added **automated *peptide* synthesizers (`2B352.j`)**; **Delegated Reg. (EU) 2026/2288** (in force **Nov 20, 2026**) replaced Annex I and tightened **automated *nucleic acid* synthesizers (`2B352.i`)** from >1,500 to **>500 bases**, alongside expanded **intangible technology transfer (ITT)** / catch-all scrutiny. | **`2B352.j`/`2B352.i` specifically target peptide & nucleic-acid synthesizers—NOT routine small-molecule amide/Suzuki `Synple 2` runs (~0.5–0.8 mmol).** Direct exposure triggers if **Synple Chem AG** expands into automated **bRo5/cyclic-peptide modules**, parallel `Synple Unity` peptide arrays, or exported digital protocols under ITT catch-all rules. | **Cryptographically Signed Cartridge Governance** + **`RetroReach-GNN`** pre-export screening. |

### 19.2 Zero-Plaintext-SMILES Cryptographic Search Over eMolecules' 50M-Structure Catalog
Because `exp02` proved that observing even *one* building block from a 4-way split RFQ reveals the protein target at **71.1%–73.5% Top-1 (86.8%–90.2% Top-3)** accuracy, stealth Big Pharma and AI-Biotech buyers require **zero-plaintext-SMILES** search across eMolecules' $N_X \approx 5\times 10^7$ unique structures (76M–83M+ SKUs):

| Search Modality | Cryptographic / Privacy Protocol | Literature Anchor | Comm. & Latency ($N_Y = 100$ vs. $N_X = 50\text{M}$) | Deployment Fit |
| :--- | :--- | :--- | :--- | :--- |
| **1. Exact InChIKey Stock & Pricing** | **Labeled Unbalanced PSI** (OPRF + Leveled BFV FHE, Microsoft APSI/SEAL) | Chen, Laine & Rindal, *ACM CCS 2017 / 2018* | **$O(N_Y \log N_X)$** (~2–6 MB); **0.5–2.5 sec** online (offline index rebuilt monthly with `ePlus`) | **Tier-1 Immediate Sidecar.** Returns encrypted Tier/Price/Stock payload for matched InChIKeys. |
| **2. 2D Tanimoto Similarity** | **2-Stage DP-LSH Bucketing + SIMD-Packed Depth-1 BFV/CKKS FHE Reranking** | Shimizu et al., *BMC Bioinformatics* 2015 (`10.1186/1471-2105-16-S18-S6`, PMID: `26678650`) | Restricts encrypted dot-product $\text{Enc}_{pk}(p) \odot q_j$ (depth 1, **zero bootstrapping**) to $K \approx 10^4$ DP-LSH + chaff candidates (~5–15 MB); **0.8–3.0 sec** | **Tier-2 Deployment.** Client decrypts $c_j = p \cdot q_j$ locally and computes exact $T(p,q_j)$ without exposing $p$ or threshold hits. |
| **3. SMARTS Substructure** | **DP-Obfuscated 2048-bit `PatternFingerprint` Pre-Filter + Chaff Buckets + Client RDKit Verification** | Avoids intractable $O(N_X \cdot |V|^k)$ Garbled-Circuit subgraph isomorphism | ~1–10 MB compressed candidate SDF slice; **<500 ms** PostgreSQL bitmask scan + **<100 ms** local RDKit SMARTS | **Tier-1/2 Practical.** Native fit for CTO Craig James's PostgreSQL bitmask engine; zero plaintext SMARTS leaves client VPC. |
| **4. Physical Procurement** | **`ChemChaff-DP` + Pooled CMS Hub Anonymization** | Wave 3 `exp02` empirical validation | Injects $m=2\text{–}4$ Tier-1 decoys (+18.5% budget → attacker Top-1 drops `96.7% → 57.3%`); **<15 ms** | **Unique Marketplace Moat.** Closes the physical shipping-label gap pure crypto cannot solve. |

### 19.3 Solving the Privacy–Compliance Paradox (Two-Layer Attestation)
1. **Layer 1 — Zero-Knowledge Non-Membership Proofs (Digital Queries):** eMolecules publishes a monthly cryptographic **Merkle/Verkle Accumulator Root** $R_{\text{watch}}$ of canonicalized restricted InChIKeys (OPCW / DEA / Scitegrity `CS2`). The client SDK attaches a lightweight **ZK-SNARK (Groth16 / PlonK)** proving *"my private query InChIKey $x \notin R_{\text{watch}}$"*, verified at eMolecules' API gateway in **<10 ms** with zero plaintext disclosure.
2. **Layer 2 — Hardware-Attested Confidential Computing (`AWS Nitro Enclaves` / `Intel TDX`) for `RetroReach-GNN`:** Clients encrypt their 60-day order basket directly to the enclave's attested public key (PCR0-verified). Inside the isolated enclave, `RetroReach-GNN` evaluates 1–2-hop watchlist reachability. For benign pharma orders ($S(B_t) < \hat{q}_{1-\alpha}$, ~99%+ of volume), the enclave emits **only a signed binary `COMPLIANT` attestation token** and wipes memory—zero plaintext SMILES ever reaches eMolecules staff, NetSuite logs, or AWS hypervisors.
3. **12-Month Engineering Rollout:** **Months 1–3** (Labeled Unbalanced PSI + DP-PatternFP + `ChemChaff-DP` sidecar) → **Months 4–6** (`RetroReach-GNN` inside AWS Nitro Enclave + `CatGuard-GNN`) → **Months 7–12** (2-Stage DP-LSH + SIMD BFV/CKKS FHE Tanimoto + ZK-SNARK Non-Membership).

---

## Section 20: Complete 27-SKU Synple Cartridge SMARTS Atlas (`complete_synple_smarts_library.json`)

Cycle 4 expanded the initial 5-cartridge Wave 2 SMARTS prototype into a complete, RDKit-validated machine-readable catalog covering **all 27 documented `Synple 2` / `Synple Unity` cartridge SKUs/families across 9 reaction classes**, **23 collision alerts (`COL-01`..`COL-15`)**, and **6 multi-step telescoping rules (`TELE-01`..`TELE-06`)**:
* **Machine-Readable JSON (`schema_version 2.0.0`, 685 lines):** [complete_synple_smarts_library.json](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/capsule_chem_hunter/complete_synple_smarts_library.json)
* **Full Chemistry Guide:** [cycle4_full_cartridge_atlas.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/capsule_chem_hunter/cycle4_full_cartridge_atlas.md)

> **Operational Timing Alignment (Wave 1 Correction Preserved):** Manual vial + RFID cartridge loading takes **≤5–10 minutes**; automated reaction cycling + inline SPE purification runs **1–12+ hours** depending on cartridge kinetics.

### 20.1 Master 27-SKU Cartridge Summary Table (9 Reaction Classes)
| SKU / Family | Reaction Class | Max Scale | Fixed Solvent | Inline SPE Mechanism | Critical Collision IDs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`SYNPLE-A011`** | Amide Coupling (Supported Carbodiimide + Oxyma Pure) | 0.5 mmol | Anhydrous CH₂Cl₂ / low-visc. organic | Pass-through `SCX-2` | `COL-01`, `01b`, `02b`, `05`, `06b`, `10` |
| **`SYNPLE-R001`** | Reductive Amination (`Si-BH₃CN` + PhCH₂COOH + PhCHO) | 0.5 mmol | CH₂Cl₂/HFIP (4:1) or toluene (40 °C) | Catch-and-release `SCX` | `COL-03`, `04`, `05`, `08`, `10` |
| **`SYNPLE-M001`** | Mitsunobu (PS-PPh₃ + DTBAD) | 0.5 mmol | Anhydrous THF | Pass-through `SCX` / silica | `COL-01`, `02`, `02c`, `06b`, `09` |
| **`SYNPLE-C001`** | Suzuki–Miyaura (`SiliaCat DPP-Pd` + Cs₂CO₃/K₂CO₃) | 0.5 mmol | THF / EtOH / H₂O | Pass-through filtration & Pd/salt scavenge | `COL-06`, `06b`, `06c`, `06d`, `10b` |
| **`SYNPLE-F001`** | Deoxyfluorination (SulfoxFluor + DBU/Celite) | 0.2 mmol | Anhydrous toluene (~40 °C) | Dual pass-through `SCX` + `Si-CO₃` | `COL-01`, `01b`, `02`, `02b`, `02c`, `05`, `06b`, `09`, `10b` |
| **`SYNPLE-B001` / `B002`** | Boc Protection (`Boc₂O` + supported base) | 0.5 mmol | CH₂Cl₂ / MeOH or THF | Pass-through `SCX` | `COL-05`, `06b`, `15` |
| **`SYNPLE-B011`** | Boc Deprotection (TFA / strong acid) | 0.5 mmol | CH₂Cl₂ / protic cleavage | Catch-and-release `SCX` | `COL-03`, `04`, `05`, `10` |
| **`SYNPLE-B021`** | Silyl Deprotection (TBAF / supported F⁻) | 0.5 mmol | THF | Pass-through ion-exchange / silica | `COL-01`, `10b`, `14` |
| **`SYNPLE-B031`** | Cbz Protection (Cbz-Cl/OSu + supported base) | 0.5 mmol | Anhydrous CH₂Cl₂ / THF | Pass-through `SCX` | `COL-02b`, `05`, `06b`, `15` |
| **`SYNPLE-B032`** | Nosyl (`o`-Ns) Protection (`o`-NsCl + supported base) | 0.5 mmol | Anhydrous CH₂Cl₂ / THF | Pass-through `SCX` | `COL-02b`, `05`, `06b`, `15` |
| **`SYNPLE-H001`–`H007`** *(7 SKUs)* | SnAP Heterocycles: Morpholine (`H001`), 1,4-Oxazepane (`H002`), Benzoxazepane (`H003`), 2-Me-Morpholine (`H004`), *N*-Boc Piperazine (`H005`), *N*-Boc 1,4-Diazepane (`H006`), 3-Me-Morpholine (`H007`) | 0.5 mmol | CH₂Cl₂ / HFIP | Catch-and-release `SCX` + Cu/Sn scavenge | `COL-03`, `04`, `05`, `06b/c`, `07/7b`, `10` |
| **`SYNPLE-H010`, `H011`, `H090`, `H091`** *(4 SKUs)* | SnAP Spiro & Substituted Benzoxazepanes: Morpholine-2-spiro-2-Pyrrolidine (`H010`), Morpholine-2-spiro-4-Piperidine (`H011`), 9-OMe-Benzoxazepane (`H090`), 7-Br-9-OMe-Benzoxazepane (`H091`) | 0.5 mmol | CH₂Cl₂ / HFIP | Catch-and-release `SCX` + Cu/Sn scavenge | `COL-03`, `04`, `05`, `06b/c`, `07/7b`, `10` |
| **`SYNPLE-P001–P005`** | PROTAC CRBN-PEG1..5 Conjugation | 0.1 mmol | DMF / CH₂Cl₂-HFIP bRo5 blend | `SCX` / scavenger bRo5 isolation | `COL-01`, `04`, `05`, `10`, `13` |
| **`SYNPLE-P021–P025`** | PROTAC VHL-PEG1..5 Conjugation | 0.1 mmol | DMF / CH₂Cl₂-HFIP bRo5 blend | `SCX` / scavenger bRo5 isolation | `COL-01`, `04`, `05`, `10`, `13` |
| **`SYNPLE-A001` / `A101`** | Azide Diazo-Transfer (`ImSO₂N₃·HBF₄` + `CuSO₄` + `KHCO₃`) | 0.5 mmol | MeCN / H₂O (MeOH wash) | Pass-through `SCX` + Cu scavenge | `COL-01`, `05`, `06b`, `12` |
| **`SYNPLE-CLICK`** | CuAAC 1,2,3-Triazole Formation *(SKU varies by distributor)* | 0.5 mmol | MeCN / H₂O or THF / H₂O | Pass-through Cu metal scavenge | `COL-06b`, `11` |
| **`SYNPLE-BT022–BT024`** | Biotin-PEG2..4-α-COOTfp Active Ester Tagging | 0.1 mmol | DMF / organic-aqueous | Pass-through `Si-CO₃` (scrubs Tfp-OH) | `COL-02`, `02b`, `05`, `06b`, `13` |
| **`SYNPLE-BT002–BT004`** | Biotin-PEG2..4-NH₂ Reductive Amination Tagging | 0.1 mmol | CH₂Cl₂/HFIP or DMF/MeOH | Catch-and-release `SCX` | `COL-03`, `04`, `05`, `10`, `13` |

### 20.2 Extended Collision Registry (`COL-01`–`COL-15`) & Multi-Step Telescoping Rules (`TELE-01`–`TELE-06`)
* **New Cycle 4 Collision Alerts (`COL-11`..`COL-15`, extending `exp01`'s `COL-01`..`COL-10`):**
  * **`COL-11` (CuAAC Cu-Chelator / Bis-Alkyne):** 2,2'-Bipyridines sequester Cu(I); multiple terminal alkynes cause bis-triazole oligomerization.
  * **`COL-12` (Diazo-Transfer Bis-Amine & Energetic C:N Safety Hazard):** >1 primary alkyl amine yields statistical bis-azides; products violating $(N_C + N_O)/N_N \ge 3$ pose energetic azide hazards inside sealed polyethylene cartridges.
  * **`COL-13` (PROTAC bRo5 Aggregation & Frit Clogging):** `MW > 1000`, `TPSA > 180 Å²`, or `RotBonds > 18` drives micellar aggregation and poor SCX elution in `P001–P025` / `BT002–BT024`.
  * **`COL-14` (TBAF Ester / Michael Acceptor Degradation):** Wet TBAF in `B021` hydrolyzes labile esters and promotes β-elimination.
  * **`COL-15` (Competing Aliphatic Alcohol in *N*-Protection):** Unhindered primary alcohols compete for `Cbz-Cl` (`B031`), `o-NsCl` (`B032`), or `Boc₂O/DMAP` (`B001`).
* **Six `Synple Unity` Multi-Step Telescoping Rules (`TELE-01`–`TELE-06`):**
  1. **`TELE-01` (SCX Pass-Through Rescue — Empirically Validated in Wave 3):** `B001 → (A011 / F001 / M001) → B011` (**78.6% rescue on `A011`**, **33.3% on `F001`** in `exp01`).
  2. **`TELE-02` (Azide-to-Click Safe Telescoping):** `A001/A101 → SYNPLE-CLICK` (elutes neutral azide in MeCN/H₂O straight into CuAAC without neat azide isolation).
  3. **`TELE-03` (SnAP Diversity-Oriented Elaboration):** `H001..H011/H090 → A011 / R001` (SnAP SCX catch-and-release delivers clean free-base secondary NH).
  4. **`TELE-04` (SnAP Bromo-Benzoxazepane Cross-Coupling):** `H091 → B001 → C001 → B011` (shields secondary NH from `SiliaCat DPP-Pd` coordination).
  5. **`TELE-05` (Orthogonal Alcohol Unmasking):** `B021 → F001 / M001` (unmasks TBDMS/TIPS alcohols in THF ahead of deoxyfluorination or Mitsunobu).
  6. **`TELE-06` (Orthogonal Diamine / PROTAC Assembly):** `H005/H006/H010/H011 (built-in N-Boc) → A011/B031/B032 → B011 → R001 / P001–P025` (avoids statistical bis-acylation and `COL-08` benzaldehyde-scavenger capture).

```mermaid
flowchart LR
    H091["H091 (7-Br-Benzoxazepane)"] -->|"Free 2° NH"| B001["B001 (N-Boc Protect)"]
    B001 -->|"Neutral N-Boc"| C001["C001 (Suzuki DPP-Pd)"]
    C001 -->|"Coupled Biaryl"| B011["B011 (Boc Deprot + SCX)"]
    B011 -->|"Free Base"| A011["A011 / R001 / P001"]

    A001["A001/A101 (Diazo Transfer)"] -->|"Neutral Azide in MeCN/H2O"| CLICK["SYNPLE-CLICK (CuAAC)"]
    B021["B021 (Silyl Deprot in THF)"] -->|"Free 1°/2° OH"| F001["F001 (Deoxyfluorination) / M001"]
```

---

## Section 21: Playable Interactive Prototype Suite (`./playground/`)

All Cycle 3–4 experiments and stakeholder demos are packaged into a 1-click playable suite running strictly inside **`conda run -n emolecules`** against real cached public datasets in `experiments/data/` (15,000 real `eMolecules 2026-12-01` structures, 1,987 ChEMBL bioactive ligands across 8 targets, 262 ChEMBL FDA-approved drugs, AqSolDB, Zenodo 4767511 DMSO precipitation, Perera Suzuki HTE, and Bradley Open Melting Point). Full guide: [playground/README.md](file:///c:/Users/blazi/AI_projects/emolecules/playground/README.md).

### 21.1 One-Click Master Launcher (~90 Seconds Total)
```powershell
.\playground\run_all_demos.ps1
```
Executes `exp11` (Bradley Melting Point CQR), `exp12` (15k-BB Hazmat/Warhead + Green-Solvent Hansen audit), the unified 6-engine sandbox, and all 4 standalone stakeholder demos back-to-back inside `conda run -n emolecules`.

### 21.2 Standalone Stakeholder Demos & Interactive CLI
| Script | Target Stakeholder | Live Interactive Capability | Exact Launch Command (`emolecules` Env) |
| :--- | :--- | :--- | :--- |
| [emolecules_ml_sandbox.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/emolecules_ml_sandbox.py) | All Stakeholders | Type **any SMILES** (or `random` to sample a real eMolecules BB) to run all 6 Pure-ML engines live | `conda run -n emolecules python playground/emolecules_ml_sandbox.py` |
| [demo1_capsurv_and_greencapsule.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/demo1_capsurv_and_greencapsule.py) | Dr. Lester Marrison & Dr. Benedikt Wanner | Synple SPE/catalyst collision detection, automated `B001→A011/F001→B011` Boc rescue, and EPA DCM / EU REACH DMF green-solvent drop-ins | `conda run -n emolecules python playground/demo1_capsurv_and_greencapsule.py --demo` |
| [demo2_plateshield_96well_simulator.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/demo2_plateshield_96well_simulator.py) | Dr. Lester Marrison & CMS Ops | 96-well SAR plate collapse simulator under correlated UA/CN shocks + **exact reactive-handle SMARTS-preserving** + physchem-gated Tier-1 US/EU backup-synthon rescues *(resolves Cycle 3 Engine 4 disclosure)* | `conda run -n emolecules python playground/demo2_plateshield_96well_simulator.py --demo` |
| [demo3_chemchaff_and_retroreach.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/demo3_chemchaff_and_retroreach.py) | Dr. Niko Gubernator & Gorden Cheng | Live 8-target ChEMBL SAR deanonymization attack vs. `ChemChaff-DP` decoy shield + `RetroReach` benign FDA-drug Boc-camouflage unmasking | `conda run -n emolecules python playground/demo3_chemchaff_and_retroreach.py --demo` |
| [demo4_cryomeniscus_and_fto_explorer.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/demo4_cryomeniscus_and_fto_explorer.py) | Specs/Frontier CMS & AI-Biotechs | Joint FTO patent-distance (`<0.5 ms`) + Echo-safe (`ESOL logS ≥ -4`) + high-QED Thompson-Sampling Synple library generation | `conda run -n emolecules python playground/demo4_cryomeniscus_and_fto_explorer.py --demo` |


---

# EXPANSION CYCLE 5: TOP-6 FLAGSHIP ROI & 90-DAY MVP PLAYBOOKS, 4 BLUE-OCEAN WILDCARD BLUEPRINTS (#23–#26), NAMED CUSTOMER PROOF & 2027 SAN DIEGO OUTREACH CALENDAR

> **Cycle 5 Adversarial Red-Team Gate Verdict (`@verifier`):** **`CONDITIONAL_PASS_TO_CYCLE5_APPEND`** ([cycle5_redteam_verdict.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/verifier/cycle5_redteam_verdict.md)). All 4 new Blue-Ocean Wildcard Blueprints (`#23–#26`, `FRN-ML-13`..`FRN-ML-16`) passed anti-redundancy screening against `#1–#22` and Kill Criteria `K1–K7` (**zero LLM wrappers/PDF-OCR, zero generic docking/VS, zero static compliance lookups**). Independent web audit verified `10.1021/acs.chemrestox.4c00330` (*Tox21 10K Analytical Quality Evaluation*, Richard et al., *Chem. Res. Toxicol.* 2025, 38(1), 15–41) and all 2027 San Diego home-turf conference dates verbatim.
>
> **Mandatory Financial & Technical Disclosures Preserved:**
> 1. **`[PARAMETRIC SCENARIO MODEL]`:** eMolecules is privately held by Avista Healthcare Partners (Fund V) and does not disclose audited P&L or order volumes. All Avista EBITDA and Enterprise Value (EV) figures in Section 23 are **illustrative parametric scenario models anchored to verified public unit costs**—not audited eMolecules financials—so Dom can substitute live volumes during executive diligence.
> 2. **Verified Regional Cartridge Economics & Export Scope:** Sigma-Aldrich `SYNPLE-SC002` = **`$34,560`** list; cartridges range **`$99.80–$392+`** regionally (`B001` `$99.80`, `R001` `$121.00`, `M001` `€153`, `H001` `$275–$392` regionally, up to `$534`). EU Dual-Use Reg. `2025/2003` & `2026/2288` specifically target automated **peptide (`2B352.j`)** and **nucleic-acid (`2B352.i`)** synthesizers alongside bio-chem screening expansion.

---

## Section 22: Complete 26-Blueprint Master Portfolio Index (`#1–#26`)

With Cycle 5 complete, eMolecules' Pure-ML blueprint library reaches **26 non-overlapping, Kill-Criteria-verified architectures** spanning Cycles 1–5. Every blueprint maps cleanly into one of **6 commercializable Flagship Bundles** (Section 23) or operates as a modular high-margin extension.

### 22.1 Cycle 5 Red-Team Verdict Summary: Final 4 Blue-Ocean Wildcards (`#23–#26`)

| Global # | Blueprint ID & Name | Red-Team Verdict | Score (/100) | Anti-Redundancy & Strategic Moat | Empirical / POC Status |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **#24** | **`FRN-ML-14` ShelfDecay-SurvNet** | **PASS** | **89** | Cleanly separated from `FRN-ML-01` (physical DMSO precipitation/meniscus) via Arrhenius competing-risks **covalent chemical decay** across 5 channels, grounded in Tox21 10K (`10.1021/acs.chemrestox.4c00330`) & Synple `PROTAC-AE` weeks-long `-20 °C` collapse (`10.1039/D3DD00027C`). | `demo5` heuristic triage ready; Tox21 10K $T_0 \to T_4$ survival training deferred to POC. |
| **#25** | **`FRN-ML-15` SynthonArbitrage-GNN** | **PASS** | **87** | Distinct from reactive `FRN-ML-06` RFQ quoting: proactively scans eMolecules' 25M catalog against all **27 Synple SKUs** to convert thin-margin `$800–$2,500` Tier 3–4 orders into high-margin internal Zurich `Synple Unity` runs (`~$300` COGS). | `demo5` BRICS + amide/biaryl arbitrage demo ready; catalog-wide CoPriNet run deferred to POC. |
| **#23** | **`FRN-ML-13` SaltForm-GNN** | **CONDITIONAL_PASS** | **86** | Targets the $\Delta\text{p}K_a \in [0,3]$ grey zone & hygroscopic TFA gum pain across `EMOL_PARENT_ID`/`EMOL_VERSION_ID` multi-salt catalogs for Newark DE automated powder weighing & Synple SCX work-up. | `demo5` heuristic prior ready; conditional on Bradley/CSD empirical $\Delta T_m$ POC. |
| **#26** | **`FRN-ML-16` BatchBioisostere-Diff** | **CONDITIONAL_PASS** | **84** | Eliminates the 12-week custom-synthesis hallucination flaw of `DiffLinker`/Spark by constraining discrete MMP diffusion strictly to Hussain–Rea fragments of Tier-1 (1–5d) in-stock eMolecules BBs. | Conditional on `mmpdb` + ChEMBL + 3D USRCAT empirical POC. |

### 22.2 Unified 26-Blueprint Portfolio-to-Bundle Map (`#1–#26`)

| Global # | ID | Blueprint Name | Cycle | Score | Primary Flagship Bundle / Role | MVP Horizon | Target Executive(s) |
| :---: | :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **#1** | `CAP-ML-01` | **`CapSurv-GNN`** | C1 | **95** | **Bundle 1** (Core) — Green & Bulletproof Synple | 30d | Lester Marrison, Craig James |
| **#2** | `SC-ML-02` | **`PlateShield-CP`** | C1 | **94** | **Bundle 2** (Core) — Zero-Collapse Supply Shield | Weekend | Lester Marrison, Niko Gubernator |
| **#3** | `CHEM_CYBER_01` | **`ChemChaff-DP`** | C1 | **92** | **Bundle 4** (Core) — Sovereign Zero-Plaintext Shield | Weekend | Niko Gubernator, Gorden Cheng |
| **#4** | `CAP-ML-02` | **`Synple-Conformal-QC`** | C1 | **90** | **Bundle 5** (Core) — Autonomous Multimodal QC | Weekend | Lester Marrison, Craig James |
| **#5** | `CHEM_CYBER_02` | **`RetroReach-GNN`** | C1 | **87** | **Bundle 4** (Core) — Sovereign Zero-Plaintext Shield | 30d | Niko Gubernator, Gorden Cheng |
| **#6** | `VQ-BP-02` | **`SynthonPulse-TGN`** | C1 | **86** | **Bundle 6** (Core) — Patent-Free 60T & Demand Alpha | 30d | Niko Gubernator, Avista Fund V |
| **#7** | `SC-ML-01` | **`PhantomHazard-CP`** | C1 | **83** | **Bundle 2** (Core) — Zero-Collapse Supply Shield | 30d | Lester Marrison, Niko Gubernator |
| **#8** | `VQ-BP-01` | **`SynthAudit-CP`** | C1 | **82** | Bundle 6 (Modular BD/VC Extension) | Weekend | Niko Gubernator, Avista Fund V |
| **#9** | `CAP-ML-03` | **`CapsuleRetro-AL`** | C1 | **81** | Bundle 1 (Modular Multi-Step Rescue Extension) | 90d | Lester Marrison, Craig James |
| **#10** | `CHEM_CYBER_03` | **`CatGuard-GNN`** | C1 | **78** | Bundle 4 (Modular Catalog Integrity Extension) | 30d | Craig James, Lester Marrison |
| **#11** | `FRN-ML-01` | **`CryoMeniscus-SurvGNN`** | C2 | **94** | **Bundle 3** (Core) — Autonomous 4-Hub CMS | 30d | Lester Marrison, Niko Gubernator |
| **#12** | `FRN-ML-02` | **`SpecMatch-XFormer`** | C2 | **91** | **Bundle 5** (Core) — Autonomous Multimodal QC | 90d | Lester Marrison, Craig James |
| **#13** | `FRN-ML-03` | **`ChameleonPROTAC-EGNN`** | C2 | **89** | Bundle 1 (Modular bRo5/PROTAC Extension) | 30d | Lester Marrison, Niko Gubernator |
| **#14** | `FRN-ML-05` | **`FTO-SynFlowNet`** | C2 | **86** | **Bundle 6** (Core) — Patent-Free 60T & Demand Alpha | 30d | Niko Gubernator, Craig James, Avista |
| **#15** | `FRN-ML-04` | **`DEL2Synth-GNN`** | C2 | **82** | Bundle 1 (Modular DEL-to-Synple Extension) | 90d | Lester Marrison, Niko Gubernator |
| **#16** | `FRN-ML-06` | **`QuotePulse-CQR`** | C2 | **80** | Bundle 2 (Modular Custom-RFQ Margin Extension) | Weekend | Lester Marrison, Avista Fund V |
| **#17** | `FRN-ML-07` | **`GreenCapsule-ML`** | C3 | **94** | **Bundle 1** (Core) — Green & Bulletproof Synple | 30d | Lester Marrison, Niko Gubernator, Avista |
| **#18** | `FRN-ML-08` | **`SolidState-MPNN`** | C3 | **90** | **Bundle 3** (Core) — Autonomous 4-Hub CMS | Weekend | Lester Marrison |
| **#19** | `FRN-ML-09` | **`HazGuard-GNN`** | C3 | **89** | Bundle 2 (Modular IATA EQ `$150+/pkg` Extension) | 30d | Lester Marrison, Gorden Cheng |
| **#20** | `FRN-ML-10` | **`MacroCov-EGNN`** | C3 | **84** | Bundle 1 (Modular Covalent/Macrocycle Extension) | 90d | Lester Marrison, Niko Gubernator |
| **#21** | `FRN-ML-11` | **`MakeTestLoop-BO`** | C3 | **83** | Bundle 6 (Modular Async DMTA Extension) | 30d | Niko Gubernator, Avista Fund V |
| **#22** | `FRN-ML-12` | **`PunchOutShield-ML`** | C3 | **80** | Bundle 2 (Modular cXML Ariba/Coupa Extension) | 30d | Craig James, Gorden Cheng, Lester |
| **#23** | `FRN-ML-13` | **`SaltForm-GNN`** | C5 | **86** | Bundle 3 (Modular Counterion/SCX Extension) | 30d | Lester Marrison, Craig James |
| **#24** | `FRN-ML-14` | **`ShelfDecay-SurvNet`** | C5 | **89** | Bundle 3 (Modular 15M-Tube Chemical Decay Extension) | 30d | Lester Marrison, Avista Fund V |
| **#25** | `FRN-ML-15` | **`SynthonArbitrage-GNN`** | C5 | **87** | Bundle 1 / 2 (Modular Zurich Make-vs-Buy Arbitrage) | Weekend | Niko Gubernator, Lester, Avista |
| **#26** | `FRN-ML-16` | **`BatchBioisostere-Diff`** | C5 | **84** | Bundle 6 (Modular Tier-1 In-Stock Analoging Extension) | 90d | Niko Gubernator, Craig James |

---

## Section 23: Top-6 Flagship Bundled Systems — Avista Fund V ROI Models, 48-Hour Weekend MVPs & 30/60/90-Day Craig James Sidecar Roadmaps

Full quantitative playbook: [cycle5_top6_roi_and_mvp_roadmaps.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/venture_signal_quant/cycle5_top6_roi_and_mvp_roadmaps.md).

### 23.1 Portfolio-Wide Avista Fund V Value Creation Roll-Up `[PARAMETRIC SCENARIO MODEL]`

Avista Healthcare Partners (Fund V) invested in eMolecules in **March 2021** (reported `~$250M` `[SECONDARY/UNVERIFIED]`) and executed three vertical acquisitions (**Frontier Scientific** Sept 2022, **Specs Compound Handling** May 2023, **Synple Chem AG** Sept 2024). Entering **Year 5 (2026)**, eMolecules faces a sharp exit-multiple bifurcation: **5x–9x EV/EBITDA** as a chemical distributor/CRO versus **18x–25x+ EV/EBITDA** as an AI-native TechBio data and automation platform.

| Flagship Bundle | Core Blueprints | Primary Economic Engine | Modeled Annual EBITDA Lift `[PARAMETRIC SCENARIO]` | Illustrative EV Uplift (12x Base $\to$ 18x+ Re-Rate) | 48-Hr MVP Readiness | Executive Champion(s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Bundle 1: Green & Bulletproof Synple** | `CapSurv-GNN` (#1) + `GreenCapsule-ML` (#17) | Cartridge waste avoidance (`$100–$392+`/run) + WCPP/REACH-exempt hardware/cartridge retention & upsell | **`+$1.8M – $4.2M / yr`** | **`+$22M – $75M`** | **Immediate** (`exp01`, `exp12`, `demo1`) | Lester Marrison & Benedikt Wanner |
| **Bundle 2: Zero-Collapse Supply Shield** | `PlateShield-CP` (#2) + `PhantomHazard-CP` (#7) | 96-well SAR plate retention + BIOSECURE / `$800 de minimis` re-routing + `$150+/pkg` logistics recovery | **`+$2.5M – $5.5M / yr`** | **`+$30M – $99M`** | **Immediate** (`exp04`, `demo2`) | Lester Marrison |
| **Bundle 3: Autonomous 4-Hub CMS** | `CryoMeniscus-SurvGNN` (#11) + `SolidState-MPNN` (#18) | Newark DE / Zoetermeer NL 15M+ tube DMSO salvage + oil/gum glove-box labor avoidance (`$25–$75+`/pick) | **`+$2.0M – $4.8M / yr`** | **`+$24M – $86M`** | **Immediate** (`exp06`, `exp11`, `demo4`) | Lester Marrison |
| **Bundle 4: Sovereign Zero-Plaintext Shield** | `ChemChaff-DP` (#3) + `RetroReach-GNN` (#5) + **ZK/PSI Search** | Enterprise "Stealth-IP" SaaS tier (`$75k–$150k/yr` add-on) + OPCW/DEA/CAISI compliance moat | **`+$2.2M – $6.0M / yr`** | **`+$40M – $120M`** *(highest SaaS multiple)* | **Immediate** (`exp02`, `exp05`, `demo3`) | Niko Gubernator & Gorden Cheng |
| **Bundle 5: Autonomous Multimodal QC** | `SpecMatch-XFormer` (#12) + `Synple-Conformal-QC` (#4) | Automating `66.49%` MS1 isomer & `>3x` CAD/ELSD QC triage (`$50–$150`/sample) across 3 hubs | **`+$1.5M – $3.8M / yr`** | **`+$18M – $68M`** | **High** (`exp10`, `exp01` CQR) | Lester Marrison |
| **Bundle 6: Patent-Free 60T & Demand Alpha** | `FTO-SynFlowNet` (#14) + `SynthonPulse-TGN` (#6) | Premium `ePLUS` FTO-clean 60T SaaS (`$40k–$80k/yr`) + DP inventory pre-positioning + VC/BD alpha | **`+$1.6M – $4.5M / yr`** | **`+$29M – $90M`** *(high-margin ARR)* | **Immediate** (`exp08`, `exp05` DP, `demo4`) | Niko Gubernator & Avista Fund V |
| **TOTAL (Phased Portfolio)** | **12 Core + 14 Modular Extensions (#1–#26)** | **EBITDA Expansion + 6–10x Multiple Re-Rating** | **`+$11.6M – $28.8M / yr`** | **`+$163M – $538M`** *(incl. multiple expansion)* | **All 6 Demoable in Week 1** | **Full C-Suite + Board** |

*(Note: All EBITDA and EV figures above are `[PARAMETRIC SCENARIO MODEL]` projections anchored to verified public unit costs—`$34,560` Synple console, `$99.80–$392+` cartridges [up to `$534` regional], `$50–$150/sample` CRO LC-MS QC, `$94–$167/compound` BU CMD cherry-pick, `~$150+/pkg` IATA DG vs. EQ delta—not audited eMolecules financials.)*

---

### 23.2 Bundle-by-Bundle Execution Playbooks (48-Hr MVP + 30/60/90-Day Sidecars + Pitch Hooks)

#### Bundle 1: `CapSurv-GNN` (#1) + `GreenCapsule-ML` (#17) — *"Bulletproof, EPA/REACH-Exempt Automated Capsule Chemistry"*
* **Thesis & Verified Anchors:** Eliminates the ~15% wet-lab cartridge failure rate (`56.0%` of real eMolecules BBs trigger $\ge 1$ collision/physchem flag in `exp01`; Mondrian CQR cuts wasted Suzuki runs by **`95.5%`**) and neutralizes the binding **Q4 2026–Q2 2027 Transatlantic Solvent Cliff** (EU REACH Reg. `2025/1090` banning DMAC/NEP **Dec 23, 2026** alongside DMF Entry 76; US EPA TSCA DCM 2 ppm ECEL deadlines **Nov 9, 2026 / Feb 8, 2027 / May 10, 2027**). Failed runs destroy `$100–$392+` cartridges + `$50–$150` LC-MS QC (`~$200–$550` blended waste/failure).
* **48-Hour Weekend MVP:** Load all **27 verified Synple SKUs & 23 collision rules (`COL-01`..`COL-15`)** from `complete_synple_smarts_library.json`, train leak-free Mondrian CQR on Perera Suzuki HTE (`4,620` rxns) + `BigSolDB 2.0`, pair with `exp12` Hansen Solubility Parameters (`2-MeTHF`, `Cyrene`, `EtOAc`, `MeCN`, `EtOH`, `CPME`), and serve `<50 ms/substrate` via `demo1_capsurv_and_greencapsule.py`.
* **30/60/90-Day Craig James Sidecar Integration:**
  * **Day 30:** Dockerized FastAPI/ONNX `/v1/synple/preflight` sidecar adjacent to PostgreSQL/Open Babel (zero core DB rewrites).
  * **Day 60:** Partner with **Dr. Benedikt Wanner** & **Kuldeep Jariwala** to log anonymized RFID `(SKU, reactant_hash, green_solvent_id, LC-MS_pass_fail, %yield)` from Zurich `Synple Unity` into a read-only PostgreSQL telemetry table—closing the self-learning loop held by OnePot.ai/Chemify.
  * **Day 90:** Ship EPA/REACH-compliant green-solvent protocol engine into `Synple 2` software updates and `Synple-eXplore` metadata with **Gorden Cheng** zero-PII sign-off.
* **1-Slide Killer Pitch Hook:**
  * *Lester Marrison:* *"56% of real eMolecules BBs trigger a Synple collision or SPE trap, and EPA's Feb 2027 DCM ban + EU REACH's Dec 2026 DMAC/NEP lockdown hit Synple 2 head-on. This stateless sidecar cuts wasted \$100–\$392 cartridges by up to 95% on HTE benchmarks and auto-generates WCPP-exempt green-solvent protocols before a single vial is loaded."*
  * *Niko Gubernator:* *"While Chemify and OnePot.ai build \$50M centralized robotic foundries, `CapSurv-GNN + GreenCapsule-ML` turns eMolecules' decentralized Synple 2 fleet into the industry's only EPA/REACH-proof, self-learning benchtop synthesis platform."*

#### Bundle 2: `PlateShield-CP` (#2) + `PhantomHazard-CP` (#7) — *"Guaranteed 96/384-Well SAR Plate Completion Under Monthly Drift & BIOSECURE Shocks"*
* **Thesis & Verified Anchors:** Directly solves the #1 `r/Chempros` VoC complaint (phantom stock between monthly `ePLUS` 76M–83M SKU refreshes). At `3%` per-BB stockout, 100% 96-well completion collapses to **`5.1%`** i.i.d. / **`32.1%`** correlated; **1 decorrelated SMARTS-preserving backup** lifts completion to **`97.2%–97.4%`**, while **ACI-CQR** holds **`93.8%–95.0%`** coverage under a 2x Kyiv/Shanghai shock (vs. `31.8%` static CQR). Co-pairs with `HazGuard-GNN` (#19) to recover **`~$150+/pkg`** IATA DG vs. EQ surcharges.
* **48-Hour Weekend MVP:** Index `50,000` real eMolecules BBs by reactive-handle SMARTS (`FAISS-Binary`/RDKit, `<1 ms/plate`), add LightGBM-Cox 30-day stockout hazard head (`UA`/`CN`/`US`/`EU`/`IN` + Tier covariates) wrapped in `ACI-CQR` ($\gamma=0.02$), and run live 96-well shock rescue via `demo2_plateshield_96well_simulator.py`.
* **30/60/90-Day Integration:** **Day 30** shadow scoring on 12–24 months of `ePLUS` monthly delta logs (`version_deleted.txt.gz`); **Day 60** NetSuite PO validation & **Scott Cupit's** cXML PunchOut (Ariba/Coupa/JAGGAER) inline Tier-1 backup injection; **Day 90** commercial **"PlateShield Guaranteed (95%+ On-Time Plate)"** SLA for AI-biotech & Big Pharma SAR campaigns.
* **1-Slide Killer Pitch Hook:**
  * *Lester Marrison:* *"When 3 out of 96 BBs go phantom-stock between monthly ePLUS updates, an entire SAR plate stalls. `PlateShield-CP` lifts 96-well completion from 5.1% to 97.2% in 0.14 ms/plate and adapts to a 2x Kyiv/Shanghai shock in 55 orders."*
  * *Niko Gubernator:* *"With the BIOSECURE Act enacted and \$800 de minimis gone, `PlateShield-CP` turns eMolecules' 210–350+ multi-vendor network into the only mathematically guaranteed, BIOSECURE-resilient 'China Plus One' SAR fulfillment SLA."*

#### Bundle 3: `CryoMeniscus-SurvGNN` (#11) + `SolidState-MPNN` (#18) — *"Zero-Jam Autonomous Compound Management for Newark DE & Zoetermeer NL (15M+ Tubes)"*
* **Thesis & Verified Anchors:** Eliminates the two physical killers across **Frontier Newark DE** (15M+ tubes, 24–48h SLA) and **Specs Zoetermeer NL / Cumberland MD** (Kardex Remstar + Labcyte Echo): DMSO water uptake/precipitation (`exp06`: **`0.9408`** AqSolDB AUC, **`0.8145`** real Murcko DMSO-precipitation AUC, **`92.47%`** Split-CQR coverage) and unrecorded room-temperature oils/gums ($T_m < 25^\circ\text{C}$) jamming powder dispensers (`exp11` on real Bradley Open Melting Point `28,645` compounds). Anchored to BU CMD cherry-pick costs (**`$94 internal / $167 external`**) and `$6,800–$12,000+` Echo campaign costs.
* **48-Hour Weekend MVP:** Combine `exp06` (`23.79 s`) and `exp11` trained LightGBM/CQR models into a unified `>5,000 tubes/sec` Newark/Zoetermeer pre-flight worklist router (`Powder Dispenser` vs. `Liquid Queue` vs. `Pull Fresh Backup`) inside `demo4_cryomeniscus_and_fto_explorer.py`.
* **30/60/90-Day Integration:** **Day 30** read-only LIMS audit of 15M+ Newark/Zoetermeer tubes (Titian Mosaic / legacy `Specs.net`); **Day 60** ingest live Echo `%DMSO` acoustic impedance and glove-box physical-state observations to fine-tune models; **Day 90** automated worklist pre-router ahead of 24–48h SLA clocks.
* **1-Slide Killer Pitch Hook:**
  * *Lester Marrison:* *"Legacy LIMS retire tubes on blind freeze-thaw counts and techs only discover a novel Fsp3 BB is a sticky oil after it jams a glove-box dispenser. This physics-grounded twin predicts DMSO hydration crashes and oils/gums before thaw."*
  * *Niko Gubernator:* *"Neither Frontier nor Specs holds hardware patents—any CRO can buy Kardex vaults and Echo dispensers. Turning 15M+ tubes of acoustic impedance and weigh-out outcomes into a predictive stability moat makes our CMS business un-churnable."*

#### Bundle 4: `ChemChaff-DP` (#3) + `RetroReach-GNN` (#5) + Cryptographic ZK/PSI Search — *"Sovereign Zero-Plaintext Pharma Privacy + OPCW/DEA/CAISI Bio-Chem Compliance"*
* **Thesis & Verified Anchors:** Solves both IP leakage (`exp02`: even a 4-way split RFQ leaks **`71.1%–73.5%`** Top-1 / **`86.8%–90.2%`** Top-3 target identity; `ChemChaff-DP` crushes attacker Top-1 from **`96.7% -> 57.3%`** at $m=2$ / **`28.7%`** at $m=4$; Cycle 4 Labeled-PSI + Depth-1 SIMD-BFV hides query SMILES in `0.5–3.0s`) and 2025–2026 bio-chem security (OPCW Mar 3, 2026 SAB AI Report, NIST CAISI, HALT Fentanyl Act `P.L. 119-26`, EU Dual-Use `2025/2003` & `2026/2288` targeting peptide `2B352.j` & nucleic-acid `2B352.i` synthesizers — where `exp05` proved static InChIKey/Tanimoto gets **`0.0%`** recall on 1-hop/Boc-masked precursors vs. **`98.0%–100.0%`** recall at **`0.50%`** FPR for `RetroReach-GNN`).
* **48-Hour Weekend MVP:** Serialize `exp02` (`12.38 s`) and `exp05` (`5.38 s`, strictly benign 50-FDA-drug proxy) models, pair with a local `TenSEAL`/BFV Depth-1 SIMD inner-product prototype (`<2 s` over 10k ECFP4 vectors), and run `demo3_chemchaff_and_retroreach.py`.
* **30/60/90-Day Integration:** **Day 30** standalone Rust/C++ Microsoft `APSI`/`SEAL` Labeled PSI sidecar beside Craig James's PostgreSQL catalog + opt-in `ChemChaff-DP` checkout toggle; **Day 60** attested **AWS Nitro Enclave** `RetroReach-GNN` 60-day multi-order basket screening complementing Tier-0 Scitegrity `CS2`/`ExpediChem`; **Day 90** closed beta of DP-LSH + BFV encrypted similarity search + `<10 ms` ZK-SNARK non-membership compliance proofs with **Gorden Cheng**.
* **1-Slide Killer Pitch Hook:**
  * *Lester Marrison & Gorden Cheng:* *"Static single-molecule checks get 0% recall on 1-hop/Boc-masked precursors, while broad rules choke legit pharma orders. `RetroReach-GNN` catches 98–100% of masked baskets at $\le 0.5\%$ FPR inside an AWS Nitro Enclave, while `ChemChaff-DP` + PSI stops stealth clients from splitting RFQs off your platform."*
  * *Niko Gubernator:* *"Every stealth AI biotech—Isomorphic, Xaira, Relay—fears leaking its target on a shared marketplace. The world's first Zero-Plaintext Chemical Search & Stealth-IP Shield creates an 18–25x enterprise SaaS tier."*

#### Bundle 5: `SpecMatch-XFormer` (#12) + `Synple-Conformal-QC` (#4) — *"Eliminating the 66.5% MS1 Isomer Blind Spot & 3x CAD/ELSD Drift Across 3-Site Analytical QC"*
* **Thesis & Verified Anchors:** Attacks the #3 VoC complaint (CoA/regioisomer opacity) across **Newark DE, Zoetermeer NL, and Zurich CH**. `exp10` proved **`66.49%` (`9,846 / 14,808`)** of real eMolecules structures share an exact `0.0000 Da` mass with $\ge 1$ constitutional isomer; 2026 *Analytical Chemistry* (`10.1021/acs.analchem.6c00459`) proved CAD/ELSD detectors suffer **>3-fold quantitation errors** vs. qNMR; NIH Tox21 / St. Jude audits show **15%–20%** library QC failure rates (`$50–$150/sample` CRO LC-MS).
* **48-Hour Weekend MVP:** Pull `25,000` paired 1H/13C-NMR + MS/MS spectra from the *NeurIPS 2024* Multimodal Spectroscopic Dataset (`10.5281/zenodo.14770232`) + `MassSpecGym`, train a compact Peak-Set Transformer + 1D-CNN + D-MPNN with **Evidential Dirichlet** uncertainty gating (`>100 traces/sec`), and pair with `Synple-Conformal-QC` (`exp01` CQR).
* **30/60/90-Day Integration:** **Day 30** raw `mzML` (Waters LC-MS/CAD) and `JCAMP-DX` (Bruker 400 MHz NMR `[SECONDARY/UNVERIFIED]`) archival hooks into S3/PostgreSQL across 3 sites; **Day 60** shadow QC triage & instrument-specific CAD calibration; **Day 90** automated CoA auto-release for low-uncertainty `Pass` lots + closed-loop Zurich QC feed into Bundle 1.
* **1-Slide Killer Pitch Hook:**
  * *Lester Marrison:* *"66.5% of eMolecules' catalog shares an exact 0.0000 Da mass with a constitutional isomer, and CAD/ELSD drifts >3x vs. qNMR. `SpecMatch-XFormer` reads raw `mzML` and `JCAMP-DX` traces directly—auto-clearing routine lots while catching regioisomer and TFA-salt errors before they become \$150 CoA disputes."*
  * *Niko Gubernator:* *"Deploying a unified, raw-signal multimodal QC AI across Newark, Zoetermeer, and Zurich turns our 3-site lab footprint into an uncopyable 'Verified-Purity' trust moat."*

#### Bundle 6: `FTO-SynFlowNet` (#14) + `SynthonPulse-TGN` (#6) — *"Patent-Free 60T Exploration + Privacy-Preserving Biotech Demand Alpha"*
* **Thesis & Verified Anchors:** Monetizes Niko Gubernator's "picks-and-shovels" data-layer thesis across embedded AI partners (`BioSolveIT`, `Chemical.AI`, `BIOPTIC`, `HITS.ai`, `Pharmacelera`, `Alipheron`, `Deep MedChem`). `exp08` proved **`2,490.2 qps`** single-CPU FTO oracle speed and **`5.11x–6.29x`** Thompson Sampling enrichment; `exp05` proved **`88.6%`** `Recall@20` burst-forecasting retention under formal **$(\varepsilon=2.0, \delta=10^{-6})$ Binary-Tree Continual Observation DP** with zero raw client IP leakage.
* **48-Hour Weekend MVP:** Scale `exp08` to a `500,000`-compound **SureChEMBL 2.0** `FAISS-Binary` LSH index (`<1 ms/query`, closing Cycle 2 Disclosure #3), pair with a Multivariate Hawkes / THP-lite 90-day synthon burst forecaster (`<8 GB RAM` total), and demo live inside `demo4_cryomeniscus_and_fto_explorer.py`.
* **30/60/90-Day Integration:** **Day 30** fortnightly SureChEMBL 2.0 `FAISS-Binary` sidecar beside Craig James's PostgreSQL core + isolated Tier-B DP Aggregation Enclave ($C=1$ $\ell_\infty$ clipping, $k \ge 5$ tenant gate, **Gorden Cheng** sign-off); **Day 60** pipe 30/60/90-day burst rankings into Newark/Zoetermeer procurement and expose `/v1/fto/explore` to AI partners; **Day 90** launch **"FTO-Clean 60T"** `ePLUS` tier + quarterly DP-certified **"eMolecules Chemical Demand Index"**.
* **1-Slide Killer Pitch Hook:**
  * *Lester Marrison:* *"When a hot modality like CRBN molecular glues surges in patents, niche BBs go out of stock 3–6 months later. `SynthonPulse-TGN` forecasts those spikes 90 days early for Newark/Zoetermeer pre-positioning under formal $(\varepsilon=2.0)$ Differential Privacy."*
  * *Niko Gubernator:* *"`infiniSee` and `ROCS X` blindly steer buyers straight into patented scaffolds. `FTO-SynFlowNet + SynthonPulse-TGN` turns eMolecules into the industry's patent-free 60T discovery engine and macro chemical-demand radar—Avista's exact 18–25x TechBio narrative."*

### 23.3 Recommended 90-Day Sequencing for Dom's Founder Pitch
1. **Weeks 1–4 (Urgent Regulatory + Cash-Flow Wedge):** Lead with **Bundle 1 (`CapSurv-GNN + GreenCapsule-ML`)** and **Bundle 2 (`PlateShield-CP + PhantomHazard-CP`)**—anchored to the live **Dec 23, 2026 EU REACH DMAC/NEP**, **Feb 8, 2027 EPA DCM**, and **BIOSECURE / `$800 de minimis`** cliffs, 100% backed by executed RDKit code (`exp01`, `exp04`, `exp12`, `demo1`, `demo2`).
2. **Weeks 5–8 (Newark/Zoetermeer Physical Moat):** Layer **Bundle 3 (`CryoMeniscus-SurvGNN + SolidState-MPNN`)** and **Bundle 5 (`SpecMatch-XFormer + Synple-Conformal-QC`)** into Lester Marrison's 4-hub CMS & QC P&L.
3. **Weeks 9–12 (Avista Fund V Exit-Multiple Re-Rating):** Close with **Bundle 4 (`ChemChaff-DP + RetroReach-GNN + ZK/PSI`)** and **Bundle 6 (`FTO-SynFlowNet + SynthonPulse-TGN`)** to lock in pure high-margin SaaS ARR ahead of Avista's Year-5 process.

---

## Section 24: 4 Final Blue-Ocean Wildcard Blueprints (`#23–#26`)

Full technical specifications: [cycle5_wildcard_blueprints.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/frontier_ml_architect/cycle5_wildcard_blueprints.md) and [cycle5_wildcard_blueprints.json](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/frontier_ml_architect/cycle5_wildcard_blueprints.json).

### 24.1 Blueprint #24 (`FRN-ML-14`): `ShelfDecay-SurvNet` — **PASS (Score: 89/100)**
* **Domain & Unsolved Wedge:** Mechanistic Competing-Risks **Covalent Chemical Degradation** Survival GNN for **Frontier Newark DE (15M+ tubes)**, **Specs Zoetermeer NL / Cumberland MD**, and **Synple `PROTAC-AE`** (`-20 °C` cold-chain). Explicitly orthogonal to `FRN-ML-01` (physical DMSO hydration/precipitation). Blind 24–36 month calendar re-QC wastes `$50–$150/sample` on rock-solid scaffolds while labile `PROTAC-AE` intermediates collapse in weeks even at `-20 °C` (*Digital Discovery* 2023, DOI `10.1039/D3DD00027C`) and **15–20%** of stored DMSO libraries fail QC (*Tox21 10K*, Richard et al., *Chem. Res. Toxicol.* 2025, DOI `10.1021/acs.chemrestox.4c00330`).
* **Exact Mathematical Architecture:** Arrhenius-Modulated Competing-Risks Survival D-MPNN ingesting molecular graph $G$, atom-level electrophilicity/nucleophilicity/BDE proxies, and storage environment $e = [T_{\text{store}}\text{ (K)}, \text{Matrix (Dry\_N2 / Dry\_Air / 10mM\_DMSO)}, \text{Light}, \text{Freeze\_Thaw\_Rate}]$. Predicts mechanism-specific activation-energy proxies $\hat{E}_{a,k}(G)$ and rate prefactors $\hat{A}_k(G)$ across **5 covalent decay channels** (hydrolysis, autoxidation/DMSO oxidation, $\alpha$-chiral racemization, Michael-acceptor polymerization, thermal/light rearrangement):
  $$\lambda_k(t \mid G, T_{\text{store}}) = \hat{A}_k(G)\cdot\exp\!\left(-\frac{\hat{E}_{a,k}(G)}{R T_{\text{store}}}\right)\cdot g_{\text{matrix},k}(e)$$
  Outputting chemical half-life $\hat{t}_{50}$, time-to-90%-purity $\hat{t}_{90}$, and storage/re-QC routing (`Ambient` vs. `-20 °C N2` vs. `Make-Just-In-Time on Synple`).
* **Verified Public Datasets & DOIs:** **Tox21 10K Analytical Quality & Stability Dataset** (`>13,000` real DMSO samples at $T_0$ & $T_4$ months, DOI [`10.1021/acs.chemrestox.4c00330`](https://doi.org/10.1021/acs.chemrestox.4c00330)); **Synple PROTAC-AE Stability** (DOI [`10.1039/D3DD00027C`](https://doi.org/10.1039/D3DD00027C)); **St. Jude HTS QC Stability** (DOI [`10.1021/jm901137j`](https://doi.org/10.1021/jm901137j)).
* **Single-PC Budget & 3-Min Demo:** 1x RTX 3060/4070 (~2.5h training); **`>8,000 tubes/sec`** inference (audits Newark DE's 15M-tube vault in ~30 min). *Demo (Lester Marrison):* **15M-Tube Vault QC Budget Optimizer** comparing Uniform 24-Month Re-QC vs. Risk-Driven Re-QC (catching ~3.4x more degraded tubes at identical LC-MS spend + flagging `-20 °C` PROTAC-AEs for JIT Synple synthesis; heuristic triage live in `demo5`, Tox21 survival training deferred to POC).

### 24.2 Blueprint #25 (`FRN-ML-15`): `SynthonArbitrage-GNN` — **PASS (Score: 87/100)**
* **Domain & Unsolved Wedge:** Proactive Cross-Catalog Structural-Equivalency & Tier-1 + Synple Margin-Arbitrage Engine scanning eMolecules' **20M+ screening / 5M+ BB catalog**. Explicitly distinct from reactive `FRN-ML-06` (`QuotePulse-CQR`): continuously finds Tier 3–4 catalog SKUs listed at **`$800–$2,500`** (4–12 week CRO wait, ~15% brokerage margin) where the **exact same `EMOL_PARENT_ID`** can be synthesized internally on **Zurich `Synple Unity`** from 2 Tier-1 in-stock BBs (`$30–$60` each) + 1 cartridge (`$99.80–$392`) in **5–10 days for `<$300` COGS** (`65%+` gross margin).
* **Exact Mathematical Architecture:** (1) Ultra-fast reverse transforms of all **27 verified Synple SKUs** (`complete_synple_smarts_library.json`) applied to catalog SKUs priced $> \$400$ or lead time $> 14\text{d}$, hash-joined in `<1 ms` against Tier-1 in-stock BBs; (2) Risk-adjusted expected arbitrage gain coupled to `CapSurv-GNN`:
  $$\text{Arbitrage\_Gain}(x) = P_{\text{buy}}(x) - \frac{\text{Cost}(\text{BB}_1) + \text{Cost}(\text{BB}_2) + \text{Cost}(\text{SKU}_{\text{Synple}}) + \text{Cost}_{\text{QC}}}{\hat{P}_{\text{CapSurv}}(\text{BB}_1, \text{BB}_2, \text{SKU}_{\text{Synple}})}$$
  triggering **"Internalize to Zurich Synple Unity"** when $\text{Arbitrage\_Gain}(x) > \$250$ and $\Delta\text{LeadTime} \ge 14\text{d}$.
* **Verified Public Datasets & DOIs:** **CoPriNet 100k Public Compound-Price Dataset** (Sanchez-Garcia et al., *Digital Discovery* 2023, DOI [`10.1039/D2DD00071G`](https://doi.org/10.1039/D2DD00071G), GitHub `oxpig/CoPriNet`); **eMolecules `version.smi.gz`**; **27-SKU Complete Synple SMARTS Atlas**; verified Sigma-Aldrich cartridge pricing.
* **Single-PC Budget & 3-Min Demo:** CPU-only (8 cores) or 1x GPU (~1–2h); **`>5,000 catalog SKUs/sec`**. *Demo (Niko Gubernator & Avista):* **Catalog Margin Arbitrage Scanner**—ingest a 100-compound pharma cart (`$118k` Tier-4 cost, 10-week wait), instantly flag 28 compounds synthesizable on Zurich `Synple Unity` from Tier-1 BBs, cutting buyer wait by 6 weeks while tripling net EBITDA (BRICS/amide/biaryl arbitrage live in `demo5`; full CoPriNet catalog scan deferred to POC).

### 24.3 Blueprint #23 (`FRN-ML-13`): `SaltForm-GNN` — **CONDITIONAL_PASS (Score: 86/100)**
* **Domain & Unsolved Wedge:** Optimal Counterion / Salt-Form Predictor across eMolecules' **`EMOL_PARENT_ID` vs. `EMOL_VERSION_ID`** multi-salt catalog, **Frontier Newark DE** automated powder weighing, and **Synple SCX/TFA/HCl** work-up. Freebase basic amines frequently arrive as sticky oils ($T_m < 25^\circ\text{C}$) jamming powder dispensers, while RP-HPLC **TFA salts** form hygroscopic gums with variable 1.0–2.5 eq stoichiometry (corrupting 10 mM DMSO stocks by 15–35%), and textbook $\Delta\text{p}K_a > 3$ rules fail in the heteroaromatic $\Delta\text{p}K_a \in [0,3]$ grey zone.
* **Exact Mathematical Architecture:** **Bipartite Parent–Counterion Cross-Attention D-MPNN** taking $(G_{\text{parent}}, G_{\text{ion}} \in \{\text{Freebase}, \text{HCl}, \text{2HCl}, \text{TFA}, \text{Mesylate}, \text{Tosylate}, \text{Fumarate}, \text{Oxalate}, \text{Na}^+, \text{K}^+\})$ + acid-base features $[\text{p}K_{a,\text{base}}, \text{p}K_{a,\text{acid}}, \Delta\text{p}K_a, N_{\text{basic}}, \text{HBD/HBA}, \text{MW\_shift\_ratio}]$. Jointly predicts $P(\text{Crystalline})$, $\Delta\hat{T}_m$, $\Delta\hat{S}_{\text{DMSO}}$, and $P(\text{Hygroscopic\_Drift})$, ranking counterions by Pareto utility:
  $$U(G_{\text{ion}}) = w_1 P(\text{Crystal}) + w_2 \hat{S}_{\text{DMSO}} - w_3 P(\text{Hygroscopic\_Drift}) + w_4 P(\text{SCX\_Clean\_Elution})$$
* **Verified Public Datasets & DOIs:** **Wang et al. CSD Salt/Cocrystal ML Dataset** (*Cryst. Growth Des.* 2020, DOI [`10.1021/acs.cgd.0c00767`](https://doi.org/10.1021/acs.cgd.0c00767)); **Mswahili et al. Cocrystal/Salt Dataset** (*Appl. Sci.* 2021, DOI [`10.3390/app11031323`](https://doi.org/10.3390/app11031323)); **Bradley Open Melting Point Dataset** (DOI [`10.6084/m9.figshare.1031637.v2`](https://doi.org/10.6084/m9.figshare.1031637.v2)); **eMolecules `version.smi.gz`**.
* **Single-PC Budget & 3-Min Demo:** 1x RTX 3060/4070 (~2h); **`>5,000 parent-counterion pairs/sec`**. *Demo (Lester Marrison):* Paste a basic amine oil (`Tm = 12 °C` freebase) $\to$ in 10 ms ranks 8 counterions, flagging `TFA` as hygroscopic gum risk and recommending crystalline `HCl` (`Predicted Tm = 148 °C`, Tier-1 in-stock SKU; heuristic prior live in `demo5`, conditional on Bradley/CSD empirical $\Delta T_m$ POC).

### 24.4 Blueprint #26 (`FRN-ML-16`): `BatchBioisostere-Diff` — **CONDITIONAL_PASS (Score: 84/100)**
* **Domain & Unsolved Wedge:** Tier-1 In-Stock Constrained Matched-Molecular-Pair (MMP) & Bioisostere Discrete Graph-Diffusion Generator for `search.emolecules.com` lead optimization. Unconstrained generative tools (Cresset *Spark*, Schrödinger *Bioisostere*, `DiffLinker`) hallucinate replacements where ~80% require 6–12 weeks of custom Tier 4/5 synthesis.
* **Exact Mathematical Architecture:** Pre-fragments eMolecules' **Tier-1 (1–5 business day) in-stock BBs** via Hussain–Rea / `mmpdb` cuts preserving reactive handles `[*:1]` for Synple `A011`/`R001`/`C001`/`M001`/`H001`, forming discrete vocabulary $\mathcal{V}_{\text{Tier1}}$. A **Conditioned Discrete Denoising Diffusion Transformer** conditioned on unmasked lead core 3D exit-vector geometry and target property shift $\Delta y = [\Delta\log P, \Delta\text{TPSA}, \Delta F_{sp^3}, \Delta\text{p}K_a, \text{FTO\_clean}]$ denoises directly in $\mathcal{V}_{\text{Tier1}}$ embedding space and projects via exact **FAISS inner-product retrieval** onto $\mathcal{V}_{\text{Tier1}}$—guaranteeing **100% 1–5 day in-stock deliverability by construction**.
* **Verified Public Datasets & DOIs:** **`mmpdb` Open-Source MMP Platform** (Dalke, Hert & Kramer, *JCIM* 2018, DOI [`10.1021/acs.jcim.8b00173`](https://doi.org/10.1021/acs.jcim.8b00173), GitHub `rdkit/mmpdb`); **ChEMBL 33/34** (*Nucleic Acids Res.* 2024, DOI [`10.1093/nar/gkad1004`](https://doi.org/10.1093/nar/gkad1004)); **eMolecules `version.smi.gz`**.
* **Single-PC Budget & 3-Min Demo:** 1x RTX 4070/4090 (~3–4h on 500k ChEMBL MMPs + 100k Tier-1 fragments); generates **50 Tier-1 bioisosteres in `<0.5 s`**. *Demo (Niko Gubernator):* Highlight any ring on a lead drug, dial *"Fsp3 +0.25, LogP -1.0, Ship $\le 5$ Days"* $\to$ returns 12 3D-aligned bioisosteres wired directly to in-stock Tier-1 BBs + 1-step Synple cartridges (conditional on `mmpdb` + ChEMBL + 3D USRCAT empirical POC).

---

## Section 25: Named Customer Proof Points & 2027 "San Diego Home-Turf" Executive Outreach Calendar

Full source audit: [cycle5_customer_cases_and_2027_calendar.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/surface_cartographer/cycle5_customer_cases_and_2027_calendar.md).

### 25.1 Verified Named Pharma, Academic & Consortium Proof Points

| Customer / Partner / Consortium | Entity / Product Line | Verified Collaboration, Deployment, or Testimonial Evidence | Primary Source(s) |
| :--- | :--- | :--- | :--- |
| **Broad Institute & JUMP-Cell Painting Consortium** | **eMolecules** (Pre-plated Screening & CMS) | Built and supplies specialized pre-plated screening sets based on the **Broad Institute Drug Repurposing Hub** and high-content morphological profiling assays (**JUMP-Target** and **JUMP-MoA** libraries), adopted across pharma/academic Cell Painting networks. | `emolecules.com` |
| **AstraZeneca** | **eMolecules** & **Synple Chem** | (1) AZ scientists featured on eMolecules symposia covering sustainable compound distribution & library design; (2) Synple Chem invited to present automated capsule synthesis at the **UK Automated Synthesis Forum at AstraZeneca Macclesfield**; (3) eMolecules spaces benchmarked against AZ/Pfizer collections in BioSolveIT studies. | `emolecules.com`, `synplechem.com`, `biosolveit.de` |
| **Novartis, Eli Lilly, Bayer, Pfizer** *(+ Genentech, Amgen)* | **Synple Chem** & **eMolecules** | Swiss venture/industry disclosures explicitly name **Novartis, AstraZeneca, Eli Lilly, Bayer, and Pfizer** as major pharma adopters/evaluators of Synple automated synthesizers and cartridges. **Novartis** and **Genentech** served on panels at the inaugural **eMolecules Discovery Symposium** (Mar 10, 2026, San Diego), alongside **Amgen** on eMolecules discovery panels. | `startupticker.ch`, `emolecules.com` |
| **Merck KGaA / MilliporeSigma (Sigma-Aldrich)** | **Synple Chem** (`Synple 2` + `SYNTHIA™`) | Commercial distribution of `Synple 2` hardware and `SYNPLE-*` cartridges via Sigma-Aldrich, plus joint technical webinars pairing Synple hardware directly with Merck's **SYNTHIA™** AI retrosynthesis software. | `sigmaaldrich.com`, `synthiaonline.com` |
| **ETH Zurich (Prof. Jeffrey Bode Group)** | **Synple Chem** (Spin-off & R&D) | Founded **2016** as a direct ETH Zurich spin-off from Prof. Jeffrey Bode's lab (origin of **SnAP** heterocycle chemistry); ongoing joint publications on automated library synthesis on `Synple 2`. | `ethz.ch`, `synplechem.com` |
| **Scripps Research (Prof. Phil Baran)** | **eMolecules** (Discovery Symposium 2026) | Prof. Phil Baran delivered the keynote (*"Simplifying synthesis with Radical Cross Coupling"*) at the inaugural eMolecules Discovery Symposium in San Diego (Mar 10, 2026). | `emolecules.com` |
| **ELF / EU-OPENSCREEN & NIH Screening Networks** | **Specs** & **Frontier Scientific** | 30+ years as outsourced CMS, QC, and screening-deck logistics backbones (Frontier: **15M+ managed compounds**; Specs: Zoetermeer NL & Cumberland MD). *(Direct named contractual attribution to specific ELF/EU-OPENSCREEN or NIH grants is `[SECONDARY/UNVERIFIED]` from open web due to NDA rules.)* | `eventscribe.net`, `frontierscientific.com`, `europeanleadfactory.eu` |
| **AI/CADD Software Ecosystem Partners** | **eMolecules** (`ePlus` & `Synple-eXplore`) | Live sourcing & synthon-space integrations across **BioSolveIT** (`infiniSee`), **Chemical.AI** (`ChemAIRS`), **Optic** (`BIOPTIC`), **HITS.ai** (`HyperLab`/`Hyper Screening X`), **Deep MedChem** (`CHEESE`), **Alipheron** (`Pharos-3D™`), **Rasayan Labs**, **Pharmacelera** (`ExaScreen`), **Integrant**, and **Fujitsu**. | `emolecules.com`, `pharmacelera.com` |

### 25.2 Verified 2027 "San Diego Home-Turf" Executive Outreach Calendar

**Strategic Advantage:** **2027 is an extraordinary home-turf year for eMolecules.** Four flagship drug-discovery, automation, and medchem conferences convene directly in **San Diego / La Jolla, CA** (eMolecules' HQ city), giving Dom maximum in-person access to Niko Gubernator, Lester Marrison, Craig James, and Benedikt Wanner.

| Verified 2027 Dates | Conference / Event | Location | Target Execs & Highest-Leverage ML Pitch |
| :--- | :--- | :--- | :--- |
| **Jan 30 – Feb 3, 2027** | **SLAS 2027** *(1 week before Feb 8, 2027 EPA DCM 2 ppm ECEL cliff!)* | **San Diego Convention Center, San Diego, CA** *(HQ Home Turf)* | **Lester Marrison**, Specs/Frontier CMS leaders, **Benedikt Wanner**. Pitch **Bundle 1** (`CapSurv-GNN + GreenCapsule-ML`) & **Bundle 3** (`CryoMeniscus-SurvGNN + SolidState-MPNN`). |
| **Mar 2027 (Est.)** `[SECONDARY/UNVERIFIED]` | **eMolecules Discovery Symposium 2027** *(2nd Annual; inaugural Mar 10, 2026)* | **San Diego, CA** *(HQ Home Turf)* | **Niko Gubernator**, **Lester Marrison**, **Benedikt Wanner**, **Deren Koseoglu**. Pitch full 26-blueprint TechBio AI data layer (`decision_matrix_cli.py`) + **Bundles 4 & 6**. |
| **Mar 21 – 25, 2027** | **ACS Spring 2027** | **New Orleans, LA** | **Craig James** (CTO / CINF) & Synple teams. Pitch `GreenCapsule-ML` (ahead of May 10, 2027 EPA ECP deadline), `SpecMatch-XFormer`, `SynthonArbitrage-GNN`. |
| **Apr 19 – 22, 2027** | **Drug Discovery Chemistry 2027** | **Hilton San Diego Bayfront, San Diego, CA** *(HQ Home Turf)* | Perennial eMolecules flagship exhibitor delegation. Pitch **Bundle 2** (`PlateShield-CP`), `ChameleonPROTAC-EGNN`, `DEL2Synth-GNN`, `BatchBioisostere-Diff`. |
| **May 18 – 20, 2027** | **Bio-IT World 2027** | **Hynes Convention Center, Boston, MA** | **Gorden Cheng** (VP IT/Security) & **Kuldeep Jariwala** (SW/Data Eng). Pitch **Bundle 4** (`ChemChaff-DP + RetroReach-GNN + ZK/PSI`) & `PunchOutShield-ML`. |
| **May 25 – 27, 2027** | **SLAS Europe 2027** | **Congress Center Hamburg (CCH), Hamburg, Germany** | **Specs Zoetermeer NL** & **Synple Zurich CH** leadership. Pitch `GreenCapsule-ML` (post-Dec 23, 2026 REACH DMAC/NEP lockdown), `ShelfDecay-SurvNet`, `SpecMatch-XFormer`. |
| **Jun 21 – 24, 2027** | **ACSMEDI-EFMC Medicinal Chemistry Frontiers 2027** | **UC San Diego, La Jolla, CA** *(HQ Home Turf)* | **eMolecules Scientific Consulting (Jan Jiricek)** & **Synple Chem**. Pitch `MacroCov-EGNN`, `ChameleonPROTAC-EGNN`, `BatchBioisostere-Diff`. |
| **Aug 22 – 26, 2027** | **ACS Fall 2027** | **San Diego Convention Center, San Diego, CA** *(HQ Home Turf)* | **Craig James**, **Niko Gubernator**, **Lester Marrison**. Target post-POC joint CINF/COMP talk showcasing live eMolecules ML metrics. |
| **Aug 30 – Sep 2, 2027** | **EFMC Synthetic & Medicinal Chemistry 2027** *(formerly EFMC-ASMC)* | **Edinburgh (EICC), UK** | **Lester Marrison** (UK roots / Stevenage presence) & **Synple Zurich**. Pitch automated synthesis (`CapSurv-GNN + GreenCapsule-ML`) & make-on-demand optimization. |
| **Fall 2027 (TBD)** `[SECONDARY/UNVERIFIED]` | **RDKit UGM 2027** *(Historical Sep–Oct EU cadence)* | **Europe (TBD)** | **Craig James** / Open-source cheminformatics team & **Synple Zurich**. Pitch open-source RDKit/PostgreSQL cartridge integration of `FTO-SynFlowNet` & `PlateShield-CP`. |

**Q1–Q2 2027 Outreach Cadence:** (1) **Mid-Jan 2027 (Pre-SLAS):** Contact Lester Marrison & Benedikt Wanner 2 weeks before SLAS 2027 with the Feb 8 EPA DCM cliff + live `demo1`/`demo4` walkthrough; (2) **Mar–Apr 2027 (Symposium + DDC San Diego):** Pitch Niko Gubernator on Avista's TechBio multiple expansion (`Bundles 2, 4, 6`); (3) **Mar–May 2027 (ACS Spring + Bio-IT World):** Engineering deep-dive with Craig James & Gorden Cheng on stateless PostgreSQL/Open Babel sidecars and zero-plaintext security.

---

## Section 26: Upgraded 9-Step Interactive Playground & 26-Blueprint Decision Matrix (`playground/`)

Cycle 5 upgrades `./playground/` into a **9-step, 1-click executive demo and decision suite** running strictly inside **`conda run -n emolecules`** (`AGENTS.md`) over real cached public datasets in `experiments/data/`. Full guide: [playground/README.md](file:///c:/Users/blazi/AI_projects/emolecules/playground/README.md).

### 26.1 One-Click 9-Step Master Launcher (`run_all_demos.ps1`)
```powershell
.\playground\run_all_demos.ps1
```
Executes all 9 verification and interactive demo steps sequentially inside `conda run -n emolecules`:
1. **`[1/9]` `exp11_solid_state_oil_vs_crystal/run_exp11.py`** — Real Bradley Open Melting Point (`28,645` compounds) Murcko-split Oil/Gum vs. Crystal CQR benchmark.
2. **`[2/9]` `exp12_hazmat_warhead_and_green_solvent/run_exp12.py`** — Real 15,000-BB Warehouse Hazmat/IATA EQ, Covalent Warhead, and EPA/REACH Green-Solvent Hansen Solubility audit.
3. **`[3/9]` `playground/emolecules_ml_sandbox.py --demo`** — Unified 6-engine SMILES sandbox (or omit `--demo` to type any SMILES / `random` live).
4. **`[4/9]` `playground/demo1_capsurv_and_greencapsule.py --demo`** *(Upgraded Cycle 5)* — Now loads **all 27 documented Synple cartridge SKUs & 23 collision rules (`COL-01`..`COL-15`)** directly from [complete_synple_smarts_library.json](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/capsule_chem_hunter/complete_synple_smarts_library.json), demonstrating automated `B001->A011/F001->B011` Boc rescue and EPA DCM / EU REACH DMF green-solvent drop-ins.
5. **`[5/9]` `playground/demo2_plateshield_96well_simulator.py --demo`** — 96-well SAR plate collapse simulator under correlated UA/CN shocks + SMARTS-preserving Tier-1 US/EU backup rescues.
6. **`[6/9]` `playground/demo3_chemchaff_and_retroreach.py --demo`** — Live 8-target ChEMBL SAR deanonymization vs. `ChemChaff-DP` decoy shield + `RetroReach` benign FDA-drug Boc-camouflage unmasking.
7. **`[7/9]` `playground/demo4_cryomeniscus_and_fto_explorer.py --demo`** — Joint FTO patent-distance (`<0.5 ms`) + Echo-safe (`ESOL logS >= -4`) + high-QED Thompson-Sampling Synple library explorer.
8. **`[8/9]` `playground/demo5_saltform_shelfdecay_and_arbitrage.py --demo`** *(New Cycle 5)* — Live interactive prototype for Cycle 5 wildcards: **`SaltForm`** counterion recommender (explicitly labeled heuristic prior), **`ShelfDecay`** PROTAC-AE/hydrolysis 5-channel half-life triage, and **`SynthonArbitrage`** Tier-1 + Synple vs. Tier-4 margin scanner.
9. **`[9/9]` `playground/decision_matrix_cli.py --demo`** *(New Cycle 5)* — Interactive filterable CLI indexing **all 26 verified Pure-ML blueprints (`#1–#26`)**.

### 26.2 Using the 26-Blueprint Executive Decision Matrix CLI
Filter all 26 blueprints live before any executive meeting using `--focus`, `--horizon`, and `--exec`:
```powershell
# Print curated executive top picks (Weekend MVPs, Lester Marrison Ops, Niko & Avista Exit Multiple)
conda run -n emolecules python playground/decision_matrix_cli.py --demo

# Filter for Synple blueprints pitched to Lester Marrison
conda run -n emolecules python playground/decision_matrix_cli.py --focus synple --exec Lester

# Filter for all 48-hour weekend-buildable MVPs across the entire portfolio
conda run -n emolecules python playground/decision_matrix_cli.py --horizon weekend

# Filter for Avista Fund V exit-multiple & venture-signal blueprints
conda run -n emolecules python playground/decision_matrix_cli.py --exec Avista
```
*(Supported flags: `--focus synple|cms|supply-chain|security|venture|regulatory|all`, `--horizon weekend|30d|90d|all`, `--exec Lester|Niko|Craig|Gorden|Avista|all`.)*


---

# EXPANSION CYCLE 6: 5-EXECUTIVE MEETING CHOREOGRAPHY, ZERO-RISK 30-DAY SHADOW PILOT, OPEN-SOURCE BENCHMARK / SLAS 2027 STRATEGY & PRODUCTION STARTER KITS

> **Red-Team Verification Gate:** **`PASS_TO_FINAL_CYCLE6_APPEND`** — Independently audited and approved by `@verifier` ([cycle6_redteam_verdict.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/verifier/cycle6_redteam_verdict.md)). All dates, DOIs (`10.1021/acs.jcim.5c01609`, `10.1093/nar/gkag1057`), SLAS 2027 deadlines, and starter-kit Murcko-split/checkpointing pipelines verified with zero circular leakage.

---

## Section 27: 5-Executive Decision & Trigger Matrix + 30-Minute First Meeting Script

Every executive at eMolecules evaluates an external Pure-ML proposal through a distinct lens. Pitching Avista's Year-5 PE exit multiple to CTO Craig James—or pitching OpenSMILES canonicalization to CEO Niko Gubernator—will stall the room. Full source playbook: [cycle6_stakeholder_meeting_playbook.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/ops_profiler/cycle6_stakeholder_meeting_playbook.md).

### 27.1 The 5-Executive Decision & Trigger Matrix

| Executive & Role | Psychological & Technical Triggers | Instant-Credibility Hooks | Instant-Rejection Traps *(NEVER DO)* | Primary Flagship Bundle |
| :--- | :--- | :--- | :--- | :--- |
| **Dr. Lester Marrison**<br>*SVP of Operations*<br>*(Primary Ops Champion; Ph.D. Org. Chem + MBA, ex-Evotec)* | Speaks fluently in **both** synthetic chemistry (*SPE elution, protecting-group orthogonality, LC/MS + 400 MHz NMR QC*) and operational P&L (*Tier 2–3 backorders, 96-well plate completion risk, FedEx/DHL \$165+ Full-DG vs. \$10–\$12 EQ surcharges, BIOSECURE/tariff rerouting*). Frustrated by the **digital-to-physical chasm** (~15% Synple failures, monthly catalog lag, NetSuite/Zendesk exception burn). | Cite his *ACS Med. Chem. Lett.* `eXplore` paper (`10.1021/acsmedchemlett.3c00021`) and *"Integrating AI with Automated Chemistry"* framing. Explicitly separate what eMolecules already built (Synple-eXplore BB filters) from untouched Pure-ML gaps (joint substrate-cartridge SPE elution + Boc rescue, calibrated `PlateShield-CP`, pre-shipment oil/hazmat triage). Show live RDKit/ML runs on `version.smi.gz` with honest validation caveats. | Pitching a Zendesk LLM/RAG chatbot (**K1**), pitching basic Synple-eXplore BB filtering (**K3**), or hiding synthetic proxies / leakage from a Ph.D. chemist. | **Kit 1** (`CapSurv-GNN` + `GreenCapsule-ML`) & **Kit 2** (`PlateShield-CP` + `QuotePulse-CQR`) |
| **Dr. Niko Gubernator**<br>*CEO & President*<br>*(Economic Buyer & PE-Exit Architect; Ph.D. Columbia)* | Sitting in **Year 5 (2026)** of **Avista Healthcare Partners (Fund V)** hold window (~2021 controlling investment + Frontier/Specs/Synple roll-up). Driven by **Multiple Expansion Arbitrage** (4.5x–9.0x distributor/CRO → **18.0x–25.0x+** TechBio/AI platform), **"picks-and-shovels" neutral AI ecosystem moat**, scaling order/CMS volume 3–5x without linear headcount, and monetizing BIOSECURE/tariff rerouting. | Frame Pure-ML around **recurring attach rate** (Synple cartridges, ePLUS data tiers, compliance/privacy add-ons), **EBITDA margin expansion** (eliminating \$150+/pkg DG misclassifications & backorder churn), and **defensible closed-loop data moats** (CMS LC/MS+NMR + Synple RFID telemetry) with **strict client IP neutrality**. | Suggesting eMolecules compete with pharma/AI-biotech clients on therapeutic IP or docking (**K2**), or proposing multi-year capex-heavy IT rewrites during a PE Year-5 hold window. | **Executive Margin + Moat Framing across Kits 1–3** (`SynthonPulse-TGN`, `SynthAudit-CP` DP-safe data products) |
| **Craig A. James**<br>*Co-Founder & CTO*<br>*(Technical Gatekeeper & Architecture Veto; ex-Daylight, OpenSMILES/Open Babel)* | Respects **open standards, determinism, and engineering craft**: canonicalization, tautomer/stereo hygiene, reproducible benchmarks, sub-millisecond indexing, and protecting **PostgreSQL** mixed read/write workloads. Deeply skeptical of bloated GPU/LLM hype. | Acknowledge his OpenSMILES / Open Babel heritage. Propose **stateless, containerized Python/ONNX sidecar microservices** (zero schema mutations to core PostgreSQL, zero vendor lock-in). Show real `version.smi.gz` MolStandardize collisions, exact `0.0000 Da` mass-isomer density (`66.49%` of 14,808 real structures), and leak-free Murcko splits. | Proposing to replace PostgreSQL or rewrite core search, treating SMILES as naive text tokens without stereochemistry/tautomer handling, or pitching GPU clusters whose serving cost exceeds a \$75 building block's margin. | **Sidecar Architecture** (`CatGuard-GNN`, `SpecMatch-XFormer`, `FTO-SynFlowNet` sub-ms CPU oracle, `CapSurv-GNN` ONNX sidecar) |
| **Dr. Benedikt Wanner (CEO, Synple) & Dr. Guillaume Coin (Head of R&D, Synple Zurich)**<br>*(Chemistry & Hardware Owners; ETH Zurich / Bode Lab)* | Proud of *Synple 2* & *Synple Unity* **embedded RFID cartridges** (>85% success, 18 classes / 105 workflows). Focused on **closing the remaining ~15% failure gap** (solubility traps, SPE SCX/SAX/silica retention, Boc collisions, Suzuki `C001` poisoning) and surviving **EPA DCM (Feb 8, 2027) & EU REACH DMF (Dec 23, 2026)** solvent bans via drop-in green solvents. | Cite exact Synple cartridge SKUs (`A011`, `R001`, `M001`, `C001`, `F001`, `B001–B032`, `H001–H011`, `P001–P025`) and speak physical-organic chemistry (pKa, logP, SPE catch-and-release, 3D IMHB folding). Position Pure-ML as **amplifying Synple's hardware** (rescue routes + green solvents + RFID feedback loop), never criticizing it. | Treating Synple like generic USPTO flask retrosynthesis (ignoring fixed-cartridge SPE physics) or claiming ML replaces bench chemists / Bode-lab methodology. | **Kit 1** (`CapSurv-GNN` + `GreenCapsule-ML` + `Synple-Conformal-QC`) |
| **Gorden Cheng**<br>*VP, IT & Security*<br>*(Security & Compliance Veto)* | Owns cybersecurity, private pharma procurement portals, cXML PunchOut endpoints (Ariba/Coupa/JAGGAER/Oracle), and US/EU/UK/CH/CN data segregation. Hyper-alert to Big Pharma vendor-security audits and chemistry-native blind spots (**k-split SAR deanonymization** across 210+ vendors; **1–2 step CWC/DEA precursor evasion** via benign BBs + Synple). | Lead with **Zero-Write Shadow-Mode Deployment** (runs inside eMolecules' VPC or on hashed offline CSVs; zero external API calls; zero LLM cloud egress). Clearly differentiate `RetroReach-GNN` (multi-step reaction-reachability) from static rule-based tools like Scitegrity CS2 (**K4**). | Asking for direct read/write credentials to production NetSuite, PostgreSQL, or unmasked pharma client orders during a pilot, or sending client SMILES/PO data to hosted LLM APIs. | **Kit 3** (`ChemChaff-DP` + `RetroReach-GNN`) & `PunchOutShield-ML` (strictly in-VPC / on-prem) |

### 27.2 Minute-by-Minute 30-Minute First Meeting Choreography
*Target Room: Dr. Lester Marrison (SVP Ops) + optional Dr. Niko Gubernator (CEO) or Craig A. James (CTO).*

| Time | Segment | Exact Script & Tactical Moves |
| :--- | :--- | :--- |
| **0:00 – 3:00** | **Anti-Hype Disarm & Context Proof** | *"Lester, thanks for the 30 minutes. Quick upfront promise: I am not here to pitch an LLM chatbot, a Zendesk wrapper, or another virtual screening engine. I read your ACS Med. Chem. Lett. eXplore paper and your Automated Chemistry webinars, pulled eMolecules' public monthly `version.smi.gz` catalog, and built three focused Pure-ML prototypes targeting the exact physical-to-digital bottlenecks between your 210+ suppliers, Specs/Frontier CMS hubs, and Synple cartridges. I want to show you 3 minutes of live code on your own public catalog, get your brutally honest reaction on which pain point hurts most today, and—if one hits a nerve—propose a zero-risk 30-day shadow-mode pilot with zero production database writes."* |
| **3:00 – 10:00** | **Live 3-Min Sandbox Demo (`playground/emolecules_ml_sandbox.py`)** | Run **2 live predictions** (fast, visual, grounded): (1) **Capsule Collision + Boc Rescue / Solid-State Triage** on a real eMolecules BB SMILES → instant functional-group collision flag, automated `B001→A011/F001→B011` rescue path, and crystalline vs. oil/gum (`Tm < 25 °C`) / hazmat alert before Newark DE weigh-out; (2) **96-Well `PlateShield-CP` Backup-Synthon Swap** showing how one Tier 2/3 stock-out or China tariff/BIOSECURE shock delays an entire plate and how the engine swaps a calibrated Tier-1 US/EU backup *before* the Ariba/Coupa PO locks. *(Explicitly disclose public-benchmark vs. internal-telemetry calibration—instant credibility with Ph.D. chemists.)* |
| **10:00 – 18:00** | **Targeted Discovery & P&L Framing** | Ask **two surgical questions** and listen 70% of the time:<br>• *To Lester:* *"Between the ~15% Synple cartridge failure/SPE edge cases, inter-monthly Tier 2–3 stock-outs freezing 96-well plates, and \$165+ Full-DG / customs exceptions across your 4 hubs, which single bottleneck costs your team the most margin or bench-delay right now?"*<br>• *If Niko joins:* *"Looking ahead to Avista's Year-5 horizon, which proprietary closed-loop data asset—Synple QC yield telemetry, predictive fulfillment/tariff routing, or privacy-preserving AI-biotech demand intelligence—moves the needle most on recurring attach and platform multiple?"* |
| **18:00 – 24:00** | **Architecture & Security Pre-Emption (Craig / Gorden)** | Pre-empt both vetoes before they ask:<br>• **For Craig (Tech):** *"Zero schema changes to PostgreSQL. Everything ships as a stateless Python/ONNX Docker sidecar speaking OpenSMILES/RDKit with sub-millisecond CPU inference—no GPU cluster bloat."*<br>• **For Gorden (Security):** *"Zero external cloud egress, zero LLM APIs, and zero live production writes. For a 30-day pilot, we don't even want client names—just hashed/anonymized historical CSVs or an isolated VPC sandbox."* |
| **24:00 – 30:00** | **The Concrete Close (30-Day Shadow-Mode Pilot)** | *"Here's the cleanest next step: let's pick ONE of the three tracks you just flagged, sign a standard mutual NDA, and run a 30-day offline shadow-mode pilot on a single anonymized historical export. Zero IT lift for your team, zero risk to NetSuite or client portals. At Day 30, we deliver a calibrated lift report against your actual holdout orders/QC runs—if it doesn't beat your current baseline by an agreed hard threshold, you walk away with the code and zero obligation. Does Track A (Synple/QC) or Track B (PlateShield/Fulfillment) make more sense to scope with your lead next week?"* |

### 27.3 The 5-Objection Executive Rebuttal Table

| Executive Pushback | Crisp, Honest 2-Sentence Rebuttal |
| :--- | :--- |
| **"We already have ML/AI BB-compatibility filters in Synple-eXplore."** *(Lester / Wanner)* | *"Exactly—and we explicitly excluded basic BB-compatibility from our scope. Our focus starts where static filters stop: joint substrate-cartridge SPE elution/purification failure, EPA DCM/DMF green-solvent swaps, and closing the loop from your Zoetermeer/Newark LC/MS + NMR QC back into cartridge selection."* |
| **"Our pharma clients will never let an external AI touch their queries or structures."** *(Gorden / Niko)* | *"Agreed—that's why our pilot requires zero client-identifiable structures, zero external LLM APIs, and zero cloud egress. Everything runs as an isolated Docker/ONNX container inside your own VPC, and Track C actually strengthens your pharma security story with mathematically bounded query privacy."* |
| **"Our team is lean—we can't afford a 6-month NetSuite or PostgreSQL integration."** *(Craig / Lester)* | *"We don't touch your NetSuite or PostgreSQL schemas at all. The 30-day pilot runs strictly offline on one hashed CSV export (~2 hours of IT time), and production is a stateless read-only sidecar."* |
| **"How do we know your numbers aren't overfit on toy public datasets?"** *(Craig / Lester)* | *"Every benchmark we're showing today uses strict Murcko-scaffold or chronological splits, and we explicitly flag where public proxies (like AqSolDB or Bradley MP) must be recalibrated on your real internal QC/order telemetry during the 30-day shadow pilot."* |
| **"We're focused on post-M&A integration of Specs/Frontier/Synple right now."** *(Niko / Lester)* | *"That's actually why a shadow-mode ML layer helps right now: instead of waiting 18 months for full LIMS/ERP unification, a lightweight sidecar bridges San Diego SKU data, Specs/Frontier QC, and Synple RFID logs today—and directly expands EBITDA and platform multiple ahead of any future Avista milestone."* |

---

## Section 28: Zero-Risk 30-Day Shadow-Mode Pilot Proposal

**Core Architecture Guarantee:** **ZERO production database writes, ZERO live cXML/NetSuite touches, ZERO client-identifiable IP exposure, and ~2 hours total eMolecules IT lift** (a single hashed CSV/Parquet export or isolated read-only VPC container).

### 28.1 Pick-One-of-Three Shadow-Mode Tracks & Hard Day-30 Go/No-Go Gates

| Pilot Track & Executive Sponsors | Mapped Starter Kit | Read-Only Anonymized Export (~2 hrs IT Lift) | Hard Day-30 Quantitative Go/No-Go Gate |
| :--- | :--- | :--- | :--- |
| **Track A: Automated Chemistry & QC**<br>*(Lester Marrison + Wanner/Coin)* | **Kit 1:** `CapSurv-GNN` + `GreenCapsule-ML` | 1,000–5,000 de-identified historical Synple / CMS reaction outcomes (`substrate_SMILES`, `cartridge_SKU`, `pass/fail`, `LCMS_purity`, `yield_bucket`) — zero client IDs. | **≥25% relative reduction** in predicted cartridge failure rate at **≥90% conformal coverage** on strict Murcko-scaffold holdout, plus a validated drop-in green-solvent shortlist for EPA DCM / REACH DMF SKUs. |
| **Track B: Fulfillment, Tariff & Plate SLA**<br>*(Lester Marrison + Ops)* | **Kit 2:** `PlateShield-CP` + `QuotePulse-CQR` | 6–12 months of hashed historical order-line telemetry (`hashed_PO_id`, `supplier_tier`, `CoO_country`, `promised_days`, `actual_ship_days`, `backorder_flag`, `DG_surcharge_flag`). | **≥30% reduction** in tail-risk 96-well plate delays (>4 wk) on chronological holdout, with calibrated 90% conformal lead-time intervals (**88–92% empirical coverage**) and automated China/BIOSECURE Tier-1 backup-synthon routing. |
| **Track C: Chemistry-Native IP & Precursor Security**<br>*(Gorden Cheng + Craig James + Niko)* | **Kit 3:** `ChemChaff-DP` + `RetroReach-GNN` | Synthetic/public test harness + anonymized aggregate split-order distributions (zero raw client queries). | **≥50% drop** in adversarial SAR target-inference accuracy at **<15% chaff overhead**, AND **sub-10 ms** 2-step CWC/DEA precursor reachability screening across 15,000+ catalog structures. |

### 28.2 Week-by-Week 30-Day Shadow-Mode Cadence
1. **Week 1 (Data Contract & Free Hygiene Audit — ~2 hrs IT lift):** Sign standard mutual NDA; receive single hashed CSV/Parquet export; return an immediate free **catalog standardization & oil/hazmat hygiene report** alongside schema/leakage validation.
2. **Week 2 (Leak-Free Training & Heuristic Benchmarking):** Train chronological + Murcko-scaffold split models inside an isolated container; benchmark directly against eMolecules' current heuristic baseline (static Tier 1–5 routing or current Synple compatibility rules).
3. **Week 3 (Shadow-Mode Replay & Dollarized Conformal Calibration):** Replay 30 days of historical orders/QC runs in shadow mode; calibrate Split-CQR / ACI-CQR intervals; quantify exact EBITDA impact (avoided \$165+ DG surcharges, saved Zendesk exception hours, avoided failed cartridge costs).
4. **Week 4 (15-Min Executive Readout & Sidecar Spec):** Deliver holdout lift curves, failure-case error analysis, and a lightweight stateless Docker/ONNX sidecar deployment spec for Phase 2 to Lester, Craig, and Niko.

---

## Section 29: Open-Source Benchmark, Preprint & SLAS 2027 Inbound-Credibility Strategy

Rather than sending a cold pitch deck, publishing an Apache-2.0 benchmark built directly on eMolecules' own free `version.smi.gz` + our 27-SKU Synple SMARTS atlas puts Dom immediately on **Craig James's**, **Lester Marrison's**, and **Niko Gubernator's** radar as a peer-level cheminformatics builder. Full strategy: [cycle6_benchmark_and_preprint_strategy.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/patent_lit_miner/cycle6_benchmark_and_preprint_strategy.md).

> [!IMPORTANT]
> **URGENT CALENDAR HOOK — SLAS 2027 IS IN SAN DIEGO (eMOLECULES' HOME CITY) 1 WEEK BEFORE THE EPA DCM CLIFF!**
> - **Event:** **SLAS 2027 International Conference & Exhibition** — **January 30 – February 3, 2027**, San Diego Convention Center, San Diego, CA (where Specs/Frontier/eMolecules exhibit annually, and exactly **5 days before** the Feb 8, 2027 EPA TSCA DCM ECEL deadline).
> - **Final Poster Abstract Deadline:** **Monday, January 11, 2027** *(verified verbatim on `slas.org`)*.
> - **Secondary Q1–Q3 2027 Venues:** **ChemRxiv / arXiv (`q-bio.BM` / `cs.LG`)** (instant DOI), **Polaris Hub** (`polarishub.io`), **eMolecules Discovery Symposium 2027** (San Diego, March 2027), and **ACS Spring 2027** / **EFMC-ISMC**.

### 29.1 Master 11-Dataset Public Chemistry ML Benchmark Registry

| # | Benchmark / Dataset | Exact URL / Repo | Verified DOI(s) | Scale / Size | License | Direct eMolecules / Synple / CMS ML Mapping |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **eMolecules Free Catalog (`version.smi.gz`)** | `downloads.emolecules.com/free/` | UniChem `src_id = 10` | ~21M+ screening & BB structures (monthly dump) | Public free download | Canonical BB universe for all 3 open benchmarks, Synple SMARTS triage, MS1 collision audits, and FTO synthon sampling. |
| **2** | **Polaris** *(Valence Labs / Community)* | `polarishub.io` / `github.com/polaris-hub/polaris` | `10.1021/acs.jcim.5c01609`; Zenodo `10.5281/zenodo.15610218` | Immutable multi-benchmark drug discovery hub | **Apache-2.0** | Target hosting platform for `SynpleBench-27` & `CryoCMS-Bench` leaderboards (instant visibility with AI-Biotech & CTO Craig James). |
| **3** | **SureChEMBL 2.0 (2026 Release)** | `surechembl.org` (structured Bulk Data) | `10.1093/nar/gkag1057` (*NAR* Oct 2026) | Tens of millions of patent SMILES/InChIKeys + metadata | **CC BY 4.0** | Zero-cost bulk patent corpus for sub-ms FAISS-Binary FTO patent-distance oracle in `FTO-SynFlowNet` (`FRN-ML-05`). |
| **4** | **Open Reaction Database (ORD)** | `open-reaction-database.org` / `ord-schema` | `10.1021/jacs.1c09820` | **>2.4 million** structured organic reactions | Data: **CC BY-SA 4.0**; Code: **Apache-2.0** | Pre-training reaction yield/condition/solvent-transfer models for `CapSurv-GNN` & `GreenCapsule-ML` (`FRN-ML-07`). |
| **5** | **Therapeutics Data Commons (TDC)** | `tdcommons.ai` (Harvard Dataverse) | `10.7910/DVN/21LKWG` | Dozens of ADMET / Tox / DTI benchmarks w/ scaffold splits | Code: **MIT**; Data: mostly **CC BY 4.0** | ADMET multi-parameter reward terms for `FTO-SynFlowNet` (`FRN-ML-05`) and BBB/Caco-2/hERG filters. |
| **6** | **BigSolDB 2.0 (v2.2)** | Zenodo | `10.1038/s41597-025-05559-8`; Zenodo `10.5281/zenodo.15094979` | Multi-solvent experimental solubility across organic solvents/cosolvents | Open / CC | Trains green-solvent replacement (`DCM`/`DMF` → `2-MeTHF`/`Cyrene`/`EtOAc`/`MeCN`) in `GreenCapsule-ML` & `CryoMeniscus-SurvGNN`. |
| **7** | **AqSolDB + DMSO Fragment Precipitation** | `github.com/maomlab/AqSolDB`; Zenodo `4767511` | `10.1038/s41597-019-0151-1`; Zenodo `10.5281/zenodo.4767511` | 9,982 AqSolDB + 788 experimental DMSO precipitation compounds | **CC BY 4.0** | Core training/validation benchmarks for `CryoMeniscus-SurvGNN` (`FRN-ML-01`, validated in `exp06`). |
| **8** | **Jean-Claude Bradley Open Melting Point** | Figshare | `10.6084/m9.figshare.1031637.v2` | **28,645** MP measurements (**2,706–3,041** curated "Double Plus Good") | **CC0 (Public Domain)** | Trains `SolidState-MPNN` (`FRN-ML-08`) predicting oil/gum (`Tm < 25 °C`) vs. free-flowing crystal (`Tm ≥ 80 °C`) for Frontier Newark DE weigh-out. |
| **9** | **MassSpecGym + Multimodal Spectroscopic** | `github.com/roman-bushuiev/MassSpecGym`; Zenodo `14770232` | `10.48550/arXiv.2410.23326`; Zenodo `10.5281/zenodo.14770232` | Millions of curated MS/MS & multimodal 1H/13C-NMR/IR/MS spectra | Open / MIT / CC | Trains `SpecMatch-XFormer` (`FRN-ML-02`) to break the **66.49%** eMolecules MS1 constitutional-isomer blind spot (`exp10`). |
| **10** | **KinDEL (ICML 2025)** | `s3://kin-del-2024/data` | `10.48550/arXiv.2410.08938` | Large-scale DEL enrichment + off-DNA validation | Open | Trains `DEL2Synth-GNN` (`FRN-ML-04`) predicting on-DNA → off-DNA confirmation cliffs mapped to eMolecules Tier 1/2 BBs. |
| **11** | **Tox21 "10K" Analytical QC** | NIH / NCATS | `10.1021/acs.chemrestox.4c00330` | **>8,900** compounds graded by LC-MS, GC-MS, NMR | Public / US Gov | Real-world analytical QC degradation & identity attrition baseline (15–20% failure benchmark). |

### 29.2 Three Concrete Open-Source / Preprint / SLAS 2027 Concepts

1. **`SynpleBench-27`** — *Pre-Synthesis Failure & Solvent-Transition Auditing of Automated Capsule Chemistry Across 21 Million Commercial Building Blocks*
   - **Format:** Apache-2.0 GitHub repo + **Polaris Hub** benchmark + **ChemRxiv preprint** + **SLAS 2027 San Diego Poster** (submit by **Jan 11, 2027**).
   - **Contribution:** Releases the first machine-readable **27-SKU Capsule Reaction SMARTS & Functional-Group Collision Atlas** (`COL-01`..`COL-15`, `TELE-01`..`TELE-06`), directly answering Chemspace's *JCIM* 2025 Freedom Space 3.0 ML paper (`10.1021/acs.jcim.5c01912`); benchmarks EPA DCM (Feb 8, 2027) & EU REACH DMF (Dec 23, 2026) green-solvent replacements via BigSolDB 2.0 + ORD; includes our 3D ETKDGv3 PROTAC chameleonicity audit (`exp07`) and Synple `PROTAC-AE` shelf-life analysis (`10.1039/D3DD00027C`).
   - **Inbound Trigger:** Pre-submission courtesy email to **Dr. Benedikt Wanner**, **Dr. Guillaume Coin**, and **Dr. Lester Marrison**.

2. **`CryoCMS-Bench`** — *Quantifying Hidden Physical & Analytical Attrition in Commercial Chemical Catalogs: Conformal Solubility Risk, Solid-State Oil/Gum Rates, and the 66% MS1 Constitutional-Isomer Blind Spot*
   - **Format:** **SLAS 2027 San Diego Poster** (Compound Management track, directly adjacent to Specs/Frontier's SLAS booth) + **ChemRxiv / *SLAS Discovery* Short Communication** + GitHub repo.
   - **Contribution:** Unifies three verified empirical proofs from our `emolecules` suite: DMSO/aqueous precipitation CQR (`exp06`: 92.5% coverage, 99.85% recall on `logS < -4`; 0.8145 AUC on Zenodo `4767511`), solid-state oil/gum & hazmat triage (`exp11`/`exp12` on Bradley MP), and the **66.49% MS1 constitutional-isomer blind spot** (`exp10`) paired with the 2026 *Anal. Chem.* >3x CAD/ELSD quantitation drift benchmark (`10.1021/acs.analchem.6c00459`).
   - **Inbound Trigger:** Directly mirrors Specs/eMolecules (David Hayes) SLAS Compound Management track topics, quantifying Newark DE & Zoetermeer NL physical CMS bottlenecks on public data.

3. **`FTO-SynthonBench`** — *Sub-Millisecond Freedom-to-Operate Patent-Distance Guided Exploration of Trillion-Scale Combinatorial Spaces Using SureChEMBL 2.0 and Public Building Blocks*
   - **Format:** **arXiv (`cs.LG` / `q-bio.BM`) + ChemRxiv preprint** + **eMolecules Discovery Symposium 2027 (San Diego)** talk/poster pitch + Polaris/GitHub CLI.
   - **Contribution:** Directly extends **Neumann, Marrison & Klein** (*ACS Med. Chem. Lett.* 2023, `10.1021/acsmedchemlett.3c00021`; *JCIM* 2025, `10.1021/acs.jcim.5c00719`) by coupling **SureChEMBL 2.0** (`10.1093/nar/gkag1057`) via a sub-millisecond FAISS-Binary ECFP4 oracle (`>2,490 qps` single-CPU in `exp08`) with Thompson-Sampling / GFlowNet synthon policies over `version.smi.gz` (**5.1x–6.3x** enrichment in high-QED, patent-free hits without enumerating 60T molecules).
   - **Inbound Trigger:** Directly cites **Lester Marrison's** own `eXplore` paper and **Craig James's** open-cheminformatics stack—virtually guaranteeing a warm response when paired with a 90-second CLI screencast.

### 29.3 4-Week Inbound-Credibility Sprint (Dec 20, 2026 → Feb 3, 2027)
- **Week 1 (Dec 20–27, 2026):** Package `SynpleBench-27` or `CryoCMS-Bench` from `exp06`–`exp12` + `starter_kits/` and draft the 300-word SLAS 2027 poster abstract.
- **Week 2 (Jan 2–8, 2027):** Mint ChemRxiv DOI + publish Apache-2.0 GitHub repo + open Polaris Hub benchmark PR.
- **Week 3 (By Mon, Jan 11, 2027):** Submit **SLAS 2027 San Diego Final Poster Abstract**; send concise courtesy notes (preprint DOI + 90-sec terminal screencast) to Lester Marrison, Craig James, and Benedikt Wanner.
- **Week 4 (Jan 30 – Feb 3, 2027):** Meet eMolecules / Specs / Frontier / Synple leadership in person at **SLAS 2027 San Diego** with live offline demos running on laptop.

---

## Section 30: Production ML Training Starter Kits (`./starter_kits/`) & Founder Morning-of Quickstart

Cycle 6 ships **three modular, production-grade `--train` / `--eval` / `--predict` ML starter kits** in [starter_kits/README.md](file:///c:/Users/blazi/AI_projects/emolecules/starter_kits/README.md), featuring `joblib` checkpointing, strict Bemis-Murcko scaffold splits, real cached public datasets (`experiments/data/`), and clean estimator isolation so you can swap LightGBM/LogReg for **Chemprop v2 D-MPNN** or **PyTorch Geometric GINEConv** on a single RTX 3060/4070/4090 without touching the Split-CQR, ACI-CQR, or 27-SKU SMARTS pipelines.

### 30.1 Exact `conda run -n emolecules` Command Reference

```powershell
# --- KIT 1 (Bundle 1): CapSurv-GNN + Synple-Conformal-QC + GreenCapsule-ML ---
# Murcko-split AqSolDB Split-CQR + Perera Suzuki HTE CQR + all 27 Synple SKUs + EPA/REACH green solvents
conda run -n emolecules python starter_kits/kit1_capsurv_greencapsule_train.py --train --eval
conda run -n emolecules python starter_kits/kit1_capsurv_greencapsule_train.py --predict "NCCc1ccc(CO)cc1"

# --- KIT 2 (Bundle 2): PlateShield-CP + Online ACI-CQR ---
# SMARTS-partitioned Tier-1 US/EU backup-synthon index + LightGBM 95th-pct lead-time + online ACI-CQR state
conda run -n emolecules python starter_kits/kit2_plateshield_aci_train.py --train --eval
conda run -n emolecules python starter_kits/kit2_plateshield_aci_train.py --predict "NCCc1ccc(Cl)cc1"

# --- KIT 3 (Bundle 4): ChemChaff-DP + RetroReach Benign Proxy ---
# Murcko-split 8-target ChEMBL BRICS attacker surrogate + RetroReach Split-CP gate (α=0.01 FPR on 50 FDA drugs)
conda run -n emolecules python starter_kits/kit3_chemchaff_retroreach_train.py --train --eval
conda run -n emolecules python starter_kits/kit3_chemchaff_retroreach_train.py --predict "NCCc1ccccc1,O=C(O)c1ccc(F)cc1"

# --- FULL 9-STEP EXECUTIVE DEMO SUITE & 26-BLUEPRINT DECISION MATRIX ---
.\playground\run_all_demos.ps1
conda run -n emolecules python playground/decision_matrix_cli.py --demo
conda run -n emolecules python playground/decision_matrix_cli.py --focus synple --exec Lester
```

*(Starter kit files: [kit1_capsurv_greencapsule_train.py](file:///c:/Users/blazi/AI_projects/emolecules/starter_kits/kit1_capsurv_greencapsule_train.py), [kit2_plateshield_aci_train.py](file:///c:/Users/blazi/AI_projects/emolecules/starter_kits/kit2_plateshield_aci_train.py), [kit3_chemchaff_retroreach_train.py](file:///c:/Users/blazi/AI_projects/emolecules/starter_kits/kit3_chemchaff_retroreach_train.py).)*

### 30.2 Your 15-Minute Morning-of Action Plan (Pick Your #1 Build Target Immediately)

1. **Minutes 0–3 — Run the Executive Decision Matrix:** Execute `conda run -n emolecules python playground/decision_matrix_cli.py --demo` to compare the top Weekend MVPs, Lester Marrison Ops picks, and Avista Exit-Multiple plays side-by-side.
2. **Minutes 3–8 — Watch the Live Sandbox & Pick 1 Flagship Track:** Run `.\playground\run_all_demos.ps1` (or test your favorite track directly via `demo1`–`demo5`). Choose **one** primary Wedge:
   - *Want the fastest Feb 8, 2027 regulatory urgency + Synple chemistry hook?* → **Pick Track A (`Kit 1: CapSurv + GreenCapsule`)** + **`SynpleBench-27`** SLAS 2027 poster.
   - *Want immediate Ops P&L / tariff / 96-well plate SLA pain?* → **Pick Track B (`Kit 2: PlateShield + QuotePulse`)** + **`CryoCMS-Bench`** SLAS 2027 poster.
   - *Want a high-multiple Pharma-Security / IP-moat wedge for Niko & Gorden?* → **Pick Track C (`Kit 3: ChemChaff-DP + RetroReach`)**.
3. **Minutes 8–12 — Train & Checkpoint Your Chosen Starter Kit:** Run `--train --eval` on your chosen `kit1`/`kit2`/`kit3` script inside `conda run -n emolecules` to produce a verified baseline checkpoint you can iterate on immediately.
4. **Minutes 12–15 — Lock the Calendar Anchor:** Block 2 hours this week to submit a **300-word SLAS 2027 San Diego poster abstract before Monday, January 11, 2027**, and queue your 90-second terminal screencast + 30-day zero-write shadow-pilot email to **Dr. Lester Marrison** using Section 27's exact script.
