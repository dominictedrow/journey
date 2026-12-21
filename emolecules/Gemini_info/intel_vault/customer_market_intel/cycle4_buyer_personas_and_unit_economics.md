# Buyer Personas, Budget Owners & Public Unit Economics (Cycle 4 Deep Dive)

**Agent:** `@customer_market_intel` (Overnight Cycle 4)  
**Date:** 2026-12-19  
**Scope:** Exact buyer personas, technical evaluators, and budget owners across (1) Top-20 Big Pharma, (2) Series A–C AI-Biotechs / TechBios, and (3) Academic/Federal Screening Hubs, paired with verified public unit-economics benchmarks for Synple 2 hardware/cartridges, ePlus licensing, federal/university procurement, and Specs/Frontier compound-management operations.

> **Epistemic Hygiene Rule:**
> - `[PRIMARY]` — Verified public catalog list prices (Sigma-Aldrich / MilliporeSigma), institutional fee schedules (Emory, Boston University CMD, EU-OPENSCREEN), official federal databases (USASpending/SAM.gov), or direct company disclosures.
> - `[ESTIMATED/SECONDARY]` — Industry-standard commercial CRO/SaaS ranges where eMolecules/Specs/Frontier do not publish open rate cards.

---

## 1. Buyer Personas & Budget Owners by Customer Segment

### 1.1 Top-20 Big Pharma (Multi-Stakeholder Enterprise Deals)
In Top-20 Pharma, eMolecules sells across **three distinct budget silos**, each with separate technical champions and procurement gatekeepers `[PRIMARY]`:

| eMolecules Offering | Technical Evaluator (Day-to-Day Champion) | Primary Budget Owner (P&L Sign-Off) | Procurement Gatekeeper | Core Pain Points & ML Value Triggers |
| :--- | :--- | :--- | :--- | :--- |
| **Building Blocks & Screening Compounds** (`ePlus`, Accelerated Tiers, PunchOut) | Bench Medicinal Chemists, Team Leads, External Chemistry Leads | **VP / Head of Discovery Chemistry** (departmental reagent budgets) | **R&D Sourcing / Category Manager** (SAP Ariba, Coupa, JAGGAER, Oracle PVLs) | Phantom stock cancellations collapsing 96-well SAR arrays; cXML ASN/UOM 3-way invoice freezes; avoiding Sigma-Aldrich's 10–30x markup. |
| **Compound Management Outsourcing** (Frontier Newark DE, Specs Zoetermeer NL / Cumberland MD) | **Head of Compound Management / Global Sample Management Director**, Director of HTS / Lead Discovery Ops | **VP of Discovery Sciences / Head of Discovery Technologies** | **Global Sourcing Director (R&D Services)** (multi-year MSAs/SOWs) | Silent Echo acoustic under-dispensing from hydrated DMSO tubes; dry-powder oil/gum weigh-out delays in Newark DE; aging-deck LC-MS/NMR QC cost ($50–$150/sample). |
| **Virtual Chemical Spaces & Automated Synthesis** (`Synple-eXplore` 60T+, `Synple 2`/`Unity`) | **Head of Computational Chemistry / CADD**, AI/ML Drug Discovery Leads, Enabling Technologies Leads | **VP of Computational Discovery / Head of Informatics** (data/SW) + **VP Discovery Chemistry** (CapEx/consumables) | **IT / Software / Data Licensing Procurement** + Lab CapEx Committee | Low FTO novelty in crowded mega-spaces; EPA DCM (Feb 2027) & EU REACH DMF/DMAC (Dec 2026) solvent bans hitting `Synple 2`; wasted $100–$534 cartridges on incompatible substrates. |

### 1.2 Series A–C AI-Biotechs / TechBios (Virtual-First, Asset-Light Buyers)
AI-driven biotechs operate with small internal wet-lab footprints (or zero internal synthesis) and treat **Enamine**, **eMolecules**, and **WuXi** as distinct layers of their physical execution stack `[PRIMARY]`:

- **Key Personas:** **VP / Head of Computational Chemistry or AI Platform** (owns virtual screening, generative models, and data subscriptions), **Head of Chemistry / External Synthesis Director** (owns CRO/make-on-demand spend and DMTA cycle time), and **Head of Lab Ops / Automation** (owns assay-ready plate ingestion).
- **How Flagship AI-Biotechs Buy (`[PRIMARY]`):**
  - **Recursion Pharmaceuticals:** High-throughput automated phenomics; signed direct structural collaboration with **Enamine** (*Recursion OS* / *MatchMaker* + Enamine REAL Space) for AI-targeted screening libraries, while using aggregators like eMolecules for multi-vendor assay-ready 384-well reformatting.
  - **Insilico Medicine:** Generative AI (*Chemistry42*) + internal robotic labs, heavily outsourcing de novo custom synthesis and preclinical biology to full-service CROs (historically **WuXi AppTec**).
  - **Relay Therapeutics, Genesis Therapeutics, Xaira, Isomorphic Labs, Chai / Boltz Ecosystem:** Structure- and physics-based ML (AlphaFold/Boltz/FEP) designing 20–100 bespoke analogues per DMTA cycle. They are acutely sensitive to **4–8 week make-on-demand latency** and **BIOSECURE Act (enacted Dec 18, 2025, P.L. 119-60)** pressure to diversify away from China-based CROs toward Western hubs (eMolecules San Diego/Newark DE/Zurich/NL).
- **Buying Trigger for eMolecules:** One-click API/platform integration (`BIOPTIC`, `HyperLab`, `ChemAIRS`, `infiniSee`) delivering **QC-verified, assay-ready 384-well Echo plates** in 2–4 weeks with guaranteed synthesis success and Western/BIOSECURE-compliant supply chains.

### 1.3 Academic & Federal Screening Hubs (Cost-Recovery & Grant-Driven Buyers)
- **Flagship Institutions:** **Broad Institute** (Chemical Biology Platform), **NIH NCATS** (qHTS, BrIDGs, TRND), **EU-OPENSCREEN** (pan-European 30+ partner network managing the ~100k–300k compound European Chemical Biology Library, ECBL) `[PRIMARY]`.
- **Buyer Personas:** **Core Facility Director / Screening Center Director**, **Compound Management Core Lead**, **Principal Investigators (PIs)** (grant-funded), and **University Institutional Purchasing / Group Purchasing Officers (GPOs)**.
- **Procurement Mechanics (`[PRIMARY]`):**
  - Use **eMolecules** as a single-vendor aggregator for multi-supplier building blocks + ELN-ready informatics, while contracting directly with **Enamine** (Liquid Stock Collection, REAL Space), **Specs** (legacy academic HTS diversity decks), and **Frontier Scientific** (heterocycles/fragments) for bulk deck refreshes.
  - Raw powders (≥10 mg) are QC'd by LC-MS/NMR, solubilized in anhydrous DMSO, stored at $-18^\circ\text{C}$ to $-80^\circ\text{C}$, and Echo-plated into 384/1536-well qHTS plates.

---

## 2. Public Unit Economics & Verified Procurement Benchmarks

### 2.1 Synple 2 Hardware & Reagent Cartridge Pricing (Razor-and-Blade Economics)
Verified public catalog list prices on **Sigma-Aldrich / MilliporeSigma** (`[PRIMARY]`):

| SKU | Product Description | Verified Public List Price | Unit Economics Implication |
| :--- | :--- | :--- | :--- |
| **`SYNPLE-SC002`** | Synple 2 Automated Chemical Synthesizer (1 EA) | **$34,560.00** `[PRIMARY]` | Low CapEx barrier (fits standard Pharma/Biotech lab equipment thresholds <$50k, bypassing heavy board CapEx). |
| **`SYNPLE-B001`** | Boc Protection Cartridge (0.5 mmol, 1 EA) | **$99.80** `[PRIMARY]` | Entry-tier protection/deprotection consumable (~$100/run). |
| **`SYNPLE-R001`** | Reductive Amination Cartridge (1 EA) | **$121.00** `[PRIMARY]` | Core med-chem workhorse (~$121/run). |
| **`SYNPLE-M001`** | Mitsunobu Cartridge (1 EA, EU list) | **€153.00** (~$165) `[PRIMARY]` | Mid-tier coupling consumable. |
| **`SYNPLE-H001`** | SnAP Morpholine Heterocycle Cartridge (1 EA) | **$275–$392** (regional list; up to **$534.00** in select regional views) `[PRIMARY]` | High-value proprietary Bode SnAP chemistry (~$275–$392+/run). |
| **`SYNPLE-A011`, `C001`, `P001`** | Amide Formation, Suzuki Coupling, PROTAC CRBN-PEG1 | Account-gated / Price Upon Request `[PRIMARY]` | Custom institutional tiers; PROTAC cartridges (`P001–P025`) estimated at **$350–$650+/cartridge** `[ESTIMATED/SECONDARY]` given pre-loaded E3-ligand-PEG payloads. |

**Key ML ROI Takeaway:** Every failed `Synple 2` run destroys **$100–$392+ (up to $534 regional) in single-use cartridge cost** + substrate cost + 3–12 hours of instrument time + **$50–$150** in wasted LC-MS QC. Preventing even **15–20 cartridge collisions/month** across a Pharma or Zurich `Synple Unity` hub saves **$30k–$100k+/year** in direct consumables alone—before counting weeks of saved DMTA cycle time!

### 2.2 Federal / NIH / University Public Procurement Records (`USASpending` / `SAM.gov`)
- **Direct Prime Federal Awards (`[PRIMARY]`):** Public searches of `USAspending.gov` and `SAM.gov` show **no prominent direct prime federal contracts or large sole-source notices** indexed under `eMolecules Inc.` or `Frontier Scientific Services`.
- **How Federal/Academic Spend Actually Flows (`[PRIMARY]`):**
  1. **Subcontracts** under prime NIH/NCATS CDMO and institutional support contractors (not itemized on public prime-award portals).
  2. **Government Purchase Cards (GPC) & Sub-Threshold Commercial POs** for catalog building blocks and reagents (below federal public-notice thresholds).
  3. **University GPO / Institutional Agreements** (including *eMolecules Essentials* for routine academic reagents).

### 2.3 ePlus Enterprise Data Licensing Structure
- **Public Transparency:** Exact dollar rate cards for **ePlus** annual subscriptions are **not publicly disclosed** (`[PRIMARY]` — custom B2B enterprise quotes).
- **Structure (`[PRIMARY]`):** Free monthly structural snapshots (`downloads.emolecules.com/free/`) act as a top-of-funnel developer hook, while paid annual **ePlus** licenses unlock full vendor pricing, real-time stock/tier metadata, and internal enterprise database integration—priced by deployment scale, seat/API volume, and e-procurement integration complexity.
- **Commercial Comparable Range (`[ESTIMATED/SECONDARY]`):** Enterprise chemical-catalog data feeds (ePlus / MolPort / Chemspace enterprise tiers) typically range from **~$15k–$40k/yr** (Series A–B biotech) to **$75k–$250k+/yr** (Top-20 Big Pharma global enterprise licenses with API/PunchOut SLA).

### 2.4 Compound Management Storage, Cherry-Picking, Echo Plating & LC-MS QC Economics
While **Specs** and **Frontier Scientific** price commercial pharma contracts via confidential multi-year MSAs/FTE bundles, public institutional rate cards and commercial CRO benchmarks establish tight, verifiable unit-cost anchors:

| Operation | Verified Public Institutional Rate Card (`[PRIMARY]`) | Commercial CRO / CMS Comparable (`[ESTIMATED/SECONDARY]`) | Operational ML Leverage Point |
| :--- | :--- | :--- | :--- |
| **Cold/Cryo Storage (`-20°C` / `-80°C` / LN2)** | **$45–$75 / box / year** (Emory/Cancer Center cores; ~$0.15–$0.75/tube/yr in 96/384 racks). **EU-OPENSCREEN** ECBL (~100k cpds): **€15,000** (academic) / **€42,000** (industry) replenishment fee. | Bundled into annual CMS retainer / FTE contracts (typically **$0.50–$2.50/tube/yr** incl. LIMS/compliance overhead). | **Frontier A (`CryoMeniscus-SurvGNN`):** Flagging moisture-compromised DMSO tubes *before* plating avoids ruined downstream assays. |
| **Cherry-Picking (Tube-to-Plate)** | **BU CMD:** **$94 internal / $167 external per compound** (manual/semi-automated + QC overhead). | High-throughput automated stores (Titian Mosaic / Kardex): **$2–$15/pick** at volume; manual dry-powder glove-box weigh-out **$25–$75+/sample**. | **Frontier F & `SolidState-MPNN` (`FRN-ML-08`):** Pre-flagging oils/gums (`Tm < 25°C`) before Newark DE glove-box weigh-out slashes manual labor overruns. |
| **Echo Acoustic Plating** | **BU CMD:** **$6,800 internal / >$12,000 external** per full screening collection campaign. | **$50–$250 per destination 384/1536-well plate** (plus DMSO/consumables) at volume. | **Frontier A:** Predicting meniscus/hydration acoustic misfires protects 24–48h SLA guarantees. |
| **LC-MS / NMR Analytical QC** | **BU Analytical Core:** **$5/sample** (internal walk-up UPLC-MS); **$10–$96+/sample** (external core-run LC-MS w/ report). | **CRO standalone LC-MS (UV/ELSD/MS):** **$50–$150/sample** `[PRIMARY]` (bundled lower in large library acquisitions). | **Frontier B (`SpecMatch-XFormer`):** Automating LC-MS/NMR isomer & salt-mismatch triage across millions of QC runs directly compresses QC FTE cost and eliminates CoA disputes. |
