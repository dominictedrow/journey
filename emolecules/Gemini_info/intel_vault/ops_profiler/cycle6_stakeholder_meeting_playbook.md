# Cycle 6 Playbook: 5-Executive Decision Matrix, 30-Minute Meeting Script & Zero-Risk 30-Day Shadow-Mode Pilot

**Prepared by:** `@ops_profiler` (Overnight Cycle 6 — Founder Execution & Stakeholder Choreography)  
**Deliverable:** `intel_vault/ops_profiler/cycle6_stakeholder_meeting_playbook.md`  
**Audience:** Founder (Dom) — actionable playbook for first-contact outreach, live 30-minute discovery/demo meetings, and closing a zero-risk 30-day shadow-mode pilot with eMolecules' leadership.

---

## 1. The 5-Executive Decision & Trigger Matrix

Every executive at eMolecules evaluates an external Pure-ML pitch through a completely different lens. Pitching Niko's PE-exit narrative to Craig James—or pitching OpenSMILES canonicalization to Niko—will stall the room. Use this exact mapping:

### 1.1 Dr. Lester Marrison — SVP of Operations *(Primary Operational Champion)*
* **Pedigree & Lens:** Ph.D. Organic Chemistry + MBA; ~10 years at Evotec (UK & India parallel-synthesis collaborations); co-author of the *ACS Med. Chem. Lett.* *eXplore* paper with BioSolveIT; hosts *"Integrating AI with Automated Chemistry"* webinars; owns global logistics, IT coordination, 140–350+ suppliers, Tier 1–5 routing, monthly 76M–83M SKU normalization, NetSuite/Zendesk order ops, and post-M&A Specs/Frontier/Synple integration.
* **Psychological & Technical Triggers:**
  * Speaks fluently in **both** synthetic chemistry (*SPE elution, protecting-group orthogonality, LC/MS + 400 MHz NMR QC*) and operational P&L (*Tier 2–3 backorders, 96-well plate completion risk, FedEx/DHL $165+ Full-DG vs. $10–$12 EQ surcharges, BIOSECURE/tariff rerouting*).
  * Deeply frustrated by the **"digital-to-physical chasm"**: AI platforms generate trillions of virtual hits, yet ~15% of Synple capsules fail, monthly catalog lag creates phantom stock-outs, and staff burn hours in NetSuite/Zendesk chasing CoAs, SDSs, and partial shipments.
* **Instant-Credibility Signals:**
  * Reference his *ACS Med. Chem. Lett.* *eXplore* paper and his *"Integrating AI with Automated Chemistry"* framing.
  * Distinguish **what eMolecules already built** (Synple-eXplore BB-compatibility filters) from **untouched Pure-ML gaps** (joint substrate-cartridge SPE elution + Boc rescue, calibrated 96-well plate completion `PlateShield-CP`, pre-shipment hazmat/oil-vs-crystal triage).
  * Show real RDKit/ML outputs run on eMolecules' own public monthly `version.smi.gz` snapshot—zero hand-waving, full disclosure of validation scope.
* **Instant-Rejection Traps (NEVER DO):**
  * Pitching an LLM/RAG chatbot for Zendesk or CoA PDF-OCR (**K1** — he will dismiss it as generic SaaS noise).
  * Pitching basic Synple-eXplore building-block filtering (**K3** — they already have it in production).
  * Showing synthetic/mocked metrics or hiding validation caveats (he is a Ph.D. chemist who will spot leakage immediately).
* **Primary Flagship Bundles:** **Kit 1 (`CapSurv-GNN` + `GreenCapsule-ML`)** & **Kit 2 (`PlateShield-CP` + `QuotePulse-CQR`)**.

### 1.2 Dr. Niko Gubernator — CEO & President *(Economic Buyer & PE-Exit Architect)*
* **Pedigree & Lens:** Ph.D. Organic Chemistry (Columbia), co-founder; led **Avista Healthcare Partners (Fund V)** March 2021 controlling investment (~$250M reported) and vertical M&A roll-up (Frontier Sept 2022, Specs May 2023, Synple Sept 2024). Sitting in **Year 5 (2026)** of Avista's hold window.
* **Psychological & Technical Triggers:**
  * **Multiple Expansion Arbitrage:** Shifting eMolecules' exit narrative from a **4.5x–9.0x EV/EBITDA** specialty chemical distributor/CRO to an **18.0x–25.0x+ EV/EBITDA** TechBio/AI data & automated-chemistry platform.
  * **"Picks-and-Shovels" AI Ecosystem Moat:** Positioning eMolecules as the indispensable, neutral data & execution layer embedded inside every AI drug discovery startup (Optic/BIOPTIC, HITS.ai, Pharmacelera, BioSolveIT) *without* competing on therapeutic IP.
  * **Enterprise Stickiness & Margin Leverage:** Scaling order/CMS volume 3–5x without linear NetSuite/Zendesk headcount growth, while turning **BIOSECURE Act (FY 2026 NDAA Sec. 851)** and **US–China *de minimis* / Section 232 tariffs** into a competitive moat.
* **Instant-Credibility Signals:**
  * Frame Pure-ML systems around **recurring attach rate** (Synple cartridges, ePLUS data tiers, compliance/privacy add-ons), **EBITDA margin expansion** (eliminating $150+/pkg hazmat misclassification & manual backorder churn), and **defensible closed-loop data moats** (CMS LC/MS+NMR + Synple RFID telemetry).
  * Emphasize **strict client IP neutrality**—never training client-identifying models on proprietary pharma structures.
* **Instant-Rejection Traps (NEVER DO):**
  * Suggesting eMolecules compete with its own pharma/AI-biotech customers on drug discovery or docking (**K2**).
  * Proposing multi-year, multi-million-dollar "rip-and-replace" IT rewrites during a PE Year-5 hold window (Avista wants fast, capital-efficient EBITDA and multiple accretion, not capex sinks).
* **Primary Flagship Bundles:** **Executive Margin + Moat Framing across Kits 1–3** (plus `SynthonPulse-TGN` / `SynthAudit-CP` as aggregated, DP-safe data products).

### 1.3 Craig A. James — Co-Founder & CTO *(Technical Gatekeeper & Architecture Veto)*
* **Pedigree & Lens:** Ex-**Daylight Chemical Information Systems**; launched *Chmoogle* (2005); co-initiated **OpenSMILES (2007)** with Blue Obelisk; core **Open Babel** contributor; **PostgreSQL** mixed-workload chemical DB architect.
* **Psychological & Technical Triggers:**
  * **Open Standards, Determinism & Engineering Craft:** Respects clean chemical canonicalization, reproducible benchmarks, sub-millisecond indexing, and modular architectures that respect PostgreSQL's read/write balance.
  * **Skepticism of Bloated ML Hype:** Will immediately test whether your model understands stereochemistry, tautomers, salt stripping, and real-world SDF noise from 210–350+ messy vendors.
* **Instant-Credibility Signals:**
  * Acknowledge his OpenSMILES/Open Babel heritage and propose **stateless, containerized Python/ONNX sidecar microservices** (zero schema mutations to core PostgreSQL, zero vendor lock-in).
  * Show concrete **real-catalog MolStandardize collision rates** (from `version.smi.gz`) and **exact 0.0000 Da mass-isomer density** (`66.49%` of 14,808 real eMolecules structures) alongside leak-free Murcko scaffold splits.
* **Instant-Rejection Traps (NEVER DO):**
  * Proposing to replace PostgreSQL or rewrite eMolecules' core search engine.
  * Calling SMILES "text tokens" without handling canonicalization, tautomerism, or stereoisomerism.
  * Presenting bloated LLM/GPU infrastructure that costs more to serve than the margin on a $75 building block.
* **Primary Flagship Bundles:** **Sidecar Architecture** (`CatGuard-GNN` real-collision audit, `SpecMatch-XFormer`, `FTO-SynFlowNet` sub-ms CPU oracle, `CapSurv-GNN` ONNX sidecar).

### 1.4 Dr. Benedikt Wanner (CEO, Synple) & Dr. Guillaume Coin (Head of R&D, Synple Zurich) *(Chemistry & Hardware Owners)*
* **Pedigree & Lens:** ETH Zurich (Prof. Jeffrey Bode lab, SnAP reagents); built *Synple 2* & *Synple Unity* with **embedded RFID cartridges** encoding time/temp/flow protocols. Deeply proud of their >85% synthesis success rate and 18 reaction classes / 105 workflows.
* **Psychological & Technical Triggers:**
  * **Closing the Remaining ~15% Failure Gap:** Pinpointing *why* a valid substrate fails on a fixed-protocol cartridge (solubility traps, SPE SCX/SAX/silica retention/elution, Boc/protecting-group collisions, catalyst poisoning on Suzuki `C001`).
  * **Regulatory Survival (EPA DCM Ban & EU REACH DMF Restriction):** External DCM/DMF solvent bottles on *Synple 2* face tightening 2024–2026 regulatory bans—predictive green-solvent replacement (`Cyrene`, `2-MeTHF`, `EtOAc`, `MeCN`, `DMSO`) directly protects hardware adoption.
  * **RFID Run-Log Feedback Loop:** Turning local benchtop/Unity run logs + QC into smarter cartridge recommendations.
* **Instant-Credibility Signals:**
  * Cite exact Synple cartridge SKUs (`A011`, `R001`, `M001`, `C001`, `F001`, `B001–B032`, `H001–H011`, `P001–P025`) and speak in physical-organic chemistry terms (pKa, logP, SPE catch-and-release, IMHB folding).
  * Frame Pure-ML as **amplifying Synple's chemistry** (rescue routes + green solvents), never criticizing their hardware.
* **Instant-Rejection Traps (NEVER DO):**
  * Treating Synple like generic USPTO flask retrosynthesis (ignoring fixed-cartridge SPE purification physics).
  * Claiming ML replaces bench chemists or Bode-lab methodology development.
* **Primary Flagship Bundles:** **Kit 1 (`CapSurv-GNN` + `GreenCapsule-ML` + `Synple-Conformal-QC`)**.

### 1.5 Gorden Cheng — VP, IT & Security *(Security & Compliance Veto)*
* **Pedigree & Lens:** Owns corporate IT, cybersecurity, private pharma procurement portals, cXML PunchOut endpoints (Ariba/Coupa/JAGGAER/Oracle), and strict physical/digital data segregation across US/EU/UK/CH/CN hubs.
* **Psychological & Technical Triggers:**
  * **Zero-Trust & Client IP Isolation:** Any external vendor or ML model touching client queries, proprietary structures, or multi-tenant ERP logs is an existential audit risk for Big Pharma vendor-security questionnaires.
  * **Chemistry-Native Security Blind Spots:** Standard firewalls cannot stop **k-split building-block SAR deanonymization** across 210+ external vendors or **multi-step CWC/DEA precursor evasion** (1–2 steps from regulated toxins via benign BBs + Synple cartridges).
* **Instant-Credibility Signals:**
  * Lead with **Zero-Write Shadow-Mode Deployment** (runs inside eMolecules' VPC or on anonymized/hashed offline exports; zero external API calls; zero LLM cloud egress).
  * Differentiate `RetroReach-GNN` (multi-step reaction-reachability) from static rule-based tools like Scitegrity CS2 (**K4**).
* **Instant-Rejection Traps (NEVER DO):**
  * Asking for direct read/write credentials to production NetSuite, PostgreSQL, or unmasked pharma client orders during a pilot.
  * Sending any client SMILES or PO data to third-party hosted LLM APIs.
* **Primary Flagship Bundles:** **Kit 3 (`ChemChaff-DP` + `RetroReach-GNN`)** & **`PunchOutShield-ML`** (deployed strictly in-VPC / on-prem).

---

## 2. Minute-by-Minute 30-Minute First Meeting Script

*Target Room: Dr. Lester Marrison (SVP Ops) + optional Niko Gubernator (CEO) or Craig James (CTO).*

| Time | Segment | Exact Script & Tactical Moves |
| :--- | :--- | :--- |
| **0:00 – 3:00** | **Anti-Hype Disarm & Context Proof** | *"Lester, thanks for the 30 minutes. Quick upfront promise: I am not here to pitch an LLM chatbot, a Zendesk wrapper, or another virtual screening engine. I read your ACS Med. Chem. Lett. eXplore paper and your Automated Chemistry webinars, pulled eMolecules' public monthly `version.smi.gz` catalog, and built three focused Pure-ML prototypes targeting the exact physical-to-digital bottlenecks between your 210+ suppliers, Specs/Frontier CMS hubs, and Synple cartridges. I want to show you 3 minutes of live code on your own public catalog, get your brutally honest reaction on which pain point hurts most today, and—if one hits a nerve—propose a zero-risk 30-day shadow-mode pilot with zero production database writes."* |
| **3:00 – 10:00** | **Live 3-Min Sandbox Demo (`playground/emolecules_ml_sandbox.py`)** | Run **2 live predictions** (keep it fast, visual, and grounded):<br>1. **Capsule Collision + Boc Rescue / Solid-State Triage:** Feed a real eMolecules BB SMILES -> show instant functional-group collision flag, automated protecting-group rescue path, and crystalline vs. oil/gum (`Tm < 25°C`) / hazmat alert before Newark DE weigh-out.<br>2. **96-Well `PlateShield-CP` Backup-Synthon Swap:** Show how a single Tier 2/3 vendor stock-out or China tariff/BIOSECURE flag delays an entire 96-well plate, and how the engine swaps a calibrated, fast-tier backup synthon *before* the Ariba/Coupa PO locks.<br>*(Explicitly disclose what is trained on public benchmarks vs. what needs 30 days of anonymized eMolecules telemetry to calibrate—instant credibility with Ph.D. chemists!)* |
| **10:00 – 18:00** | **Targeted Discovery & P&L Framing** | Ask **two surgical diagnostic questions** and listen 70% of the time:<br>• *To Lester:* *"Between the ~15% Synple cartridge failure/SPE edge cases, inter-monthly Tier 2–3 stock-outs freezing 96-well plates, and $165+ Full-DG / customs exceptions across your 4 hubs, which single bottleneck costs your team the most margin or bench-delay right now?"*<br>• *If Niko is in the room:* *"Looking ahead to Avista's Year-5 horizon, which proprietary closed-loop data asset—Synple QC yield telemetry, predictive fulfillment/tariff routing, or privacy-preserving AI-biotech demand intelligence—moves the needle most on recurring attach and platform multiple?"* |
| **18:00 – 24:00** | **Architecture & Security Pre-Emption (Craig / Gorden)** | Pre-empt the two inevitable vetoes before they ask:<br>• **For Craig (Tech):** *"Zero schema changes to PostgreSQL. Everything ships as a stateless Python/ONNX Docker sidecar speaking OpenSMILES/RDKit with sub-millisecond CPU inference—no GPU cluster bloat."*<br>• **For Gorden (Security):** *"Zero external cloud egress, zero LLM APIs, and zero live production writes. For a 30-day pilot, we don't even want client names—just hashed/anonymized historical CSVs or an isolated VPC sandbox."* |
| **24:00 – 30:00** | **The Concrete Close (30-Day Shadow-Mode Pilot)** | *"Here's the cleanest next step: let's pick ONE of the three tracks you just flagged, sign a standard mutual NDA, and run a 30-day offline shadow-mode pilot on a single anonymized historical export. Zero IT lift for your team, zero risk to NetSuite or client portals. At Day 30, we deliver a calibrated lift report against your actual holdout orders/QC runs—if it doesn't beat your current baseline by an agreed hard threshold, you walk away with the code and zero obligation. Does Track 1 (Synple/QC) or Track 2 (PlateShield/Fulfillment) make more sense to scope with your lead next week?"* |

---

## 3. Zero-Risk 30-Day Shadow-Mode Pilot Proposal

**Core Design Principle:** **ZERO production database writes, ZERO live cXML/NetSuite touches, ZERO client-identifiable IP exposure.** All evaluation runs offline on de-identified historical exports or inside an isolated read-only VPC container.

### 3.1 Pick-One-of-Three Pilot Tracks (Mapped to Cycle 6 Starter Kits)

| Track | Starter Kit | Anonymized Input Required (Read-Only Export) | Day-30 Hard Go/No-Go Acceptance Gate |
| :--- | :--- | :--- | :--- |
| **Track A: Automated Chemistry & QC** *(Lester + Wanner/Coin)* | **Kit 1:** `CapSurv-GNN` + `GreenCapsule-ML` | 1,000–5,000 de-identified historical Synple / CMS reaction outcomes (`substrate_SMILES`, `cartridge_SKU`, `pass/fail`, `LCMS_purity`, `yield_bucket`) — zero client IDs. | ≥**25% relative reduction** in predicted cartridge failure rate at ≥90% conformal coverage on Murcko-scaffold holdout, plus validated green-solvent swap shortlist for DCM/DMF SKUs. |
| **Track B: Fulfillment, Tariff & Plate SLA** *(Lester + Ops)* | **Kit 2:** `PlateShield-CP` + `QuotePulse-CQR` | 6–12 months of hashed historical order-line telemetry (`hashed_PO_id`, `supplier_tier`, `CoO_country`, `promised_days`, `actual_ship_days`, `backorder_flag`, `DG_surcharge_flag`). | ≥**30% reduction** in tail-risk 96-well plate delays (>4wk) on chronological holdout, with calibrated 90% conformal lead-time intervals (`88–92%` empirical coverage) and automated China/BIOSECURE backup-synthon routing. |
| **Track C: Chemistry-Native IP & Precursor Security** *(Gorden + Craig + Niko)* | **Kit 3:** `ChemChaff-DP` + `RetroReach-GNN` | Synthetic/public test harness + anonymized aggregate split-order distributions (zero raw client queries). | Demonstrate ≥**50% drop** in adversarial SAR target-inference accuracy at <15% chaff overhead, AND sub-10ms 2-step CWC/DEA precursor reachability screening on 15,000+ catalog structures. |

### 3.2 Week-by-Week Shadow-Mode Execution Timeline
* **Week 1 (Data Contract & Audit — 2 hrs total eMolecules IT lift):** Execute mutual NDA; receive single hashed CSV/Parquet export; run automated schema/collision/leakage audit (sharing immediate free value: catalog standardization & oil/hazmat hygiene report).
* **Week 2 (Baseline & Leak-Free Model Training):** Train chronological + Murcko-scaffold split models inside isolated container; benchmark against eMolecules' current heuristic baseline (e.g., static Tier 1–5 rules or current Synple compatibility filters).
* **Week 3 (Shadow-Mode Replay & Conformal Calibration):** Replay 30 days of historical orders/runs in shadow mode; calibrate conformal prediction intervals; quantify dollarized EBITDA impact (saved $165+ DG surcharges, avoided Zendesk exception hours, avoided failed cartridge costs).
* **Week 4 (Executive Readout & Production Sidecar Spec):** Deliver 15-minute readout to Lester, Craig, and Niko with exact holdout lift curves, failure-case error analysis, and a lightweight Docker/ONNX sidecar deployment spec for Phase 2.

---

## 4. Tough-Objection Handling Cheat Sheet

| Executive Pushback | Crisp, Honest 2-Sentence Response |
| :--- | :--- |
| **"We already have ML/AI BB-compatibility filters in Synple-eXplore."** *(Lester / Wanner)* | *"Exactly—and we explicitly excluded basic BB-compatibility from our scope. Our focus starts where static filters stop: joint substrate-cartridge SPE elution/purification failure, EPA DCM/DMF green-solvent swaps, and closing the loop from your Zoetermeer/Newark LC/MS + NMR QC back into cartridge selection."* |
| **"Our pharma clients will never let an external AI touch their queries or structures."** *(Gorden / Niko)* | *"Agreed—that's why our pilot requires zero client-identifiable structures, zero external LLM APIs, and zero cloud egress. Everything runs as an isolated Docker/ONNX container inside your own VPC, and Track C actually strengthens your pharma security story with mathematically bounded query privacy."* |
| **"Our team is lean—we can't afford a 6-month NetSuite or PostgreSQL integration."** *(Craig / Lester)* | *"We don't touch your NetSuite or PostgreSQL schemas at all. The 30-day pilot runs strictly offline on one hashed CSV export (~2 hours of IT time), and production is a stateless read-only sidecar."* |
| **"How do we know your numbers aren't overfit on toy public datasets?"** *(Craig / Lester)* | *"Every benchmark we're showing today uses strict Murcko-scaffold or chronological splits, and we explicitly flag where public proxies (like AqSolDB or Bradley MP) must be recalibrated on your real internal QC/order telemetry during the 30-day shadow pilot."* |
| **"We're focused on post-M&A integration of Specs/Frontier/Synple right now."** *(Niko / Lester)* | *"That's actually why a shadow-mode ML layer helps right now: instead of waiting 18 months for full LIMS/ERP unification, a lightweight sidecar bridges San Diego SKU data, Specs/Frontier QC, and Synple RFID logs today—and directly expands EBITDA and platform multiple ahead of any future Avista milestone."* |
