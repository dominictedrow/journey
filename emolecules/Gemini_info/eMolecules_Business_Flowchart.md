# eMolecules End-to-End Business Architecture & Pure-ML Opportunity Flowchart

This document maps **eMolecules, Inc.** (`emolecules.com`) across four visual layers:
1. **Master End-to-End Business, Operations & Revenue Engine** (from 210–350+ global suppliers through 4 acquired hubs to pharma & AI-biotech buyers)
2. **Physical-to-Digital Execution Seam & Friction Map** (the 9 structural, physical, and 2026–2027 regulatory bottlenecks)
3. **Pure-ML Stateless Sidecar Overlay** (how all 6 Flagship Bundles / 26 Pure-ML blueprints plug in without modifying CTO Craig James's PostgreSQL core)
4. **Avista Fund V Valuation & Multiple-Expansion Flywheel** (4.5x–9.0x Chemical Distributor to 18x–25x+ TechBio AI Data Platform)

---

## 1. Master End-to-End Business, Operations & Revenue Engine

```mermaid
flowchart TD
    subgraph GOV["CORPORATE GOVERNANCE & LEADERSHIP"]
        PE["Avista Healthcare Partners Fund V (Majority Owner, Mar 2021 - Year 5 Exit Window 2026)"]
        EXEC["C-Suite: Dr. Niko Gubernator (CEO) | Dr. Lester Marrison (SVP Ops) | Craig A. James (CTO) | Gorden Cheng (VP IT/Security)"]
        PE --> EXEC
    end

    subgraph SUP["1. GLOBAL SUPPLY BASE (210-350+ VETTED SUPPLIERS; 140+ CORE)"]
        S_UA["Ukraine / Eastern Europe (e.g., Enamine Kyiv)"]
        S_CN["China / Asia (Shanghai Hub, Bellen Chem, India)"]
        S_WE["US / EU Vendors + eMolecules Essentials Stock"]
        S_SDF["Monthly Raw Vendor 2D SDF + Catalog Files (76M-83M+ Supplier SKUs)"]
        S_UA & S_CN & S_WE --> S_SDF
    end

    subgraph ETL["2. DIGITAL DATA LAYER (SAN DIEGO HQ - CRAIG JAMES / KULDEEP JARIWALA)"]
        NORM["Open Babel / OpenSMILES / PostgreSQL Ingestion & Canonicalization"]
        DEDUP["Parent/Version Deduplication: 76M-83M+ SKUs -> 50M+ Unique Structures (4.5-5M BBs, 20-21M Screening)"]
        TIER["6-Level Performance SLA Tiering: Accelerated (1-2d), Tier 1 (1-5d), Tier 2 (10d), Tier 3 (4w), Tier 4 (12w), Tier 5 (Custom)"]
        EPLUS["Commercial ePLUS Monthly Dumps + Live Search + Free version.smi.gz (UniChem src_id=10)"]
        EXPLORE["Synple-eXplore Make-on-Demand Virtual Space (>60 Trillion Compounds, >85% Claimed Success, ~4w)"]
        S_SDF --> NORM --> DEDUP --> TIER --> EPLUS
        DEDUP --> EXPLORE
    end

    subgraph CH["3. COMMERCIAL CHANNELS & EMBEDDED AI ECOSYSTEM"]
        C_WEB["search.emolecules.com & Private Pharma Portals"]
        C_CXML["Enterprise cXML PunchOut (SAP Ariba, Coupa, JAGGAER, Oracle)"]
        C_AI["Embedded AI/CADD Partners: BioSolveIT, Chemical.AI, OpenEye, Schrodinger, BIOPTIC, HITS.ai, Pharmacelera, Alipheron, Deep MedChem, Fujitsu"]
        EPLUS --> C_WEB & C_CXML
        EXPLORE --> C_AI
    end

    subgraph OPS["4. ORDER ORCHESTRATION & COMMERCIAL OPS (NETSUITE + ZENDESK + SALESFORCE)"]
        PO["Single Customer PO & Consolidated Merchant-of-Record Invoice (NetSuite ERP)"]
        SPLIT["Multi-Vendor PO Splitting & Routing (Direct Ship vs. Hub Consolidation vs. Custom RFQ)"]
        ZENDESK["Manual Exception Triage (Zendesk): Phantom Stock Re-Sourcing, CoA/SDS Chasing, Customs/ASN Fixes"]
        C_WEB & C_CXML & C_AI --> PO --> SPLIT
        SPLIT <--> ZENDESK
    end

    subgraph HUBS["5. FOUR ACQUIRED PHYSICAL FULFILLMENT, CMS & AUTOMATED SYNTHESIS HUBS"]
        H_FRONTIER["Frontier Scientific (Newark DE / Logan UT - Acq. Sep 2022): 15M+ Client Tubes, -20C Vaults, Glove-Box Powder Weighing, 24-48h SLA"]
        H_SPECS["Specs Compound Handling (Zoetermeer NL / Cumberland MD - Acq. May 2023): Kardex Remstar Vaults, Echo Acoustic Plating (96/384/1536-Well), EU Consolidation"]
        H_SYNPLE["Synple Chem AG (Zurich CH - Acq. Sep 2024): Synple 2 / Unity Benchtop Synthesizers, 27 RFID Cartridge SKUs, Inline SPE (1-12+ hr Runs)"]
        H_QC["3-Site Analytical QC: Waters UPLC/HPLC-LC/MS + CAD/ELSD + 400 MHz Bruker NMR"]
        SPLIT --> H_FRONTIER & H_SPECS & H_SYNPLE
        H_SYNPLE --> H_QC
        H_FRONTIER & H_SPECS --> H_QC
    end

    subgraph BUY["6. TARGET CUSTOMER SEGMENTS & REVENUE STREAMS"]
        B_PHARMA["Top-20 Big Pharma (Novartis, AZ, Lilly, Bayer, Pfizer, Genentech, Amgen): Reagents, CMS MSAs, Synple Fleets"]
        B_AI["Series A-C AI-Biotechs / TechBios: Ultra-Large 60T Make-on-Demand, Rapid 96/384-Well SAR Plates"]
        B_ACAD["Academic & Consortia (Broad Institute / JUMP-Cell Painting, NIH, EU-OPENSCREEN): Pre-Plated Sets & BBs"]
        H_QC --> B_PHARMA & B_AI & B_ACAD
        C_WEB -.->|"ePLUS Data Subscriptions"| B_PHARMA & B_AI
        H_SYNPLE -.->|"Hardware ($34.5k) + Cartridges ($100-$392+)"| B_PHARMA & B_AI
    end

    EXEC -.->|"Strategic & Operational Control"| ETL & OPS & HUBS
```

---

## 2. Physical-to-Digital Execution Seam & 2026–2027 Friction Map

```mermaid
flowchart LR
    subgraph F_DATA["CATALOG & SUPPLY FRICTION"]
        F1["1. 30-Day Monthly ePLUS Lag -> Phantom Stock & Backorder Triage"]
        F2["2. UA/CN Corridor Concentration + BIOSECURE Act (Dec 2025) + $800 De Minimis End"]
        F3["3. Weakest-Link 96/384-Well Collapse: 3% Stockout -> 5.1% Plate Completion"]
        F4["4. 8.05% Residual Tautomer False-Splits & 100% InChIKey-14 Racemate False-Merges"]
    end

    subgraph F_LOG["COMMERCE, COMPLIANCE & LOGISTICS FRICTION"]
        F5["5. cXML PunchOut Failures: 1,000x UOM Typos, Split-ASN 3-Way Invoice Freezes"]
        F6["6. IATA Air DG Margin Bleed: $165-$180+/pkg Full DG vs. $10-$12 EQ (~$150/pkg Lost)"]
        F7["7. Dual Security Paradox: 71-74% Target Leak at k=4 Split RFQs vs. 0% Static Recall on 1-Hop Precursors"]
    end

    subgraph F_LAB["WET-LAB, CMS & SYNPLE PHYSICAL FRICTION"]
        F8["8. Newark/Zoetermeer CMS Pain: 3-15% DMSO Hydration/Echo Crashes + Unflagged Oils/Gums Jamming Dispensers + 15-20% Shelf Decay"]
        F9["9. 3-Site QC Blind Spot: 66.49% Exact-Mass Constitutional Isomers (MS1 Blind) + >3x CAD/ELSD Quantitation Drift"]
        F10["10. Synple 2/Unity ~15% Failure + Solvent Cliff: SPE Traps (56% BBs Flagged) + Dec 2026 EU REACH DMAC/NEP & Feb 2027 US EPA DCM 2 ppm Ban"]
    end

    F1 --> F3
    F2 --> F3
    F4 --> F9
    F5 --> F6
    F8 --> F9
    F10 --> F9
```

---

## 3. Pure-ML Stateless Sidecar Architecture (All 6 Flagship Bundles / 26 Blueprints)

Aligned strictly with **CTO Craig A. James's** architecture: zero schema mutations to core PostgreSQL/Open Babel, zero LLM wrappers, and zero cloud egress for sensitive structures.

```mermaid
flowchart TB
    CORE["EXISTING eMOLECULES CORE (UNTOUCHED): PostgreSQL + Open Babel + NetSuite ERP + cXML PunchOut + 4-Hub LIMS + Synple RFID"]

    subgraph B1["BUNDLE 1: GREEN & BULLETPROOF SYNPLE"]
        M1["#1 CapSurv-GNN (95) + #17 GreenCapsule-ML (94)"]
        M1_EXT["Extensions: #9 CapsuleRetro-AL, #13 ChameleonPROTAC-EGNN, #15 DEL2Synth-GNN, #20 MacroCov-EGNN, #25 SynthonArbitrage-GNN"]
    end

    subgraph B2["BUNDLE 2: ZERO-COLLAPSE SUPPLY SHIELD"]
        M2["#2 PlateShield-CP (94) + #7 PhantomHazard-CP (83)"]
        M2_EXT["Extensions: #16 QuotePulse-CQR, #19 HazGuard-GNN, #22 PunchOutShield-ML"]
    end

    subgraph B3["BUNDLE 3: AUTONOMOUS 4-HUB CMS"]
        M3["#11 CryoMeniscus-SurvGNN (94) + #18 SolidState-MPNN (90)"]
        M3_EXT["Extensions: #23 SaltForm-GNN, #24 ShelfDecay-SurvNet"]
    end

    subgraph B4["BUNDLE 4: SOVEREIGN ZERO-PLAINTEXT SHIELD"]
        M4["#3 ChemChaff-DP (92) + #5 RetroReach-GNN (87) + ZK/PSI Search"]
        M4_EXT["Extensions: #10 CatGuard-GNN (AWS Nitro Enclave + APSI/SEAL)"]
    end

    subgraph B5["BUNDLE 5: AUTONOMOUS MULTIMODAL QC"]
        M5["#12 SpecMatch-XFormer (91) + #4 Synple-Conformal-QC (90)"]
        M5_EXT["Raw mzML + JCAMP-DX + CAD/ELSD Cross-Modal Evidential Verifier"]
    end

    subgraph B6["BUNDLE 6: PATENT-FREE 60T & DEMAND ALPHA"]
        M6["#14 FTO-SynFlowNet (86) + #6 SynthonPulse-TGN (86)"]
        M6_EXT["Extensions: #8 SynthAudit-CP, #21 MakeTestLoop-BO, #26 BatchBioisostere-Diff"]
    end

    CORE <-->|"Stateless FastAPI / ONNX Sidecar (<50 ms)"| B1
    CORE <-->|"Stateless Pre-PO & cXML Sidecar (<150 ms)"| B2
    CORE <-->|"Read-Only LIMS Worklist Pre-Router (>5k tubes/s)"| B3
    CORE <-->|"In-VPC / AWS Nitro Enclave (<10 ms ZK / 0.5-3s PSI)"| B4
    CORE <-->|"S3 Raw Instrument Trace Hook (>100 traces/s)"| B5
    CORE <-->|"FAISS-Binary SureChEMBL + DP Enclave (>2.4k qps)"| B6
```

---

## 4. Avista Fund V Multiple-Expansion & Value-Creation Flywheel

```mermaid
flowchart LR
    START["TODAY (2026 - AVISTA YEAR 5): Chemical Aggregator + 3 Acquired Ops Hubs (4.5x-9.0x EV/EBITDA Ceiling)"]
    W1["PHASE 1 (WEEKS 1-4): Regulatory & Margin Wedge -> Bundles 1 & 2 (EPA DCM / REACH DMAC + BIOSECURE PlateShield)"]
    W2["PHASE 2 (WEEKS 5-8): Physical CMS & QC Moat -> Bundles 3 & 5 (Newark/Zoetermeer 15M-Tube Salvage + 3-Site Multimodal QC)"]
    W3["PHASE 3 (WEEKS 9-12): High-Margin SaaS ARR -> Bundles 4 & 6 (Zero-Plaintext Stealth-IP Tier + FTO-Clean 60T + DP Demand Index)"]
    EXIT["TARGET RE-RATING: AI-Native TechBio Data & Automated Chemistry Platform (18.0x-25.0x+ EV/EBITDA Multiple)"]

    START --> W1 --> W2 --> W3 --> EXIT
    W2 -.->|"Closed-Loop RFID + LC/MS + Echo Telemetry"| W1
    W3 -.->|"90-Day DP Demand Forecasts -> Hub Pre-Positioning"| W2
```
