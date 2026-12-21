# eMolecules Cycle 2 Deep Dive: Compound Management Services, Search/API/PunchOut Architecture, Symposia & Synple Hardware

**Agent:** `@surface_cartographer` (Overnight Cycle 2 — Deep Frontier Expansion)  
**Deliverable:** `intel_vault/surface_cartographer/cycle2_deep_services_and_apis.md`  
**Scope:** Non-redundant technical expansion covering (1) Specs Compound Handling & Frontier Scientific physical service menus and SLA bottlenecks, (2) `search.emolecules.com` facets, API/cXML PunchOut technical stack, and Discovery Symposium / webinar speaker-abstract catalog, and (3) `Synple 2` / `Synple Unity` hardware architecture and extended cartridge reaction classes.

---

## 1. Compound Management Service Menus: Specs Compound Handling & Frontier Scientific

Following the acquisitions of **Frontier Scientific Inc.** (Sep 7, 2022; rebranded under eMolecules in early 2025) and **Specs Compound Handling B.V.** (May 25, 2023), eMolecules operates a transatlantic compound-management network spanning four distinct physical hubs:

| Hub / Legacy Entity | Location | Primary Role & Verified Infrastructure |
|---|---|---|
| **Specs Compound Handling (EU HQ)** | Zoetermeer, The Netherlands | European compound repository, high-throughput plate reformatting, acoustic dispensing, climate- & humidity-controlled **Kardex Remstar** automated vertical stores, and analytical QC ([specs.net](https://www.specs.net/)). |
| **Specs Compound Handling (US Hub)** | Cumberland, Maryland, USA | North American compound repository expanded to thousands of square meters of dedicated compound storage and collaborative repository management ([specs.net](https://www.specs.net/)). |
| **Frontier Scientific (US East CMS)** | 601 Interchange Blvd, Newark, Delaware, USA | Primary US compound management, sample processing, custom glove-box weighing, liquid handling, segregated **–20 °C walk-in freezers**, managing **15M+ client compounds** with **24–48 hour turnaround** via web-based inventory portal ([frontierscientific.com](https://www.frontierscientific.com/)). |
| **Frontier Scientific (US West Synthesis)** | Logan, Utah, USA | Historical chemical manufacturing and specialty synthesis hub (notably boronic acids, porphyrins, and custom building blocks) ([frontiersciencepartnerships.com](https://www.frontiersciencepartnerships.com/)). |

### 1.1 Exact Physical Handling, Plating & Storage Service Menu
- **Plate Formatting & Cherry-Picking:**
  - Assay-ready plate generation in **96-, 384-, and 1536-well** formats (including replicate/backup sets and custom concentration/volume series) ([emolecules.com](https://www.emolecules.com/), [frontierscientific.com](https://www.frontierscientific.com/)).
  - **Acoustic Liquid Handling:** Contact-free nanoliter-to-microliter dispensing and high-density cherry-picking using **Labcyte / Beckman Coulter Echo** acoustic liquid handlers at both Specs and eMolecules CMS hubs ([specs.net](https://www.specs.net/), [emolecules.com](https://www.emolecules.com/)).
  - **Automated Tip-Based Liquid Handling & Labware:** Automated liquid handling workstations (Hamilton/Tecan class) and 2D-barcoded tube racks (Micronic / Matrix / FluidX class) with programmatic **2D barcode + container tare weight** linkage ([frontierscientific.com](https://www.frontierscientific.com/), `[SECONDARY/UNVERIFIED]` for specific Hamilton/Tecan/Micronic/FluidX model numbers at Specs Zoetermeer).
  - **Dry-Powder vs. DMSO Processing:**
    - Dry powders: Gravimetric/stoichiometric weigh-out in custom **glove boxes**, container taring, and solubilization into DMSO or custom solvents ([frontierscientific.com](https://www.frontierscientific.com/)).
    - Liquid stocks: DMSO stock preparation, dilution, cherry-picking, and replicate plating ([emolecules.com](https://www.emolecules.com/)).
- **Storage Environments:**
  - **–20 °C walk-in freezers** in segregated client areas (Newark, DE) and customized low-temperature / cool storage at Zoetermeer, NL & Cumberland, MD ([frontierscientific.com](https://www.frontierscientific.com/), [specs.net](https://www.specs.net/)).
  - Automated, semi-automated, and manual repositories including climate- and humidity-controlled **Kardex Remstar** systems, monitored via Building Management Systems (BMS) ([specs.net](https://www.specs.net/), [frontierscientific.com](https://www.frontierscientific.com/)).
  - Inert **nitrogen** / low relative humidity (**RH**) dry atmospheres used for moisture- and oxidation-sensitive DMSO and powder libraries (`[SECONDARY/UNVERIFIED]` for exact %RH setpoint, e.g., <10% RH, not published on open web pages).

### 1.2 Analytical Quality Control (QC) & Physicochemical Profiling Menu
- **Dual Identity & Purity Confirmation:** eMolecules emphasizes a dual analytical approach combining **LC-MS** (Waters class) and **1H-NMR** (Bruker class; 400 MHz NMR noted in Cycle 1) alongside **GC-MS** (Frontier Newark) for incoming stock and client repository QC ([emolecules.com](https://www.emolecules.com/), [specs.net](https://www.specs.net/), [frontierscientific.com](https://www.frontierscientific.com/)).
- **Universal / Non-Chromophore Detection:** Industry-standard CMS workflows for HTS libraries pair LC-MS with **ELSD** (Evaporative Light Scattering) or **CAD** (Charged Aerosol Detection) to quantify compounds lacking UV chromophores or ionizing poorly (`[SECONDARY/UNVERIFIED]` whether CAD vs. ELSD is the default detector at Zoetermeer/Newark).
- **Physicochemical Profiling (Solubility, logD, pKa):** Referenced across Frontier/eMolecules early drug discovery workflows, though not published as a standardized public price-list assay menu on `emolecules.com` (`[SECONDARY/UNVERIFIED]` for exact in-house throughput vs. partner-outsourced logD/pKa assays).

### 1.3 Compound-Management SLA Bottlenecks (High-Leverage ML Targets)
1. **24–48 Hour Cherry-Pick SLA vs. Physical DMSO Failure Modes:** Frontier Scientific commits to 24–48h fulfillment from web-portal requests ([frontierscientific.com](https://www.frontierscientific.com/)). In high-density acoustic dispensing (Echo), **DMSO water uptake** (hygroscopic hydration across freeze-thaw cycles) and **compound precipitation/out-of-solution events** alter acoustic impedance and fluid meniscus, causing silent under-dispensing or QC failures that break 24–48h SLAs.
2. **Dry-Powder Weigh-Out Bottleneck:** Gravimetric weighing in custom glove boxes is inherently lower-throughput and more error-prone (static/electrostatic powders, oils/gums, deliquescent salts) than acoustic liquid handling, creating a sharp operational divide between DMSO-plated vs. dry-powder fulfillment.
3. **Dual LC-MS + NMR QC Throughput:** Running LC-MS + 1H-NMR across incoming vendor lots and aging client DMSO stocks creates analytical triage bottlenecks—especially detecting silent hydrolysis/oxidation degradation in stored DMSO tubes prior to screening dispatch.

---

## 2. `search.emolecules.com` Facets, Enterprise eProcurement / APIs & Symposium/Webinar Catalog

### 2.1 `search.emolecules.com` Search Modes & Facets
Verified from `emolecules.com` search documentation ([emolecules.com](https://www.emolecules.com/), [excedr.com](https://www.excedr.com/)):
- **Query Input Modes:** Exact structure, Substructure, Similarity (structure-based), Text/Identifier (CAS, MFCD/MDL, chemical name), and batch file upload (**SMILES / SDF**).
- **Documented Facets & Property Filters:**
  - **Physicochemical:** Molecular Weight (`MW`), `LogP`, and chemical property/functional-group filters.
  - **Commercial & Logistics:** **eMolecules Supplier Tiers** (daily-updated performance-based shipping tiers: Accelerated 1–2d, Tier 1 1–5d, Tier 2 10d, Tier 3 4w, Tier 4 12w, Tier 5 custom), **Pack Sizes**, **Price**, **Brands / Suppliers**, and **Availability**.

### 2.2 Enterprise eProcurement (`cXML` / `OCI` PunchOut) & API Architecture
- **Supported eProcurement Platforms:** **SAP Ariba**, **Coupa**, **JAGGAER** (SciQuest), and **Oracle** ([emolecules.com](https://www.emolecules.com/), [excedr.com](https://www.excedr.com/)).
- **PunchOut Protocol:** Uses **cXML** and **OCI** standards via secure custom client web portals. Researchers browse live eMolecules catalogs, build carts, and punch carts back into internal ERP/procurement approval workflows before PO transmission ([emolecules.com](https://www.emolecules.com/)).
- **Programmatic API Posture:** eMolecules does **not** publish an open, self-serve public REST/GraphQL API spec on the public web. Bulk structural/commercial ingestion is primarily served via **ePlus** monthly/incremental FTP/download dumps (`downloads.emolecules.com` / `ftp.emolecules.com`), while direct programmatic/API queries and cXML schemas are provisioned privately through enterprise account management ([emolecules.com](https://www.emolecules.com/)).

### 2.3 Complete Discovery Symposium & Webinar Speaker / Abstract Catalog
- **Symposium Cadence Verification:** The **March 10, 2026** event in San Diego, CA was explicitly billed as the **inaugural** *eMolecules Discovery Symposium* ([emolecules.com](https://www.emolecules.com/)). There were no prior 2024 or 2025 editions under the "Discovery Symposium" brand; instead, 2024–2025 scientific outreach occurred via joint workshops and on-demand webinars.

#### eMolecules Discovery Symposium 2026 — *"From Virtual Libraries to Real-World Hits"* (March 10, 2026, San Diego, CA)
| Speaker & Affiliation | Role / Session | Title / Abstract Focus | Source |
|---|---|---|---|
| **Dr. Niko Gubernator** (CEO, eMolecules) | Welcome & Opening (09:30–09:45) | Strategic framing: virtual libraries to physical hits. | [emolecules.com](https://www.emolecules.com/) |
| **Prof. Phil Baran** (Scripps Research) | Keynote (09:45–10:15) | *Simplifying synthesis with Radical Cross Coupling* | [emolecules.com](https://www.emolecules.com/) |
| **Derrick Miyao** (Satomic.AI) | Opening Talk (10:15–10:45) | *The Missing Layer in Chemistry: Why AI Can't Deliver without Automation* | [emolecules.com](https://www.emolecules.com/) |
| **Benedikt Wanner** (CEO, Synple Chem AG) + **OnePot.ai, Synfini, Satomic** | Panel Discussion (11:15–12:00) | *Virtual Libraries and Automated Synthesis* | [emolecules.com](https://www.emolecules.com/) |
| **Christopher Przybylski** (BioSolveIT) | Partner Talk (hosted by Deren Koseoglu, VP Global Accounts) | *Going beyond Trillions with Chemical Space Docking® - Next Generation of Structure-Based Virtual Screening* | [emolecules.com](https://www.emolecules.com/) |
| **Arthur Li** (Managing Director, Chemical.AI) | Partner Talk | *AI-driven retrosynthesis planning supported by automated synthesis of polysubstituted gentisaldehydes* | [emolecules.com](https://www.emolecules.com/) |
| **Ben Wahab** (Lead Drug Discovery Consultant, Fujitsu) | Partner Talk | *Innovation at the Speed of Thought: Double Digit Trillions in Single Digit Hours - a Quantum-inspired 3D search reality* | [emolecules.com](https://www.emolecules.com/) |
| **Dr. Kalistyn Lemke** (Lead Application Scientist, OpenEye) | Featured Presentation | *3D Search in Seconds: Driving Drug Discovery with Real-time Exploration of Chemical Space* | [emolecules.com](https://www.emolecules.com/) |
| **Gary Zhang** (Director, Hit Discovery Technologies, Schrödinger) | Featured Presentation | *Leveraging Cloud Computing to Efficiently Identify the Most Promising Compounds in Ultra-Large Chemical Spaces for In-Silico Hit Discovery* | [emolecules.com](https://www.emolecules.com/) |
| **Alexander Neumann** (BioSolveIT) & **Dr. Lester Marrison** (SVP Ops, eMolecules) | Featured Presentation | *Making Trillions of Compounds Accessible – Navigating the eXplore Chemical Space* | [emolecules.com](https://www.emolecules.com/) |
| **HITS.ai** | Featured Technology Partner | Ultra-large virtual screening & instant synthesis quoting (`Hyper Screening X` / `HyperLab`). | [emolecules.com](https://www.emolecules.com/) |

#### Key 2024–2025 Webinars & Joint Workshops
- **Chemical Space Exploration Workshop (September 2024, Co-hosted with BioSolveIT):** Speakers **Jan Jiricek** (Director of Scientific Consulting, eMolecules) and **Kortney Melancon** (Application Scientist, BioSolveIT). Hands-on workflows in `eXplore` covering **Kinase Inhibitors, Fragment-Based Drug Discovery (FBDD), Scaffold Hopping, PROTACs, and Chemical Space Docking** ([emolecules.com](https://www.emolecules.com/)).
- **DNA-Encoded Libraries (DEL) Webinar:** Guest speaker **Dr. Andreas Brunschweiger** — solving DNA solubility challenges in organic solvents for DEL synthesis ([emolecules.com](https://www.emolecules.com/)).
- **PROTAC & Targeted Protein Degradation Webinar:** *Computational Modeling of PROTAC-Mediated Protein Degradation* (molecular glues, PROTAC design case studies) ([emolecules.com](https://www.emolecules.com/)).
- **AI & Automated Chemistry Series:** *Integrating AI with Automated Chemistry* (hosted by Dr. Lester Marrison, addressing the AI-design to wet-lab synthesis bottleneck) ([emolecules.com](https://www.emolecules.com/)).

---

## 3. `Synple 2` & `Synple Unity` Granular Hardware Specs & Extended Reaction Classes

### 3.1 `Synple 2` & `Synple Unity` Hardware Engineering Specifications
| Parameter | Verified Specification | Source |
|---|---|---|
| **Synple 2 Dimensions** | **26 cm W × 49 cm D × 36 cm H** (10.2" × 19.3" × 14.2") | [labmanager.com](https://www.labmanager.com/) |
| **Fluidics & Metering** | Internal **dual syringe pumps** coupled with **rotary valves** metering solvents, reagents, and reaction mixtures. | [sigmaaldrich.com](https://www.sigmaaldrich.com/) |
| **Thermal Control** | Programmable reaction block heating from **25 °C (RT) up to 80 °C** (higher on specialized packages) with integrated stirring. | [sigmaaldrich.com](https://www.sigmaaldrich.com/), [scribd.com](https://www.scribd.com/) |
| **Cartridge Architecture** | Single-use disposable multi-compartment cartridges pre-loaded with exact stoichiometric reagents, catalysts, scavengers, and built-in **silica gel** and/or **strong cation exchange (SCX)** purification beds. | [sigmaaldrich.com](https://www.sigmaaldrich.com/), [labmanager.com](https://www.labmanager.com/) |
| **RFID Control** | Embedded **RFID chip** on each cartridge's colored field; scanned by onboard reader to auto-load reaction method, timing, valve sequence, and temperature profile (zero user programming). | [sigmaaldrich.com](https://www.sigmaaldrich.com/), [scribd.com](https://www.scribd.com/) |
| **Solvent System** | External solvent intake lines drawing from external solvent bottles (**DCM, DMF, MeOH, THF** documented across protocols) + external waste container; automated post-run line washing; up to **90% chemical/solvent waste reduction**. | [labmanager.com](https://www.labmanager.com/), [scribd.com](https://www.scribd.com/) |
| **Reaction Scale & Throughput** | **0.5–0.8 mmol** reaction scale; ≤5 min manual setup; automated reaction + work-up + purification + wash cycle. | [sigmaaldrich.com](https://www.sigmaaldrich.com/), [emolecules.com](https://www.emolecules.com/) |
| **Synple Unity (Parallel)** | Links multiple **Synple 2** units under a **central terminal** with shared **central solvent storage**; modularly scales up/down for 24-hour small libraries or multi-day larger libraries. *(Exact max unit count per Unity manifold not disclosed publicly — `[SECONDARY/UNVERIFIED]`.)* | [synplechem.com](https://www.synplechem.com/), [emolecules.com](https://www.emolecules.com/) |

### 3.2 Extended Synple Reaction Classes Beyond Cycle 1's Core 6
In addition to the 6 core transformations stress-tested in Cycle 1 (Amide `A011`, Reductive Amination `R001`, Mitsunobu `M001`, Suzuki `C001`, Boc protection/deprotection `B001/B002/B011`, SnAP heterocycles `H001–H011/H090/H091`), Cycle 2 verified the following additional automated cartridge chemistries:
1. **Azide Formation (Diazo-Transfer):** Automated conversion of primary amines to organic azides using **imidazole-1-sulfonyl azide tetrafluoroborate** safely contained inside the closed cartridge, eliminating direct handling of explosive/volatile azide intermediates ([synplechem.com](https://www.synplechem.com/)).
2. **CuAAC Click Chemistry:** Automated copper-catalyzed azide-alkyne cycloaddition cartridges for bioconjugation and triazole synthesis ([synplechem.com](https://www.synplechem.com/)).
3. **Biotinylation / Biotin Tagging:** Automated biotin tag attachment for chemical biology probes and assay development ([labmanager.com](https://www.labmanager.com/), [emolecules.com](https://www.emolecules.com/)).
4. **Deoxyfluorination / Fluorination (`SYNPLE-F001`):** Automated C–F bond formation inside enclosed fluidics ([synplechem.com](https://www.synplechem.com/)).
5. **Expanded Protecting Group Suite:** Silyl Deprotection (`SYNPLE-B021`), Cbz Protection (`SYNPLE-B031`), and Nosyl / o-Ns Protection (`SYNPLE-B032`) ([synplechem.com](https://www.synplechem.com/)).
6. **PROTAC Formation (`SYNPLE-P001`–`P005`, `P021`–`P025`):** Pre-packed CRBN-PEG (1–5) and VHL-PEG linker cartridges for automated targeted protein degrader library generation ([synplechem.com](https://www.synplechem.com/), [sigmaaldrich.com](https://www.sigmaaldrich.com/)).
