# eMolecules Digital Footprint, Product Architecture, Data Schemas & Partner Ecosystem

**Agent:** `@surface_cartographer` (Wave 1 — eMolecules Deep ML Intelligence Swarm)  
**Target:** eMolecules, Inc. (`emolecules.com`)  
**Ownership & Backing:** Majority-owned by **Avista Healthcare Partners** (formerly Avista Capital Partners; investment in 2021 — [emolecules.com](https://www.emolecules.com/), [avistahealthcare.com](https://www.avistahealthcare.com/)).  
**Global Footprint:**
- **San Diego, California, USA:** Global headquarters, commercial operations, and digital engineering.
- **Newark, Delaware, USA & Logan, Utah, USA:** US compound management, reformatting, storage, and specialty chemical synthesis hubs (via Frontier Scientific acquisition).
- **Zoetermeer, The Netherlands:** European compound management, sample handling, plating, and logistics hub (via Specs Compound Handling acquisition).
- **Zurich, Switzerland:** Automated capsule-based synthesis R&D, hardware/cartridge operations, and make-on-demand virtual space engineering (via Synple Chem AG acquisition, an ETH Zurich spin-off).

---

## 1. Digital Footprint & Domain Architecture

| Subdomain / Endpoint | Function & Public Access | Key Citations / Notes |
|---|---|---|
| `https://www.emolecules.com/` | Corporate storefront, product catalog, webinars, news, and technical guides (HubSpot CMS assets hosted under `/hubfs/`). | [emolecules.com](https://www.emolecules.com/) |
| `https://search.emolecules.com/` | Interactive chemical structure search engine (exact, substructure, similarity) over aggregated building blocks and screening compounds. | [search.emolecules.com](https://search.emolecules.com/) |
| `https://downloads.emolecules.com/` (`https://downloads.emolecules.com/free/YYYY-MM-01/`) | Public monthly structural database dumps (`version.smi.gz`, `version.sdf.gz`, incremental additions & deletion logs) plus historical `/ordersc/YYYY-MM-01/` screening compound paths (`parent.smi.gz`). | [downloads.emolecules.com](https://downloads.emolecules.com), [emolecules.com/info/plus](https://www.emolecules.com/info/plus) |
| `https://www.emolecules.com/info/plus` & `/info/plus/download-database` | **ePlus** commercial data licensing portal & documentation for full monthly/incremental catalog dumps (with pricing, suppliers, SKUs, tiers, lead times). | [emolecules.com/info/plus](https://www.emolecules.com/info/plus) |
| `https://www.emolecules.com/info/sdf-guide` | *Chemical Structure Definition File Guidelines* specifying supplier SDF formatting (2D coordinates, Catalog ID, CAS, MFCD/MDL, price, quantity, currency, availability). | [emolecules.com/info/sdf-guide](https://www.emolecules.com/info/sdf-guide) |
| `marketing.emolecules.com` & `ftp.emolecules.com` | HubSpot/marketing campaign & webinar landing hub (`marketing.emolecules.com`) and bulk enterprise data transfer infrastructure (`ftp.emolecules.com`) for ePlus / client catalog synchronization. | eMolecules public infrastructure & ePlus data distribution docs |

---

## 2. Core Product Architecture & Catalog Metrics

### 2.1 Aggregated Physical Catalog & `ePlus` Data License
- **Catalog Scale:**
  - **Building Blocks:** >5 million unique chemical building blocks (also cited as >4.5M unique structures across tens of millions of vendor part numbers/SKUs) ([emolecules.com](https://www.emolecules.com/)).
  - **Screening Compounds:** >20–21 million unique off-the-shelf screening compounds ([emolecules.com](https://www.emolecules.com/)).
  - **Supplier Network:** Aggregated from **210 to 350+** vetted global chemical and biological suppliers ([emolecules.com](https://www.emolecules.com/)).
- **Supplier Fulfillment Tier System** (driven by historical delivery performance and real-time logistics — [emolecules.com](https://www.emolecules.com/)):
  - **Accelerated Tier:** Guaranteed delivery in **1–2 business days**.
  - **Tier 1:** Shipped within **1–5 business days** (suppliers proven to ship to destination in <5 days).
  - **Tier 2:** Shipped within **10 business days** (proven global shipping in <10 days).
  - **Tier 3:** Shipped within **4 weeks** (longer-distance/complex logistics; synthesis may be required).
  - **Tier 4:** Shipped within **12 weeks** (typically custom synthesis on demand).
  - **Tier 5:** Varied ship times (custom synthesis & custom quote required).
- **ePlus Commercial Data License (`https://www.emolecules.com/info/plus`):**
  - Paid annual subscription providing full monthly and incremental structural data dumps (`.smi.gz` and 2D `.sdf.gz`) enriched with commercial metadata (supplier names, vendor SKUs/catalog IDs, CAS numbers, pack sizes, standardized USD pricing, availability, and fulfillment tiers).
  - Supports enterprise **API** and **PunchOut** eProcurement integrations (SAP Ariba, Coupa, Jaggaer/SciQuest) for direct cart routing into corporate purchasing workflows.

### 2.2 Public Free Structure Downloads & Licensing
- **Endpoint:** `https://downloads.emolecules.com/free/YYYY-MM-01/` (and historical `/ordersc/YYYY-MM-01/`).
- **Key Files:**
  - `version.smi.gz`: Space-delimited compressed SMILES file with header row. Columns: `SMILES`, `VERSION_ID` (`emol_id`), `PARENT_ID` (`parent_id`). Widely used as a benchmark dataset in RDKit/PostgreSQL cartridge tutorials ([rdkit.org](https://www.rdkit.org/), [depth-first.com](https://depth-first.com/)).
  - `version.sdf.gz`: Compressed 2D Structure-Data File containing normalized structures and core eMolecules IDs (`EMOL_VERSION_ID`, `EMOL_PARENT_ID`).
  - `parent.smi.gz`: Neutralized / de-salted canonical parent structures (found in `/ordersc/` and parent-level releases).
  - Incremental & deletion logs (`version_incremental.sdf.gz`, `version_deleted.txt.gz`) for delta syncing local databases without full re-downloads.
- **Licensing Boundary:** Free tier is structural-only (SMILES/SDF + `VERSION_ID` + `PARENT_ID`) for academic, benchmarking, and evaluation use; commercial supplier SKUs, pricing matrices, CAS cross-references, and lead-time/tier metadata require a paid **ePlus License** ([emolecules.com/info/plus](https://www.emolecules.com/info/plus)).

### 2.3 SDF Data Schema (`/info/sdf-guide` & ePlus)
Documented in `https://www.emolecules.com/info/sdf-guide` and ePlus catalog specifications:
- **Core Internal Identifiers:** `<EMOL_VERSION_ID>` (specific normalized structure/salt record), `<EMOL_PARENT_ID>` (canonical parent structure linking salt forms and variants).
- **Supplier & Catalog Identifiers:** `<SUPPLIER_ID>` / Supplier Name / Library Source, `Catalog Number` (vendor SKU / part number).
- **Chemical Registry Identifiers:** `CAS Number`, `Chemical Name` (IUPAC / common / trade), `MFCD` / `MDL Number`.
- **Commercial & Logistics Metadata:** `Price` (per quantity), `Currency` (standardized to USD in base schemas), `Quantity` (SI units: mg, g, mL), `Availability` (stock amount in mg), `Shipping Lead Time`, and `Supplier Tier` (Accelerated, Tier 1–5).

### 2.4 `eXplore` & `Synple-eXplore` (Ultra-Large Make-on-Demand Chemical Space)
- **Origin & Unification:** Originally launched as **eXplore** in partnership with **BioSolveIT**; following the September 2024 acquisition of Synple Chem AG, eMolecules merged **eXplore** and **Synple Space** into the unified **Synple-eXplore** (also branded **eXplore-Synple**) virtual chemical space ([emolecules.com](https://www.emolecules.com/)).
- **Scale & Composition:**
  - **>60 trillion** synthetically accessible, make-on-demand virtual compounds (scaled up from earlier 11-trillion milestones).
  - Enumerated from **~330,000 curated, readily available building blocks** (prioritizing eMolecules Tier 1 & Tier 2 in-stock building blocks).
  - Built on **105 validated reaction workflows** spanning **18 proven medicinal chemistry reaction classes**.
- **Synthesizability & Fulfillment:**
  - Reported **>85% wet-lab synthesis success rate** with typical make-on-demand delivery within **~4 weeks** (synthesized via Synple automated systems in Zurich or eMolecules CRO/supply network).
  - **Existing AI/ML Filtering Already in Production:** eMolecules explicitly states that Synple-eXplore *"combines rule-based, physics-based, and machine learning (ML) / AI models to screen out incompatible building block combinations"* to preserve high wet-lab synthesis success ([emolecules.com](https://www.emolecules.com/)). *Critical note for Wave 2+ agents: basic BB-compatibility filtering already exists in production; novel ML opportunities must go deeper (e.g., cartridge-level reaction condition/yield/purification prediction, multi-step route optimization, or dynamic Tier-1/2 supply-chain-aware enumeration).*
  - Embedded transparent pricing and drug-like property filters (**Rule-of-5** and **Beyond Ro5**) within downloadable synthon/fragment space files.

### 2.5 `Synple 2` & `Synple Unity` Automated Capsule-Chemistry Hardware
- **Synple 2 (Benchtop Automated Synthesizer):**
  - Compact enclosed benchtop footprint (~25–26 cm W × 35–49 cm D × ~36 cm H), fitting standard fume hoods ([emolecules.com](https://www.emolecules.com/), [sigmaaldrich.com](https://www.sigmaaldrich.com/)).
  - **Capsule / Cartridge Architecture:** Single-use disposable cartridges pre-loaded with exact stoichiometric reagents, catalysts, scavengers, and solid-phase extraction (SPE) / SCX purification media. Each cartridge carries an **RFID/data chip** read by the onboard scanner to auto-load pre-optimized protocols (zero programming required).
  - **Workflow & Scale:** ≤5 min manual setup (user adds dissolved starting material vial + inserts cartridge); typical cycle time **5–10 min** (or automated overnight runs for multi-hour reactions) including work-up and purification; milligram to ~0.5–0.8 mmol scale; up to **90% reduction in solvent/chemical waste** ([labmanager.com](https://www.labmanager.com/), [synplechem.com](https://www.synplechem.com/)).
- **Synple Unity (Parallel / Library Synthesis Platform):**
  - Modular multi-unit parallel synthesis array controlled via a central terminal with shared central solvent storage ([emolecules.com](https://www.emolecules.com/)).
  - Generates small compound libraries within **24 hours** and larger libraries over a few days with zero manual method optimization.
- **Cataloged Synple Reagent Cartridges (Publicly Documented SKUs via `synplechem.com` & `sigmaaldrich.com`):**
  - **Amide Formation:** `SYNPLE-A011`
  - **Reductive Amination:** `SYNPLE-R001` (supported cyanoborohydride + automated cartridge purification)
  - **Mitsunobu Reaction:** `SYNPLE-M001`
  - **Suzuki-Miyaura Cross-Coupling:** `SYNPLE-C001` (Suzuki DPP-Pd)
  - **Deoxyfluorination / Fluorination:** `SYNPLE-F001`
  - **Protecting Group Chemistry:** Boc Protection (`SYNPLE-B001` [0.5 mmol], `B002`), Boc Deprotection (`SYNPLE-B011`), Silyl Deprotection (`SYNPLE-B021`), Cbz Protection (`SYNPLE-B031`), Nosyl (o-Ns) Protection (`SYNPLE-B032`)
  - **N-Heterocycle Formation (SnAP Chemistry):** `SYNPLE-H001`–`H011`, `H090`, `H091` (converts aldehydes into morpholines, piperazines, oxazepanes, diazepanes, spiro/bicyclic heterocycles while safely containing tin reagents)
  - **Targeted Protein Degradation (PROTAC Formation):** `SYNPLE-P001`–`P005` (CRBN-PEG1..5 linkers) and `SYNPLE-P021`–`P025` (VHL-PEG linkers)
  - **Additional Documented Cartridge Classes:** Biotin tagging, Azide formation, and specialized/scavenging modules (`T001`/`S001` series).

---

## 3. Strategic Acquisitions & Corporate Integration

| Target Company | Acquisition Date | HQ / Facilities | Core Capabilities Acquired | Integration into eMolecules |
|---|---|---|---|---|
| **Frontier Scientific Inc.** (incl. Frontier Agricultural Sciences) | **September 7, 2022** ([prnewswire.com](https://www.prnewswire.com/), [avistahealthcare.com](https://www.avistahealthcare.com/)) | Newark, DE & Logan, UT, USA | Outsourced compound management CRO, sample storage, high-throughput solid/liquid reformatting, weighing, custom plating, QC, specialty chemical/building block manufacturing. | Fully rebranded under unified **eMolecules** banner in early 2025. Anchors eMolecules' North American physical compound management and library fulfillment infrastructure. |
| **Specs Compound Handling B.V.** | **May 25, 2023** ([emolecules.com](https://www.emolecules.com/)) | Zoetermeer, The Netherlands | European compound management, acoustic dispensing (nanoliter/microliter), solubilization, QC analysis, plate reformatting, web-based inventory control, EU distribution logistics. | Anchors eMolecules' European physical compound lifecycle management, mirroring Frontier Scientific's US footprint for global pharma outsourcing. |
| **Synple Chem AG** | **September 23–24, 2024** ([prnewswire.com](https://www.prnewswire.com/), [publicnow.com](https://www.publicnow.com/), [venturelab.swiss](https://www.venturelab.swiss/)) | Zurich, Switzerland (ETH Zurich spin-off) | Automated capsule/cartridge-based benchtop synthesizers (`Synple 2`, `Synple Unity`), proprietary pre-packed reagent cartridges, and Synple virtual chemical space. | Merged with eXplore to form **Synple-eXplore** (>60T compounds); closes the loop from virtual screening hits directly to automated physical synthesis in Zurich. |

---

## 4. Discovery Symposium, Webinars & Technical Content

### 4.1 eMolecules Discovery Symposium 2026 (Inaugural Flagship Event)
- **Date & Location:** **March 10, 2026** — San Diego, California ([emolecules.com](https://www.emolecules.com/)).
- **Theme:** *"From Virtual Libraries to Real-World Hits"*
- **Verified Agenda & Speakers:**
  - **Opening:** Niko Gubernator (CEO, eMolecules)
  - **Keynote:** Prof. Phil Baran (Scripps Research) — *"Simplifying synthesis with Radical Cross Coupling"*
  - **Opening Talk:** Derrick Miyao (Satomic.AI) — *"The Missing Layer in Chemistry: Why AI Can't Deliver without Automation"*
  - **Panel Discussion:** *"Virtual Libraries and Automated Synthesis"* — Representatives from **OnePot.ai**, **Synfini**, and **Satomic**; moderated by **Benedikt Wanner** (CEO, Synple Chem AG)
  - **Partner Presentations** (hosted by Deren Koseoglu, VP of Global Accounts, eMolecules):
    - **BioSolveIT** (Christopher Przybylski) — *"Going beyond Trillions with Chemical Space Docking® - Next Generation of Structure-Based Virtual Screening"*
    - **Chemical.AI** (Arthur Li) — *"AI-driven retrosynthesis planning supported by automated synthesis of polysubstituted gentisaldehydes"*
    - **Fujitsu** (Ben Wahab) — *"Innovation at the Speed of Thought: Double Digit Trillions in Single Digit Hours - a Quantum-inspired 3D search reality"*
  - **Additional Featured Platforms/Participants:** HITS.ai, OpenEye, Schrödinger.

### 4.2 Webinars & Technical Guides
- **eMolecules Webinar Library** ([emolecules.com](https://www.emolecules.com/)):
  - *DNA-Encoded Libraries (DEL):* Solving DNA solubility challenges in organic solvents (guest speaker: Dr. Andreas Brunschweiger).
  - *Navigating Trillion-Scale Chemical Spaces:* Joint webinars with BioSolveIT on `infiniSee` + `eXplore`.
  - *Targeted Protein Degradation:* Modelling and AI applications for PROTACs and molecular glues.
  - *Novel Synthons for Organic Synthesis:* Leveraging curated building blocks in medicinal chemistry.
- **Technical Resources:** Cheminformatics & Chemical Searching Guide, Supplier Tier Guide, SDF Guidelines (`/info/sdf-guide`), and Synple 2 / Cartridge Application Notes (distributed via `emolecules.com`, `synplechem.com`, and `sigmaaldrich.com`).

---

## 5. Existing AI/ML & CADD Partner Ecosystem (Anti-Redundancy Map)

To prevent downstream waves from proposing capabilities already deployed via eMolecules' active partnerships, below is the verified ecosystem already integrated with eMolecules catalogs and `Synple-eXplore`:

| Partner / Platform | Relationship Type | Specific Capabilities Already Integrated with eMolecules | Sources |
|---|---|---|---|
| **BioSolveIT** (`infiniSee`, `Chemical Space Docking®`) | Co-developer & Core Space Partner | Co-created `eXplore`; 2D/3D similarity, scaffold hopping, and structure-based Chemical Space Docking across 60T+ `Synple-eXplore` space on standard hardware. | [biosolveit.de](https://www.biosolveit.de/), [emolecules.com](https://www.emolecules.com/) |
| **Chemical.AI** (`ChemAIRS`) | Strategic Partnership | AI-driven retrosynthesis planning with direct integration of eMolecules building blocks + automated synthesis workflow (demonstrated on polysubstituted gentisaldehydes at Discovery Symposium 2026). | [chemical.ai](https://www.chemical.ai/), [emolecules.com](https://www.emolecules.com/) |
| **Optic / BIOPTIC** | Strategic Integration | AI-powered digital biology & small-molecule discovery platform directly wired to eMolecules' in-stock and virtual libraries for instant screen-to-order fulfillment. | [bioptic.io](https://www.bioptic.io/), [emolecules.com](https://www.emolecules.com/) |
| **HITS.ai** (`HyperLab`, `Hyper Screening X`) | Strategic Alliance / MoU | South Korea-based AI drug discovery platform with direct access to eMolecules virtual spaces and instant synthesis quoting. | [emolecules.com](https://www.emolecules.com/) |
| **Deep MedChem** (`CHEESE`) | Data & Platform Integration | Integrated `eXplore` into `CHEESE` for 2D fingerprint, 3D shape, and electrostatic similarity search across make-on-demand space. | [deepmedchem.com](https://www.deepmedchem.com/), [emolecules.com](https://www.emolecules.com/) |
| **Alipheron** (`Pharos-3D™`) | Strategic Collaboration | Integrated `eXplore-Synple` for trillion-scale 3D shape and pharmacophore searching. | [emolecules.com](https://www.emolecules.com/) |
| **Fujitsu** | Ecosystem / Symposium Collaborator | Quantum-inspired 3D virtual screening across double-digit trillion compound spaces in single-digit hours (featured at Discovery Symposium 2026). | [emolecules.com](https://www.emolecules.com/) |
| **Rasayan Labs** (`RasayanDraw`) | Strategic Partnership | AI-native computational chemistry, predictive ADMET, and retrosynthesis platform embedding real-time eMolecules building block availability and pricing. | [emolecules.com](https://www.emolecules.com/) |
| **Pharmacelera** (`ExaScreen`) | Ecosystem Integration | QM + ML virtual screening software interfacing with commercial spaces including eMolecules/eXplore. | [pharmacelera.com](https://www.pharmacelera.com/) |
| **OpenEye (Cadence)** & **Schrödinger** | Ecosystem / Symposium Participants | Industry-standard CADD platforms (`ROCS X`, `OMEGA`, physics/ML suites) participating in eMolecules Discovery Symposium 2026; users ingest ePlus/synthon files, though less tightly bundled as exclusive e-commerce integrations than BioSolveIT/HITS/BIOPTIC. | [eyesopen.com](https://www.eyesopen.com/), [emolecules.com](https://www.emolecules.com/) |
| **OnePot.ai, Synfini, Satomic.AI** | Symposium Panelists (2026) | Automated synthesis & AI-chemistry collaborators featured alongside Synple Chem AG on the 2026 *Virtual Libraries and Automated Synthesis* panel. | [emolecules.com](https://www.emolecules.com/) |
