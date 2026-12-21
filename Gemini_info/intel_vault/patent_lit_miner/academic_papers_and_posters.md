# eMolecules Ecosystem: Academic Papers, Benchmarks & Conference Posters

> **Prepared by:** `@patent_lit_miner` (Overnight Cycle 2 — eMolecules Deep ML Intelligence Swarm)  
> **Scope:** Primary peer-reviewed papers, preprints, and conference presentations authored by or quantitatively benchmarking **eMolecules**, **eXplore**, **Synple Chem**, **Specs Compound Handling**, **Frontier Scientific**, and **Craig James**, with exact DOIs, quantitative metrics, failure rates, and **explicitly acknowledged unmet technical problems**.

---

## 1. Synple Chem / ETH Zurich Automated Capsule Synthesis Papers

### 1.1 Foundational Console Paper (*Chemical Science*, 2021)
- **Citation:** Tuo Jiang, Samuele Bordi, Angus E. McMillan, Kuang-Yen Chen, Fumito Saito, Paula L. Nichols, Benedikt M. Wanner, and Jeffrey W. Bode, *"An integrated console for capsule-based, automated organic synthesis"*, **Chemical Science** (2021).
- **DOI:** `10.1039/D1SC01048D`
- **Quantitative Benchmarks:**
  - **Purity:** Consistently **≥90% to >95%** directly from the automated console without manual flash chromatography.
  - **Operating Scale:** Up to **~0.5 mmol** (medicinal chemistry / library discovery scale).
  - **Chemistries:** SnAP N-heterocycle synthesis, reductive aminations, and standardized couplings.
- **Explicitly Acknowledged Limitations / Failure Modes:**
  - **Electronic & Side-Reaction Failures:** Electron-rich aldehydes exhibit **slow imine formation**, and alkyl aldehydes suffer **competitive enamine formation**, driving lower isolated yields despite high final purity.
  - **Rigid Capsule Topology:** Introducing novel transformations requires physically re-engineering capsule compartments and solid-phase workup trains rather than software reprogramming alone.

### 1.2 PROTAC / bRo5 Automated Capsule Assembly (*Digital Discovery*, 2023)
- **Citation:** Samuele Bordi, Tuo Jiang, Anna Konopka, Guillaume Coin, Paula L. Nichols, and Benedikt M. Wanner, *"Capsule-based automated synthesis for the efficient assembly of PROTAC-like molecules"*, **Digital Discovery** (2023).
- **DOI:** `10.1039/D3DD00027C`
- **Quantitative Benchmarks:**
  - **Isolated Yields:** **57–92%** on a **0.1 mmol** scale across CRBN and VHL E3-ligase partial PROTACs coupled to amine/carbonyl POI fragments (amide coupling & reductive amination).
  - **Console Run Times:** **3–12 hours** per run.
  - **Crude Purity:** **>90%** directly off-console using buffered SCX + supported-carbonate capsules (no flash/prep HPLC needed unless >95% purity is required).
- **Explicitly Acknowledged Unmet Technical Problem (GOLD FOR ML):**
  - **PROTAC Active Ester (`PROTAC-AE`) Instability:** Key active-ester PROTAC intermediates are **"tedious and capricious to synthesize"** and suffer **poor shelf-life / low storage stability — half-lives of only a few weeks even when stored at −20 °C or in a desiccator**, creating a severe commercial kit-inventory and spoilage bottleneck.

### 1.3 Capsule-Based Suzuki–Miyaura Cross-Couplings (*Organic Letters*, 2023/2024)
- **Citation:** Guillaume Coin, Tuo Jiang, Samuele Bordi, Paula L. Nichols, Jeffrey W. Bode, and Benedikt M. Wanner, *"Automated, Capsule-Based Suzuki–Miyaura Cross Couplings"*, **Organic Letters** (Epub Apr 2023; Issue 2024).
- **DOI:** `10.1021/acs.orglett.3c01057`
- **Quantitative Benchmarks:**
  - **Scope:** **>50** cross-coupling products across aryl bromides, aryl chlorides, and boronic acids (including late-stage drug functionalization).
  - **Yields:** **35–99%** depending on substrate class/complexity.
  - **Run Times & Workup:** Up to **12 hours** for less-reactive aryl chlorides; integrated silica-bound **palladium scavengers** remove residual Pd automatically.
- **Acknowledged Constraints:** Fixed capsule protocols face solubility/mass-transfer bottlenecks and extended run times on deactivated aryl chlorides.

### 1.4 Safe Automated Organic Azides & Click Chemistry (*J. Org. Chem.* & *Org. Lett.*, 2024)
- **Citations:**
  1. Tuo Jiang, Guillaume Coin, Samuele Bordi, Paula L. Nichols, Jeffrey W. Bode, and Benedikt M. Wanner, *"Automated Synthesis for the Safe Production of Organic Azides from Primary Amines"*, **J. Org. Chem.** (2024), DOI: `10.1021/acs.joc.4c00603`.
  2. Tuo Jiang, Guillaume Coin, Samuele Bordi, Paula L. Nichols, Jeffrey W. Bode, and Benedikt M. Wanner, *"Capsules for Automated Azide–Alkyne Click Reactions"*, **Org. Lett.** (2024), DOI: `10.1021/acs.orglett.4c03258`.
- **Quantitative Benchmarks:** Isolated yields typically **50% to >90%**; purities **≥90% to >95%**; avoids manual handling of explosive organic azide intermediates.
- **Explicitly Acknowledged Bottleneck:** In **telescoped multi-step sequences** (azide generation → CuAAC click), **incomplete conversion in cartridge 1 directly propagates impurities** and depresses yield in cartridge 2 unless intermediate scavenging is tightly tuned.

### 1.5 Automated & Parallel 96-Well Amide Synthesis (*Eur. J. Org. Chem.*, 2025)
- **Citation:** Tuo Jiang, Guillaume Coin, Samuele Bordi, Paula L. Nichols, Jeffrey W. Bode, and Benedikt M. Wanner, *"Automated and Parallel Amide Synthesis"*, **European Journal of Organic Chemistry** (2025).
- **DOI:** `10.1002/ejoc.202401258`
- **Key Technical Shift:** Miniaturizes capsule automation into **96-well plate kits** with autonomous reaction, workup, and microplate isolation after manual acid/amine addition.
- **Acknowledged Trade-off:** Standardized generalized conditions prioritize throughput over per-substrate optimization, leading to **diminished conversions on sterically hindered or strongly electron-deficient amines**.

---

## 2. eMolecules `eXplore` Chemical Space & Cheminformatics Publications

### 2.1 `eXplore` Drug-Discovery Relevance Paper (*ACS Med. Chem. Lett.*, 2023)
- **Citation:** Alexander Neumann, **Lester Marrison** (eMolecules), and Raphael Klein (BioSolveIT), *"Relevance of the Trillion-Sized Chemical Space 'eXplore' as a Source for Drug Discovery"*, **ACS Medicinal Chemistry Letters**, 2023, 14(4), 466–472.
- **DOI:** `10.1021/acsmedchemlett.3c00021`
- **Exact Quantitative Metrics:**
  - **Space Size (2023 release):** **2.8 trillion ($2.8 \times 10^{12}$)** virtual products (subsequently expanded to 8T+ and 60T+ with Synple-eXplore).
  - **Reaction Rules:** Built from **47 robust, well-established medicinal chemistry reactions** over commercial eMolecules building blocks.
  - **FDA-Approved Drug Coverage:** Using `FTrees`, `SpaceLight`, and `SpaceMACS`, `eXplore` retrieved proximal chemical analogs for **~1/3 (~33%) of all investigated FDA-approved drugs**.
- **Explicitly Acknowledged Limitations:**
  - **Computational Intractability for Naive Screening:** Standard enumerated screening/docking fails at trillion scale; requires specialized synthon-graph algorithms (`FTrees`/`SpaceMACS`/`SpaceGrow`).
  - **Physicochemical Clustering & Synthetic Blind Spots:** Combinatorial spaces cluster in narrow physicochemical regions (risking aggregators/promiscuous binders) and systematically under-represent macrocycles, complex natural products, and intricate stereocenters outside the 47 reactions.

### 2.2 Head-to-Head Diversity Benchmark: `eXplore` vs. Enamine `REAL Space` (*JCIM*, Aug 2025)
- **Citation:** Alexander Neumann and Raphael Klein (BioSolveIT), *"A Benchmark Set of Bioactive Molecules for Diversity Analysis of Compound Libraries and Combinatorial Chemical Spaces"*, **J. Chem. Inf. Model.**, Aug 20, 2025, 65(17), 9097–9124.
- **DOI:** `10.1021/acs.jcim.5c00719`
- **Benchmark Design:** Three ChEMBL-derived bioactive reference sets spanning orders of magnitude:
  - **Set L:** 379,000 molecules
  - **Set M:** 25,000 molecules
  - **Set S:** 3,000 molecules (broad topological/physicochemical coverage used for combinatorial space benchmarking)
- **Key Result:** Across `FTrees`, `SpaceLight`, and `SpaceMACS`, **`eXplore` and Enamine `REAL Space` co-lead**, both vastly outperforming enumerated libraries in high-similarity analog count and unique scaffold retrieval.

### 2.3 Craig A. James (eMolecules CTO) Open-Cheminformatics Publications
- **Open Babel:** Noel M. O'Boyle, Michael Banck, **Craig A. James** (eMolecules), Chris Morley, Tim Vandermeersch, and Geoffrey R. Hutchison, *"Open Babel: An open chemical toolbox"*, **Journal of Cheminformatics**, 2011, 3:33.
- **Blue Obelisk:** Noel M. O'Boyle, Rajarshi Guha, Egon L. Willighagen, ..., **Craig A. James**, et al., *"Open Data, Open Source and Open Standards in chemistry: The Blue Obelisk five years on"*, **Journal of Cheminformatics**, 2011, 3:37.
- **OpenSMILES Specification:** Community standard (`opensmiles.org`) authored/stewarded by Craig James; underpins modern SMILES parsers across cheminformatics and ML pipelines.
- **Retrosynthesis Benchmark Usage:** eMolecules stock lists are a standard terminal-node benchmark in CASP frameworks such as **AiZynthFinder** and **PaRoutes** (*Digital Discovery*) alongside Enamine and ZINC.

---

## 3. Compound Management, DMSO Physics & Acoustic Dispensing Benchmarks (Specs / Frontier Domain)

> **Conference Signal (Specs / eMolecules at SLAS):**  
> - **David Hayes** (*Specs, an eMolecules Company*), SLAS Conference presentation (*Physical Lab Moves: Challenges and Best Practices* track): ***"Case Study: Modernizing a Legacy Neat Collection"*** — highlights the real operational friction of migrating legacy dry-powder/neat libraries into modern automated tube/DMSO workflows.  
> - Frontier Scientific (acquired 2022) and Specs Compound Handling (acquired 2023) formally unified under the **eMolecules** brand in **March 2025**, exhibiting jointly at SLAS 2024–2025.

### Quantitative Compound-Management Failure & Degradation Benchmarks

| Study & Exact Citation / DOI | Cohort & Conditions | Exact Quantitative Findings & Failure Rates | Direct ML Implication (Frontier A / B) |
| :--- | :--- | :--- | :--- |
| **Popa-Burke & Russell (2014)**<br>*"Compound Precipitation in High-Concentration DMSO Solutions"*, *J. Biomol. Screen.* 19(9):1302–1308<br>DOI: `10.1177/1087057114541146` | Multi-collection visual/acoustic precipitation audit (GSK) | • **15.17%** precipitation in 100 mM Tox set<br>• **4.76%** precipitation in 100 mM fragment set<br>• **3.45%** precipitation in 40 mM fragment set ($n=7,137$)<br>• **3.11%** precipitation in 10 mM diversity set ($n=38,360$)<br>• **Initial purity** is a dominant statistical predictor of downstream stability/precipitation; many compounds crash out immediately from metastable supersaturation. | Precipitation is **far more frequent and disruptive than chemical degradation**; predicts pre-plating failure directly from structure + concentration + initial QC purity. |
| **Kozikowski et al. (2003)**<br>*"The Effect of Freeze/Thaw Cycles on the Stability of Compounds in DMSO"*, *J. Biomol. Screen.* 8(2):210–215<br>DOI: `10.1177/1087057103252618` | 320 diverse P&G compounds at 20 mM DMSO, 25 freeze-thaw cycles with ambient exposure; HPLC-MS/ELSD | • Cumulative loss progresses roughly **~3–4% per freeze-thaw cycle** under ambient exposure.<br>• Controls stored at RT or 4 °C under argon without freeze-thaw cycling showed significantly less loss. | Freeze-thaw cycle count + ambient exposure time are primary survival-model covariates for tube-level remaining-concentration prediction. |
| **Cheng et al. (2003)**<br>*"Studies on Repository Compound Stability in DMSO under Various Conditions"*, *J. Biomol. Screen.* 8(3):292–304<br>DOI: `10.1177/1087057103008003007` | 10 mM DMSO repository solutions under varying H2O, O2, container, and freeze-thaw regimes | • **No significant loss after 11 freeze-thaw cycles** when thawed under **dry nitrogen**.<br>• Confirms **atmospheric water absorption** (not thermal cycling alone) is the primary destabilizer. | Isolates **DMSO hydration state (% H2O)** as the causal physical variable; around **33 wt% H2O (1:2 DMSO:H2O molar ratio)**, ice-I-like hydrogen-bonded lattices form and crash lipophilic solutes out of solution. |
| **Waybright, Britt & McCloud (2009)**<br>*"Overcoming Problems of Compound Storage in DMSO: Solvent and Process Alternatives"*, *J. Biomol. Screen.* 14(6):708–715<br>DOI: `10.1177/1087057109335670` | Solvent & process stability benchmarks for HTS repositories | • Quantifies hygroscopic water uptake, precipitation, and degradation across DMSO vs. alternative storage protocols; reinforces dry-inert storage and concentration caps. | Benchmarks operational mitigation thresholds for Newark DE & Zoetermeer NL repositories. |
| **Ellson et al. (2005)**<br>*"In situ DMSO hydration measurements of HTS compound libraries"*, *Comb. Chem. High Throughput Screen.* 8(6):489–498<br>DOI: `10.2174/1386207054867382` | Labcyte Echo acoustic impedance sensing across HTS DMSO libraries | • Acoustic pulse-echo transit time/impedance directly measures **in situ %DMSO / %H2O hydration** and liquid height non-invasively per well before dispensing. | Provides the exact **physics-informed telemetry feature** (acoustic %DMSO + meniscus height) to pair with molecular GNNs for pre-dispense failure prediction. |
| **Olechno, Shieh & Ellson (2006)**<br>*"Improving IC50 Results with Acoustic Droplet Ejection"*, *JALA* 11(4):240–246<br>DOI: `10.1016/j.jala.2006.06.007` | Acoustic droplet ejection (Echo) vs. tip-based serial aqueous dilution | • Eliminates tip-adsorption and serial aqueous precipitation artifacts, **but** particulates/micro-precipitates inside DMSO source wells scatter/absorb acoustic beams, causing dead wells, zero-volume transfers, and assay false negatives/positives. | Defines the exact acoustic dispense-failure target variable for `Specs` / `Frontier` plate-formatting ML. |

---

## 4. High-Signal Unmet Technical Problems (Actionable for Cycle 2 ML Blueprints & Experiments)

1. **PROTAC Active-Ester (`PROTAC-AE`) Shelf-Life Collapse (`10.1039/D3DD00027C`):** Synple Chem explicitly notes PROTAC-AE capsule intermediates decay within **weeks even at −20 °C**. An ML shelf-life/hydrolysis stability + linker-solubility predictor directly addresses Synple's hardest commercial PROTAC bottleneck (feeds `@frontier_ml_architect` **Frontier C**).
2. **Telescoped Multi-Cartridge Impurity Propagation (`10.1021/acs.joc.4c00603`, `10.1021/acs.orglett.4c03258`) & Electronic/Steric Yield Drops (`10.1039/D1SC01048D`, `10.1002/ejoc.202401258`):** Fixed-protocol capsules and 96-well amide kits fail silently on electron-rich/alkyl aldehydes (enamine side reactions), hindered/electron-deficient amines, and deactivated aryl chlorides. Predicting conversion *before* burning a capsule—and detecting co-eluting side products from raw LC-MS/NMR traces—solves real lab waste (feeds **Frontier B**).
3. **DMSO Precipitation & Acoustic Failure (`10.1177/1087057114541146`, `10.1177/1087057103252618`, `10.2174/1386207054867382`):** With **3.11%–15.17%** baseline precipitation rates, **~3–4% loss/freeze-thaw cycle** under ambient air, and the **33 wt% H2O DMSO lattice trap**, combining molecular graphs with acoustic %DMSO telemetry and freeze-thaw history can predict tube precipitation and Echo dispense failures before plating (feeds **Frontier A**).
4. **Trillion-Space Navigation & Physicochemical Clustering (`10.1021/acsmedchemlett.3c00021`, `10.1021/acs.jcim.5c00719`):** `eXplore` (2.8T–60T+) covers ~1/3 of FDA drugs via 47 reactions, yet BioSolveIT/eMolecules acknowledge naive enumeration is intractable and combinatorial products cluster in aggregation-prone physicochemical zones without FTO patent-distance awareness (feeds **Frontier E**).
