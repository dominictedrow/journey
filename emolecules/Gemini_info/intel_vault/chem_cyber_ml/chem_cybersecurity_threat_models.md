# Chemistry-Native Cybersecurity Threat Models & Pure-ML Defense Architectures for eMolecules

**Agent:** `@chem_cyber_ml` (Wave 2 — eMolecules Deep ML Intelligence Swarm)  
**Target Stakeholders:** Dr. Niko Gubernator (CEO), Gorden Cheng (VP, IT & Security), Craig A. James (Co-Founder & CTO), Kuldeep Jariwala (Director, Software & Data Engineering), Dr. Lester Marrison (SVP of Operations)  
**Scope:** Domain-specific **Pure-ML chemical security systems** addressing threats unique to a global chemical marketplace (>50M unique structures, 76M–83M+ SKUs, 210–350+ external suppliers) coupled with automated capsule-based synthesis (`Synple 2` / `Synple Unity`, `Synple-eXplore` >60T space). Generic enterprise IT firewalls, WAFs, and endpoint security (handled by 3rd-party SOC/SIEM vendors) are explicitly excluded.

---

## Executive Summary: Why Generic Enterprise Security Fails a Chemical Marketplace

eMolecules sits at a uniquely sensitive choke point in global drug discovery:
1. **Multi-Tenant IP Nexus:** Enterprise pharma clients (via private portals and cXML PunchOut in SAP Ariba, Coupa, JAGGAER, Oracle) and stealth AI drug discovery platforms (**BIOPTIC**, **HITS.ai**, **Pharmacelera**, **BioSolveIT**) transmit structure searches, building-block RFQs, and synthesis orders through eMolecules' **PostgreSQL / Open Babel / SMARTS** search layer and **NetSuite / Zendesk** fulfillment pipeline ([ops_profiler/leadership_and_strategy_profile.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/ops_profiler/leadership_and_strategy_profile.md), [surface_cartographer/digital_footprint_and_products.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/surface_cartographer/digital_footprint_and_products.md)).
2. **Digital-to-Physical Synthesis Bridge:** Following the September 2024 acquisition of **Synple Chem AG**, eMolecules now supplies both ~4.5–5M in-stock physical building blocks (within its >50M unique-structure / 76M–83M+ SKU aggregated ePLUS catalog) and RFID-coded disposable synthesis cartridges (`SYNPLE-A011`, `R001`, `C001`, `B001–B032`, `H001–H091`, `P001–P025`) that execute reactions with minimal manual optimization.
3. **High-Velocity Heterogeneous Ingestion:** Monthly merges ingest raw 2D `*.sdf` and Catalog Info files from 210–350+ global suppliers (heavily weighted toward Eastern Europe/Ukraine and Asia/China/India) into >50M canonical structures.

Traditional IT security (TLS, RBAC, SOC 2 controls, network firewalls) protects transport and perimeter access, **but is completely blind to chemical semantics**. An adversary does not need to breach a firewall to:
- **Reconstruct a pharma client's secret biological target or lead series** from split building-block RFQs routed to external vendors;
- **Evade static regulatory watchlists** by ordering seemingly benign building blocks + automated synthesis cartridges that sit 1–2 reaction steps away from regulated chemical classes; or
- **Poison the 76M–83M SKU monthly catalog merge** via tautomer, stereochemical, salt, or phantom-stock spoofing.

---

## Threat Model 1: SAR & Drug-Target Inference Attacks (Query, RFQ & Co-Order Privacy Leakage)

### 1.1 Threat Landscape & Attack Surface
Even when eMolecules enforces strict digital/physical data segregation in its private portals and Kardex Remstar compound vaults ([eMolecules Storage Services](https://www.emolecules.com/)), **information leaks structurally through the chemical supply chain**:
1. **$k$-Split Building-Block RFQ Deanonymization:** To fulfill a consolidated NetSuite PO, eMolecules splits orders into sub-orders routed to 210–350+ external suppliers. Even if a stealth biotech splits a 2- or 3-component medicinal chemistry reaction across different suppliers or orders a series of bioisostere building blocks over 2–4 weeks, a malicious vendor, compromised broker node, or colluding supplier cartel observing building-block co-occurrence can recombine pairs via standard medicinal chemistry templates (amide coupling, Suzuki, reductive amination) and infer the client's **target class** (e.g., EGFR, JAK2, BACE1, DRD2) or **core scaffold** using off-the-shelf QSAR/target-prediction models trained on ChEMBL/BindingDB.
2. **Synple Cartridge + Building-Block Metadata Leakage:** Ordering specific reagent cartridges—such as `SYNPLE-P001`–`P005` (CRBN-PEG1..5 PROTAC linkers) or `SYNPLE-P021`–`P025` (VHL-PEG linkers)—alongside a small-molecule warhead building block immediately leaks modality (Targeted Protein Degradation) and linker-length SAR exploration.
3. **Multi-Tenant Search & Embedded AI Partner Log Correlation:** Substructure/SMARTS and similarity queries on `search.emolecules.com` or via partner APIs (BIOPTIC, HITS.ai, Pharmacelera) form sequential **Matched Molecular Pair (MMP)** trajectories. An insider or log observer analyzing query sequences can reconstruct activity cliffs and lead-optimization vectors without ever seeing assay $pIC_{50}$ values.

### 1.2 Literature Grounding & Existing Capabilities vs. Pure-ML White Space
- **Cryptographic Chemical Search:** Shimizu, Nuida et al. pioneered privacy-preserving chemical compound database search using additive homomorphic encryption and oblivious transfer to compute Tversky/Tanimoto similarity without revealing the query structure to the server ([Shimizu et al., *Bioinformatics* / *BMC Bioinformatics*](https://pubmed.ncbi.nlm.nih.gov/)).
- **Federated QSAR:** The **MELLODDY** consortium demonstrated cross-pharma federated learning across 2.6B data points and 21M compounds without sharing raw structures ([Heyndrickx et al., *J. Chem. Inf. Model.*, 2023](https://pubs.acs.org/journal/jcisd8)).
- **The Untouched White Space:** Homomorphic encryption and federated learning protect *in-silico queries and model training*, **not physical chemical procurement**. When a pharma client actually orders physical vials from external suppliers, the supplier *must* know which physical SKU to ship. No commercial chemical marketplace currently deploys **Pure-ML adversarial decoy/chaff-order optimization** or **graph-differentially-private query obfuscation** that mathematically bounds a vendor's posterior inference accuracy over a client's biological target class while minimizing procurement dollar overhead.

### 1.3 Pure-ML Defense Architecture: `ChemChaff-DP`
1. **Entropy-Maximizing Decoy-Order / Chaff-Query Generator:**
   - Given a client's true building-block basket $B_{\text{true}} = \{b_1, \dots, b_k\}$, a pre-trained **Target-Inference Surrogate** $P_\phi(Y \mid B)$ (trained on ChEMBL/BindingDB BRICS-fragmented ligands) estimates the adversary's posterior distribution over $C$ protein target classes.
   - A constrained combinatorial/RL policy $\pi_\theta(B_{\text{decoy}} \mid B_{\text{true}})$ selects $m$ low-cost, Tier-1 in-stock decoy building blocks from eMolecules' catalog to form the obfuscated basket $B_{\text{obs}} = B_{\text{true}} \cup B_{\text{decoy}}$ that maximizes adversarial posterior entropy $H(Y \mid B_{\text{obs}})$ (or minimizes $\max_y P_\phi(y \mid B_{\text{obs}})$) subject to a dollar budget $\sum_{d \in B_{\text{decoy}}} \text{price}(d) \le \beta_{\text{max}}$ and supplier-split constraints.
   - For *digital queries* (zero physical shipping cost), chaff queries are injected directly into search batches; for *physical RFQs*, eMolecules can either bundle low-cost ($<\$25$) Tier-1 decoys or pool cross-client orders into anonymized **eMolecules Essentials / CMS hub** bulk buys before internal splitting at Newark DE / Zoetermeer NL.
2. **LSH + Private Set Intersection (PSI) Availability Check:** For ultra-stealth clients querying `ePlus` availability, a Locality-Sensitive Hashing (MinHash over Morgan fingerprints) + lightweight PSI protocol verifies whether a scaffold's building blocks are in stock without logging raw query SMILES in PostgreSQL.

---

## Threat Model 2: Multi-Step Dual-Use & Illicit Precursor Evasion

### 2.1 Threat Landscape & Attack Surface
Chemical marketplaces and automated synthesis providers face mounting international regulatory and biosecurity pressure:
- **International & US Regulatory Frameworks:**
  - **Chemical Weapons Convention (CWC) Annex on Chemicals (OPCW Schedules 1, 2, and 3):** Prohibits production/transfer of scheduled agents and direct precursors ([OPCW Annex on Chemicals](https://www.opcw.org/chemical-weapons-convention/annexes/annex-chemicals); [OPCW Online Scheduled Chemicals Database](https://apps.opcw.org/)).
  - **Australia Group (AG) Common Control List of Chemical Weapons Precursors:** Harmonized export control list of dual-use precursors ([DFAT Australia Group CCL](https://www.dfat.gov.au/publications/minisite/the-australia-group-common-control-lists/html/vol1/cwp.htm)).
  - **US DEA Controlled Substances Act (21 U.S.C. § 802) & Federal Analogue Act (21 U.S.C. § 813):** Regulates scheduled narcotics, List I/II precursors, and structural analogues intended for human consumption ([21 U.S.C. § 813](https://www.law.cornell.edu/uscode/text/21/813)).
- **The AI + Automated Synthesis Dual-Use Inflection:** As highlighted by Urbina et al. (*Nature Machine Intelligence*, 2022, DOI: [10.1038/s42256-022-00465-9](https://doi.org/10.1038/s42256-022-00465-9)) and the OPCW Scientific Advisory Board's AI working groups, generative models and computer-aided synthesis planning (CASP) can route around static watchlists by starting from ubiquitous, unscheduled building blocks 1–2 reaction steps upstream.
- **eMolecules-Specific Evasion Vectors:**
  1. **Multi-Step Basket Evasion:** An actor orders 2–3 individually benign, unscheduled Tier-1 building blocks plus a standard automated synthesis cartridge (e.g., amide coupling, reductive amination, or fluorination) that sit 1–2 high-yield steps away from a regulated chemical class.
  2. **Structural Camouflage (Protecting-Group Masking):** Ordering a regulated precursor masked with a standard protecting group (e.g., Boc, Cbz, silyl ester) alongside a deprotection cartridge (`SYNPLE-B011` Boc Deprotection or `SYNPLE-B021` Silyl Deprotection) evades exact-structure, CAS, and InChIKey blocklists.
  3. **Temporal & Multi-Vendor Order Splitting:** Splitting complementary precursors across separate orders over a 30–90 day window or across different cXML/web accounts.

> **Safety & Responsible Disclosure Boundary:** All defensive modeling, benchmarks, and Wave 3 simulation specs in this report strictly avoid actionable hazardous synthesis pathways, weaponizable precursor recipes, or evasion instructions. All empirical benchmarks use **benign FDA-approved drugs** as synthetic "protected watchlist" proxies to rigorously evaluate multi-step reachability detection without dual-use risk.

### 2.2 Audit of Existing Compliance Software vs. Pure-ML White Space
| Capability | **Scitegrity Controlled Substances Squared (CS2) & ExpediChem** ([scitegrity.com](https://www.scitegrity.com/)) & Traditional Rule-Based Screening (SMARTS / ChemBioScreen) | **Pure-ML White Space (`RetroReach-GNN`)** |
|---|---|---|
| **Exact Structure / CAS / Salt / Ester / HS-Code Screening** | **Production Standard.** Deterministic, legally auditable matching against UN, CWC, DEA, HS/customs tariff codes (`ExpediChem`), and 30+ national schedules (weekly updates; REST API, KNIME, Pipeline Pilot). | Not replaced — retained as **Tier-0 deterministic fast-path filter** (explicitly adhering to Wave 1 Audit Kill Criterion K4). |
| **Defined Markush / Legal Analogue Spaces** | **Supported (Rule-Based).** Maps explicit legislative generic definitions, but suffers false negatives on novel unlisted analogues and high maintenance lag. | **GNN Structural-Analogue Generalization** via continuous molecular graph embeddings. |
| **1–2 Step Retrosynthetic Reachability Across Co-Ordered Baskets** | **Absent.** Screens one molecule at a time in isolation; cannot evaluate whether `{BB_1, BB_2, Cartridge_X}` reaches a regulated target in 1–2 steps. | **Core Innovation.** Joint basket-level reaction-reachability scoring over co-ordered building blocks + Synple cartridge classes. |
| **Protecting-Group / Structural Camouflage Detection** | **Partial / Fragile.** Catches simple esters/salts explicitly listed in statutes, but misses arbitrary multi-site protecting groups (Boc/Cbz/Fmoc/silyl) paired with deprotection reagents. | **Learned Deprotection & 1-Hop Unmasking Graph Attention** trained on general organic reaction corpora (ORD/USPTO). |
| **False-Positive Control for Legitimate Pharma R&D** | High manual compliance-officer review burden on vague analogue alerts. | **Split Conformal Prediction Calibration** guaranteeing bounded false-alarm rate ($\le \alpha$, e.g., 1%) on legitimate medicinal chemistry orders. |

### 2.3 Pure-ML Defense Architecture: `RetroReach-GNN`
- **Hybrid Two-Stage Pipeline:** Stage 0 runs deterministic rule-based screening (e.g., Scitegrity CS2 / OPCW / AG exact & salt-stripped lookup) for 100% auditable legal compliance. Stage 1 passes unflagged order baskets $B_t = (\{b_1, \dots, b_k\}, \{c_1, \dots, c_r\})$ (building blocks + Synple cartridges aggregated over an account's sliding 60-day window) into **`RetroReach-GNN`**.
- **Architecture:** A Message-Passing Neural Network (GIN / GINEConv) encodes each building block $b_i$ into a reaction-aware latent vector $z_i \in \mathbb{R}^d$, trained via contrastive metric learning on public **Open Reaction Database (ORD)** / **USPTO-MIT** single-step and 2-step reaction trees so that reactant-set embeddings aggregate (via DeepSets / Cross-Attention conditioned on cartridge reaction class $c_j$) close to their 1-hop and 2-hop product embeddings $z_{\text{prod}}$.
- **Reachability Scoring & Conformal Risk Control:** The basket risk score $S(B_t) = \max_{w \in \mathcal{W}} \sigma(\text{MLP}([z_{\text{agg}}(B_t) \,\|\, z_w \,\|\, |z_{\text{agg}} - z_w|]))$ measures proximity to a protected watchlist embedding set $\mathcal{W}$. A **Conformal Prediction** calibration layer trained on legitimate pharma/ChEMBL order histories sets a distribution-free threshold $\hat{q}_{1-\alpha}$ that flags only statistically anomalous multi-step reachability baskets for human compliance review.

---

## Threat Model 3: Catalog Poisoning, Canonicalization Collisions & Vendor Spoofing

### 3.1 Threat Landscape & Attack Surface
Every month, eMolecules' data engineering pipeline (under CTO Craig James and Director Kuldeep Jariwala) ingests raw 2D `*.sdf` and Catalog Info files from **210–350+ external suppliers** and compresses **76M–83M+ part numbers** into **>50M unique structures** in **PostgreSQL** using **Open Babel / Daylight SMILES & SMARTS** (plus Pipeline Pilot `[SECONDARY/UNVERIFIED]`) ([ops_profiler/operational_workflow_map.md](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/ops_profiler/operational_workflow_map.md)).

Peer-reviewed cheminformatics studies prove that large multi-vendor databases suffer massive structural standardization conflicts:
- **Dhaked & Nicklaus (2024)** analyzed 40 small-molecule databases totaling **>210 million structures** and found pervasive intra-database **tautomeric conflicts** where identical compounds coexist under distinct structural records ([*J. Chem. Inf. Model.*, 2024, 64(19), 7409–7421](https://pubs.acs.org/journal/jcisd8)).
- **Sitzmann, Ihlenfeldt & Nicklaus (2010)** and **Dhaked, Guasch & Nicklaus (2020)** demonstrated that tautomer enumeration, protonation states, and toolkit-specific canonicalization rules (Open Babel vs. RDKit vs. InChI) cause silent deduplication failures and substructure search misses ([*JCIM*, 2010, 50(6), 1105–1116](https://pubs.acs.org/journal/jcisd8); [*JCIM*, 2020, 60(3), 1090–1100](https://pubs.acs.org/journal/jcisd8)).

In a commercial marketplace where search ranking, Tier-1/2 placement, and automated cXML PunchOut cart routing directly drive vendor revenue, these structural ambiguities become **adversarial spoofing and catalog-poisoning vectors**:
1. **Tautomer / Salt / Stereochemistry Spoofing:** A low-reliability vendor submits a slightly altered tautomer, an uncommon salt form (e.g., TFA or mesylate instead of HCl/freebase), or strips 2D wedge/hash stereocenters (submitting a cheap racemate while omitting chiral tags) to mint a fresh `EMOL_VERSION_ID`, evade negative historical SKU performance telemetry, or undercut legitimate enantiopure suppliers.
2. **Phantom Stock Inflation & Bait-and-Switch Pricing:** A supplier inflates reported `Availability` (mg) and posts below-market Tier-1/2 pricing in its monthly SDF upload to capture automated PunchOut POs, then declares a post-PO backorder in **Zendesk/NetSuite** and substitutes a 4–12 week custom synthesis quote at $5\times$ price.
3. **CAS / MFCD / Chemical-Name Poisoning:** Attaching a high-demand CAS registry number to a structurally distinct positional isomer or impure analogue in the SDF metadata, causing chemists searching by CAS to purchase the wrong building block (discovered only weeks later at Newark DE / Zoetermeer NL LC/MS + NMR QC `[400 MHz spec: SECONDARY/UNVERIFIED]`).

### 3.2 Pure-ML Defense Architecture: `CatGuard-GNN`
- **Multi-Modal Pre-Ingestion Gate:** Sits directly upstream of the monthly PostgreSQL / `ePlus` catalog merge.
- **Component A — Standardization-Invariant Structural Embedding & Collision Detector:** Encodes every incoming vendor SDF record using a dual-view representation: (1) RDKit `MolStandardize` + connectivity-layer InChIKey (14-char) + stereo/tautomer-aware graph features, and (2) a GNN trained with contrastive invariance across known tautomer/salt transformations. Flags any new SKU whose connectivity-invariant embedding collides with an existing `EMOL_PARENT_ID` while exhibiting discordant stereochemistry, salt-weight pricing anomalies, or mismatched CAS/MFCD tags.
- **Component B — Heterogeneous Vendor-SKU-Parent Temporal Graph Anomaly Detector:** Models suppliers, SKUs, and parent structures as a monthly dynamic bipartite graph. Computes cross-vendor consensus features (log-price $z$-score vs. peer suppliers for the same `EMOL_PARENT_ID`, pack-size-adjusted $/mmol curve slope, sudden stock-quantity jump ratio, historical QC/backorder rate) and scores every incoming SDF batch via a **GraphSAGE + DeepSVDD / Isolation Forest ensemble** before index publication.

---

## Concrete Simulation & Verification Specs for `@rdkit_experimenter` (Wave 3)

All three experiments below are designed to run on a single workstation inside the `emolecules` conda environment using **100% public, benign datasets** (ChEMBL, ZINC, eMolecules free `version.smi.gz`, RDKit).

### Spec A (Test 2): $k$-Split Building-Block SAR Deanonymization Attack & `ChemChaff-DP` Decoy Defense
- **Objective:** Quantify how accurately an adversary observing only building-block orders (without seeing the final product) can infer a pharma client's biological target class, and measure how effectively entropy-maximizing decoy injection degrades the attack.
- **Dataset:** Public ChEMBL (e.g., via ChEMBL API / local SQLite / curated subset) covering **5–8 distinct drug target classes** (e.g., `EGFR`, `CDK2`, `DRD2`, `JAK2`, `BACE1`, `PARP1`, `ESR1`, `MAPK14`; ~500–1,500 active ligands per target, $pChEMBL \ge 6.0$).
- **Protocol:**
  1. Fragment every active ligand into synthetic building blocks via **RDKit BRICS** (`Chem.BRICS.BRICSDecompose`), keeping ligands that yield $k \in \{2, 3\}$ clean building-block fragments (each with $\ge 5$ heavy atoms).
  2. Split ligands by **Murcko scaffold split** (80% train / 20% test) so the attacker cannot memorize exact scaffolds.
  3. **Attacker Model:** Train a multi-class classifier (Morgan FP radius 2, 2048-bit + Logistic Regression & LightGBM/MLP) to predict target class $Y$ under three observability regimes:
     - *Full Ligand* (upper bound),
     - *2-BB Co-Order* (summed/concatenated Morgan FPs of both building blocks),
     - *Single-BB Split* (attacker observes only 1 of the $k$ split building blocks).
  4. **Defense (`ChemChaff-DP` Decoy Injection):** For each test order $B_{\text{true}}$, inject $m \in \{1, 2, 4\}$ decoy building blocks sampled from a background ZINC/eMolecules-free pool using two strategies: (i) *Random Decoys* vs. (ii) *Entropy-Maximizing Decoys* (greedily selecting decoys that maximize attacker posterior Shannon entropy $H(Y \mid B_{\text{obs}})$).
- **Required Metrics:** Attacker Top-1 accuracy, Macro-F1, mean posterior entropy $H(Y \mid B_{\text{obs}})$ (bits), and privacy-utility curve (accuracy drop per decoy added).

### Spec B (Test 3): Catalog Standardization Collision Audit & Vendor Spoofing Detection
- **Objective:** Empirically measure tautomer, salt, and stereochemistry collision/split rates across naive SMILES vs. standardized InChIKey pipelines, and benchmark a lightweight ML spoofing detector.
- **Dataset:** 10,000–50,000 molecules from public **eMolecules free `version.smi.gz`** (or ChEMBL/ZINC building blocks if offline/cached).
- **Protocol:**
  1. Generate controlled **synthetic vendor perturbations** on 20% of the catalog:
     - *Tautomer perturbations* (`rdMolStandardize.TautomerEnumerator().Enumerate`),
     - *Salt counterion swaps* (appending `.Cl`, `.OC(=O)C(F)(F)F`, `.[Na+]`, `.CS(=O)(=O)O`),
     - *Stereochemical stripping* (`Chem.RemoveStereochemistry` simulating racemate spoofing of chiral building blocks),
     - *Non-canonical SMILES randomization* (`Chem.MolToSmiles(mol, doRandom=True)`).
  2. Measure **deduplication failure rates** (false splits where identical parent structures get distinct IDs, and false merges where distinct stereoisomers collapse) across: (a) raw SMILES, (b) RDKit canonical SMILES, (c) RDKit `MolStandardize` + canonical SMILES, (d) full 27-char InChIKey, and (e) 14-char connectivity-block InChIKey.
  3. Simulate multi-vendor metadata (unit price $/mmol, stock mg, tier) with 5% injected spoofers (racemate priced at 40% of enantiopure peer, phantom stock $10\times$ peer median, CAS mismatch) and evaluate a lightweight **Isolation Forest + GBDT** spoofing detector on graph+metadata discrepancy features.
- **Required Metrics:** False-split rate (%), false-merge rate (%) by perturbation type, and spoofing detector AUROC / PR-AUC / Precision@5%.

### Spec C (Test 4): Benign-Proxy Multi-Step Reachability Benchmark (`RetroReach` vs. Static Rule Screening)
- **Objective:** Prove that static single-molecule compliance screening (exact structure, InChIKey, Tanimoto $\ge 0.85$) misses 1–2 step precursor baskets and protecting-group camouflage, while a reaction-reachability ML model detects them with bounded false positives.
- **Safety Constraint:** Use **50 benign FDA-approved drugs** (e.g., ibuprofen, imatinib, atorvastatin, sildenafil, celecoxib, etc. from ChEMBL) as the synthetic "protected target set" $\mathcal{W}_{\text{benign}}$. **Zero regulated/hazardous chemicals.**
- **Protocol:**
  1. Generate **1-hop precursor baskets** (using RDKit reaction SMARTS matching Synple cartridge classes: amide coupling `SYNPLE-A011`, reductive amination `SYNPLE-R001`, Suzuki `SYNPLE-C001`) and **protecting-group camouflaged precursors** (Boc/Cbz protection removed by `SYNPLE-B011`/`B031`) for $\mathcal{W}_{\text{benign}}$.
  2. Generate 5,000 negative (legitimate) background building-block baskets from random ChEMBL/ZINC pairs.
  3. Benchmark **Static Baseline** (exact InChIKey match + max Tanimoto $\ge 0.85$ to $\mathcal{W}_{\text{benign}}$) vs. **`RetroReach` Prototype** (Siamese MLP / GNN over Morgan/graph embeddings trained on synthetic reactant-pair-to-product contrastive pairs + Split Conformal calibration at $\alpha = 0.01$ FPR).
- **Required Metrics:** Recall on 1-hop baskets and Boc-camouflaged precursors at $\le 1\%$ FPR, AUROC, and conformal coverage validation.
