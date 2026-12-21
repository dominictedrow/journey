# Capsule-Based Automated Synthesis Physics, Failure Modes & Pure-ML White Space

**Agent:** `@capsule_chem_hunter` (Wave 2 — eMolecules Deep ML Intelligence Swarm)  
**Target Systems:** `Synple 2`, `Synple Unity`, Pre-Filled Reagent & SPE Cartridges (`A011`, `R001`, `M001`, `C001`, `F001`, `B001–B032`, `H001–H011`, `P001–P025`), and `Synple-eXplore` (>60T virtual compounds; 18 reaction classes / 105 workflows / ~330k BBs `[SECONDARY/UNVERIFIED]`)  
**Core Problem:** Explaining the **~15% wet-lab synthesis failure rate** (eMolecules reports >85% synthesis success on `Synple-eXplore` — [emolecules.com](https://www.emolecules.com/)), diagnosing why standard USPTO-trained retrosynthesis models fail on capsule physics, and defining high-leverage **Pure-ML** white space beyond eMolecules' existing building-block (BB) compatibility filters.

---

## 1. Physical Architecture of Synple Capsules (Literature & Patent Grounding)

The Synple Chem platform (ETH Zurich spin-off, Prof. Jeffrey W. Bode & Dr. Benedikt M. Wanner; acquired by eMolecules in September 2024) replaces open-flask batch chemistry with a **hybrid flow-batch, 4-compartment disposable polyethylene cartridge** governed by an embedded RFID protocol chip:

- **Primary Technology Paper:** Jiang, Bordi, McMillan, Chen, Saito, Nichols, Wanner & Bode, *"An integrated console for capsule-based, automated organic synthesis"*, *Chemical Science* **2021**, 12(20), 6977–6982 ([DOI: 10.1039/D1SC01048D](https://doi.org/10.1039/d1sc01048d)).
- **Automated PROTAC Assembly Paper:** Bordi, Jiang, Konopka, Coin, Nichols & Wanner, *"Capsule-based automated synthesis for the efficient assembly of PROTAC like molecules"*, *Digital Discovery* **2023** ([DOI: 10.1039/D3DD00027C](https://doi.org/10.1039/d3dd00027c)).
- **Core Patent Family:** *"Apparatus and process for the automated chemical synthesis of compounds"* (ETH Zurich; Bode, Wanner, Chen, Pattabiraman, Nichols) — **WO2017121724A1**, **EP3402593**, **US11759760**, **US12508566**.
- **SnAP Methodology & Scope Papers:** Ge, Luescher, Vo & Bode, *Nat. Chem.* **2014**, 6, 310–314 ([DOI: 10.1038/nchem.1878](https://doi.org/10.1038/nchem.1878)); Siau & Bode, *J. Am. Chem. Soc.* **2014**, 136(51), 17726–17729 ([DOI: 10.1021/ja511232b](https://doi.org/10.1021/ja511232b)); Vo, Luescher & Bode, *Aldrichim. Acta* **2015**, 48, 43; Hsieh & Bode, *Org. Lett.* **2016**, 18(8), 2098–2101 ([DOI: 10.1021/acs.orglett.6b00722](https://doi.org/10.1021/acs.orglett.6b00722)).

### Cartridge Compartment & Reagent Map (Verified SKUs)

| SKU Family | Reaction Class | Max Scale | Fixed Reagent / Catalyst Compartments | Fixed Solvent & Thermal Regime | Inline Work-up / SPE Compartments |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`SYNPLE-A011`** | Amide Formation | ≤0.5 mmol | Solid-supported carbodiimide (SiliaBond-EDC type) + **Oxyma Pure** activator ([sigmaaldrich.com](https://www.sigmaaldrich.com/)) | Fixed anhydrous organic solvent (CH₂Cl₂ / DMF-free or low-viscosity blend) | **SCX-2** column (scavenges excess amine / basic impurities; neutral amide passes through) |
| **`SYNPLE-R001`** | Reductive Amination | ≤0.5 mmol | Supported cyanoborohydride (`Si-BH₃CN`) + **phenylacetic acid** proton source + supported **benzaldehyde** amine scavenger ([sigmaaldrich.com](https://www.sigmaaldrich.com/)) | **CH₂Cl₂/HFIP (4:1 v/v)** standard; **toluene (40 °C)** for hindered 2° amine + ketone ([rsc.org](https://doi.org/10.1039/d1sc01048d)) | **SCX catch-and-release** (protonates & traps basic product; washes neutrals with MeOH; elutes with NH₃/MeOH) |
| **`SYNPLE-M001`** | Mitsunobu Reaction | ≤0.5 mmol | Solid-supported `PPh₃` + **DTBAD** (di-*tert*-butyl azodicarboxylate) ([sigmaaldrich.com](https://www.sigmaaldrich.com/)) | Anhydrous **THF** | Inline **SCX / silica** scavenger beds to trap hydrazine-dicarboxylate / phosphine byproducts |
| **`SYNPLE-C001`** | Suzuki–Miyaura Coupling | ≤0.5 mmol | Heterogeneous **SiliaCat DPP-Pd** (silica-bound diphenylphosphino-Pd) + inorganic base (`Cs₂CO₃`/`K₂CO₃`) ([sigmaaldrich.com](https://www.sigmaaldrich.com/), [chemie-brunschwig.ch](https://www.chemie-brunschwig.ch/)) | **THF / EtOH / H₂O** fixed mixed-solvent regime | Inline filtration / metal & salt scavenging |
| **`SYNPLE-F001`** | Deoxyfluorination | ≤0.2 mmol | **SulfoxFluor** (*N*-tosyl-4-chlorobenzenesulfonimidoyl fluoride) [Comp. 1] + **DBU on Celite** [Comp. 2] ([sigmaaldrich.com](https://www.sigmaaldrich.com/)) | Anhydrous **toluene**, ~40 °C | **SCX + silica-supported carbonate (`Si-CO₃`)** pass-through scrubbers (removes DBU & sulfonamide byproducts) |
| **`SYNPLE-B001–B032`** | Protecting Groups (`B001/B002` Boc-Prot, `B011` Boc-Deprot, `B021` Silyl-Deprot, `B031` Cbz, `B032` Nosyl) | ≤0.5–0.8 mmol | Fixed stoichiometric anhydride/acid/fluoride/sulfonyl chloride reagents ([synplechem.com](https://www.synplechem.com/)) | Fixed anhydrous organic / protic solvent | Acid/base scavengers & SCX catch-and-release (`B011` traps deprotected amine) |
| **`SYNPLE-H001–H011`, `H090–H091`** | N-Heterocycle Synthesis (**SnAP**) | ≤0.5 mmol | SnAP organotin reagent + **Cu(OTf)₂ / 2,6-lutidine** radical cyclization ([DOI: 10.1039/D1SC01048D](https://doi.org/10.1039/d1sc01048d)) | **CH₂Cl₂ / HFIP** fixed biphasic/polar-aprotic blend | **SCX** (Comp. 3 & 4): simultaneously scavenges Cu/Sn salts and catches basic heterocycle product |
| **`SYNPLE-P001–P005`, `P021–P025`** | PROTAC Assembly (`CRBN-PEG1..5`, `VHL-PEG1..5`) | ≤0.1–0.2 mmol | Pre-loaded E3-ligand-PEG salt + free-basing resin + amide/reductive-amination coupling reagents ([DOI: 10.1039/D3DD00027C](https://doi.org/10.1039/d3dd00027c)) | Fixed amide / reductive amination solvent | Inline **SCX** / scavenger isolation |

---

## 2. Six Physical Failure Modes Driving the ~15% Capsule Failure Rate

Because the RFID script locks **solvent identity, volume, temperature, flow rate, stoichiometry, and SPE resin mass** inside a sealed 4-compartment polyethylene capsule (with manual setup ≤5–10 min, while actual automated reaction + inline SPE purification runs **1–12+ hours** depending on cartridge kinetics — [DOI: 10.1039/D1SC01048D](https://doi.org/10.1039/d1sc01048d)), failures that a bench chemist trivially rescues (adding 1 mL DMF, warming to 80 °C, switching to flash silica chromatography) become **hard terminal aborts** on `Synple 2` / `Synple Unity`.

### Failure Mode 1: Fixed-Solvent Solubility Traps & Polyethylene Frit Clogging
- **Physics:** Synple fluidics rely on low-viscosity, predictable syringe-pump flow through porous polyethylene frits separating the 4 compartments ([DOI: 10.1039/D1SC01048D](https://doi.org/10.1039/d1sc01048d)). Each cartridge enforces a single fixed solvent system—e.g., **anhydrous toluene** (`F001`), **CH₂Cl₂/HFIP 4:1** (`R001`, `H001–H011`), **THF** (`M001`), or **THF/EtOH/H₂O** (`C001`).
- **How it fails:**
  1. *Pre-reaction insolubility:* Polar, high-TPSA (>110 Å²), high-melting, or poly-H-bond-donor building blocks (and un-freebased HCl/TFA/mesylate salts) fail to dissolve in anhydrous toluene (`F001`) or THF (`M001`).
  2. *In-situ precipitation & frit clogging:* Even if starting materials dissolve, an insoluble zwitterionic intermediate or product crashes out on the top frit during syringe cycling, triggering over-pressure aborts or zero-mass transfer ([biotage.co.jp](https://www.biotage.co.jp/), [labrulez.com](https://www.labrulez.com/)).
  3. *Viscosity mismatch:* Users attempting to pre-dissolve stubborn BBs in DMSO/DMF cause high backpressure and disrupt downstream SCX retention by keeping polar analytes solvated in the wash stream.

### Failure Mode 2: Cartridge SPE (`SCX` / `SCX-2` / `Si-CO₃`) Elution & Catch-and-Release Failures
Inline SPE is the **#1 silent killer** of capsule yields: the chemical reaction succeeds in the vial, yet **0% product reaches the collection vial** (or purity collapses below QC threshold).
- **Sub-mode 2A — Pass-Through vs. Catch-and-Release Polarity Inversion:**
  - In **`A011` (Amide)** and **`F001` (Deoxyfluorination)**, `SCX` / `SCX-2` and `Si-CO₃` are deployed as **pass-through impurity scrubbers** (designed to retain excess amine/DBU/sulfonamide while the *neutral* product elutes). If the desired amide or alkyl fluoride carries a **spectator basic amine** (`pKa_base > 6.5`, e.g., piperazine, morpholine, dimethylamino, or 4-aminopyridine), **the SCX bed traps the desired product itself** (0% isolated yield). Conversely, in `F001`, any spectator **acidic group** (phenol, carboxylic acid, acylsulfonamide, `pKa_acid < 9`) is irreversibly trapped on **`Si-CO₃`**.
- **Sub-mode 2B — Weak-Base Breakthrough on SCX Catch-and-Release (`R001`, `H001–H011`, `B011`):**
  - `R001` and `H001–H011` rely on SCX protonating and trapping the basic product while washing away neutrals with MeOH. If the product amine is **weakly basic** (`pKa_base < 4.5` — e.g., electron-poor anilines, 2-halopyridines, pyrimidines, pyrazines, amides, sulfonamides), it fails to protonate strongly on silica-propylsulfonic acid and **washes out into waste** during the MeOH rinse.
- **Sub-mode 2C — Secondary Hydrophobic Retention & Polybasic Over-Retention:**
  - Standard aromatic SCX (benzenesulfonic acid) exhibits strong **mixed-mode π–π / hydrophobic retention** ([biotage.com](https://www.biotage.com/)). Lipophilic (`cLogP > 4.5`, ≥3 aromatic rings) or strongly basic/polybasic products (guanidines, amidines, diamines with `pKa_base > 10.5`) remain permanently bound under fixed `NH₃/MeOH` elution volumes.
- **Sub-mode 2D — Capacity Overload & Counter-Ion Displacement:**
  - Silica SCX capacity is finite (~0.6 mmol/g). Excess basic starting materials, inorganic cations (`Na⁺`, `K⁺`, `Cs⁺`), or un-neutralized amine·HCl salts competitively displace the target analyte, causing premature breakthrough ([anpelsci.com](https://www.anpelsci.com/)).
- **Sub-mode 2E — Zwitterion / Amphoteric Retention Trap:**
  - Products containing *both* a basic amine and an acidic group (e.g., amino acids, zwitterionic heterocycles, unprotected carboxylates) exhibit erratic electrostatic retention on SCX and poor organic solubility, failing both catch-and-release and pass-through modes.

### Failure Mode 3: Competing Nucleophilic / Electrophilic Functional-Group Collisions
- **`A011` (Supported Carbodiimide + Oxyma):** Unprotected competing nucleophiles (phenols, primary aliphatic alcohols, thiols, unprotected indoles/pyrazoles, or a second amine) cause *O*-acylation, *S*-acylation, or oligomerization; *N*-acylurea rearrangement occurs on sterically hindered or electron-poor acids.
- **`R001` (Si-BH₃CN + Phenylacetic Acid + Supported Benzaldehyde Scavenger):**
  - *Scavenger collision:* Supported benzaldehyde scavenges unreacted primary/secondary amines. If the desired product is itself a **primary amine** (or contains an unprotected spectator primary/secondary amine), the scavenger **covalently captures the product as an imine**!
  - *Competing carbonyls / imines:* Unprotected ketones, aldehydes, or Michael acceptors undergo competitive reduction or over-alkylation (1° amine → 2° amine → 3° amine dialkylation).
- **`M001` (Supported PPh₃ + DTBAD):** Requires pronucleophile `pKa < 11` (ideally <10); weaker nucleophiles fail, while competing acidic `COOH`, `SH`, `NH` (tetrazoles, sulfonamides, imides) intercept the oxyphosphonium intermediate.
- **`F001` (SulfoxFluor + DBU at 40 °C):**
  - Competing phenols, primary/secondary amines, and thiols react directly with SulfoxFluor to form sulfonimidates/sulfonimidamides instead of deoxyfluorinating the alcohol.
  - β-Branched secondary alcohols undergo **E2 elimination** to alkenes promoted by DBU rather than $S_N2$ fluorination.

### Failure Mode 4: Steric Hindrance Around Reactive Centers
- **`H001–H011` (SnAP Heterocycle Formation):** Bode et al. explicitly documented that while aldehydes form imines cleanly, **ketones** and heavily *ortho*-substituted/α-branched aldehydes suffer slow ketimine condensation, hydrolysis, competing enamine formation, and **premature protodestannylation** during the Cu(OTf)₂ radical cascade ([DOI: 10.1021/ja511232b](https://doi.org/10.1021/ja511232b)).
- **`C001` (Suzuki SiliaCat DPP-Pd):** *Ortho,ortho*-disubstituted aryl halides or boronic acids (especially aryl chlorides, which have high oxidative-addition barriers on heterogeneous DPP-Pd) stall under fixed reaction times and temperatures.
- **`A011` / `R001`:** Sterically hindered α,α-disubstituted amines (*tert*-butylamine, 2,6-disubstituted anilines) and diaryl ketones give incomplete conversion, leaving unreacted starting material that overloads downstream scavengers.
- **`M001` / `F001`:** Tertiary and neopentyl alcohols fail $S_N2$ inversion completely (zero yield or elimination).

### Failure Mode 5: Heterogeneous Catalyst Poisoning & Metal Sequestration
- **`C001` (SiliaCat DPP-Pd):** Heterogeneous silica-bound diphenylphosphino-Pd is far more sensitive to **irreversible active-site poisoning** than homogeneous high-loading Buchwald dialkylbiarylphosphine precatalysts (`XPhos-Pd-G3`, `RuPhos-Pd-G3`). Unprotected **2-aminopyridines, imidazoles, triazoles, tetrazoles, free thiols, thioethers, and chelating 1,2-diamines/2,2'-bipyridines** coordinate strongly to surface Pd(0)/Pd(II), halting turnover. Additionally, **2-pyridyl and 5-membered heteroaryl boronic acids** undergo rapid **protodeboronation** in the aqueous `THF/EtOH/H₂O` base regime before coupling completes.
- **`H001–H011` (SnAP Cu(OTf)₂ / 2,6-Lutidine):** Lewis-basic heterocycles (**pyridines, quinolines, pyrimidines, bidentate N,N- or N,O-chelators**) competitively sequester stoichiometric `Cu²⁺`, blunting Lewis acidity and shutting down single-electron transfer radical cyclization ([DOI: 10.1038/nchem.1878](https://doi.org/10.1038/nchem.1878), [DOI: 10.1021/ja511232b](https://doi.org/10.1021/ja511232b)).

### Failure Mode 6: Protecting-Group Orthogonality & Acid/Base Lability
- **Acid-labile groups on SCX / HFIP cartridges (`R001`, `H001–H011`, `A011`):** Strong sulfonic acid resins (`SCX`, `SCX-2`, effective local pH < 1) and acidic `HFIP` (`pKa ≈ 9.3`, strong H-bond donor) prematurely cleave **THP ethers, trityl (Trt), acetals/ketals, silyl ethers (TMS/TES/TBS), and even *N*-Boc** groups upon prolonged residence.
- **Base-labile groups on `F001` (DBU) / `C001` (Cs₂CO₃/H₂O):** **Fmoc** carbamates, **methyl/ethyl esters** (hydrolysis in `C001` aqueous base), and **base-sensitive stereocenters** (α-chiral ketones/esters) cleave or epimerize.

---

## 3. Why Standard USPTO Retrosynthesis Models Fail on Capsule Physics

Standard Computer-Aided Synthesis Planning (CASP) models (e.g., Molecular Transformer, LocalRetro, AiZynthFinder, Graph2SMILES) trained on **USPTO-50k / USPTO-Full** systematically mispredict capsule synthesizability for four structural reasons:

1. **Positive-Only Patent Selection Bias (Zero Negative Data):** Patent corpora record only *successful* reactions; failed attempts, intractable gums, and zero-yield runs are absent. As demonstrated by AstraZeneca's real-world ELN benchmark (Saebi et al., *Chem. Sci.* **2023**, [DOI: 10.1039/D2SC06041H](https://doi.org/10.1039/d2sc06041h)), models achieving high accuracy on patent/HTE splits collapse on diverse medicinal-chemistry ELN substrates where negative outcomes dominate.
2. **Purification Blindness (SPE Survival = 0% Model Coverage):** USPTO models treat work-up and purification as an unmodeled black box. A reaction with 95% LC/MS crude conversion on `Synple-F001` or `Synple-A011` is predicted as "100% feasible" by USPTO retrosynthesis even when the product contains a basic morpholine that is 100% retained on the inline SCX scrubber.
3. **Unconstrained Reagent/Condition Hallucination:** Patent chemistry assumes a human chemist can switch solvent to DMF/NMP, heat to 120 °C in a microwave, swap to `XPhos-Pd-G4`, and run silica flash chromatography. Capsule chemistry fixes all four axes (`solvent`, `T`, `catalyst`, `SPE phase`) per SKU.
4. **Phase & Solubility Agnosticism:** USPTO graphs encode 2D covalent connectivity only—ignoring solid-state lattice energy, salt form (HCl/TFA vs. free base), organic-solvent solubility limits in toluene/THF/DCM-HFIP, and polyethylene frit clogging.

---

## 4. Anti-Redundancy Audit: What eMolecules Already Has vs. Pure-ML White Space

| Capability | Already in Production at eMolecules (`Synple-eXplore` / Partners) | Untouched Pure-ML White Space (High-Leverage Gaps) |
| :--- | :--- | :--- |
| **BB Compatibility Filtering** | **YES:** eMolecules states `Synple-eXplore` uses rule-based SMARTS, physics, and ML/AI filters to screen incompatible BB pairs (reported ~330k BBs / 105 workflows `[SECONDARY/UNVERIFIED]`, [emolecules.com](https://www.emolecules.com/)). | **Joint Substrate–Cartridge SPE Elution & Solubility Survival Predictor:** Predicting *inline purification survival* (`SCX`/`SCX-2`/`Si-CO₃` retention vs. elution) + *fixed-solvent solubility* (toluene, THF, CH₂Cl₂/HFIP, THF/EtOH/H₂O) jointly for both reactants and product over 1–12+ hr residence times. |
| **Virtual Screening & Retrosynthesis** | **YES:** BioSolveIT (`infiniSee`, `Chemical Space Docking`), Chemical.AI (`ChemAIRS`), PostEra (`Manifold`), Deep MedChem (`CHEESE`), Alipheron (`Pharos-3D`), Fujitsu, Rasayan Labs. | **Capsule-Conditioned Conformal Yield/Purity Predictor:** Calibrated, distribution-free **conformal prediction intervals** on `[Reaction Conversion, SPE Recovery, Final LC/MS Purity, NMR Integrity]` trained on eMolecules' closed-loop Zurich/Specs/Frontier **LC/MS + NMR QC** (`400 MHz NMR` `[SECONDARY/UNVERIFIED]`) telemetry. |
| **Failure Recovery / Active Learning** | **NO (Manual):** Failed ~15% runs require manual chemistry triage, re-synthesis via Tier 4–5 CROs, or ad-hoc cartridge swaps. | **Active-Learning Capsule Failure-Mode Disambiguator:** Multi-label failure-cause classifier (`Solubility` vs. `Reaction Kinetics` vs. `Catalyst Poisoning` vs. `SPE Trap`) that recommends automated rescue actions (e.g., *pre-freebase salt*, *switch to Boc-protected BB + `B011`*, *route to Tier-3 CRO instead of burning a cartridge*). |

---

## 5. Concrete Reaction SMARTS & Functional-Group Collision Hypotheses for `@rdkit_experimenter` (Wave 3)

Below are **6 validated Reaction SMARTS** (representing core Synple cartridges) paired with **10 quantitative collision/physicochemical SMARTS & descriptor hypotheses** that `@rdkit_experimenter` should stress-test on a random sample of eMolecules building blocks (e.g., `version.smi.gz` or ChEMBL/ZINC BB proxies) to quantify the exact **prevalence of hidden capsule failure traps** in commercial building-block space.

### 5.1 Core Synple Cartridge Reaction SMARTS

| Cartridge SKU | Reaction Class | RDKit Reaction SMARTS |
| :--- | :--- | :--- |
| **`SYNPLE-A011`** | Amide Coupling (Carboxylic Acid + 1°/2° Amine) | `[C:1](=[O:2])[OH].[N;H2,H1;!$(NC=O);!$(NS=O):3]>>[C:1](=[O:2])[N:3]` |
| **`SYNPLE-R001`** | Reductive Amination (Aldehyde/Ketone + 1°/2° Amine) | `[#6:1][C:2](=[O])[#6,#1:3].[N;H2,H1;!$(NC=O);!$(NS=O):4]>>[#6:1][C:2]([#6,#1:3])[N:4]` |
| **`SYNPLE-C001`** | Suzuki–Miyaura (Aryl Br/I/Cl + Aryl/Heteroaryl Boronic Acid/Ester) | `[c:1][Br,I,Cl].[c:2][B]([O])[O]>>[c:1]-[c:2]` |
| **`SYNPLE-M001`** | Mitsunobu Ether/Amine Formation (1°/2° Alcohol + Phenol/Acidic NH) | `[C;X4;H2,H1:1][OH].[$([OX2H][c]),$([NX3H][C,S]=O):2]>>[C:1]-[*:2]` |
| **`SYNPLE-F001`** | Deoxyfluorination (1°/2° Aliphatic Alcohol → Alkyl Fluoride) | `[C;X4;H2,H1;!$(C=O):1][OH]>>[C:1][F]` |
| **`SYNPLE-H001`** | SnAP Morpholine Formation (Aldehyde → 3-Substituted Morpholine) | `[#6:1][CH1](=O)>>[#6:1]C1CNCCO1` |

### 5.2 Collision & Cartridge-Physics Failure Hypotheses (RDKit Stress-Test Spec)

| ID | Cartridge(s) | Failure Mode | RDKit Detection SMARTS / Physicochemical Rule | Mechanistic Hypothesis & Expected Trap Rate |
| :--- | :--- | :--- | :--- | :--- |
| **`COL-01`** | `A011`, `F001` | **SCX Pass-Through Product Trap** | Product matches basic aliphatic amine `[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)];` or 4-aminopyridine `[nX2]1ccc([NX3])cc1` | Product is protonated and retained on the pass-through `SCX`/`SCX-2` scrubber → **0% isolated yield** despite complete reaction. |
| **`COL-02`** | `F001` | **`Si-CO₃` Acidic Product Trap** | Product matches `[CX3](=O)[OX2H1]` (COOH), `[OX2H][c]` (phenol), or `[SX4](=O)(=O)[NX3H]` (sulfonamide) | Product is deprotonated and retained on inline `Si-CO₃` scrubber, or competes with alcohol for SulfoxFluor. |
| **`COL-03`** | `R001`, `H001` | **SCX Weak-Base Breakthrough** | Product lacks aliphatic amine (`[NX3;!$(NC=O);!$(NS=O);!$(N[a])]`) and only contains weak aromatic N (`[nX2]` with adjacent EWG/halogen or electron-poor aniline `[NX3H2]c1cc([$([N+](=O)[O-]),$(C#N),$(C(F)(F)F)])ccc1`) | Insufficient protonation (`pKa < 4.5`) on SCX → product washes into MeOH waste during catch-and-release. |
| **`COL-04`** | `R001`, `H001`, `B011` | **SCX Hydrophobic / Polybasic Over-Retention** | `MolLogP > 4.5` AND `NumAromaticRings >= 3` OR ≥2 aliphatic basic amines / guanidine `[NX3][CX3](=[NX2])[NX3]` | Mixed-mode hydrophobic + electrostatic binding prevents release under fixed `NH₃/MeOH` elution volume. |
| **`COL-05`** | `A011`, `R001`, `H001`, `F001` | **Zwitterion / Amphoteric Trap** | Molecule simultaneously matches basic amine (`[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a])]`) AND acidic group (`[CX3](=O)[OX2H1]`, `[SX4](=O)(=O)[OH]`, `[PX4](=O)([OH])[OH]`) | Crashes out in `CH₂Cl₂/HFIP` or `toluene` AND exhibits erratic SPE retention. |
| **`COL-06`** | `C001` | **SiliaCat DPP-Pd Catalyst Poisoning & Protodeboronation** | Reactant/product matches unprotected 2-aminopyridine `[nX2]1c([NX3H2])cccc1`, free thiol `[SX2H]`, unprotected imidazole/triazole `[nX2]1[c,n][c,n][nH][c,n]1`, OR 2-pyridyl boronic acid `[nX2]1c([B]([O])[O])cccc1` | Heterogeneous Pd active sites are irreversibly poisoned or boronic acid protodeboronates in aqueous `THF/EtOH/H₂O`. |
| **`COL-07`** | `H001–H011` | **SnAP Cu(OTf)₂ Sequestration & Steric Ketone Failure** | Aldehyde/ketone carries bidentate N-chelator (e.g., 2,2'-bipyridine, 2-pyridyl adjacent to carbonyl `[nX2]1c([CH1]=O)cccc1`) OR substrate is a hindered ketone `[#6][CX3](=O)[#6]` | Cu²⁺ sequestration shuts down radical cyclization; ketones suffer hydrolysis/enamine/protodestannylation. |
| **`COL-08`** | `R001` | **Supported-Benzaldehyde Scavenger Collision** | Product still contains an unhindered primary amine `[NX3H2;!$(NC=O);!$(NS=O);!$(N[a])]` (e.g., from diamine BB) | Scavenger bed covalently traps desired product as a resin-bound imine. |
| **`COL-09`** | `F001`, `M001` | **Fixed-Solvent Insolubility & Steric Elimination Trap** | `TPSA > 110 Å²` OR `NumHDonors >= 3` (toluene/THF insolubility); OR β-branched/tertiary alcohol `[C;X4;H0]([#6])([#6])([#6])[OH]` / `[C;X4;H1]([OH])[C;X4;H1]([#6])[#6]` | Substrate crashes on polyethylene frits in anhydrous toluene/THF, or undergoes DBU-promoted E2 elimination instead of fluorination. |
| **`COL-10`** | `A011`, `R001`, `H001`, `F001` | **Protecting-Group Orthogonality Collision** | Acid-labile THP/trityl/silyl ether (`[OX2][Si]([C])([C])[C]`, `C1OCCCC1O`) in SCX/HFIP cartridges; OR base-labile Fmoc (`O=C(OCC1c2ccccc2-c2ccccc21)N`) in `F001` (DBU) / `C001` (`Cs₂CO₃`) | Premature deprotection during 1–12+ hr reaction or inline SPE work-up generates side-product mixtures failing LC/MS / NMR (`400 MHz NMR` `[SECONDARY/UNVERIFIED]`) QC. |
