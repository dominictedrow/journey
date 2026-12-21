# eMolecules Pure-ML Interactive Playground

All scripts run strictly inside the **`emolecules` conda environment** (`AGENTS.md`) using real cached public datasets in `experiments/data/` (15,000 real `eMolecules` `2026-12-01` structures, 1,987 ChEMBL bioactive ligands across 8 targets, 262 ChEMBL FDA-approved drugs, AqSolDB, Zenodo 4767511 DMSO precipitation, Perera Suzuki HTE, and Bradley Open Melting Point).

## 1-Click Run Everything (6:00 AM Quickstart)
```powershell
.\playground\run_all_demos.ps1
```
This runs `exp11` (Bradley Melting Point CQR), `exp12` (15k-BB Hazmat/Warhead + Green-Solvent Hansen audit), the unified 6-engine sandbox, and all 4 standalone stakeholder demos in ~90 seconds total.

## Individual Interactive Demos

| Script | Target Stakeholder | What You Can Play With | Command |
| :--- | :--- | :--- | :--- |
| [emolecules_ml_sandbox.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/emolecules_ml_sandbox.py) | All Stakeholders | Type **any SMILES** (or `random` to sample a real eMolecules BB) to run all 6 engines live | `conda run -n emolecules python playground/emolecules_ml_sandbox.py` |
| [demo1_capsurv_and_greencapsule.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/demo1_capsurv_and_greencapsule.py) | Dr. Lester Marrison & Dr. Benedikt Wanner | Synple SPE/catalyst collision detection, automated `B001->A011/F001->B011` Boc rescue, and EPA DCM / EU REACH DMF green-solvent drop-ins | `conda run -n emolecules python playground/demo1_capsurv_and_greencapsule.py --demo` |
| [demo2_plateshield_96well_simulator.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/demo2_plateshield_96well_simulator.py) | Dr. Lester Marrison & CMS Ops | 96-well SAR plate collapse simulator under correlated UA/CN shocks + live SMARTS-preserving Tier-1 US/EU backup-synthon rescues | `conda run -n emolecules python playground/demo2_plateshield_96well_simulator.py --demo` |
| [demo3_chemchaff_and_retroreach.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/demo3_chemchaff_and_retroreach.py) | Dr. Niko Gubernator & Gorden Cheng | Live 8-target ChEMBL SAR deanonymization attack vs. `ChemChaff-DP` decoy shield + `RetroReach` benign FDA-drug Boc-camouflage unmasking | `conda run -n emolecules python playground/demo3_chemchaff_and_retroreach.py --demo` |
| [demo4_cryomeniscus_and_fto_explorer.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/demo4_cryomeniscus_and_fto_explorer.py) | Specs/Frontier CMS & AI-Biotechs | Joint FTO patent-distance (`<0.5 ms`) + Echo-safe (`ESOL logS >= -4`) + high-QED Thompson-Sampling Synple library generation | `conda run -n emolecules python playground/demo4_cryomeniscus_and_fto_explorer.py --demo` |
| [demo5_saltform_shelfdecay_and_arbitrage.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/demo5_saltform_shelfdecay_and_arbitrage.py) | Lester Marrison & Avista Ops | `SaltForm` counterion recommender + `ShelfDecay` PROTAC-AE/hydrolysis half-life triage + `SynthonArbitrage` Tier-1+Synple vs. Tier-4 savings | `conda run -n emolecules python playground/demo5_saltform_shelfdecay_and_arbitrage.py --demo` |
| [decision_matrix_cli.py](file:///c:/Users/blazi/AI_projects/emolecules/playground/decision_matrix_cli.py) | Dom (Founder) | Filter & rank all **26 verified Pure-ML blueprints** (`#1`–`#26`) by focus, MVP build horizon (`weekend`/`30d`/`90d`), and target executive | `conda run -n emolecules python playground/decision_matrix_cli.py --demo` |
