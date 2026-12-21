# eMolecules Flagship Pure-ML Starter Kits (`starter_kits/`)

Three modular, production-grade `--train` / `--eval` / `--predict` templates with `joblib` checkpointing, strict Bemis-Murcko scaffold splits, and real cached public datasets (`experiments/data/`). Strictly invoke via the **`emolecules` conda environment** (`AGENTS.md`).

## Quickstart Commands

### Kit 1 — `CapSurv-GNN` + `Synple-Conformal-QC` + `GreenCapsule-ML` (Bundle 1)
Trains Murcko-split AqSolDB Split-CQR solubility + Perera Suzuki HTE CQR yield models, loads all 27 Synple SKUs from `complete_synple_smarts_library.json`, and recommends EPA DCM / EU REACH DMF green-solvent drop-ins:
```powershell
conda run -n emolecules python starter_kits/kit1_capsurv_greencapsule_train.py --train --eval
conda run -n emolecules python starter_kits/kit1_capsurv_greencapsule_train.py --predict "NCCc1ccc(CO)cc1"
```

### Kit 2 — `PlateShield-CP` + Online `ACI-CQR` (Bundle 2)
Builds a SMARTS-partitioned Tier-1 US/EU backup-synthon index over real eMolecules BBs + trains a LightGBM 95th-percentile lead-time model with online Adaptive Conformal Inference (`ACI-CQR`) state:
```powershell
conda run -n emolecules python starter_kits/kit2_plateshield_aci_train.py --train --eval
conda run -n emolecules python starter_kits/kit2_plateshield_aci_train.py --predict "NCCc1ccc(Cl)cc1"
```

### Kit 3 — `ChemChaff-DP` + `RetroReach` Benign Proxy (Bundle 4)
Trains a Murcko-split 8-target ChEMBL BRICS attacker surrogate for entropy-maximizing decoy injection + calibrates the `RetroReach` Split Conformal gate ($\alpha=0.01$ FPR) on 50 strictly benign FDA-approved drugs:
```powershell
conda run -n emolecules python starter_kits/kit3_chemchaff_retroreach_train.py --train --eval
conda run -n emolecules python starter_kits/kit3_chemchaff_retroreach_train.py --predict "NCCc1ccccc1,O=C(O)c1ccc(F)cc1"
```

## Upgrading to GPU GNNs (Single RTX 3060 / 4070 / 4090)
Each starter kit isolates featurization (`featurize_mol`) and conformal calibration (`q_sol`, `q_yld`, `q_rr`, `aci_window`) from the base estimator so you can swap `LGBMRegressor` / `LogisticRegression` directly for a **Chemprop v2 D-MPNN** or **PyTorch Geometric GINEConv** encoder while keeping 100% of the Split-CQR / ACI-CQR / 27-SKU SMARTS pipeline intact.
