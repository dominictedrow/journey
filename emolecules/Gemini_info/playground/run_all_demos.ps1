<#
.SYNOPSIS
    One-click runner for Cycle 3 remaining empirical benchmarks (exp11, exp12)
    and all 7 interactive eMolecules Pure-ML Playground Demos & Decision Matrix.
    Strictly uses the `emolecules` conda environment per AGENTS.md.
#>
$ErrorActionPreference = "Stop"

Write-Host "=== [1/9] Running Experiment 11: Solid-State Oil/Gum vs. Crystal Melting Point CQR ===" -ForegroundColor Cyan
conda run -n emolecules python experiments/exp11_solid_state_oil_vs_crystal/run_exp11.py

Write-Host "`n=== [2/9] Running Experiment 12: Warehouse Hazmat, Warheads & Green-Solvent Hansen Audit ===" -ForegroundColor Cyan
conda run -n emolecules python experiments/exp12_hazmat_warhead_and_green_solvent/run_exp12.py

Write-Host "`n=== [3/9] Running Unified 6-Engine ML Sandbox (--demo) ===" -ForegroundColor Green
conda run -n emolecules python playground/emolecules_ml_sandbox.py --demo

Write-Host "`n=== [4/9] Running Demo 1: 27-SKU CapSurv-GNN + GreenCapsule-ML ===" -ForegroundColor Green
conda run -n emolecules python playground/demo1_capsurv_and_greencapsule.py --demo

Write-Host "`n=== [5/9] Running Demo 2: PlateShield-CP 96-Well Simulator ===" -ForegroundColor Green
conda run -n emolecules python playground/demo2_plateshield_96well_simulator.py --demo

Write-Host "`n=== [6/9] Running Demo 3: ChemChaff-DP + RetroReach Benign Proxy ===" -ForegroundColor Green
conda run -n emolecules python playground/demo3_chemchaff_and_retroreach.py --demo

Write-Host "`n=== [7/9] Running Demo 4: CryoMeniscus + FTO-SynFlowNet Explorer ===" -ForegroundColor Green
conda run -n emolecules python playground/demo4_cryomeniscus_and_fto_explorer.py --demo

Write-Host "`n=== [8/9] Running Demo 5: SaltForm + ShelfDecay + SynthonArbitrage ===" -ForegroundColor Green
conda run -n emolecules python playground/demo5_saltform_shelfdecay_and_arbitrage.py --demo

Write-Host "`n=== [9/9] Running 26-Blueprint Executive Decision Matrix CLI ===" -ForegroundColor Yellow
conda run -n emolecules python playground/decision_matrix_cli.py --demo

Write-Host "`n=== ALL BENCHMARKS AND PLAYGROUND DEMOS COMPLETE ===" -ForegroundColor Yellow
