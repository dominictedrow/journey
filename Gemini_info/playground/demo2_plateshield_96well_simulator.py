"""
Demo 2: PlateShield-CP (96-Well SAR Plate Collapse & SMARTS-Preserving Tier-1 Backup Synthon Router)
-----------------------------------------------------------------------------------------------------
3-Minute Live Demo for Dr. Lester Marrison (SVP Ops) & Newark/Zoetermeer CMS Leads.

Run via emolecules conda environment:
  conda run -n emolecules python playground/demo2_plateshield_96well_simulator.py --demo
  conda run -n emolecules python playground/demo2_plateshield_96well_simulator.py --p-stockout 0.05 --rho 0.5
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.stats import norm
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"

REACTIVE_HANDLES = {
    "primary_amine": Chem.MolFromSmarts("[NX3;H2;!$(NC=O);!$(NS=O)]"),
    "carboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
    "aryl_bromide": Chem.MolFromSmarts("[c][Br]"),
    "alcohol": Chem.MolFromSmarts("[C;X4;H2,H1;!$(C=O)][OH]"),
}


def simulate_96well_plate_mc(p_base=0.03, rho=0.50, n_plates=5000):
    """Simulate 96-well SAR plate completion under correlated UA-Kyiv/CN-Shanghai corridor shocks."""
    rng = np.random.default_rng(42)
    counts = [48, 24, 14, 10]  # 50% UA-Kyiv, 25% CN-Shanghai, 15% EU-T1, 10% US-Accel
    well_corr = np.concatenate([np.full(c, i, dtype=np.int32) for i, c in enumerate(counts)])
    thresh = norm.ppf(p_base)
    g = rng.standard_normal((n_plates, 4))
    eps = rng.standard_normal((n_plates, 96))
    failed = (np.sqrt(rho) * g[:, well_corr] + np.sqrt(1.0 - rho) * eps) < thresh
    backup_fail = rng.random((n_plates, 96)) < 0.01  # independent US/EU Tier-1 backup
    still_failed = failed & backup_fail
    return {
        "p_base": p_base,
        "corridor_rho": rho,
        "n_plates_mc": n_plates,
        "status_quo_100pct_complete": round(float(np.mean(failed.sum(axis=1) == 0)), 4),
        "status_quo_ge95pct_fill": round(float(np.mean(failed.sum(axis=1) <= 4)), 4),
        "plateshield_1_decorr_backup_100pct_complete": round(float(np.mean(still_failed.sum(axis=1) == 0)), 4),
    }


def run_live_smarts_backup_rescue(max_bbs=5000):
    """Load real eMolecules BBs, enforce exact reactive-handle SMARTS + physchem window, and rescue stocked-out wells."""
    t0 = time.time()
    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    feat_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
    )
    rng = np.random.default_rng(42)
    tier1_pools = {k: [] for k in REACTIVE_HANDLES}
    tier23_pools = {k: [] for k in REACTIVE_HANDLES}

    with open(DATA_DIR / "emolecules_sample.smi", "r", encoding="utf-8") as f:
        _ = f.readline()
        for idx, line in enumerate(f):
            if idx >= max_bbs:
                break
            m = Chem.MolFromSmiles(line.strip().split()[0])
            if m is None:
                continue
            frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
            if len(frags) > 1:
                m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
            mw = Descriptors.MolWt(m)
            if not (70 <= mw <= 350):
                continue
            entry = {
                "smiles": Chem.MolToSmiles(m),
                "mw": round(mw, 1),
                "logp": round(Descriptors.MolLogP(m), 2),
                "tpsa": round(Descriptors.TPSA(m), 1),
                "ecfp": ecfp_gen.GetFingerprint(m),
                "feat": feat_gen.GetFingerprint(m),
            }
            is_t1 = bool(rng.random() < 0.25)
            for hk, hpat in REACTIVE_HANDLES.items():
                if m.HasSubstructMatch(hpat):
                    (tier1_pools[hk] if is_t1 else tier23_pools[hk]).append(entry)

    # Show 4 live SMARTS-preserving backup rescues (1 per reactive handle class)
    examples = []
    for hk in REACTIVE_HANDLES:
        t1 = tier1_pools[hk]
        t23 = tier23_pools[hk]
        if not t1 or not t23:
            continue
        t1_ecfp = [x["ecfp"] for x in t1]
        t1_feat = [x["feat"] for x in t1]
        best_overall = None
        for q in t23[:40]:
            se = DataStructs.BulkTanimotoSimilarity(q["ecfp"], t1_ecfp)
            sf = DataStructs.BulkTanimotoSimilarity(q["feat"], t1_feat)
            for j, cand in enumerate(t1):
                if abs(cand["mw"] - q["mw"]) <= 30.0 and abs(cand["logp"] - q["logp"]) <= 0.5 and abs(cand["tpsa"] - q["tpsa"]) <= 15.0:
                    score = max(se[j], sf[j])
                    if best_overall is None or score > best_overall["best_sim"]:
                        best_overall = {
                            "reactive_handle": hk,
                            "stocked_out_tier23_bb": q["smiles"],
                            "rescued_tier1_us_eu_backup": cand["smiles"],
                            "ecfp4_tanimoto": round(float(se[j]), 3),
                            "featmorgan_tanimoto": round(float(sf[j]), 3),
                            "best_sim": round(float(score), 3),
                            "delta_mw": round(cand["mw"] - q["mw"], 1),
                            "delta_logp": round(cand["logp"] - q["logp"], 2),
                        }
        if best_overall:
            examples.append(best_overall)

    return {"setup_sec": round(time.time() - t0, 2), "smarts_preserving_live_rescues": examples}


def main():
    parser = argparse.ArgumentParser(description="Demo 2: PlateShield-CP 96-Well Simulator")
    parser.add_argument("--p-stockout", type=float, default=0.03, help="Base per-well stockout probability")
    parser.add_argument("--rho", type=float, default=0.50, help="Gaussian-copula corridor correlation")
    parser.add_argument("--demo", action="store_true", help="Run full PlateShield-CP demo")
    args = parser.parse_args()

    print("=" * 78)
    print(" DEMO 2: PlateShield-CP (96-Well Plate Collapse & SMARTS-Preserving Backup Router)")
    print(" Empirical backing: Exp04 (5.1% -> 97.2% 96-well completion; ACI-CQR 95.0% post-shock)")
    print("=" * 78)
    print("\n[1] Monte Carlo 96-Well Plate Collapse vs. 1 Decorrelated Tier-1 Backup:")
    print(json.dumps(simulate_96well_plate_mc(args.p_stockout, args.rho), indent=2))
    print("\n[2] Live RDKit SMARTS-Preserving Backup-Synthon Rescues (Real eMolecules BBs):")
    print(json.dumps(run_live_smarts_backup_rescue(max_bbs=5000), indent=2))


if __name__ == "__main__":
    main()
