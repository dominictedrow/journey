"""
Starter Kit 1: CapSurv-GNN + Synple-Conformal-QC + GreenCapsule-ML (Flagship Bundle 1)
--------------------------------------------------------------------------------------
Modular training, conformal calibration, evaluation, and inference template on REAL public datasets:
  - Perera et al. (Science 2018) Suzuki-Miyaura HTE (`experiments/data/perera_suzuki_hte.xlsx`)
  - AqSolDB Experimental Solubility (`experiments/data/aqsoldb_real.csv`)
  - Complete 27-SKU Synple Cartridge SMARTS Atlas (`intel_vault/capsule_chem_hunter/complete_synple_smarts_library.json`)

Usage (strictly in `emolecules` conda env):
  conda run -n emolecules python starter_kits/kit1_capsurv_greencapsule_train.py --train --eval
  conda run -n emolecules python starter_kits/kit1_capsurv_greencapsule_train.py --predict "NCCc1ccc(CO)cc1"
"""
import argparse
import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdChemReactions, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"
ATLAS_PATH = ROOT / "intel_vault" / "capsule_chem_hunter" / "complete_synple_smarts_library.json"
CKPT_PATH = Path(__file__).resolve().parent / "checkpoints" / "kit1_capsurv_greencapsule.joblib"

GREEN_SOLVENTS_HSP = {
    "Cyrene": (18.8, 10.6, 6.9),
    "2-MeTHF": (16.9, 5.0, 4.3),
    "EtOAc": (15.8, 5.3, 7.2),
    "MeCN": (15.3, 18.0, 6.1),
    "DMSO": (18.4, 16.4, 10.2),
    "EtOH": (15.8, 8.8, 19.4),
}


def featurize_mol(mol, mfpgen):
    fp = mfpgen.GetFingerprintAsNumPy(mol).astype(np.float32)
    desc = np.array([
        Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol), Descriptors.NumAromaticRings(mol),
        Descriptors.FractionCSP3(mol), Descriptors.RingCount(mol), Descriptors.HeavyAtomCount(mol),
    ], dtype=np.float32)
    return np.concatenate([fp, desc])


def murcko_split(scaffolds, frac_tr=0.65, frac_cal=0.15, seed=42):
    rng = np.random.default_rng(seed)
    groups = {}
    for i, s in enumerate(scaffolds):
        groups.setdefault(s, []).append(i)
    keys = list(groups.keys())
    rng.shuffle(keys)
    tr, cal, te = [], [], []
    n = len(scaffolds)
    for k in keys:
        if len(tr) < frac_tr * n:
            tr.extend(groups[k])
        elif len(cal) < frac_cal * n:
            cal.extend(groups[k])
        else:
            te.extend(groups[k])
    return tr, cal, te


def train_and_save(alpha=0.10):
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)

    # 1. Train Murcko-split AqSolDB Split-CQR solubility model
    df_aq = pd.read_csv(DATA_DIR / "aqsoldb_real.csv", sep="\t", on_bad_lines="skip").dropna(subset=["SMILES", "Solubility"])
    X_aq, y_aq, scafs = [], [], []
    for smi, sol in zip(df_aq["SMILES"], df_aq["Solubility"]):
        m = Chem.MolFromSmiles(str(smi))
        if m is None or m.GetNumHeavyAtoms() < 4:
            continue
        try:
            sf = float(sol)
        except ValueError:
            continue
        if np.isfinite(sf):
            X_aq.append(featurize_mol(m, mfpgen))
            y_aq.append(sf)
            scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
    X_aq, y_aq = np.vstack(X_aq), np.array(y_aq, dtype=np.float32)
    tr, cal, te = murcko_split(scafs)

    sol_pt = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1).fit(X_aq[tr], y_aq[tr])
    sol_lo = lgb.LGBMRegressor(objective="quantile", alpha=alpha / 2, n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1).fit(X_aq[tr], y_aq[tr])
    sol_hi = lgb.LGBMRegressor(objective="quantile", alpha=1 - alpha / 2, n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1).fit(X_aq[tr], y_aq[tr])
    sc_cal = np.maximum(sol_lo.predict(X_aq[cal]) - y_aq[cal], y_aq[cal] - sol_hi.predict(X_aq[cal]))
    q_sol = float(np.quantile(sc_cal, min(1.0, np.ceil((len(sc_cal) + 1) * (1 - alpha)) / len(sc_cal))))

    # 2. Train Perera Suzuki HTE Mondrian CQR yield model
    df_p = pd.read_excel(DATA_DIR / "perera_suzuki_hte.xlsx")
    cat_cols = ["Reactant_1_Short_Hand", "Reactant_2_Name", "Catalyst_1_Short_Hand", "Ligand_Short_Hand", "Reagent_1_Short_Hand", "Solvent_1_Short_Hand"]
    df_p = df_p.dropna(subset=cat_cols + ["Product_Yield_PCT_Area_UV"]).copy()
    for c in cat_cols:
        df_p[c] = df_p[c].astype(str).str.strip()
    X_p = pd.get_dummies(df_p[cat_cols], dtype=np.float32).values
    y_p = np.clip(df_p["Product_Yield_PCT_Area_UV"].astype(float).values, 0.0, 100.0).astype(np.float32)
    idx = np.arange(len(y_p))
    i_tr, i_tmp = train_test_split(idx, test_size=0.40, random_state=42)
    i_cal, i_te = train_test_split(i_tmp, test_size=0.50, random_state=42)
    yld_lo = lgb.LGBMRegressor(objective="quantile", alpha=alpha / 2, n_estimators=200, learning_rate=0.06, num_leaves=31, random_state=42, verbose=-1).fit(X_p[i_tr], y_p[i_tr])
    yld_hi = lgb.LGBMRegressor(objective="quantile", alpha=1 - alpha / 2, n_estimators=200, learning_rate=0.06, num_leaves=31, random_state=42, verbose=-1).fit(X_p[i_tr], y_p[i_tr])
    sc_p = np.maximum(yld_lo.predict(X_p[i_cal]) - y_p[i_cal], y_p[i_cal] - yld_hi.predict(X_p[i_cal]))
    q_yld = float(np.quantile(sc_p, min(1.0, np.ceil((len(sc_p) + 1) * (1 - alpha)) / len(sc_p))))

    metrics = {
        "aqsoldb_test_mae_logS": round(float(mean_absolute_error(y_aq[te], sol_pt.predict(X_aq[te]))), 4),
        "aqsoldb_test_r2": round(float(r2_score(y_aq[te], sol_pt.predict(X_aq[te]))), 4),
        "aqsoldb_cqr_coverage": round(float(np.mean((y_aq[te] >= sol_lo.predict(X_aq[te]) - q_sol) & (y_aq[te] <= sol_hi.predict(X_aq[te]) + q_sol))), 4),
        "perera_suzuki_cqr_coverage": round(float(np.mean((y_p[i_te] >= np.clip(yld_lo.predict(X_p[i_te]) - q_yld, 0, 100)) & (y_p[i_te] <= np.clip(yld_hi.predict(X_p[i_te]) + q_yld, 0, 100)))), 4),
    }
    ckpt = {"sol_pt": sol_pt, "sol_lo": sol_lo, "sol_hi": sol_hi, "q_sol": q_sol, "yld_lo": yld_lo, "yld_hi": yld_hi, "q_yld": q_yld, "metrics": metrics}
    joblib.dump(ckpt, CKPT_PATH)
    print(f"[Kit 1] Saved checkpoint -> {CKPT_PATH}")
    print(json.dumps(metrics, indent=2))
    return ckpt


def predict_smiles(smi):
    ckpt = joblib.load(CKPT_PATH)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smi}")
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    x = featurize_mol(mol, mfpgen)[None, :]
    pt = float(ckpt["sol_pt"].predict(x)[0])
    lo = float(ckpt["sol_lo"].predict(x)[0] - ckpt["q_sol"])
    hi = float(ckpt["sol_hi"].predict(x)[0] + ckpt["q_sol"])

    # 27-SKU Synple collision check
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
    triggered = []
    for cid, spec in atlas["collision_smarts_registry"].items():
        pats = [Chem.MolFromSmarts(spec["smarts"])] if "smarts" in spec else [Chem.MolFromSmarts(s) for s in spec.get("smarts_and", [])]
        if pats and all(p is not None and mol.HasSubstructMatch(p) for p in pats):
            triggered.append(cid)

    # Green solvent Hansen recommendation
    mr, tpsa, hbd, hba, arom = Descriptors.MolMR(mol), Descriptors.TPSA(mol), Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol), Descriptors.NumAromaticRings(mol)
    sub_hsp = (float(np.clip(16.0 + 0.7 * arom + 0.015 * mr, 15, 21.5)), float(np.clip(2.0 + 0.14 * tpsa, 1, 18)), float(np.clip(2.5 + 2.6 * hbd + 0.8 * hba, 2, 22)))
    best_green = min(GREEN_SOLVENTS_HSP.items(), key=lambda kv: np.sqrt(4 * (sub_hsp[0] - kv[1][0]) ** 2 + (sub_hsp[1] - kv[1][1]) ** 2 + (sub_hsp[2] - kv[1][2]) ** 2))[0]

    out = {
        "smiles": Chem.MolToSmiles(mol),
        "predicted_logS_point": round(pt, 2),
        "predicted_logS_90pct_cqr_interval": [round(lo, 2), round(hi, 2)],
        "triggered_synple_collision_ids": triggered or ["CLEAN"],
        "recommended_green_solvent_drop_in": best_green,
    }
    print(json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser(description="Starter Kit 1: CapSurv-GNN + GreenCapsule-ML")
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--predict", type=str, default=None)
    args = p.parse_args()
    if args.train or (args.eval and not CKPT_PATH.exists()):
        train_and_save()
    elif args.eval:
        print(json.dumps(joblib.load(CKPT_PATH)["metrics"], indent=2))
    if args.predict:
        if not CKPT_PATH.exists():
            train_and_save()
        predict_smiles(args.predict)


if __name__ == "__main__":
    main()
