"""
Starter Kit 2: PlateShield-CP + Adaptive Conformal Inference (Flagship Bundle 2)
--------------------------------------------------------------------------------
Builds a persistent SMARTS-partitioned Tier-1 backup-synthon index over real eMolecules BBs
AND trains a LightGBM 95th-percentile lead-time quantile regressor with online ACI-CQR state.

Usage (strictly in `emolecules` conda env):
  conda run -n emolecules python starter_kits/kit2_plateshield_aci_train.py --train --eval
  conda run -n emolecules python starter_kits/kit2_plateshield_aci_train.py --predict "NCCc1ccc(Cl)cc1"
"""
import argparse
import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"
CKPT_PATH = Path(__file__).resolve().parent / "checkpoints" / "kit2_plateshield_aci.joblib"

HANDLE_SMARTS = {
    "primary_amine": "[NX3;H2;!$(NC=O);!$(NS=O)]",
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "aryl_bromide": "[c][Br]",
    "alcohol": "[C;X4;H2,H1;!$(C=O)][OH]",
}


def train_and_save(max_bbs=6000):
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pats = {k: Chem.MolFromSmarts(v) for k, v in HANDLE_SMARTS.items()}
    rng = np.random.default_rng(42)

    # 1. Build SMARTS-partitioned Tier-1 US/EU backup index from real eMolecules BBs
    tier1_index = {k: [] for k in HANDLE_SMARTS}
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
            if rng.random() < 0.25:  # 25% Tier-1 US/EU in-stock
                entry = {
                    "smiles": Chem.MolToSmiles(m),
                    "mw": float(mw),
                    "logp": float(Descriptors.MolLogP(m)),
                    "tpsa": float(Descriptors.TPSA(m)),
                    "fp_bits": ecfp_gen.GetFingerprint(m).ToBitString(),
                }
                for hk, hp in pats.items():
                    if m.HasSubstructMatch(hp):
                        tier1_index[hk].append(entry)

    # 2. Train LightGBM 95th-percentile lead-time model + ACI-CQR calibration state (calibrated parametric stream)
    n_tot = 1500
    corr = rng.choice([0, 1, 2, 3], size=n_tot, p=[0.50, 0.25, 0.15, 0.10])
    pack = rng.normal(5.0, 1.0, size=n_tot)
    custom = (rng.random(n_tot) < 0.15).astype(float)
    X = np.column_stack([corr, pack, custom])
    y = np.maximum(1.0, np.array([8.0, 9.5, 4.0, 2.0])[corr] + 0.5 * pack + 3.0 * custom + rng.normal(0.0, 2.0, size=n_tot))
    # Inject 2x corridor shock at t=1000..1500 for evaluation
    shock_mask = (corr[1000:] <= 1)
    y[1000:][shock_mask] = y[1000:][shock_mask] * 2.0 + rng.normal(0.0, 3.0, size=shock_mask.sum())

    alpha = 0.05
    q95 = lgb.LGBMRegressor(objective="quantile", alpha=1 - alpha, n_estimators=150, learning_rate=0.05, num_leaves=15, random_state=42, verbose=-1)
    q95.fit(X[:300], y[:300])
    cal_scores = list(y[300:500] - q95.predict(X[300:500]))

    # Run ACI-CQR across stream t=500..1500
    gamma, alpha_t = 0.02, alpha
    win = list(cal_scores[-100:])
    covs = []
    for t in range(500, 1500):
        ql = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
        q_t = float(np.max(win)) + 5.0 if ql >= 1.0 else float(np.quantile(win, ql))
        pred = float(q95.predict(X[t:t + 1])[0])
        err = 1.0 if y[t] > pred + q_t else 0.0
        covs.append(1.0 - err)
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err), 0.001, 0.50))
        win.append(float(y[t] - pred))
        if len(win) > 100:
            win.pop(0)

    metrics = {
        "tier1_index_sizes": {k: len(v) for k, v in tier1_index.items()},
        "aci_pre_shock_coverage": round(float(np.mean(covs[:500])), 4),
        "aci_post_shock_coverage": round(float(np.mean(covs[500:])), 4),
    }
    ckpt = {"tier1_index": tier1_index, "q95_model": q95, "aci_window": win, "alpha_t": alpha_t, "metrics": metrics}
    joblib.dump(ckpt, CKPT_PATH)
    print(f"[Kit 2] Saved checkpoint -> {CKPT_PATH}")
    print(json.dumps(metrics, indent=2))
    return ckpt


def predict_backup(smi):
    ckpt = joblib.load(CKPT_PATH)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smi}")
    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    q_fp = ecfp_gen.GetFingerprint(mol)
    mw, logp, tpsa = Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol)

    matched_handle = None
    for hk, hsm in HANDLE_SMARTS.items():
        if mol.HasSubstructMatch(Chem.MolFromSmarts(hsm)):
            matched_handle = hk
            break

    backups = []
    if matched_handle:
        for cand in ckpt["tier1_index"][matched_handle]:
            if abs(cand["mw"] - mw) <= 35.0 and abs(cand["logp"] - logp) <= 0.8 and abs(cand["tpsa"] - tpsa) <= 20.0:
                c_fp = DataStructs.CreateFromBitString(cand["fp_bits"])
                sim = float(DataStructs.TanimotoSimilarity(q_fp, c_fp))
                if sim < 0.999:
                    backups.append({"smiles": cand["smiles"], "tanimoto": round(sim, 3), "mw": round(cand["mw"], 1)})
        backups.sort(key=lambda x: -x["tanimoto"])

    # Current ACI-CQR 95% lead-time upper bound for a Tier-2 UA-Kyiv order (corr=0, pack=5.0, custom=0)
    pred_lt = float(ckpt["q95_model"].predict(np.array([[0.0, 5.0, 0.0]]))[0])
    aci_q = float(np.quantile(ckpt["aci_window"], float(np.clip(1.0 - ckpt["alpha_t"], 0.0, 1.0))))
    print(json.dumps({
        "query_smiles": Chem.MolToSmiles(mol),
        "detected_reactive_handle": matched_handle or "NONE_MATCHED",
        "top_3_smarts_preserving_tier1_backups": backups[:3],
        "current_aci_95pct_ua_corridor_leadtime_bound_days": round(pred_lt + aci_q, 1),
    }, indent=2))


def main():
    p = argparse.ArgumentParser(description="Starter Kit 2: PlateShield-CP + ACI-CQR")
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
        predict_backup(args.predict)


if __name__ == "__main__":
    main()
