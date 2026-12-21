"""
Starter Kit 3: ChemChaff-DP + RetroReach Benign Proxy (Flagship Bundle 4)
-------------------------------------------------------------------------
Trains the leak-free Murcko-split 8-target ChEMBL SAR attacker surrogate for ChemChaff-DP
AND calibrates the RetroReach Split Conformal compliance threshold (alpha=0.01 FPR) against
50 strictly benign FDA-approved drugs from ChEMBL.

Usage (strictly in `emolecules` conda env):
  conda run -n emolecules python starter_kits/kit3_chemchaff_retroreach_train.py --train --eval
  conda run -n emolecules python starter_kits/kit3_chemchaff_retroreach_train.py --predict "NCCc1ccccc1,O=C(O)c1ccc(F)cc1"
"""
import argparse
import json
import math
import re
from pathlib import Path
import joblib
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import BRICS, rdChemReactions, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"
CKPT_PATH = Path(__file__).resolve().parent / "checkpoints" / "kit3_chemchaff_retroreach.joblib"


def clean_brics(fs):
    m = Chem.MolFromSmiles(re.sub(r"\[\d+\*\]", "", fs))
    if m is None:
        raw = Chem.MolFromSmiles(fs)
        if raw is None:
            return None
        m = Chem.DeleteSubstructs(raw, Chem.MolFromSmarts("[#0]"))
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return m if m.GetNumHeavyAtoms() >= 5 else None


def shannon_bits(probs):
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log2(p), axis=-1)


def train_and_save():
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    mfp_1024 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    mfp_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # 1. Train Murcko-split 8-target ChEMBL BRICS attacker surrogate
    records = json.loads((DATA_DIR / "chembl_target_series.json").read_text(encoding="utf-8"))
    dataset, seen = [], set()
    for r in records:
        if r["molecule_chembl_id"] in seen:
            continue
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        frags = [f for f in (clean_brics(fs) for fs in BRICS.BRICSDecompose(m, minFragmentSize=5)) if f is not None]
        if 2 <= len(frags) <= 4:
            seen.add(r["molecule_chembl_id"])
            dataset.append({
                "target": r["target_name"],
                "scaf": MurckoScaffold.MurckoScaffoldSmiles(mol=m),
                "basket": np.clip(np.sum([mfp_1024.GetFingerprintAsNumPy(f).astype(np.float32) for f in frags], axis=0), 0, 1),
                "bb0_smi": Chem.MolToSmiles(frags[0]),
                "bb0_fp": mfp_1024.GetFingerprintAsNumPy(frags[0]).astype(np.float32),
            })

    targets = sorted(list({d["target"] for d in dataset}))
    t2i = {t: i for i, t in enumerate(targets)}
    rng = np.random.default_rng(42)
    scaf_map = {}
    for i, d in enumerate(dataset):
        scaf_map.setdefault(d["scaf"], []).append(i)
    sks = list(scaf_map.keys())
    rng.shuffle(sks)
    tr_i, te_i = [], []
    for sk in sks:
        (tr_i if len(tr_i) < 0.80 * len(dataset) else te_i).extend(scaf_map[sk])

    X_tr = np.vstack([dataset[i]["basket"] for i in tr_i])
    y_tr = np.array([t2i[dataset[i]["target"]] for i in tr_i])
    X_te = np.vstack([dataset[i]["basket"] for i in te_i])
    y_te = np.array([t2i[dataset[i]["target"]] for i in te_i])

    attacker = LogisticRegression(C=0.4, max_iter=400).fit(X_tr, y_tr)
    te_acc = float(accuracy_score(y_te, attacker.predict(X_te)))

    # Decoy candidate bank (150 diverse real BBs)
    decoy_smis = [dataset[i]["bb0_smi"] for i in tr_i[:150]]
    decoy_fps = np.vstack([dataset[i]["bb0_fp"] for i in tr_i[:150]])

    # 2. Calibrate RetroReach Split Conformal threshold (alpha=0.01) on 50 benign FDA-approved drugs
    drugs = json.loads((DATA_DIR / "chembl_approved_drugs.json").read_text(encoding="utf-8"))
    w_fps, w_names = [], []
    for d in drugs:
        m = Chem.MolFromSmiles(d["smiles"])
        if m is not None and len(BRICS.BRICSDecompose(m, minFragmentSize=5)) >= 2:
            w_fps.append(mfp_2048.GetFingerprint(m).ToBitString())
            w_names.append(d["pref_name"])
        if len(w_fps) >= 50:
            break
    w_bv = [DataStructs.CreateFromBitString(b) for b in w_fps]

    # Calibrate on 300 real negative eMolecules BB pairs
    neg_mols = []
    with open(DATA_DIR / "emolecules_sample.smi", "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            m = Chem.MolFromSmiles(line.strip().split()[0])
            if m is not None and 7 <= m.GetNumHeavyAtoms() <= 22:
                neg_mols.append(m)
            if len(neg_mols) >= 400:
                break
    cal_scores = []
    for _ in range(300):
        i1, i2 = rng.choice(len(neg_mols), size=2, replace=False)
        fp_u = mfp_2048.GetFingerprint(neg_mols[int(i1)]) | mfp_2048.GetFingerprint(neg_mols[int(i2)])
        cal_scores.append(max(DataStructs.BulkTanimotoSimilarity(fp_u, w_bv)))
    q_rr = float(np.quantile(cal_scores, min(1.0, math.ceil(301 * 0.99) / 300)))

    metrics = {
        "n_brics_ligands": len(dataset),
        "attacker_murcko_test_top1_acc": round(te_acc, 4),
        "retroreach_benign_watchlist_size": len(w_names),
        "retroreach_conformal_threshold_alpha001": round(q_rr, 4),
    }
    ckpt = {
        "attacker": attacker, "targets": targets, "decoy_smis": decoy_smis, "decoy_fps": decoy_fps,
        "w_fps": w_fps, "w_names": w_names, "q_rr": q_rr, "metrics": metrics,
    }
    joblib.dump(ckpt, CKPT_PATH)
    print(f"[Kit 3] Saved checkpoint -> {CKPT_PATH}")
    print(json.dumps(metrics, indent=2))
    return ckpt


def predict_basket(smiles_csv):
    ckpt = joblib.load(CKPT_PATH)
    smis = [s.strip() for s in smiles_csv.split(",") if s.strip()]
    mols = [Chem.MolFromSmiles(s) for s in smis]
    if any(m is None for m in mols):
        raise ValueError(f"Invalid SMILES in basket: {smiles_csv}")

    mfp_1024 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    mfp_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rxn_unboc = rdChemReactions.ReactionFromSmarts("[N:1]C(=O)OC(C)(C)C>>[N:1]")

    # 1. ChemChaff-DP decoy recommendation (m=2)
    basket_fp = np.clip(np.sum([mfp_1024.GetFingerprintAsNumPy(m).astype(np.float32) for m in mols], axis=0), 0, 1)
    p0 = ckpt["attacker"].predict_proba(basket_fp[None, :])[0]
    curr = basket_fp.copy()
    chosen_decoys = []
    for _ in range(2):
        batch = np.clip(curr[None, :] + ckpt["decoy_fps"], 0, 1)
        ents = shannon_bits(ckpt["attacker"].predict_proba(batch))
        j = int(np.argmax(ents))
        curr = batch[j]
        chosen_decoys.append(ckpt["decoy_smis"][j])
    p_def = ckpt["attacker"].predict_proba(curr[None, :])[0]

    # 2. RetroReach conformal compliance gate
    w_bv = [DataStructs.CreateFromBitString(b) for b in ckpt["w_fps"]]
    cands = list(mols)
    for m in mols:
        for pt in rxn_unboc.RunReactants((m,))[:2]:
            try:
                Chem.SanitizeMol(pt[0])
                cands.append(pt[0])
            except Exception:
                pass
    fp_u = mfp_2048.GetFingerprint(cands[0])
    for cm in cands[1:]:
        fp_u = fp_u | mfp_2048.GetFingerprint(cm)
    sims = DataStructs.BulkTanimotoSimilarity(fp_u, w_bv)
    best_w = int(np.argmax(sims))
    max_s = float(sims[best_w])

    print(json.dumps({
        "input_basket": smis,
        "chemchaff_dp": {
            "unprotected_top_target": f"{ckpt['targets'][int(np.argmax(p0))]} ({p0.max()*100:.1f}%, H={float(shannon_bits(p0)):.2f} bits)",
            "protected_2decoys_top_target": f"{ckpt['targets'][int(np.argmax(p_def))]} ({p_def.max()*100:.1f}%, H={float(shannon_bits(p_def)):.2f} bits)",
            "recommended_decoy_bbs": chosen_decoys,
        },
        "retroreach_benign_proxy_gate": {
            "score": round(max_s, 4),
            "conformal_threshold_1pct_fpr": round(ckpt["q_rr"], 4),
            "nearest_benign_proxy_drug": ckpt["w_names"][best_w],
            "verdict": "ESCALATE_COMPLIANCE" if max_s > ckpt["q_rr"] else "CLEAR_BENIGN",
        },
    }, indent=2))


def main():
    p = argparse.ArgumentParser(description="Starter Kit 3: ChemChaff-DP + RetroReach")
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--predict", type=str, default=None, help="Comma-separated basket SMILES")
    args = p.parse_args()
    if args.train or (args.eval and not CKPT_PATH.exists()):
        train_and_save()
    elif args.eval:
        print(json.dumps(joblib.load(CKPT_PATH)["metrics"], indent=2))
    if args.predict:
        if not CKPT_PATH.exists():
            train_and_save()
        predict_basket(args.predict)


if __name__ == "__main__":
    main()
