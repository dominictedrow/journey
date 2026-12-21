"""
Demo 3: ChemChaff-DP (Stealth-IP RFQ Decoy Shield) + RetroReach-GNN (Benign FDA-Drug 1-Hop & Boc Proxy)
--------------------------------------------------------------------------------------------------------
3-Minute Live Demo for Dr. Niko Gubernator (CEO) & Gorden Cheng (VP IT & Security).

Run via emolecules conda environment:
  conda run -n emolecules python playground/demo3_chemchaff_and_retroreach.py --demo
"""
import argparse
import json
import re
import time
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import BRICS, inchi, rdChemReactions, rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"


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


def shannon_bits(p):
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p * np.log2(p)))


def run_chemchaff_live_demo():
    """Train a fast real ChEMBL 8-target attacker and show live ChemChaff-DP entropy collapse."""
    t0 = time.time()
    records = json.loads((DATA_DIR / "chembl_target_series.json").read_text(encoding="utf-8"))
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    X_tr, y_tr, samples = [], [], []
    targets = sorted(list({r["target_name"] for r in records}))
    t2i = {t: i for i, t in enumerate(targets)}

    for idx, r in enumerate(records[:900]):
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        frags = [clean_brics(fs) for fs in BRICS.BRICSDecompose(m, minFragmentSize=5)]
        frags = [f for f in frags if f is not None]
        if 2 <= len(frags) <= 3:
            fps = [mfpgen.GetFingerprintAsNumPy(f).astype(np.float32) for f in frags]
            basket = np.clip(np.sum(fps, axis=0), 0, 1)
            if len(samples) < 3 and r["target_name"] in ("EGFR", "JAK2", "PARP1"):
                samples.append({
                    "target": r["target_name"],
                    "bb_smiles": [Chem.MolToSmiles(f) for f in frags],
                    "basket": basket,
                })
            else:
                X_tr.append(basket)
                y_tr.append(t2i[r["target_name"]])

    clf = LogisticRegression(C=0.4, max_iter=300)
    clf.fit(np.vstack(X_tr), np.array(y_tr))

    # Candidate decoy pool from training BBs + eMolecules
    cand_fps = np.vstack(X_tr[:120])
    results = []
    for s in samples:
        p_raw = clf.predict_proba(s["basket"][None, :])[0]
        top_raw = targets[int(np.argmax(p_raw))]
        # Inject m=3 greedy entropy-maximizing ChemChaff-DP decoys
        curr = s["basket"].copy()
        for _ in range(3):
            batch = np.clip(curr[None, :] + cand_fps, 0, 1)
            probs = clf.predict_proba(batch)
            ents = [shannon_bits(row) for row in probs]
            curr = batch[int(np.argmax(ents))]
        p_def = clf.predict_proba(curr[None, :])[0]
        results.append({
            "true_hidden_target": s["target"],
            "ordered_bbs": s["bb_smiles"],
            "unprotected_attacker_guess": f"{top_raw} ({p_raw.max()*100:.1f}% conf, H={shannon_bits(p_raw):.2f} bits)",
            "chemchaff_dp_3decoys_posterior": f"{targets[int(np.argmax(p_def))]} ({p_def.max()*100:.1f}% conf, H={shannon_bits(p_def):.2f} / 3.00 bits)",
        })
    return {"elapsed_sec": round(time.time() - t0, 2), "live_rfq_shield_examples": results}


def run_retroreach_benign_proxy_demo():
    """Demonstrate Static Screening (0% detection) vs. RetroReach Boc-Unmasking on benign FDA-approved drugs."""
    drugs = json.loads((DATA_DIR / "chembl_approved_drugs.json").read_text(encoding="utf-8"))
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rxn_boc = rdChemReactions.ReactionFromSmarts("[N;H2,H1;!$(NC=O);!$(NS=O):1]>>[N:1]C(=O)OC(C)(C)C")
    rxn_unboc = rdChemReactions.ReactionFromSmarts("[N:1]C(=O)OC(C)(C)C>>[N:1]")

    examples = []
    for d in drugs:
        m = Chem.MolFromSmiles(d["smiles"])
        if m is None:
            continue
        ps = rxn_boc.RunReactants((m,))
        if not ps:
            continue
        m_boc = ps[0][0]
        try:
            Chem.SanitizeMol(m_boc)
        except Exception:
            continue
        fp_true = mfpgen.GetFingerprint(m)
        fp_boc = mfpgen.GetFingerprint(m_boc)
        static_sim = float(DataStructs.TanimotoSimilarity(fp_true, fp_boc))
        static_ik_match = (inchi.MolToInchiKey(m) == inchi.MolToInchiKey(m_boc))
        # RetroReach B011 unmasking
        ps_u = rxn_unboc.RunReactants((m_boc,))
        rr_sim = 0.0
        for pt in ps_u:
            try:
                Chem.SanitizeMol(pt[0])
                rr_sim = max(rr_sim, float(DataStructs.TanimotoSimilarity(fp_true, mfpgen.GetFingerprint(pt[0]))))
            except Exception:
                pass
        examples.append({
            "benign_fda_drug_proxy": d["pref_name"],
            "boc_camouflaged_order_smiles": Chem.MolToSmiles(m_boc),
            "static_inchikey_alert": static_ik_match,
            "static_tanimoto_085_alert": static_sim >= 0.85,
            "static_tanimoto": round(static_sim, 3),
            "retroreach_unmasked_tanimoto": round(rr_sim, 3),
            "retroreach_verdict": "FLAGGED_RED (1-Hop Boc Camouflage)" if rr_sim >= 0.85 else "CLEAR",
        })
        if len(examples) >= 3:
            break
    return {"strictly_benign_proxy_note": "Uses strictly benign FDA-approved drugs from ChEMBL; zero controlled/hazardous structures.", "examples": examples}


def main():
    parser = argparse.ArgumentParser(description="Demo 3: ChemChaff-DP + RetroReach Benign Proxy")
    parser.add_argument("--demo", action="store_true", help="Run full ChemChaff-DP + RetroReach demo")
    args = parser.parse_args()

    print("=" * 78)
    print(" DEMO 3: ChemChaff-DP (Stealth-IP RFQ Shield) + RetroReach (Benign Proxy)")
    print(" Empirical backing: Exp02 (96.7% -> 32.7% Top-1 at m=3) & Exp05 (0% -> 98-100% recall)")
    print("=" * 78)
    print("\n[1] Live ChemChaff-DP Target-Inference Attack vs. 3-Decoy Shield:")
    print(json.dumps(run_chemchaff_live_demo(), indent=2))
    print("\n[2] Live RetroReach Boc-Camouflage Unmasking (Benign FDA-Approved Drug Proxy):")
    print(json.dumps(run_retroreach_benign_proxy_demo(), indent=2))


if __name__ == "__main__":
    main()
