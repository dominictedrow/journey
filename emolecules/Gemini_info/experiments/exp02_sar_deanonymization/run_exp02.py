"""
Experiment 02: k-Split Building-Block SAR Deanonymization Attack & ChemChaff-DP Decoy Defense.
Uses real ChEMBL bioactive target series (8 targets, pChEMBL >= 6.0) + real eMolecules background BBs.
"""
import json
import re
import time
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import lightgbm as lgb

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def clean_brics_fragment(frag_smi):
    # Replace BRICS dummy attachment points like [1*], [14*] with hydrogen
    cleaned = re.sub(r"\[\d+\*\]", "", frag_smi)
    m = Chem.MolFromSmiles(cleaned)
    if m is None:
        # Fallback: replace with [H] via MolFromSmiles + DeleteSubstructs
        m_raw = Chem.MolFromSmiles(frag_smi)
        if m_raw is None:
            return None
        m = Chem.DeleteSubstructs(m_raw, Chem.MolFromSmarts("[#0]"))
        if m is None:
            return None
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    if m.GetNumHeavyAtoms() < 5:
        return None
    return m


def top_k_acc(probs, y_true, k=3):
    topk = np.argsort(probs, axis=1)[:, -k:]
    return float(np.mean([y in row for y, row in zip(y_true, topk)]))


def shannon_entropy_bits(probs):
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log2(p), axis=1)


def main():
    t0 = time.time()
    chembl_path = DATA_DIR / "chembl_target_series.json"
    records = json.load(open(chembl_path, "r", encoding="utf-8"))

    # Deduplicate molecules that appear across multiple targets (keep first target)
    seen = set()
    dataset = []
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    for r in records:
        mid = r["molecule_chembl_id"]
        if mid in seen:
            continue
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        frags_raw = BRICS.BRICSDecompose(m, minFragmentSize=5)
        frags_mol = []
        for fs in frags_raw:
            fm = clean_brics_fragment(fs)
            if fm is not None:
                frags_mol.append(fm)
        if 2 <= len(frags_mol) <= 4:
            seen.add(mid)
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
            dataset.append({
                "id": mid,
                "target": r["target_name"],
                "scaffold": scaf,
                "full_fp": mfpgen.GetFingerprintAsNumPy(m).astype(np.float32),
                "bb_fps": [mfpgen.GetFingerprintAsNumPy(fm).astype(np.float32) for fm in frags_mol],
                "k": len(frags_mol),
            })

    targets = sorted(list({d["target"] for d in dataset}))
    t2i = {t: i for i, t in enumerate(targets)}
    n_classes = len(targets)
    print(f"[Exp02] {len(dataset)} BRICS-decomposable ligands across {n_classes} ChEMBL targets")

    # Murcko scaffold split (80% train / 20% test) grouped by scaffold
    scaf_groups = {}
    for idx, d in enumerate(dataset):
        scaf_groups.setdefault(d["scaffold"], []).append(idx)
    rng = np.random.default_rng(42)
    scaf_keys = list(scaf_groups.keys())
    rng.shuffle(scaf_keys)
    train_idx, test_idx = [], []
    target_train_n = int(0.80 * len(dataset))
    for sk in scaf_keys:
        if len(train_idx) < target_train_n:
            train_idx.extend(scaf_groups[sk])
        else:
            test_idx.extend(scaf_groups[sk])

    y_all = np.array([t2i[d["target"]] for d in dataset])
    y_tr = y_all[train_idx]
    y_te = y_all[test_idx]

    # 1. Full Ligand Upper Bound
    X_full_tr = np.vstack([dataset[i]["full_fp"] for i in train_idx])
    X_full_te = np.vstack([dataset[i]["full_fp"] for i in test_idx])
    clf_full = LogisticRegression(C=0.5, max_iter=500)
    clf_full.fit(X_full_tr, y_tr)
    p_full = clf_full.predict_proba(X_full_te)

    # 2. Multi-Vendor k-Split Observability Regimes
    # Basket representation = clipped binary OR (or sum) of observed building-block ECFP4 fingerprints
    # Train attacker on random subsets of size 1..k so it generalizes across k-splits
    X_basket_tr, y_basket_tr = [], []
    for i in train_idx:
        bbs = dataset[i]["bb_fps"]
        # Add full basket (all BBs)
        X_basket_tr.append(np.clip(np.sum(bbs, axis=0), 0, 1))
        y_basket_tr.append(y_all[i])
        # Add individual single-BB views
        for bb in bbs:
            X_basket_tr.append(bb)
            y_basket_tr.append(y_all[i])
        # Add 2-BB subsets if k >= 3
        if len(bbs) >= 3:
            X_basket_tr.append(np.clip(bbs[0] + bbs[1], 0, 1))
            y_basket_tr.append(y_all[i])
    X_basket_tr = np.vstack(X_basket_tr)
    y_basket_tr = np.array(y_basket_tr)

    attacker_lr = LogisticRegression(C=0.3, max_iter=500)
    attacker_lr.fit(X_basket_tr, y_basket_tr)

    attacker_lgb = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.07, num_leaves=31, random_state=42, verbose=-1)
    attacker_lgb.fit(X_basket_tr, y_basket_tr)

    regime_results = {
        "full_ligand_upper_bound": {
            "n_test": len(test_idx),
            "top1_accuracy": round(float(accuracy_score(y_te, p_full.argmax(1))), 4),
            "top3_accuracy": round(top_k_acc(p_full, y_te, k=3), 4),
            "macro_f1": round(float(f1_score(y_te, p_full.argmax(1), average="macro")), 4),
            "mean_entropy_bits": round(float(np.mean(shannon_entropy_bits(p_full))), 4),
        }
    }

    # Evaluate k-split vendor observability:
    # k_splits=1 means single vendor sees ALL BBs (100% of basket)
    # k_splits=2 means split across 2 vendors (each sees ceil(len/2) BBs)
    # k_splits=3 means split across 3 vendors (attacker sees 1 BB on average)
    # k_splits=4 means split across 4 vendors (attacker sees 1 random BB)
    for k_split in [1, 2, 3, 4]:
        X_obs_list = []
        for i in test_idx:
            bbs = dataset[i]["bb_fps"]
            if k_split == 1:
                obs = bbs
            elif k_split == 2:
                m_take = max(1, (len(bbs) + 1) // 2)
                obs = bbs[:m_take]
            elif k_split == 3:
                m_take = max(1, len(bbs) // 3)
                obs = bbs[:m_take]
            else:
                obs = [bbs[int(rng.integers(len(bbs)))]]
            X_obs_list.append(np.clip(np.sum(obs, axis=0), 0, 1))
        X_obs = np.vstack(X_obs_list)
        p_lr = attacker_lr.predict_proba(X_obs)
        p_lgb = attacker_lgb.predict_proba(X_obs)
        regime_results[f"k_split_{k_split}_vendor_rfq"] = {
            "lr_top1_accuracy": round(float(accuracy_score(y_te, p_lr.argmax(1))), 4),
            "lr_top3_accuracy": round(top_k_acc(p_lr, y_te, k=3), 4),
            "lr_macro_f1": round(float(f1_score(y_te, p_lr.argmax(1), average="macro")), 4),
            "lr_mean_entropy_bits": round(float(np.mean(shannon_entropy_bits(p_lr))), 4),
            "lgb_top1_accuracy": round(float(accuracy_score(y_te, p_lgb.argmax(1))), 4),
            "lgb_top3_accuracy": round(top_k_acc(p_lgb, y_te, k=3), 4),
        }

    # 3. ChemChaff-DP Decoy Injection Pareto Frontier (defending k_split=1 full-basket RFQ)
    # Load real background building blocks from eMolecules sample
    decoy_pool_fps = []
    smi_path = DATA_DIR / "emolecules_sample.smi"
    if smi_path.exists():
        with open(smi_path, "r", encoding="utf-8") as f:
            _ = f.readline()
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                m = Chem.MolFromSmiles(parts[0])
                if m is not None and 8 <= m.GetNumHeavyAtoms() <= 22:
                    decoy_pool_fps.append(mfpgen.GetFingerprintAsNumPy(m).astype(np.float32))
                if len(decoy_pool_fps) >= 400:
                    break
    if len(decoy_pool_fps) < 200:
        # Supplement with train BBs from diverse targets
        for i in train_idx[:300]:
            decoy_pool_fps.append(dataset[i]["bb_fps"][0])
    decoy_pool = np.vstack(decoy_pool_fps)
    # Also include 150 cross-target training BBs in candidate pool so entropy-maximization can inject confusing pharmacophores
    cross_target_pool = np.vstack([dataset[i]["bb_fps"][0] for i in train_idx[:150]])
    candidate_pool = np.vstack([decoy_pool[:250], cross_target_pool])

    # Pre-sample 120 test baskets for fast exact greedy ChemChaff-DP optimization
    eval_test_idx = test_idx[:150]
    y_eval = y_all[eval_test_idx]
    true_baskets = [np.clip(np.sum(dataset[i]["bb_fps"], axis=0), 0, 1) for i in eval_test_idx]
    avg_true_k = float(np.mean([dataset[i]["k"] for i in eval_test_idx]))

    pareto_curve = []
    for m_decoy in [0, 1, 2, 3, 4, 6]:
        # Random decoy baseline
        X_rand = []
        for b in true_baskets:
            if m_decoy == 0:
                X_rand.append(b)
            else:
                picks = rng.choice(len(candidate_pool), size=m_decoy, replace=False)
                X_rand.append(np.clip(b + np.sum(candidate_pool[picks], axis=0), 0, 1))
        p_rand = attacker_lr.predict_proba(np.vstack(X_rand))

        # ChemChaff-DP greedy entropy-maximizing decoy selector
        X_chaff = []
        for b in true_baskets:
            curr = b.copy()
            used = set()
            for _ in range(m_decoy):
                # Evaluate 60 candidate decoys in a single vectorized batch
                cand_ids = rng.choice(len(candidate_pool), size=60, replace=False)
                batch = np.clip(curr[None, :] + candidate_pool[cand_ids], 0, 1)
                probs_batch = attacker_lr.predict_proba(batch)
                ent = shannon_entropy_bits(probs_batch)
                best_j = int(np.argmax(ent))
                curr = batch[best_j]
                used.add(int(cand_ids[best_j]))
            X_chaff.append(curr)
        p_chaff = attacker_lr.predict_proba(np.vstack(X_chaff))

        decoy_fraction = m_decoy / (avg_true_k + m_decoy)
        # Assuming low-cost Tier-1 decoy BBs (~$25 each) vs. average true BB (~$85 each)
        budget_overhead_pct = round(100.0 * (m_decoy * 25.0) / (avg_true_k * 85.0), 1)
        pareto_curve.append({
            "m_decoys": m_decoy,
            "decoy_fraction": round(decoy_fraction, 3),
            "est_budget_overhead_pct": budget_overhead_pct,
            "random_decoy_top1_acc": round(float(accuracy_score(y_eval, p_rand.argmax(1))), 4),
            "random_decoy_entropy_bits": round(float(np.mean(shannon_entropy_bits(p_rand))), 4),
            "chemchaff_dp_top1_acc": round(float(accuracy_score(y_eval, p_chaff.argmax(1))), 4),
            "chemchaff_dp_top3_acc": round(top_k_acc(p_chaff, y_eval, k=3), 4),
            "chemchaff_dp_macro_f1": round(float(f1_score(y_eval, p_chaff.argmax(1), average="macro")), 4),
            "chemchaff_dp_entropy_bits": round(float(np.mean(shannon_entropy_bits(p_chaff))), 4),
        })

    out = {
        "experiment": "exp02_sar_deanonymization",
        "n_targets": n_classes,
        "targets": targets,
        "max_entropy_bits_uniform": round(float(np.log2(n_classes)), 4),
        "n_brics_ligands": len(dataset),
        "n_train_scaffolds_split": len(train_idx),
        "n_test_scaffolds_split": len(test_idx),
        "avg_true_bbs_per_ligand": round(avg_true_k, 2),
        "observability_regimes": regime_results,
        "chemchaff_dp_pareto_frontier": pareto_curve,
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = BASE_DIR / "results_exp02.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp02] Finished in {out['runtime_sec']}s -> {out_path}")
    print(json.dumps(out, indent=2)[:2000])


if __name__ == "__main__":
    main()
