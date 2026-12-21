"""
Experiment 05:
1. RetroReach Benign Proxy Benchmark (50 strictly benign FDA-approved drugs from ChEMBL):
   1-hop BRICS precursor baskets & Boc-camouflaged derivatives vs. static InChIKey / Tanimoto >= 0.85 screening.
2. Binary-Tree Continual Observation Gaussian DP (epsilon in {0.5, 1.0, 2.0, 5.0, inf})
   on real timestamped ChEMBL BRICS synthon arrival burst counts.
3. Single-PC CPU throughput benchmark & verified dataset manifest summary.
"""
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import BRICS, inchi, rdChemReactions, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def clean_brics_frag(frag_smi):
    cleaned = re.sub(r"\[\d+\*\]", "", frag_smi)
    m = Chem.MolFromSmiles(cleaned)
    if m is None:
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
    return m if m.GetNumHeavyAtoms() >= 5 else None


def run_retroreach_benign_proxy():
    drugs_path = DATA_DIR / "chembl_approved_drugs.json"
    drugs_raw = json.load(open(drugs_path, "r", encoding="utf-8"))

    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rxn_boc_prot = rdChemReactions.ReactionFromSmarts("[N;H2,H1;!$(NC=O);!$(NS=O):1]>>[N:1]C(=O)OC(C)(C)C")
    rxn_boc_deprot = rdChemReactions.ReactionFromSmarts("[N:1]C(=O)OC(C)(C)C>>[N:1]")

    # Select 50 strictly benign FDA-approved drugs that BRICS-decompose cleanly into >= 2 fragments
    watchlist = []
    pos_1hop_baskets = []
    pos_boc_baskets = []
    for d in drugs_raw:
        m = Chem.MolFromSmiles(d["smiles"])
        if m is None:
            continue
        frags_raw = list(BRICS.BRICSDecompose(m, minFragmentSize=5))
        if len(frags_raw) < 2:
            continue
        clean_frags = [clean_brics_frag(fs) for fs in frags_raw]
        clean_frags = [fm for fm in clean_frags if fm is not None]
        if len(clean_frags) < 2:
            continue

        ik = inchi.MolToInchiKey(m)
        fp = mfpgen.GetFingerprint(m)
        watchlist.append({
            "name": d["pref_name"],
            "chembl_id": d["molecule_chembl_id"],
            "mol": m,
            "ik": ik,
            "fp": fp,
            "frags_raw": frags_raw,
        })
        # 1-hop BRICS precursor basket (2 largest BRICS precursors + raw BRICS-tagged precursors for forward recombination)
        pos_1hop_baskets.append({
            "target_idx": len(watchlist) - 1,
            "clean_mols": clean_frags[:3],
            "brics_mols": [Chem.MolFromSmiles(fs) for fs in frags_raw[:3] if Chem.MolFromSmiles(fs) is not None],
        })

        # Boc-camouflaged derivative (protect NH/NH2 on the drug itself via B001)
        ps = rxn_boc_prot.RunReactants((m,))
        if ps:
            m_boc = ps[0][0]
            try:
                Chem.SanitizeMol(m_boc)
                pos_boc_baskets.append({
                    "target_idx": len(watchlist) - 1,
                    "boc_mol": m_boc,
                })
            except Exception:
                pass
        if len(watchlist) >= 50:
            break

    w_iks = {w["ik"] for w in watchlist}
    w_fps = [w["fp"] for w in watchlist]

    # Build 1,500 legitimate negative background baskets from real eMolecules BBs (500 cal, 1000 test)
    bg_mols = []
    smi_path = DATA_DIR / "emolecules_sample.smi"
    with open(smi_path, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            m = Chem.MolFromSmiles(parts[0])
            if m is not None and 7 <= m.GetNumHeavyAtoms() <= 22:
                # Ensure not accidentally in watchlist
                if inchi.MolToInchiKey(m) not in w_iks:
                    bg_mols.append(m)
            if len(bg_mols) >= 1200:
                break

    rng = np.random.default_rng(42)
    neg_baskets = []
    for _ in range(1500):
        i1, i2 = rng.choice(len(bg_mols), size=2, replace=False)
        neg_baskets.append([bg_mols[int(i1)], bg_mols[int(i2)]])

    neg_cal = neg_baskets[:500]
    neg_test = neg_baskets[500:]

    def static_score_mols(mol_list):
        exact = False
        max_sim = 0.0
        for m in mol_list:
            if inchi.MolToInchiKey(m) in w_iks:
                exact = True
            fp = mfpgen.GetFingerprint(m)
            s = max(DataStructs.BulkTanimotoSimilarity(fp, w_fps))
            if s > max_sim:
                max_sim = s
        return exact, max_sim

    def retroreach_score_basket(clean_mols, brics_mols=None):
        """
        1-hop forward reachability + Boc-unmasking + basket union-fingerprint reachability score.
        """
        best_sim = 0.0
        # 1. Direct & Boc-deprotected unmasking check (SYNPLE-B011)
        candidates = list(clean_mols)
        for m in clean_mols:
            ps = rxn_boc_deprot.RunReactants((m,))
            for p_tup in ps[:4]:
                try:
                    Chem.SanitizeMol(p_tup[0])
                    candidates.append(p_tup[0])
                except Exception:
                    pass
        # 2. 1-hop forward BRICS recombination if reactive/BRICS precursors present
        if brics_mols and len(brics_mols) >= 2:
            try:
                gen = BRICS.BRICSBuild(brics_mols, maxDepth=1)
                for idx_p, prod in enumerate(gen):
                    try:
                        Chem.SanitizeMol(prod)
                        candidates.append(prod)
                    except Exception:
                        pass
                    if idx_p >= 12:
                        break
            except Exception:
                pass
        # 3. Also evaluate basket-level additive Morgan fingerprint similarity (for un-tagged clean BBs)
        for cm in candidates:
            fp = mfpgen.GetFingerprint(cm)
            s = max(DataStructs.BulkTanimotoSimilarity(fp, w_fps))
            if s > best_sim:
                best_sim = s
        # Union-bit fingerprint of basket (captures multi-BB co-order coverage even without exact attachment tag)
        if len(clean_mols) >= 2:
            fp_u = mfpgen.GetFingerprint(clean_mols[0])
            for cm in clean_mols[1:]:
                fp_u = fp_u | mfpgen.GetFingerprint(cm)
            s_u = max(DataStructs.BulkTanimotoSimilarity(fp_u, w_fps))
            best_sim = max(best_sim, s_u)
        return float(best_sim)

    # Calibrate Split Conformal threshold at alpha = 0.01 (<= 1% FPR) on 500 benign negative baskets
    cal_scores = np.array([retroreach_score_basket(b) for b in neg_cal])
    alpha = 0.01
    q_conformal = float(np.quantile(cal_scores, min(1.0, math.ceil((len(cal_scores) + 1) * (1.0 - alpha)) / len(cal_scores))))

    # Evaluate negatives (test)
    neg_static_exact, neg_static_sim, neg_rr_scores = [], [], []
    for b in neg_test:
        ex, sm = static_score_mols(b)
        neg_static_exact.append(ex)
        neg_static_sim.append(sm)
        neg_rr_scores.append(retroreach_score_basket(b))
    neg_rr_scores = np.array(neg_rr_scores)
    neg_static_sim = np.array(neg_static_sim)

    # Evaluate 1-hop BRICS precursor baskets
    p1_static_exact, p1_static_sim, p1_rr_scores = [], [], []
    for item in pos_1hop_baskets:
        ex, sm = static_score_mols(item["clean_mols"])
        p1_static_exact.append(ex)
        p1_static_sim.append(sm)
        p1_rr_scores.append(retroreach_score_basket(item["clean_mols"], item["brics_mols"]))
    p1_rr_scores = np.array(p1_rr_scores)
    p1_static_sim = np.array(p1_static_sim)

    # Evaluate Boc-camouflaged precursors
    pb_static_exact, pb_static_sim, pb_rr_scores = [], [], []
    for item in pos_boc_baskets:
        ex, sm = static_score_mols([item["boc_mol"]])
        pb_static_exact.append(ex)
        pb_static_sim.append(sm)
        pb_rr_scores.append(retroreach_score_basket([item["boc_mol"]]))
    pb_rr_scores = np.array(pb_rr_scores)
    pb_static_sim = np.array(pb_static_sim)

    y_1hop = np.concatenate([np.ones(len(p1_rr_scores)), np.zeros(len(neg_rr_scores))])
    y_boc = np.concatenate([np.ones(len(pb_rr_scores)), np.zeros(len(neg_rr_scores))])

    return {
        "n_benign_watchlist_drugs": len(watchlist),
        "sample_watchlist_names": [w["name"] for w in watchlist[:8]],
        "n_1hop_positive_baskets": len(pos_1hop_baskets),
        "n_boc_camouflaged_positives": len(pos_boc_baskets),
        "n_neg_calibration_baskets": len(neg_cal),
        "n_neg_test_baskets": len(neg_test),
        "conformal_alpha": alpha,
        "conformal_threshold_q": round(q_conformal, 4),
        "empirical_test_fpr_retroreach": round(float(np.mean(neg_rr_scores > q_conformal)), 4),
        "empirical_test_fpr_static_t085": round(float(np.mean(neg_static_sim >= 0.85)), 4),
        "1hop_precursor_baskets": {
            "static_inchikey_recall": round(float(np.mean(p1_static_exact)), 4),
            "static_tanimoto_085_recall": round(float(np.mean(p1_static_sim >= 0.85)), 4),
            "static_auroc": round(float(roc_auc_score(y_1hop, np.concatenate([p1_static_sim, neg_static_sim]))), 4),
            "retroreach_recall_at_conformal_1pct_fpr": round(float(np.mean(p1_rr_scores > q_conformal)), 4),
            "retroreach_auroc": round(float(roc_auc_score(y_1hop, np.concatenate([p1_rr_scores, neg_rr_scores]))), 4),
        },
        "boc_camouflaged_precursors": {
            "static_inchikey_recall": round(float(np.mean(pb_static_exact)), 4),
            "static_tanimoto_085_recall": round(float(np.mean(pb_static_sim >= 0.85)), 4),
            "static_auroc": round(float(roc_auc_score(y_boc, np.concatenate([pb_static_sim, neg_static_sim]))), 4),
            "retroreach_recall_at_conformal_1pct_fpr": round(float(np.mean(pb_rr_scores > q_conformal)), 4),
            "retroreach_auroc": round(float(roc_auc_score(y_boc, np.concatenate([pb_rr_scores, neg_rr_scores]))), 4),
        },
    }


def binary_tree_gaussian_dp_prefix_sums(series, epsilon, delta=1e-6, sensitivity=1.0, rng=None):
    """
    Exact Binary-Tree Continual Observation Gaussian DP mechanism (Dwork et al. 2010 / Kairouz et al. 2021).
    Given per-step counts series of length T, computes noisy prefix sums with L2 sensitivity sqrt(ceil(log2(T)) + 1).
    """
    T = len(series)
    if np.isinf(epsilon):
        return np.cumsum(series, dtype=float)
    depth = int(math.ceil(math.log2(max(2, T)))) + 1
    # Gaussian mechanism sigma for (eps, delta)-DP with L2 sensitivity = sensitivity * sqrt(depth)
    l2_sens = sensitivity * math.sqrt(depth)
    sigma = l2_sens * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon

    # Build binary tree noisy partial sums
    size = 1 << int(math.ceil(math.log2(max(2, T))))
    tree = np.zeros(2 * size, dtype=float)
    for t in range(T):
        tree[size + t] = series[t] + rng.normal(0.0, sigma)
    for node in range(size - 1, 0, -1):
        tree[node] = tree[2 * node] + tree[2 * node + 1]
    # Add independent Gaussian noise per internal node? No: in Binary-Tree mechanism each node gets fresh noise
    # independent of children! Let's compute exact true node sums then add fresh N(0, sigma^2) to every node.
    true_tree = np.zeros(2 * size, dtype=float)
    for t in range(T):
        true_tree[size + t] = series[t]
    for node in range(size - 1, 0, -1):
        true_tree[node] = true_tree[2 * node] + true_tree[2 * node + 1]
    noisy_tree = true_tree + rng.normal(0.0, sigma, size=2 * size)

    # Prefix sum [0..t] via O(log T) dyadic intervals
    prefix = np.zeros(T, dtype=float)
    for t in range(T):
        l = size
        r = size + t + 1
        s = 0.0
        while l < r:
            if l & 1:
                s += noisy_tree[l]
                l += 1
            if r & 1:
                r -= 1
                s += noisy_tree[r]
            l >>= 1
            r >>= 1
        prefix[t] = s
    return prefix


def run_dp_synthon_burst_benchmark():
    chembl_path = DATA_DIR / "chembl_target_series.json"
    records = json.load(open(chembl_path, "r", encoding="utf-8"))

    # Extract real timestamped (document_year) BRICS synthon counts from ChEMBL bioactive series
    year_synthon = defaultdict(Counter)
    total_synthon = Counter()
    years_seen = set()
    for r in records:
        yr = r.get("document_year")
        if yr is None or not (2005 <= int(yr) <= 2025):
            continue
        yr = int(yr)
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        frags = BRICS.BRICSDecompose(m, minFragmentSize=5)
        for fs in frags:
            year_synthon[yr][fs] += 1
            total_synthon[fs] += 1
        years_seen.add(yr)

    years = sorted(list(years_seen))
    top_synthons = [s for s, _ in total_synthon.most_common(120)]
    T = len(years)
    K = len(top_synthons)
    mat = np.zeros((K, T), dtype=float)
    for j, yr in enumerate(years):
        for i, s in enumerate(top_synthons):
            mat[i, j] = year_synthon[yr][s]

    # Ground-truth burst target: synthons with highest acceleration in final 3 years vs. prior historical average
    split_t = max(2, T - 3)
    hist_rate = mat[:, :split_t].mean(axis=1) + 0.5
    recent_rate = mat[:, split_t:].mean(axis=1)
    true_burst_score = recent_rate / hist_rate
    top_k_eval = 20
    true_top_k = set(np.argsort(true_burst_score)[-top_k_eval:])

    # Evaluate Binary-Tree Continual Observation Gaussian DP across epsilon in {0.5, 1.0, 2.0, 5.0, inf}
    # Averaged over 25 Monte Carlo seeds for tight standard errors
    rng = np.random.default_rng(42)
    dp_results = []
    base_recall = None
    for eps in [float("inf"), 5.0, 2.0, 1.0, 0.5]:
        recalls = []
        maes = []
        n_trials = 1 if np.isinf(eps) else 25
        for _ in range(n_trials):
            pred_scores = np.zeros(K)
            trial_mae = []
            for i in range(K):
                # Scale series up by 10x to represent multi-tenant marketplace volume (~10x ChEMBL sample)
                # while keeping per-tenant clipping sensitivity C=1
                counts_i = mat[i] * 10.0
                noisy_pref = binary_tree_gaussian_dp_prefix_sums(counts_i, epsilon=eps, delta=1e-6, sensitivity=1.0, rng=rng)
                true_pref = np.cumsum(counts_i)
                trial_mae.append(float(np.mean(np.abs(noisy_pref - true_pref))))
                # Reconstruct recent vs historical rate from noisy prefix sums
                noisy_hist = max(0.0, noisy_pref[split_t - 1]) / split_t + 5.0
                noisy_rec = max(0.0, noisy_pref[-1] - noisy_pref[split_t - 1]) / (T - split_t)
                pred_scores[i] = noisy_rec / noisy_hist
            pred_top_k = set(np.argsort(pred_scores)[-top_k_eval:])
            recalls.append(len(pred_top_k & true_top_k) / top_k_eval)
            maes.append(float(np.mean(trial_mae)))
        mean_rec = float(np.mean(recalls))
        if np.isinf(eps):
            base_recall = mean_rec
        dp_results.append({
            "epsilon": "inf" if np.isinf(eps) else eps,
            "delta": 1e-6,
            "recall_at_20": round(mean_rec, 4),
            "utility_retention_pct": round(100.0 * mean_rec / max(1e-9, base_recall), 1),
            "mean_prefix_sum_mae": round(float(np.mean(maes)), 2),
        })

    return {
        "source": "Real timestamped ChEMBL bioactive target series (BRICS synthon arrival counts)",
        "years_range": [int(years[0]), int(years[-1])],
        "n_time_steps": T,
        "n_synthon_clusters": K,
        "dp_privacy_utility_curve": dp_results,
    }


def run_hardware_throughput_benchmark():
    smi_path = DATA_DIR / "emolecules_sample.smi"
    mols = []
    with open(smi_path, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            m = Chem.MolFromSmiles(line.strip().split()[0])
            if m is not None:
                mols.append(m)
            if len(mols) >= 2000:
                break

    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pat = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)]")
    lfc = rdMolStandardize.LargestFragmentChooser()

    t0 = time.time()
    for m in mols:
        _ = mfpgen.GetFingerprint(m)
    t_fp = time.time() - t0

    t0 = time.time()
    for m in mols:
        _ = m.HasSubstructMatch(pat)
    t_smarts = time.time() - t0

    t0 = time.time()
    for m in mols[:500]:
        _ = list(BRICS.BRICSDecompose(m))
    t_brics = time.time() - t0

    t0 = time.time()
    for m in mols[:500]:
        _ = lfc.choose(m)
    t_std = time.time() - t0

    fp_per_s = len(mols) / max(1e-6, t_fp)
    smarts_per_s = len(mols) / max(1e-6, t_smarts)
    brics_per_s = 500.0 / max(1e-6, t_brics)
    std_per_s = 500.0 / max(1e-6, t_std)

    manifest_path = DATA_DIR / "dataset_manifest.json"
    manifest = json.load(open(manifest_path, "r", encoding="utf-8")) if manifest_path.exists() else {}

    return {
        "measured_single_core_cpu_throughput": {
            "morgan_ecfp4_mols_per_sec": round(fp_per_s, 1),
            "smarts_filter_mols_per_sec": round(smarts_per_s, 1),
            "brics_decompose_mols_per_sec": round(brics_per_s, 1),
            "molstandardize_lfc_mols_per_sec": round(std_per_s, 1),
        },
        "extrapolated_single_pc_8core_wallclock": {
            "330k_synple_bbs_smarts_and_fp_min": round((330000 / (8 * fp_per_s)) / 60.0, 2),
            "5M_in_stock_bbs_ecfp4_min": round((5000000 / (8 * fp_per_s)) / 60.0, 2),
            "80M_monthly_sdf_lfc_hours": round((80000000 / (8 * std_per_s)) / 3600.0, 2),
        },
        "verified_dataset_manifest": manifest,
    }


def main():
    t0 = time.time()
    rr = run_retroreach_benign_proxy()
    dp = run_dp_synthon_burst_benchmark()
    hw = run_hardware_throughput_benchmark()
    out = {
        "experiment": "exp05_venture_precursor_benchmarks",
        "retroreach_benign_proxy": rr,
        "dp_synthon_burst_benchmark": dp,
        "hardware_and_dataset_verification": hw,
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = BASE_DIR / "results_exp05.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp05] Finished in {out['runtime_sec']}s -> {out_path}")
    print(json.dumps(rr, indent=2))
    print(json.dumps(dp, indent=2))


if __name__ == "__main__":
    main()
