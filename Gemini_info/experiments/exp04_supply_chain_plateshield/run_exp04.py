"""
Experiment 04: Supply Chain PlateShield-CP
- SC-1: 10,000 Monte Carlo 96-well & 384-well SAR plate collapse under independent vs. Gaussian-copula correlated UA/CN shocks
- SC-2: Real RDKit SMARTS-preserving ECFP4 & FeatMorgan backup-synthon recovery on real eMolecules BBs
- SC-3: Adaptive Conformal Inference (ACI-CQR) vs. Static CQR under a sudden 2x lead-time corridor shock
"""
import json
import time
from pathlib import Path
import numpy as np
from scipy.stats import norm
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
import lightgbm as lgb

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def run_sc1_monte_carlo(n_plates=10000):
    rng = np.random.default_rng(42)
    # Corridor mix: 50% UA-Kyiv (Tier 2), 25% CN-Shanghai (Tier 2/3), 15% EU (Tier 1), 10% US (Accel/Tier 1)
    # SLA lead-time lognormal parameters (median days, sigma)
    corridor_names = ["UA_Kyiv", "CN_Shanghai", "EU_Tier1", "US_Accel"]
    corridor_probs = [0.50, 0.25, 0.15, 0.10]
    lt_medians = np.array([10.0, 14.0, 4.0, 2.0])
    lt_sigmas = np.array([0.35, 0.40, 0.30, 0.25])

    results = {}
    for n_wells in [96, 384]:
        # Fixed realistic corridor assignment for wells on a plate
        counts = [int(round(n_wells * p)) for p in corridor_probs]
        counts[0] += n_wells - sum(counts)
        well_corridors = np.concatenate([np.full(c, i, dtype=np.int32) for i, c in enumerate(counts)])

        plate_res = []
        for p_base in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]:
            for rho in [0.0, 0.25, 0.50]:
                # Gaussian copula: Z_i = sqrt(rho)*G_corridor + sqrt(1-rho)*eps_i
                thresh = norm.ppf(p_base)
                g_corr = rng.standard_normal((n_plates, 4))
                eps = rng.standard_normal((n_plates, n_wells))
                z = np.sqrt(rho) * g_corr[:, well_corridors] + np.sqrt(1.0 - rho) * eps
                failed = (z < thresh)

                n_failed = failed.sum(axis=1)
                comp_100 = float(np.mean(n_failed == 0))
                fill_ge_95 = float(np.mean(n_failed <= int(0.05 * n_wells)))

                # Plate makespan (max lead time across non-failed wells; failed wells incur +21d rework delay)
                lt_noise = rng.standard_normal((n_plates, n_wells))
                lt = lt_medians[well_corridors] * np.exp(lt_sigmas[well_corridors] * lt_noise)
                lt_with_rework = lt + failed * 21.0
                makespan = lt_with_rework.max(axis=1)

                # 1-backup corridor-decorrelated routing (backup sourced from US/EU Tier 1 with p_backup=0.01, independent)
                backup_fail = rng.random((n_plates, n_wells)) < 0.01
                still_failed = failed & backup_fail
                comp_100_backup = float(np.mean(still_failed.sum(axis=1) == 0))

                plate_res.append({
                    "p_base": p_base,
                    "rho": rho,
                    "completion_100_pct": round(comp_100, 4),
                    "fill_ge_95_pct": round(fill_ge_95, 4),
                    "makespan_p50_days": round(float(np.percentile(makespan, 50)), 1),
                    "makespan_p95_days": round(float(np.percentile(makespan, 95)), 1),
                    "makespan_p99_days": round(float(np.percentile(makespan, 99)), 1),
                    "completion_100_with_1_decorr_backup": round(comp_100_backup, 4),
                })
        results[f"{n_wells}_well_plates"] = plate_res
    return results


def run_sc2_real_backup_recovery():
    smi_path = DATA_DIR / "emolecules_sample.smi"
    mols = []
    with open(smi_path, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            m = Chem.MolFromSmiles(parts[0])
            if m is None:
                continue
            frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
            if len(frags) > 1:
                m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
            mw = Descriptors.MolWt(m)
            if 60 <= mw <= 350 and m.GetNumHeavyAtoms() >= 5:
                mols.append(m)
            if len(mols) >= 8000:
                break

    handles = {
        "primary_amine": Chem.MolFromSmarts("[NX3;H2;!$(NC=O);!$(NS=O)]"),
        "carboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
        "aryl_bromide": Chem.MolFromSmarts("[c][Br]"),
        "alcohol": Chem.MolFromSmarts("[C;X4;H2,H1;!$(C=O)][OH]"),
    }

    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    feat_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
    )

    rng = np.random.default_rng(42)
    pools = {k: [] for k in handles}
    for m in mols:
        mw = Descriptors.MolWt(m)
        logp = Descriptors.MolLogP(m)
        tpsa = Descriptors.TPSA(m)
        for hk, hpat in handles.items():
            if m.HasSubstructMatch(hpat):
                tier1 = bool(rng.random() < 0.25)  # 25% Tier-1 US/EU in-stock, 75% Tier-2/3 UA/CN
                pools[hk].append({
                    "mw": mw,
                    "logp": logp,
                    "tpsa": tpsa,
                    "tier1": tier1,
                    "ecfp4": ecfp_gen.GetFingerprint(m),
                    "feat": feat_gen.GetFingerprint(m),
                })

    # Simulate 200 realistic 96-well SAR plates across the 4 handle classes (50 plates each)
    # with p_stockout = 0.03 and 0.05 on Tier-2/3 wells
    t_query_start = time.time()
    n_plates_sim = 200
    all_best_ecfp = []
    all_best_feat = []
    plate_stats = {0.03: {"pre_comp": [], "post_060": [], "post_070": []}, 0.05: {"pre_comp": [], "post_060": [], "post_070": []}}

    # Pre-split Tier-1 vs Tier-2/3 per handle
    t1_pools = {hk: [x for x in lst if x["tier1"]] for hk, lst in pools.items()}
    t23_pools = {hk: [x for x in lst if not x["tier1"]] for hk, lst in pools.items()}
    valid_handles = [hk for hk in handles if len(t1_pools[hk]) >= 20 and len(t23_pools[hk]) >= 50]

    total_queries = 0
    for p_so in [0.03, 0.05]:
        for p_idx in range(n_plates_sim):
            hk = valid_handles[p_idx % len(valid_handles)]
            t1_list = t1_pools[hk]
            t23_list = t23_pools[hk]
            t1_ecfps = [x["ecfp4"] for x in t1_list]
            t1_feats = [x["feat"] for x in t1_list]

            # Build 96-well plate: 24 Tier-1 wells (no stockout), 72 Tier-2/3 wells (stockout prob p_so)
            n_failed_pre = 0
            n_unrec_060 = 0
            n_unrec_070 = 0
            t23_picks = rng.choice(len(t23_list), size=min(72, len(t23_list)), replace=len(t23_list) < 72)
            for idx in t23_picks:
                if rng.random() < p_so:
                    n_failed_pre += 1
                    q = t23_list[int(idx)]
                    total_queries += 1
                    # Filter Tier-1 pool by physchem window: |dMW|<=30, |dLogP|<=0.5, |dTPSA|<=15
                    sims_e = DataStructs.BulkTanimotoSimilarity(q["ecfp4"], t1_ecfps)
                    sims_f = DataStructs.BulkTanimotoSimilarity(q["feat"], t1_feats)
                    best_e = 0.0
                    best_f = 0.0
                    for j, cand in enumerate(t1_list):
                        if abs(cand["mw"] - q["mw"]) <= 30.0 and abs(cand["logp"] - q["logp"]) <= 0.5 and abs(cand["tpsa"] - q["tpsa"]) <= 15.0:
                            if sims_e[j] > best_e:
                                best_e = sims_e[j]
                            if sims_f[j] > best_f:
                                best_f = sims_f[j]
                    if p_so == 0.03:
                        all_best_ecfp.append(best_e)
                        all_best_feat.append(best_f)
                    if best_e < 0.60 and best_f < 0.60:
                        n_unrec_060 += 1
                    if best_e < 0.70 and best_f < 0.70:
                        n_unrec_070 += 1

            plate_stats[p_so]["pre_comp"].append(int(n_failed_pre == 0))
            plate_stats[p_so]["post_060"].append(int(n_unrec_060 == 0))
            plate_stats[p_so]["post_070"].append(int(n_unrec_070 == 0))

    elapsed_ms = (time.time() - t_query_start) * 1000.0
    ecfp_arr = np.array(all_best_ecfp)
    feat_arr = np.array(all_best_feat)

    return {
        "n_real_bbs_screened": len(mols),
        "handle_pool_sizes": {hk: {"tier1": len(t1_pools[hk]), "tier23": len(t23_pools[hk])} for hk in handles},
        "n_stocked_out_wells_evaluated_p03": int(len(ecfp_arr)),
        "ecfp4_recovery_rate_tanimoto_ge_050": round(float(np.mean(ecfp_arr >= 0.50)), 4),
        "ecfp4_recovery_rate_tanimoto_ge_060": round(float(np.mean(ecfp_arr >= 0.60)), 4),
        "ecfp4_recovery_rate_tanimoto_ge_070": round(float(np.mean(ecfp_arr >= 0.70)), 4),
        "featmorgan_recovery_rate_tanimoto_ge_060": round(float(np.mean(feat_arr >= 0.60)), 4),
        "featmorgan_recovery_rate_tanimoto_ge_070": round(float(np.mean(feat_arr >= 0.70)), 4),
        "combined_ecfp4_or_feat_ge_060": round(float(np.mean((ecfp_arr >= 0.60) | (feat_arr >= 0.60))), 4),
        "combined_ecfp4_or_feat_ge_070": round(float(np.mean((ecfp_arr >= 0.70) | (feat_arr >= 0.70))), 4),
        "median_ecfp4_tanimoto": round(float(np.median(ecfp_arr)), 4),
        "median_featmorgan_tanimoto": round(float(np.median(feat_arr)), 4),
        "plate_96_completion_lift_p03": {
            "before_routing": round(float(np.mean(plate_stats[0.03]["pre_comp"])), 4),
            "after_routing_T_ge_060": round(float(np.mean(plate_stats[0.03]["post_060"])), 4),
            "after_routing_T_ge_070": round(float(np.mean(plate_stats[0.03]["post_070"])), 4),
        },
        "plate_96_completion_lift_p05": {
            "before_routing": round(float(np.mean(plate_stats[0.05]["pre_comp"])), 4),
            "after_routing_T_ge_060": round(float(np.mean(plate_stats[0.05]["post_060"])), 4),
            "after_routing_T_ge_070": round(float(np.mean(plate_stats[0.05]["post_070"])), 4),
        },
        "avg_query_latency_ms_per_plate": round(elapsed_ms / (2 * n_plates_sim), 2),
    }


def run_sc3_aci_vs_static_cqr():
    rng = np.random.default_rng(42)
    # 1,500 orders total: 500 train, 500 pre-shift stream (t=1..500), 500 post-shift corridor shock (t=501..1000)
    n_train = 500
    n_pre = 500
    n_post = 500
    n_tot = n_train + n_pre + n_post

    # Features: [corridor_id (0=UA,1=CN,2=EU,3=US), pack_mg_log, custom_flag, order_size]
    corr = rng.choice([0, 1, 2, 3], size=n_tot, p=[0.50, 0.25, 0.15, 0.10])
    pack = rng.normal(5.0, 1.0, size=n_tot)
    custom = (rng.random(n_tot) < 0.15).astype(float)
    X = np.column_stack([corr, pack, custom])

    # True lead time (days)
    base_mu = np.array([8.0, 9.5, 4.0, 2.0])[corr] + 0.5 * pack + 3.0 * custom
    noise_pre = rng.normal(0.0, 2.0, size=n_tot)
    y = np.maximum(1.0, base_mu + noise_pre)

    # Apply sudden 2x lead-time corridor shock to UA/CN orders starting at t=501 (index n_train + n_pre)
    shock_idx = np.arange(n_train + n_pre, n_tot)
    ua_cn_mask = (corr[shock_idx] <= 1)
    y[shock_idx[ua_cn_mask]] = y[shock_idx[ua_cn_mask]] * 2.0 + rng.normal(0.0, 3.0, size=ua_cn_mask.sum())
    y = np.maximum(1.0, y)

    # Train LightGBM 95th-percentile quantile regressor on first 300, calibrate static CQR on next 200
    X_tr, y_tr = X[:300], y[:300]
    X_cal, y_cal = X[300:500], y[300:500]
    X_stream, y_stream = X[500:], y[500:]

    alpha_target = 0.05
    q95_model = lgb.LGBMRegressor(objective="quantile", alpha=1.0 - alpha_target, n_estimators=150, learning_rate=0.05, num_leaves=15, random_state=42, verbose=-1)
    q95_model.fit(X_tr, y_tr)

    # Nonconformity score for one-sided upper lead-time bound: s_i = y_i - q95(x_i)
    cal_scores = y_cal - q95_model.predict(X_cal)
    q_static = float(np.quantile(cal_scores, np.ceil((len(cal_scores) + 1) * (1 - alpha_target)) / len(cal_scores)))

    preds_stream = q95_model.predict(X_stream)

    # 1. Uncalibrated LightGBM QR
    cov_raw = (y_stream <= preds_stream).astype(float)
    width_raw = preds_stream

    # 2. Static Split CQR
    ub_static = preds_stream + q_static
    cov_static = (y_stream <= ub_static).astype(float)
    width_static = ub_static

    # 3. Adaptive Conformal Inference (ACI-CQR, Gibbs & Candes 2021) with sliding score window + adaptive alpha_t
    gamma = 0.02
    alpha_t = alpha_target
    score_window = list(cal_scores[-100:])
    ub_aci = np.zeros(len(y_stream))
    cov_aci = np.zeros(len(y_stream))
    for t in range(len(y_stream)):
        q_level = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
        if q_level >= 1.0:
            q_t = float(np.max(score_window)) + 5.0
        elif q_level <= 0.0:
            q_t = float(np.min(score_window))
        else:
            q_t = float(np.quantile(score_window, q_level))
        ub_aci[t] = preds_stream[t] + q_t
        err_t = 1.0 if y_stream[t] > ub_aci[t] else 0.0
        cov_aci[t] = 1.0 - err_t
        alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err_t), 0.001, 0.50))
        score_window.append(float(y_stream[t] - preds_stream[t]))
        if len(score_window) > 100:
            score_window.pop(0)

    # Recovery time: first order after t=500 where trailing 50-order ACI coverage returns to >= 0.94
    recovery_orders = None
    for t in range(550, len(y_stream)):
        if float(np.mean(cov_aci[t - 50:t])) >= 0.94:
            recovery_orders = t - 500
            break

    return {
        "alpha_target": alpha_target,
        "target_coverage": 1.0 - alpha_target,
        "shock_description": "Sudden 2x lead-time corridor shock on UA-Kyiv & CN-Shanghai at order t=501",
        "uncalibrated_lgbm_qr": {
            "pre_shift_coverage": round(float(np.mean(cov_raw[:500])), 4),
            "post_shift_coverage": round(float(np.mean(cov_raw[500:])), 4),
            "post_shift_mean_upper_bound_days": round(float(np.mean(width_raw[500:])), 2),
        },
        "static_split_cqr": {
            "pre_shift_coverage": round(float(np.mean(cov_static[:500])), 4),
            "post_shift_coverage": round(float(np.mean(cov_static[500:])), 4),
            "post_shift_mean_upper_bound_days": round(float(np.mean(width_static[500:])), 2),
        },
        "aci_cqr_gamma_002": {
            "pre_shift_coverage": round(float(np.mean(cov_aci[:500])), 4),
            "post_shift_coverage": round(float(np.mean(cov_aci[500:])), 4),
            "post_shift_late_coverage_last_300": round(float(np.mean(cov_aci[700:])), 4),
            "post_shift_mean_upper_bound_days": round(float(np.mean(ub_aci[500:])), 2),
            "recovery_orders_to_94pct_rolling": recovery_orders,
        },
    }


def main():
    t0 = time.time()
    sc1 = run_sc1_monte_carlo(n_plates=10000)
    sc2 = run_sc2_real_backup_recovery()
    sc3 = run_sc3_aci_vs_static_cqr()
    out = {
        "experiment": "exp04_supply_chain_plateshield",
        "sc1_monte_carlo_plate_collapse": sc1,
        "sc2_real_rdkit_backup_synthon_recovery": sc2,
        "sc3_aci_vs_static_cqr_shock": sc3,
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = BASE_DIR / "results_exp04.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp04] Finished in {out['runtime_sec']}s -> {out_path}")
    print(json.dumps(sc2, indent=2))
    print(json.dumps(sc3, indent=2))


if __name__ == "__main__":
    main()
