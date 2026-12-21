"""
Experiment 06 (Cycle 2): DMSO / Cryo-Storage Precipitation Risk & Conformalized Quantile Regression
(Tests FRN-ML-01 CryoMeniscus-SurvGNN).
Uses TWO real experimental public datasets:
  1. AqSolDB (9,982 real experimental aqueous logS measurements, Harvard Dataverse 3407241)
  2. Real Experimental DMSO Fragment Precipitation Dataset (788 compounds, Zenodo 10.5281/zenodo.4767511)
  3. Prospective risk screening across 5,000 real eMolecules catalog structures (2026-12-01/version.smi.gz)
     before Echo acoustic plating.
Strictly leak-free Bemis-Murcko scaffold splits!
"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
import lightgbm as lgb

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def featurize_mol(m, mfpgen):
    fp = mfpgen.GetFingerprintAsNumPy(m).astype(np.float32)
    desc = np.array([
        Descriptors.MolWt(m),
        Descriptors.MolLogP(m),
        Descriptors.TPSA(m),
        Descriptors.NumHDonors(m),
        Descriptors.NumHAcceptors(m),
        Descriptors.NumRotatableBonds(m),
        Descriptors.NumAromaticRings(m),
        Descriptors.FractionCSP3(m),
        Descriptors.RingCount(m),
        Descriptors.HeavyAtomCount(m),
    ], dtype=np.float32)
    return np.concatenate([fp, desc])


def murcko_split_indices(scaffolds, frac_tr=0.65, frac_cal=0.15, seed=42):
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
        elif frac_cal > 0 and len(cal) < frac_cal * n:
            cal.extend(groups[k])
        else:
            te.extend(groups[k])
    return tr, cal, te


def run_aqsoldb_cqr_and_emolecules_screen(mfpgen):
    df = pd.read_csv(DATA_DIR / "aqsoldb_real.csv", sep="\t", on_bad_lines="skip")
    df = df.dropna(subset=["SMILES", "Solubility"]).copy()

    X_list, y_list, scafs = [], [], []
    for smi, sol in zip(df["SMILES"], df["Solubility"]):
        m = Chem.MolFromSmiles(str(smi))
        if m is None or m.GetNumHeavyAtoms() < 4:
            continue
        try:
            sol_f = float(sol)
        except ValueError:
            continue
        if not np.isfinite(sol_f):
            continue
        X_list.append(featurize_mol(m, mfpgen))
        y_list.append(sol_f)
        scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m))

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.float32)
    tr, cal, te = murcko_split_indices(scafs, frac_tr=0.65, frac_cal=0.15, seed=42)

    alpha = 0.10
    m_pt = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    m_lo = lgb.LGBMRegressor(objective="quantile", alpha=alpha / 2, n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    m_hi = lgb.LGBMRegressor(objective="quantile", alpha=1 - alpha / 2, n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)

    m_pt.fit(X[tr], y[tr])
    m_lo.fit(X[tr], y[tr])
    m_hi.fit(X[tr], y[tr])

    # Split CQR calibration
    q_lo_cal, q_hi_cal = m_lo.predict(X[cal]), m_hi.predict(X[cal])
    scores_cal = np.maximum(q_lo_cal - y[cal], y[cal] - q_hi_cal)
    q_cqr = float(np.quantile(scores_cal, min(1.0, np.ceil((len(scores_cal) + 1) * (1 - alpha)) / len(scores_cal))))

    y_pt_te = m_pt.predict(X[te])
    q_lo_te, q_hi_te = m_lo.predict(X[te]), m_hi.predict(X[te])
    lo_cqr = q_lo_te - q_cqr
    hi_cqr = q_hi_te + q_cqr

    raw_cov = float(np.mean((y[te] >= q_lo_te) & (y[te] <= q_hi_te)))
    cqr_cov = float(np.mean((y[te] >= lo_cqr) & (y[te] <= hi_cqr)))
    cqr_width = float(np.mean(hi_cqr - lo_cqr))

    # High-risk precipitation flag: true experimental logS < -4.0 (< 100 uM aqueous solubility -> precipitates on DMSO->water hydration!)
    y_risk_te = (y[te] < -4.0).astype(int)
    auroc_risk = float(roc_auc_score(y_risk_te, -y_pt_te))
    prauc_risk = float(average_precision_score(y_risk_te, -y_pt_te))
    # Recall of true logS < -4.0 compounds when flagging tubes whose CQR lower bound < -4.0 vs. point pred < -4.0
    rec_pt = float(np.mean(y_pt_te[y_risk_te == 1] < -4.0))
    rec_cqr = float(np.mean(lo_cqr[y_risk_te == 1] < -4.0))
    flag_rate_pt = float(np.mean(y_pt_te < -4.0))
    flag_rate_cqr = float(np.mean(lo_cqr < -4.0))

    # Prospective screening across 5,000 real eMolecules catalog compounds before Echo acoustic plating
    emol_X = []
    with open(DATA_DIR / "emolecules_sample.smi", "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            m = Chem.MolFromSmiles(line.strip().split()[0])
            if m is None:
                continue
            frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
            if len(frags) > 1:
                m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
            if m.GetNumHeavyAtoms() >= 5:
                emol_X.append(featurize_mol(m, mfpgen))
            if len(emol_X) >= 5000:
                break
    X_emol = np.vstack(emol_X)
    emol_pt = m_pt.predict(X_emol)
    emol_lo = m_lo.predict(X_emol) - q_cqr
    emol_hi = m_hi.predict(X_emol) + q_cqr

    return {
        "dataset": "AqSolDB (Harvard Dataverse 3407241, Sorkun et al. Sci. Data 2019)",
        "n_valid_molecules": int(len(y)),
        "n_train_murcko": len(tr),
        "n_cal_murcko": len(cal),
        "n_test_murcko": len(te),
        "point_pred_test_mae_logS": round(float(mean_absolute_error(y[te], y_pt_te)), 4),
        "point_pred_test_r2": round(float(r2_score(y[te], y_pt_te)), 4),
        "alpha": alpha,
        "uncalibrated_qr_coverage": round(raw_cov, 4),
        "cqr_empirical_coverage": round(cqr_cov, 4),
        "cqr_mean_width_logS": round(cqr_width, 3),
        "precipitation_risk_logS_lt_minus4": {
            "test_prevalence": round(float(y_risk_te.mean()), 4),
            "roc_auc": round(auroc_risk, 4),
            "pr_auc": round(prauc_risk, 4),
            "point_pred_recall": round(rec_pt, 4),
            "point_pred_flag_rate": round(flag_rate_pt, 4),
            "cqr_lower_bound_recall": round(rec_cqr, 4),
            "cqr_lower_bound_flag_rate": round(flag_rate_cqr, 4),
        },
        "emolecules_5000_prospective_echo_screen": {
            "n_catalog_compounds": int(len(X_emol)),
            "predicted_high_risk_point_lt_minus4_pct": round(100.0 * float(np.mean(emol_pt < -4.0)), 2),
            "predicted_high_risk_cqr_lower_lt_minus4_pct": round(100.0 * float(np.mean(emol_lo < -4.0)), 2),
            "predicted_severe_insoluble_point_lt_minus5_pct": round(100.0 * float(np.mean(emol_pt < -5.0)), 2),
            "median_predicted_logS": round(float(np.median(emol_pt)), 3),
            "mean_cqr_uncertainty_width_logS": round(float(np.mean(emol_hi - emol_lo)), 3),
        },
    }


def run_dmso_precipitation_benchmark(mfpgen):
    """Real experimental DMSO precipitation dataset (788 fragments, Zenodo 10.5281/zenodo.4767511)."""
    df = pd.read_excel(DATA_DIR / "dmso_precip_pict.xlsx")
    X_list, y_list, scafs = [], [], []
    for smi, lbl in zip(df["SMILES"], df["DMSO_solubility_class_label(1mM_threshold)"]):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        X_list.append(featurize_mol(m, mfpgen))
        # Label 1 = Soluble, 0 = Insoluble/Precipitates -> predict precipitation risk (1 = precipitates!)
        y_list.append(1 - int(lbl))
        scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m))

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.int32)
    tr, _, te = murcko_split_indices(scafs, frac_tr=0.75, frac_cal=0.0, seed=42)

    clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, class_weight="balanced", random_state=42, verbose=-1)
    clf.fit(X[tr], y[tr])
    probs = clf.predict_proba(X[te])[:, 1]
    return {
        "dataset": "Real Experimental DMSO Fragment Precipitation (Zenodo 10.5281/zenodo.4767511)",
        "n_molecules": int(len(y)),
        "precipitation_prevalence_1mM": round(float(y.mean()), 4),
        "n_train_murcko": len(tr),
        "n_test_murcko": len(te),
        "test_precip_count": int(y[te].sum()),
        "murcko_split_roc_auc": round(float(roc_auc_score(y[te], probs)), 4) if y[te].sum() > 0 else None,
        "murcko_split_pr_auc": round(float(average_precision_score(y[te], probs)), 4) if y[te].sum() > 0 else None,
    }


def main():
    t0 = time.time()
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    aq = run_aqsoldb_cqr_and_emolecules_screen(mfpgen)
    dmso = run_dmso_precipitation_benchmark(mfpgen)
    out = {
        "experiment": "exp06_dmso_cryo_precipitation",
        "aqsoldb_cqr_and_emolecules_screen": aq,
        "real_dmso_precipitation_benchmark": dmso,
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = BASE_DIR / "results_exp06.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Exp06] Finished in {out['runtime_sec']}s -> {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
