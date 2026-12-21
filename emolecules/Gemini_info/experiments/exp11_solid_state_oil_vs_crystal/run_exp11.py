"""
Experiment 11 (Cycle 3): Solid-State Oil/Gum vs. Crystalline Solid Prediction (Tests FRN-ML-08 SolidState-MPNN).
Uses the real Jean-Claude Bradley Open Melting Point Dataset (Figshare 10.6084/m9.figshare.1031637,
files 1503990 & 1503991) with strict Bemis-Murcko scaffold split, Split CQR (alpha=0.10),
binary oil/gum (Tm < 25 C) vs. crystalline solid (Tm >= 80 C) classification, and prospective
screening across 5,000 real eMolecules BBs for Frontier Newark DE weigh-out risk.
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


def featurize(m, mfpgen):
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


def main():
    t0 = time.time()
    # Prefer the DoublePlusGood curated Bradley melting point Excel file (1503991 or 1503990)
    xlsx_path = DATA_DIR / "bradley_figshare_full.dat"
    if not xlsx_path.exists():
        xlsx_path = DATA_DIR / "bradley_figshare_dpg.dat"
    df = pd.read_excel(xlsx_path, engine="openpyxl")
    # Identify SMILES and Melting Point (C) columns dynamically
    smi_col = [c for c in df.columns if "smi" in str(c).lower()][0]
    mp_col = [c for c in df.columns if "mp" in str(c).lower() or "melt" in str(c).lower() or "temp" in str(c).lower()][0]
    df = df.dropna(subset=[smi_col, mp_col]).copy()

    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    X_list, y_list, scafs = [], [], []
    for smi, mp in zip(df[smi_col], df[mp_col]):
        try:
            mp_f = float(mp)
        except (ValueError, TypeError):
            continue
        if not (-150.0 <= mp_f <= 450.0):
            continue
        m = Chem.MolFromSmiles(str(smi))
        if m is None or m.GetNumHeavyAtoms() < 4:
            continue
        X_list.append(featurize(m, mfpgen))
        y_list.append(mp_f)
        scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m))

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.float32)

    # Strict Bemis-Murcko scaffold split (65% train / 15% cal / 20% test)
    rng = np.random.default_rng(42)
    groups = {}
    for i, s in enumerate(scafs):
        groups.setdefault(s, []).append(i)
    keys = list(groups.keys())
    rng.shuffle(keys)
    tr, cal, te = [], [], []
    n = len(y)
    for k in keys:
        if len(tr) < 0.65 * n:
            tr.extend(groups[k])
        elif len(cal) < 0.15 * n:
            cal.extend(groups[k])
        else:
            te.extend(groups[k])

    alpha = 0.10
    m_pt = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    m_lo = lgb.LGBMRegressor(objective="quantile", alpha=alpha / 2, n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    m_hi = lgb.LGBMRegressor(objective="quantile", alpha=1 - alpha / 2, n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    m_pt.fit(X[tr], y[tr])
    m_lo.fit(X[tr], y[tr])
    m_hi.fit(X[tr], y[tr])

    q_lo_cal, q_hi_cal = m_lo.predict(X[cal]), m_hi.predict(X[cal])
    scores_cal = np.maximum(q_lo_cal - y[cal], y[cal] - q_hi_cal)
    q_cqr = float(np.quantile(scores_cal, min(1.0, np.ceil((len(scores_cal) + 1) * (1 - alpha)) / len(scores_cal))))

    y_pt_te = m_pt.predict(X[te])
    q_lo_te, q_hi_te = m_lo.predict(X[te]), m_hi.predict(X[te])
    lo_cqr, hi_cqr = q_lo_te - q_cqr, q_hi_te + q_cqr

    raw_cov = float(np.mean((y[te] >= q_lo_te) & (y[te] <= q_hi_te)))
    cqr_cov = float(np.mean((y[te] >= lo_cqr) & (y[te] <= hi_cqr)))

    # Oil/liquid/gum (Tm < 25 C) vs. Crystalline Solid (Tm >= 80 C)
    y_oil_te = (y[te] < 25.0).astype(int)
    y_cryst_te = (y[te] >= 80.0).astype(int)
    oil_auc = float(roc_auc_score(y_oil_te, -y_pt_te))
    oil_prauc = float(average_precision_score(y_oil_te, -y_pt_te))
    cryst_auc = float(roc_auc_score(y_cryst_te, y_pt_te))

    # Prospective screen across 5,000 real eMolecules BBs for Frontier Newark DE weigh-out risk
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
                emol_X.append(featurize(m, mfpgen))
            if len(emol_X) >= 5000:
                break
    X_emol = np.vstack(emol_X)
    emol_tm = m_pt.predict(X_emol)
    emol_lo = m_lo.predict(X_emol) - q_cqr

    out = {
        "experiment": "exp11_solid_state_oil_vs_crystal",
        "dataset": f"Jean-Claude Bradley Open Melting Point Dataset (Figshare 10.6084/m9.figshare.1031637, {xlsx_path.name})",
        "n_valid_compounds": int(len(y)),
        "n_train_murcko": len(tr),
        "n_cal_murcko": len(cal),
        "n_test_murcko": len(te),
        "melting_point_regression": {
            "test_mae_C": round(float(mean_absolute_error(y[te], y_pt_te)), 2),
            "test_r2": round(float(r2_score(y[te], y_pt_te)), 4),
            "uncalibrated_qr_coverage": round(raw_cov, 4),
            "cqr_empirical_coverage": round(cqr_cov, 4),
            "cqr_mean_width_C": round(float(np.mean(hi_cqr - lo_cqr)), 1),
        },
        "physical_state_classification_murcko_test": {
            "oil_liquid_lt_25C_prevalence": round(float(y_oil_te.mean()), 4),
            "oil_liquid_lt_25C_roc_auc": round(oil_auc, 4),
            "oil_liquid_lt_25C_pr_auc": round(oil_prauc, 4),
            "crystalline_ge_80C_prevalence": round(float(y_cryst_te.mean()), 4),
            "crystalline_ge_80C_roc_auc": round(cryst_auc, 4),
        },
        "emolecules_5000_frontier_newark_weighout_screen": {
            "n_bbs_screened": int(len(X_emol)),
            "predicted_oil_gum_lt_25C_pct": round(100.0 * float(np.mean(emol_tm < 25.0)), 2),
            "predicted_low_melting_gum_25_to_80C_pct": round(100.0 * float(np.mean((emol_tm >= 25.0) & (emol_tm < 80.0))), 2),
            "predicted_crystalline_solid_ge_80C_pct": round(100.0 * float(np.mean(emol_tm >= 80.0)), 2),
            "cqr_conservative_oil_risk_lower_lt_25C_pct": round(100.0 * float(np.mean(emol_lo < 25.0)), 2),
            "median_predicted_Tm_C": round(float(np.median(emol_tm)), 1),
        },
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = BASE_DIR / "results_exp11.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Exp11] Finished in {out['runtime_sec']}s -> {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
