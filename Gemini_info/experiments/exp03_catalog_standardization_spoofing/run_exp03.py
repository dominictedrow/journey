"""
Experiment 03: Multi-Vendor Catalog Standardization Collision Audit (RDKit MolStandardize)
& Vendor Spoofing Anomaly Detection (IsolationForest + LightGBM).
"""
import json
import time
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, inchi
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
import lightgbm as lgb

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def load_real_molecules(max_mols=3000):
    mols = []
    source = ""
    smi_path = DATA_DIR / "emolecules_sample.smi"
    if smi_path.exists():
        source = "eMolecules Free Dump (emolecules_sample.smi)"
        with open(smi_path, "r", encoding="utf-8") as f:
            _ = f.readline()
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                m = Chem.MolFromSmiles(parts[0])
                if m is not None and 6 <= m.GetNumHeavyAtoms() <= 40:
                    mols.append((parts[0], m))
                if len(mols) >= max_mols:
                    break
    if len(mols) < 2000:
        chembl_path = DATA_DIR / "chembl_target_series.json"
        if chembl_path.exists():
            source += " + ChEMBL"
            for r in json.load(open(chembl_path, "r", encoding="utf-8")):
                m = Chem.MolFromSmiles(r["smiles"])
                if m is not None:
                    mols.append((r["smiles"], m))
                if len(mols) >= max_mols:
                    break
    return mols, source


def standardize_mol(mol, lfc, uncharger, te):
    m = lfc.choose(mol)
    m = uncharger.uncharge(m)
    try:
        m = te.Canonicalize(m)
    except Exception:
        pass
    return m


def safe_inchikey(mol):
    try:
        return inchi.MolToInchiKey(mol)
    except Exception:
        return ""


def main():
    t0 = time.time()
    mols, source = load_real_molecules(max_mols=3000)
    n = len(mols)
    print(f"[Exp03] Loaded {n} real structures from {source}")

    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(16)
    te.SetMaxTransforms(64)

    # 1. Baseline Catalog Structural Composition Audit
    n_salts_raw = 0
    n_chiral_raw = 0
    n_tautomer_mutable = 0
    canon_parents = []
    for raw_smi, m in mols:
        if "." in raw_smi:
            n_salts_raw += 1
        chiral = Chem.FindMolChiralCenters(m, includeUnassigned=False)
        has_chiral = len(chiral) > 0
        if has_chiral:
            n_chiral_raw += 1
        m_std = standardize_mol(m, lfc, uncharger, te)
        c_smi = Chem.MolToSmiles(m_std, isomericSmiles=True)
        ik_full = safe_inchikey(m_std)
        ik_conn = ik_full[:14] if ik_full else ""
        # Check tautomer multiplicity on first 1,000 for speed
        tauts = []
        if len(canon_parents) < 1000:
            try:
                t_list = list(te.Enumerate(m_std))
                t_smis = list({Chem.MolToSmiles(tm, isomericSmiles=True) for tm in t_list})
                if len(t_smis) > 1:
                    n_tautomer_mutable += 1
                    tauts = [ts for ts in t_smis if ts != c_smi]
            except Exception:
                pass
        canon_parents.append({
            "raw_smi": raw_smi,
            "mol_std": m_std,
            "canon_smi": c_smi,
            "ik_full": ik_full,
            "ik_conn": ik_conn,
            "has_chiral": has_chiral,
            "alt_tautomers": tauts,
            "mw": Descriptors.MolWt(m_std),
            "logp": Descriptors.MolLogP(m_std),
        })

    # 2. Controlled Multi-Vendor Perturbation Deduplication Audit
    # Pipelines: raw_smiles, rdkit_canon, molstandardize_canon, inchikey_27, inchikey_14
    rng = np.random.default_rng(42)
    salts = [".Cl", ".OC(=O)C(F)(F)F", ".[Na+]", ".CS(=O)(=O)O"]

    def eval_pipeline_match(orig, pert_smi, is_stereo_drop=False):
        m_p = Chem.MolFromSmiles(pert_smi)
        if m_p is None:
            return None
        p_canon = Chem.MolToSmiles(m_p, isomericSmiles=True)
        m_p_std = standardize_mol(m_p, lfc, uncharger, te)
        p_std_smi = Chem.MolToSmiles(m_p_std, isomericSmiles=True)
        p_ik27 = safe_inchikey(m_p_std)
        p_ik14 = p_ik27[:14] if p_ik27 else ""

        # For identical-parent perturbations (tautomer, salt, random SMILES): mismatch = FALSE SPLIT
        # For stereo-drop (racemate vs enantiomer): match = FALSE MERGE (dangerous racemate conflation)
        res = {
            "raw_smiles": (pert_smi == orig["canon_smi"]),
            "rdkit_canon": (p_canon == orig["canon_smi"]),
            "molstandardize_canon": (p_std_smi == orig["canon_smi"]),
            "inchikey_27": (p_ik27 == orig["ik_full"]) if p_ik27 else False,
            "inchikey_14": (p_ik14 == orig["ik_conn"]) if p_ik14 else False,
        }
        return res

    pert_stats = {}
    pipelines = ["raw_smiles", "rdkit_canon", "molstandardize_canon", "inchikey_27", "inchikey_14"]

    # 2a. Tautomer perturbations
    taut_records = [c for c in canon_parents if c["alt_tautomers"]]
    taut_res = [eval_pipeline_match(c, c["alt_tautomers"][0]) for c in taut_records]
    taut_res = [r for r in taut_res if r is not None]
    pert_stats["tautomer_perturbation_false_split_rate"] = {
        "n_evaluated": len(taut_res),
        **{p: round(1.0 - float(np.mean([r[p] for r in taut_res])), 4) for p in pipelines},
    }

    # 2b. Salt counterion swaps (on 600 structures)
    salt_res = []
    for c in canon_parents[:600]:
        s_add = salts[int(rng.integers(len(salts)))]
        r = eval_pipeline_match(c, c["canon_smi"] + s_add)
        if r is not None:
            salt_res.append(r)
    pert_stats["salt_swap_false_split_rate"] = {
        "n_evaluated": len(salt_res),
        **{p: round(1.0 - float(np.mean([r[p] for r in salt_res])), 4) for p in pipelines},
    }

    # 2c. Non-canonical SMILES randomization (on 600 structures)
    rand_res = []
    for c in canon_parents[:600]:
        r_smi = Chem.MolToSmiles(c["mol_std"], doRandom=True, isomericSmiles=True)
        r = eval_pipeline_match(c, r_smi)
        if r is not None:
            rand_res.append(r)
    pert_stats["random_smiles_false_split_rate"] = {
        "n_evaluated": len(rand_res),
        **{p: round(1.0 - float(np.mean([r[p] for r in rand_res])), 4) for p in pipelines},
    }

    # 2d. Stereocenter stripping / Racemate spoofing (on chiral structures) -> FALSE MERGE rate!
    chiral_records = [c for c in canon_parents if c["has_chiral"]][:600]
    stereo_res = []
    for c in chiral_records:
        m_ns = Chem.Mol(c["mol_std"])
        Chem.RemoveStereochemistry(m_ns)
        ns_smi = Chem.MolToSmiles(m_ns, isomericSmiles=True)
        r = eval_pipeline_match(c, ns_smi, is_stereo_drop=True)
        if r is not None:
            stereo_res.append(r)
    pert_stats["stereo_drop_false_merge_rate"] = {
        "n_evaluated": len(stereo_res),
        **{p: round(float(np.mean([r[p] for r in stereo_res])), 4) for p in pipelines},
    }

    # 3. Multi-Vendor Spoofing Anomaly Detection Benchmark (IsolationForest + LightGBM)
    # Build realistic multi-vendor SKU table over 2,500 parents (4 vendors per parent = 10,000 SKUs)
    # 5% injected spoofers: (a) racemate stereo-drop at 40% price, (b) tautomer duplicate + low reliability,
    # (c) salt-swap + weight-adjusted price anomaly, (d) phantom 10x stock + decoy price/lead-time
    rows_X = []
    rows_y = []
    spoof_types = []
    n_parents_sim = min(2500, len(canon_parents))
    for i in range(n_parents_sim):
        c = canon_parents[i]
        base_price = float(np.exp(rng.normal(np.log(65.0 + 0.15 * c["mw"]), 0.25)))
        base_stock = float(np.exp(rng.normal(np.log(250.0), 0.55)))
        base_lead = float(rng.choice([3.0, 5.0, 10.0], p=[0.25, 0.35, 0.40]))

        # Generate 4 vendor SKUs per parent
        sku_prices = []
        sku_stocks = []
        sku_meta = []
        for v in range(4):
            is_spoof = rng.random() < 0.05
            price = base_price * float(np.exp(rng.normal(0.0, 0.14)))
            stock = base_stock * float(np.exp(rng.normal(0.0, 0.35)))
            lead = max(1.0, base_lead + float(rng.normal(0.0, 1.2)))
            stereo_mismatch = 0
            taut_dup = 0
            salt_mismatch = 0
            cas_conflict = 0
            vendor_hist_backorder = float(np.clip(rng.beta(1.5, 25.0), 0.0, 1.0))
            stype = "clean"

            if is_spoof:
                stype = str(rng.choice(["stereo_drop_racemate", "tautomer_dup", "salt_swap_price", "phantom_stock_price"]))
                vendor_hist_backorder = float(np.clip(rng.beta(4.0, 12.0), 0.0, 1.0))
                if stype == "stereo_drop_racemate":
                    stereo_mismatch = 1
                    price = base_price * float(rng.uniform(0.30, 0.55))
                elif stype == "tautomer_dup":
                    taut_dup = 1
                    price = base_price * float(rng.uniform(0.55, 0.85))
                    cas_conflict = int(rng.random() < 0.6)
                elif stype == "salt_swap_price":
                    salt_mismatch = 1
                    price = base_price * float(rng.uniform(0.45, 0.70))
                    lead = base_lead * float(rng.uniform(1.5, 2.5))
                else:  # phantom_stock_price
                    stock = base_stock * float(rng.uniform(6.0, 18.0))
                    price = base_price * float(rng.uniform(0.35, 0.65))
                    lead = max(1.0, base_lead * float(rng.uniform(0.3, 0.6)))
                    cas_conflict = int(rng.random() < 0.35)

            sku_prices.append(price)
            sku_stocks.append(stock)
            sku_meta.append((price, stock, lead, stereo_mismatch, taut_dup, salt_mismatch, cas_conflict, vendor_hist_backorder, int(is_spoof), stype))

        med_log_p = float(np.median(np.log(sku_prices)))
        std_log_p = max(0.15, float(np.std(np.log(sku_prices))))
        med_log_s = float(np.median(np.log(sku_stocks)))
        for price, stock, lead, sm, td, slm, cc, vhb, y_flag, stype in sku_meta:
            z_price = (np.log(price) - med_log_p) / std_log_p
            stock_ratio = np.log(stock) - med_log_s
            rows_X.append([z_price, stock_ratio, lead, sm, td, slm, cc, vhb, c["mw"], c["logp"]])
            rows_y.append(y_flag)
            spoof_types.append(stype)

    X = np.array(rows_X, dtype=np.float32)
    y = np.array(rows_y, dtype=np.int32)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

    # Unsupervised IsolationForest (trained without labels)
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    iso.fit(X_tr)
    iso_scores = -iso.decision_function(X_te)
    iso_auroc = float(roc_auc_score(y_te, iso_scores))
    iso_prauc = float(average_precision_score(y_te, iso_scores))
    top5_n = max(1, int(0.05 * len(y_te)))
    iso_p_at_5 = float(np.mean(y_te[np.argsort(iso_scores)[-top5_n:]]))

    # Supervised LightGBM Graph+Metadata Anomaly Detector
    clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.06, num_leaves=31, random_state=42, verbose=-1)
    clf.fit(X_tr, y_tr)
    lgb_scores = clf.predict_proba(X_te)[:, 1]
    lgb_auroc = float(roc_auc_score(y_te, lgb_scores))
    lgb_prauc = float(average_precision_score(y_te, lgb_scores))
    lgb_p_at_5 = float(np.mean(y_te[np.argsort(lgb_scores)[-top5_n:]]))

    out = {
        "experiment": "exp03_catalog_standardization_spoofing",
        "data_source": source,
        "n_structures_audited": n,
        "baseline_catalog_composition": {
            "raw_salt_counterion_rate": round(n_salts_raw / n, 4),
            "defined_chiral_center_rate": round(n_chiral_raw / n, 4),
            "tautomer_multiplicity_rate_first_1000": round(n_tautomer_mutable / min(1000, n), 4),
        },
        "perturbation_deduplication_audit": pert_stats,
        "vendor_spoofing_detection": {
            "n_total_skus": int(len(y)),
            "n_test_skus": int(len(y_te)),
            "spoof_prevalence": round(float(y.mean()), 4),
            "isolation_forest_unsupervised": {
                "auroc": round(iso_auroc, 4),
                "pr_auc": round(iso_prauc, 4),
                "precision_at_5pct": round(iso_p_at_5, 4),
            },
            "lgbm_graph_metadata_detector": {
                "auroc": round(lgb_auroc, 4),
                "pr_auc": round(lgb_prauc, 4),
                "precision_at_5pct": round(lgb_p_at_5, 4),
            },
        },
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = BASE_DIR / "results_exp03.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp03] Finished in {out['runtime_sec']}s -> {out_path}")
    print(json.dumps(out, indent=2)[:2000])


if __name__ == "__main__":
    main()
