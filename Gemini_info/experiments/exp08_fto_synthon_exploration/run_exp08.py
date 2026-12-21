"""
Experiment 08 (Cycle 2): FTO-Aware Synthon Exploration (Tests FRN-ML-05 FTO-SynFlowNet).
Builds a sub-millisecond binary ECFP4 FTO patent-distance oracle over real ChEMBL clinical/bioactive
compounds and benchmarks Random Enumeration vs. Thompson-Sampling FTO-Guided Synthon Exploration
over real eMolecules building blocks + Synple reaction SMARTS (A011, R001).
"""
import json
import time
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdChemReactions, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def load_patent_reference_fps(mfpgen):
    """Combine real ChEMBL clinical/approved drugs + bioactive target ligands as patented reference space."""
    seen = set()
    fps = []
    sources = []
    for fname in ["chembl_clinical_patented.json", "chembl_approved_drugs.json", "chembl_target_series.json"]:
        p = DATA_DIR / fname
        if not p.exists():
            continue
        sources.append(fname)
        for row in json.load(open(p, "r", encoding="utf-8")):
            smi = row.get("smiles")
            if not smi or smi in seen:
                continue
            m = Chem.MolFromSmiles(smi)
            if m is not None and m.GetNumHeavyAtoms() >= 8:
                seen.add(smi)
                fps.append(mfpgen.GetFingerprint(m))
    return fps, sources


def load_emolecules_handle_pools(max_mols=8000):
    smi_path = DATA_DIR / "emolecules_sample.smi"
    pat_acid = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    pat_amine = Chem.MolFromSmarts("[N;H2,H1;!$(NC=O);!$(NS=O)]")
    pat_carb = Chem.MolFromSmarts("[#6][CX3](=O)[#6,#1]")
    acids, amines, carbs = [], [], []
    with open(smi_path, "r", encoding="utf-8") as f:
        _ = f.readline()
        for idx, line in enumerate(f):
            if idx >= max_mols:
                break
            smi = line.strip().split()[0]
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
            if len(frags) > 1:
                m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
            mw = Descriptors.MolWt(m)
            if not (70 <= mw <= 280):
                continue
            if m.HasSubstructMatch(pat_acid) and len(acids) < 250:
                acids.append(m)
            if m.HasSubstructMatch(pat_amine) and len(amines) < 250:
                amines.append(m)
            if m.HasSubstructMatch(pat_carb) and len(carbs) < 250:
                carbs.append(m)
    return acids, amines, carbs


def main():
    t0 = time.time()
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    patent_fps, pat_sources = load_patent_reference_fps(mfpgen)
    acids, amines, carbs = load_emolecules_handle_pools(max_mols=8000)
    print(f"[Exp08] Patent reference pool: {len(patent_fps)} real compounds; BBs: {len(acids)} acids, {len(amines)} amines, {len(carbs)} carbonyls")

    rxn_a011 = rdChemReactions.ReactionFromSmarts("[C:1](=[O:2])[OH].[N;H2,H1;!$(NC=O);!$(NS=O):3]>>[C:1](=[O:2])[N:3]")
    rxn_r001 = rdChemReactions.ReactionFromSmarts("[#6:1][C:2](=[O])[#6,#1:3].[N;H2,H1;!$(NC=O);!$(NS=O):4]>>[#6:1][C:2]([#6,#1:3])[N:4]")

    # Benchmark FTO oracle throughput (queries/sec on single CPU)
    t_q0 = time.time()
    n_bench = 500
    for i in range(n_bench):
        _ = max(DataStructs.BulkTanimotoSimilarity(patent_fps[i % len(patent_fps)], patent_fps))
    oracle_qps = n_bench / max(1e-6, time.time() - t_q0)

    def eval_product(mol):
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return None
        fp = mfpgen.GetFingerprint(mol)
        t_max = float(max(DataStructs.BulkTanimotoSimilarity(fp, patent_fps)))
        qed_val = float(QED.qed(mol))
        mw = float(Descriptors.MolWt(mol))
        logp = float(Descriptors.MolLogP(mol))
        return {"t_max": t_max, "qed": qed_val, "mw": mw, "logp": logp, "smi": Chem.MolToSmiles(mol)}

    def run_policy_comparison(name, rxn, pool_a, pool_b, n_steps=1200):
        rng = np.random.default_rng(42)

        # 1. Uniform Random Enumeration Baseline
        rand_recs = []
        seen_rand = set()
        for _ in range(n_steps):
            ia = int(rng.integers(len(pool_a)))
            ib = int(rng.integers(len(pool_b)))
            ps = rxn.RunReactants((pool_a[ia], pool_b[ib]))
            if not ps:
                continue
            ev = eval_product(ps[0][0])
            if ev is not None:
                rand_recs.append(ev)
                seen_rand.add(ev["smi"])

        # 2. FTO-Guided Thompson Sampling over Synthon Hypergraph (Beta-Bernoulli per BB)
        # Joint reward: patent-free (T_max < 0.45) AND drug-like (QED >= 0.70 & MW <= 500)
        alpha_a = np.ones(len(pool_a), dtype=float)
        beta_a = np.ones(len(pool_a), dtype=float)
        alpha_b = np.ones(len(pool_b), dtype=float)
        beta_b = np.ones(len(pool_b), dtype=float)

        ts_recs = []
        seen_ts = set()
        for _ in range(n_steps):
            theta_a = rng.beta(alpha_a, beta_a)
            theta_b = rng.beta(alpha_b, beta_b)
            ia = int(np.argmax(theta_a))
            ib = int(np.argmax(theta_b))
            ps = rxn.RunReactants((pool_a[ia], pool_b[ib]))
            if not ps:
                beta_a[ia] += 0.5
                beta_b[ib] += 0.5
                continue
            ev = eval_product(ps[0][0])
            if ev is None:
                beta_a[ia] += 0.5
                beta_b[ib] += 0.5
                continue
            ts_recs.append(ev)
            seen_ts.add(ev["smi"])
            # Reward = strict patent-free novelty + high QED
            hit = (ev["t_max"] < 0.45) and (ev["qed"] >= 0.70) and (ev["mw"] <= 500.0)
            if hit:
                alpha_a[ia] += 1.0
                alpha_b[ib] += 1.0
            else:
                beta_a[ia] += 1.0
                beta_b[ib] += 1.0

        def summarize(recs, unique_n):
            t_arr = np.array([r["t_max"] for r in recs])
            q_arr = np.array([r["qed"] for r in recs])
            mw_arr = np.array([r["mw"] for r in recs])
            return {
                "n_valid_products": len(recs),
                "unique_products": unique_n,
                "frac_fto_lt_055": round(float(np.mean(t_arr < 0.55)), 4),
                "frac_fto_lt_045": round(float(np.mean(t_arr < 0.45)), 4),
                "mean_max_tanimoto_to_patent": round(float(np.mean(t_arr)), 4),
                "mean_qed": round(float(np.mean(q_arr)), 4),
                "frac_high_quality_fto_hits_t045_qed070": round(float(np.mean((t_arr < 0.45) & (q_arr >= 0.70) & (mw_arr <= 500.0))), 4),
            }

        s_rand = summarize(rand_recs, len(seen_rand))
        s_ts = summarize(ts_recs, len(seen_ts))
        lift = round(s_ts["frac_high_quality_fto_hits_t045_qed070"] / max(1e-6, s_rand["frac_high_quality_fto_hits_t045_qed070"]), 2)
        return {
            "reaction_class": name,
            "random_enumeration": s_rand,
            "fto_thompson_sampling": s_ts,
            "high_quality_fto_hit_enrichment_x": lift,
        }

    res_a011 = run_policy_comparison("SYNPLE-A011_amide", rxn_a011, acids, amines, n_steps=1200)
    res_r001 = run_policy_comparison("SYNPLE-R001_reductive_amination", rxn_r001, carbs, amines, n_steps=1200)

    out = {
        "experiment": "exp08_fto_synthon_exploration",
        "patent_reference_count": len(patent_fps),
        "patent_reference_sources": pat_sources,
        "fto_oracle_single_cpu_queries_per_sec": round(oracle_qps, 1),
        "fto_oracle_latency_ms": round(1000.0 / max(1e-6, oracle_qps), 3),
        "benchmarks": [res_a011, res_r001],
        "runtime_sec": round(time.time() - t0, 2),
    }
    out_path = BASE_DIR / "results_exp08.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Exp08] Finished in {out['runtime_sec']}s -> {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
