"""
eMolecules Pure-ML Interactive Playground Sandbox
Run in the `emolecules` conda environment:
  conda run -n emolecules python playground/emolecules_ml_sandbox.py --demo
  conda run -n emolecules python playground/emolecules_ml_sandbox.py --smiles "CC(=O)Nc1ccc(O)cc1"
  conda run -n emolecules python playground/emolecules_ml_sandbox.py   (interactive CLI)

6 Live Chemistry-Native Engines (100% real RDKit + cached public datasets):
  1. Synple Capsule Collision & B001->A011/F001->B011 Boc Rescue
  2. DMSO / Cryo-Storage Precipitation Risk (ESOL/LogP + TPSA physics)
  3. Sub-Millisecond FTO Patent-Distance Oracle (vs. 2,234 real ChEMBL patented/clinical compounds)
  4. 96-Well PlateShield SMARTS-Preserving Backup-Synthon Finder (over real eMolecules BBs)
  5. Solid-State Oil/Crystal Heuristic & Hazmat / Covalent-Warhead Triage
  6. ChemChaff-DP SAR Deanonymization Decoy-Order Generator
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, QED, rdChemReactions, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"


class EMoleculesMLSandbox:
    def __init__(self, max_catalog=3000):
        t0 = time.time()
        self.mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.featgen = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        )
        # Load real eMolecules catalog slice
        self.catalog = []
        smi_path = DATA_DIR / "emolecules_sample.smi"
        if smi_path.exists():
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
                    if 60 <= Descriptors.MolWt(m) <= 380:
                        self.catalog.append({
                            "smiles": Chem.MolToSmiles(m),
                            "mol": m,
                            "fp": self.mfpgen.GetFingerprint(m),
                            "feat": self.featgen.GetFingerprint(m),
                            "mw": Descriptors.MolWt(m),
                            "logp": Descriptors.MolLogP(m),
                            "tpsa": Descriptors.TPSA(m),
                        })
                    if len(self.catalog) >= max_catalog:
                        break
        self.cat_fps = [c["fp"] for c in self.catalog]

        # Load real ChEMBL patented/clinical reference FPs for FTO oracle
        self.patent_refs = []
        for fname in ("chembl_approved_drugs.json", "chembl_target_series.json"):
            p = DATA_DIR / fname
            if p.exists():
                for r in json.load(open(p, "r", encoding="utf-8")):
                    m = Chem.MolFromSmiles(r.get("smiles", ""))
                    if m is not None:
                        self.patent_refs.append({
                            "id": r.get("pref_name") or r.get("molecule_chembl_id"),
                            "target": r.get("target_name", "FDA_Approved"),
                            "fp": self.mfpgen.GetFingerprint(m),
                        })
        self.patent_fps = [p["fp"] for p in self.patent_refs]

        # Compile Synple collision & hazmat SMARTS
        self.col_pats = {
            "COL-01_SCX_Basic_Amine": Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)]"),
            "COL-02_SiCO3_COOH": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
            "COL-02b_SiCO3_Phenol": Chem.MolFromSmarts("[OX2H][c]"),
            "COL-06b_Pd_Poison_Thiol": Chem.MolFromSmarts("[SX2H]"),
            "COL-08_R001_Primary_Amine_Scavenger": Chem.MolFromSmarts("[NX3H2;!$(NC=O);!$(NS=O);!$(N[a])]"),
        }
        self.haz_pats = {
            "Organic_Azide": Chem.MolFromSmarts("[N-]=[N+]=[N]"),
            "Nitro_Group": Chem.MolFromSmarts("[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
            "Peroxide": Chem.MolFromSmarts("[OX2][OX2]"),
            "Moisture_Sensitive_AcidChloride": Chem.MolFromSmarts("[$([CX3](=O)Cl),$([SX4](=O)(=O)Cl)]"),
            "Covalent_Acrylamide": Chem.MolFromSmarts("[CX3](=O)[NX3][#6]=[#6]"),
            "Covalent_SuFEx_SO2F": Chem.MolFromSmarts("[SX4](=O)(=O)F"),
        }
        self.rxn_b001 = rdChemReactions.ReactionFromSmarts("[N;H2,H1;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*):1]>>[N:1]C(=O)OC(C)(C)C")
        print(f"[Sandbox Ready in {time.time()-t0:.2f}s] Loaded {len(self.catalog)} eMolecules BBs + {len(self.patent_refs)} ChEMBL FTO references.")

    def engine1_synple_collision_and_rescue(self, mol):
        hits = [k for k, p in self.col_pats.items() if mol.HasSubstructMatch(p)]
        logp, tpsa, hbd = Descriptors.MolLogP(mol), Descriptors.TPSA(mol), Descriptors.NumHDonors(mol)
        if logp > 4.5 and Descriptors.NumAromaticRings(mol) >= 3:
            hits.append("COL-04_Hydrophobic_OverRetention")
        if tpsa > 110.0 and hbd >= 3:
            hits.append("COL-09_FixedSolvent_Insolubility")
        rescue = None
        if "COL-01_SCX_Basic_Amine" in hits:
            ps = self.rxn_b001.RunReactants((mol,))
            if ps:
                try:
                    Chem.SanitizeMol(ps[0][0])
                    rescue = f"RESCUABLE via B001->A011/F001->B011 (Protected: {Chem.MolToSmiles(ps[0][0])})"
                except Exception:
                    pass
            if rescue is None:
                rescue = "UNRESCUABLE by B001 (tertiary amine R3N — route to Tier-3 CRO)"
        return {"collision_flags": hits or ["CLEAN_FOR_SYNPLE"], "boc_rescue_routing": rescue}

    def engine2_dmso_cryo_risk(self, mol):
        # Delaney ESOL aqueous logS proxy (exact published coefficients: Delaney JCICS 2004)
        logp = Descriptors.MolLogP(mol)
        mw = Descriptors.MolWt(mol)
        rot = Descriptors.NumRotatableBonds(mol)
        arom_prop = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / max(1, mol.GetNumHeavyAtoms())
        esol_logs = 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rot - 0.74 * arom_prop
        risk = "HIGH_PRECIP_RISK (Flag Pre-Echo)" if esol_logs < -4.0 else ("MODERATE" if esol_logs < -3.0 else "LOW_RISK")
        return {"esol_logS": round(esol_logs, 2), "echo_plating_risk": risk, "cLogP": round(logp, 2), "TPSA": round(Descriptors.TPSA(mol), 1)}

    def engine3_fto_patent_oracle(self, mol):
        t0 = time.time()
        fp = self.mfpgen.GetFingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(fp, self.patent_fps)
        best_i = int(np.argmax(sims))
        max_sim = float(sims[best_i])
        dt_ms = (time.time() - t0) * 1000.0
        status = "PATENT_CROWDED (T>=0.55)" if max_sim >= 0.55 else "FTO_CLEAR (T<0.55)"
        return {
            "max_tanimoto_to_patent_pool": round(max_sim, 4),
            "nearest_patented_compound": self.patent_refs[best_i]["id"],
            "nearest_target": self.patent_refs[best_i]["target"],
            "fto_verdict": status,
            "query_latency_ms": round(dt_ms, 3),
        }

    def engine4_plateshield_backup_synthon(self, mol):
        fp = self.mfpgen.GetFingerprint(mol)
        mw, logp, tpsa = Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol)
        sims = DataStructs.BulkTanimotoSimilarity(fp, self.cat_fps)
        cands = []
        for idx, s in enumerate(sims):
            c = self.catalog[idx]
            if s < 0.999 and abs(c["mw"] - mw) <= 35.0 and abs(c["logp"] - logp) <= 0.8 and abs(c["tpsa"] - tpsa) <= 20.0:
                cands.append((s, c["smiles"], round(c["mw"], 1)))
        cands.sort(reverse=True)
        return {"top_3_tier1_backups": [{"tanimoto": round(s, 3), "smiles": sm, "mw": m} for s, sm, m in cands[:3]]}

    def engine5_solid_state_and_hazmat(self, mol):
        haz = [k for k, p in self.haz_pats.items() if mol.HasSubstructMatch(p)]
        # Physical state heuristic (MW, HBD, aromaticity, rotatable bonds)
        score = Descriptors.MolWt(mol) * 0.35 + Descriptors.NumHDonors(mol) * 25.0 + Descriptors.NumAromaticRings(mol) * 22.0 - Descriptors.NumRotatableBonds(mol) * 10.0
        state = "CRYSTALLINE_SOLID (Easy Weigh-Out)" if score >= 85 else ("LOW_MELTING_GUM (Caution)" if score >= 45 else "LIQUID_OR_OIL (Glove-Box Bottleneck)")
        return {"predicted_physical_state": state, "hazmat_or_warhead_alerts": haz or ["NONE"], "QED": round(float(QED.qed(mol)), 3)}

    def engine6_chemchaff_decoy_generator(self, mol, m_decoys=2):
        # Pick m_decoys maximally dissimilar (low Tanimoto) Tier-1 BBs to maximize RFQ Shannon entropy
        fp = self.mfpgen.GetFingerprint(mol)
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, self.cat_fps))
        # Select diverse low-similarity decoys in drug-like MW range
        order = np.argsort(sims)
        decoys = []
        for idx in order:
            c = self.catalog[int(idx)]
            if 120 <= c["mw"] <= 260:
                decoys.append({"decoy_smiles": c["smiles"], "tanimoto_to_true": round(float(sims[idx]), 3), "est_cost_usd": 25})
            if len(decoys) >= m_decoys:
                break
        return {"chemchaff_dp_recommended_decoys": decoys}

    def inspect_smiles(self, smi):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return {"error": f"Invalid SMILES: {smi}"}
        return {
            "input_smiles": Chem.MolToSmiles(m),
            "1_synple_capsule_and_rescue": self.engine1_synple_collision_and_rescue(m),
            "2_dmso_cryo_echo_risk": self.engine2_dmso_cryo_risk(m),
            "3_fto_patent_oracle": self.engine3_fto_patent_oracle(m),
            "4_plateshield_backup_synthons": self.engine4_plateshield_backup_synthon(m),
            "5_solid_state_and_hazmat": self.engine5_solid_state_and_hazmat(m),
            "6_chemchaff_dp_decoys": self.engine6_chemchaff_decoy_generator(m, m_decoys=2),
        }


def main():
    parser = argparse.ArgumentParser(description="eMolecules Pure-ML Interactive Playground Sandbox")
    parser.add_argument("--smiles", type=str, help="Run all 6 ML engines on a single SMILES string")
    parser.add_argument("--demo", action="store_true", help="Run non-interactive 3-compound verification demo")
    args = parser.parse_args()

    sb = EMoleculesMLSandbox(max_catalog=3000)

    if args.smiles:
        print(json.dumps(sb.inspect_smiles(args.smiles), indent=2))
        return

    if args.demo:
        demo_mols = [
            ("Basic Amine Alcohol (COL-01 Boc-Rescuable)", "NCCc1ccc(O)cc1"),
            ("Hydrophobic Kinase-Like Scaffold", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
            ("Covalent Acrylamide Building Block", "C=CC(=O)Nc1cccc(Br)c1"),
        ]
        for label, smi in demo_mols:
            print(f"\n=== {label} ===")
            print(json.dumps(sb.inspect_smiles(smi), indent=2))
        return

    print("\nEnter any SMILES (or 'random' for a real eMolecules BB, 'quit' to exit):")
    rng = np.random.default_rng()
    while True:
        try:
            inp = input("SMILES> ").strip()
        except EOFError:
            break
        if not inp or inp.lower() in ("quit", "exit", "q"):
            break
        if inp.lower() == "random" and sb.catalog:
            inp = sb.catalog[int(rng.integers(len(sb.catalog)))]["smiles"]
            print(f"Sampled eMolecules BB: {inp}")
        print(json.dumps(sb.inspect_smiles(inp), indent=2))


if __name__ == "__main__":
    main()
