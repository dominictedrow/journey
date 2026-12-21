"""
Demo 1 (Upgraded Cycle 5): CapSurv-GNN (Full 27-SKU Synple Atlas & Boc Rescue) + GreenCapsule-ML (DCM/DMF Drop-In)
------------------------------------------------------------------------------------------------------------------
Loads ALL 27 documented Synple cartridge SKUs & 23 collision SMARTS (COL-01..COL-15) from
`intel_vault/capsule_chem_hunter/complete_synple_smarts_library.json` (with fallback).
3-Minute Live Demo for Dr. Lester Marrison (SVP Ops) & Dr. Benedikt Wanner (Synple Chem Zurich).

Run via emolecules conda environment:
  conda run -n emolecules python playground/demo1_capsurv_and_greencapsule.py --demo
  conda run -n emolecules python playground/demo1_capsurv_and_greencapsule.py --smiles "NCCc1ccc(O)cc1"
"""
import argparse
import json
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdChemReactions

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
COMPLETE_ATLAS_JSON = ROOT / "intel_vault" / "capsule_chem_hunter" / "complete_synple_smarts_library.json"
FALLBACK_JSON = ROOT / "intel_vault" / "capsule_chem_hunter" / "capsule_ml_blueprints.json"

SOLVENTS_HSP = {
    "DCM (EPA 2 ppm ECEL: Nov 2026-May 2027)": (18.2, 6.3, 6.1),
    "DMF (EU REACH Entry 76 / Reg. 2025/1090)": (17.4, 13.7, 11.3),
    "Cyrene [GREEN]": (18.8, 10.6, 6.9),
    "2-MeTHF [GREEN]": (16.9, 5.0, 4.3),
    "EtOAc [GREEN]": (15.8, 5.3, 7.2),
    "MeCN [GREEN]": (15.3, 18.0, 6.1),
    "DMSO [GREEN]": (18.4, 16.4, 10.2),
    "EtOH [GREEN]": (15.8, 8.8, 19.4),
}


def hsp_distance(a, b):
    return float(np.sqrt(4.0 * (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))


def estimate_substrate_hsp(mol):
    mr = Descriptors.MolMR(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    arom = Descriptors.NumAromaticRings(mol)
    dD = float(np.clip(16.0 + 0.7 * arom + 0.015 * mr, 15.0, 21.5))
    dP = float(np.clip(2.0 + 0.14 * tpsa, 1.0, 18.0))
    dH = float(np.clip(2.5 + 2.6 * hbd + 0.8 * hba, 2.0, 22.0))
    return (dD, dP, dH)


class CapSurvGreenDemo:
    def __init__(self):
        self.cartridges = []
        self.col_rules = {}
        if COMPLETE_ATLAS_JSON.exists():
            atlas = json.loads(COMPLETE_ATLAS_JSON.read_text(encoding="utf-8"))
            self.cartridges = atlas.get("cartridges", [])
            for cid, spec in atlas.get("collision_smarts_registry", {}).items():
                if "smarts" in spec:
                    p = Chem.MolFromSmarts(spec["smarts"])
                    if p is not None:
                        self.col_rules[cid] = {"name": spec["name"], "pats": [p], "mode": "single"}
                elif "smarts_and" in spec:
                    ps = [Chem.MolFromSmarts(s) for s in spec["smarts_and"]]
                    if all(p is not None for p in ps):
                        self.col_rules[cid] = {"name": spec["name"], "pats": ps, "mode": "and"}
            self.atlas_source = f"complete_synple_smarts_library.json ({len(self.cartridges)} SKUs, {len(self.col_rules)} collision rules)"
        else:
            fb = json.loads(FALLBACK_JSON.read_text(encoding="utf-8"))["rdkit_experimenter_handoff_smarts"]
            for cid, sm in fb["collision_filter_smarts"].items():
                p = Chem.MolFromSmarts(sm)
                if p is not None:
                    self.col_rules[cid] = {"name": cid, "pats": [p], "mode": "single"}
            self.atlas_source = "capsule_ml_blueprints.json (fallback)"

        self.rxn_b001 = rdChemReactions.ReactionFromSmarts(
            "[N;H2,H1;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*):1]>>[N:1]C(=O)OC(C)(C)C"
        )

    def analyze(self, smi, label=""):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return {"error": f"Invalid SMILES: {smi}"}

        triggered_ids = []
        triggered_details = []
        for cid, rule in self.col_rules.items():
            matched = all(mol.HasSubstructMatch(p) for p in rule["pats"])
            if matched:
                triggered_ids.append(cid)
                triggered_details.append(f"{cid}: {rule['name']}")

        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        hbd = Descriptors.NumHDonors(mol)
        arom = Descriptors.NumAromaticRings(mol)
        if logp > 4.5 and arom >= 3 and "COL-04" not in triggered_ids:
            triggered_ids.append("COL-04")
            triggered_details.append("COL-04: Hydrophobic Over-Retention (LogP>4.5 & Arom>=3)")
        if tpsa > 110.0 and hbd >= 3 and "COL-09" not in triggered_ids:
            triggered_ids.append("COL-09")
            triggered_details.append("COL-09: Fixed-Solvent Insolubility (TPSA>110 & HBD>=3)")

        # Cross-check compatibility across all 27 Synple SKUs
        blocked_skus = []
        compatible_skus = []
        for c in self.cartridges:
            incompat = set(c.get("incompatible_collision_ids", []))
            clashes = sorted(incompat & set(triggered_ids))
            if clashes:
                blocked_skus.append(f"{c['sku']} ({','.join(clashes)})")
            else:
                compatible_skus.append(c["sku"])

        # Automated B001 -> A011/F001 -> B011 Boc rescue check
        rescue_plan = "Direct 1-step Synple run (no protecting-group rescue required)."
        if "COL-01" in triggered_ids:
            ps = self.rxn_b001.RunReactants((mol,))
            if ps:
                try:
                    Chem.SanitizeMol(ps[0][0])
                    rescue_plan = (
                        f"RESCUABLE: [SYNPLE-B001 Boc-Protect] -> [A011/F001] -> [SYNPLE-B011 Boc-Deprotect]. "
                        f"Protected intermediate: {Chem.MolToSmiles(ps[0][0])}"
                    )
                except Exception:
                    rescue_plan = "UNRESCUABLE by B001 -> Route to Tier-3 CRO."
            else:
                rescue_plan = "UNRESCUABLE by B001 (tertiary R3N / 4-aminopyridine) -> Route to Tier-3 CRO."

        # GreenCapsule-ML Hansen solvent replacement ranking
        sub_hsp = estimate_substrate_hsp(mol)
        green_scores = sorted(
            [
                {"solvent": s, "hansen_Ra": round(hsp_distance(sub_hsp, h), 2), "in_sphere_Ra_le_8": hsp_distance(sub_hsp, h) <= 8.0}
                for s, h in SOLVENTS_HSP.items() if "[GREEN]" in s
            ],
            key=lambda x: x["hansen_Ra"],
        )

        return {
            "label": label or smi,
            "canonical_smiles": Chem.MolToSmiles(mol),
            "physchem": {"MW": round(mw, 1), "cLogP": round(logp, 2), "TPSA": round(tpsa, 1), "HBD": int(hbd)},
            "triggered_collisions": triggered_details or ["PASS_CLEAN"],
            "atlas_sku_compatibility": {
                "compatible_count": len(compatible_skus),
                "blocked_count": len(blocked_skus),
                "sample_blocked_skus": blocked_skus[:6],
            },
            "capsule_retro_al_routing": rescue_plan,
            "greencapsule_top3_dcm_dmf_replacements": green_scores[:3],
        }


def main():
    parser = argparse.ArgumentParser(description="Demo 1: 27-SKU CapSurv-GNN + GreenCapsule-ML")
    parser.add_argument("--smiles", type=str, help="Evaluate a single SMILES")
    parser.add_argument("--demo", action="store_true", help="Run 3-minute Lester Marrison walkthrough")
    args = parser.parse_args()

    demo = CapSurvGreenDemo()
    print("=" * 82)
    print(f" DEMO 1: CapSurv-GNN ({demo.atlas_source}) + GreenCapsule-ML")
    print("=" * 82)

    if args.smiles:
        print(json.dumps(demo.analyze(args.smiles), indent=2))
        return

    cases = [
        ("Case A: Basic Amine + Alcohol (COL-01 SCX Trap -> Rescued by B001/B011)", "NCCc1ccc(CO)cc1"),
        ("Case B: Tertiary Amine Alcohol (COL-01 Unrescuable by B001 -> Route to CRO)", "CN(C)CCc1ccc(CO)cc1"),
        ("Case C: 2-Aminopyridine Aryl Bromide (C001 DPP-Pd Catalyst Poison)", "Nc1nccc(Br)c1"),
        ("Case D: Polar Zwitterionic Acid (COL-05/09 Insolubility + Si-CO3 Trap)", "N[C@@H](Cc1ccc(O)cc1)C(=O)O"),
    ]
    for title, smi in cases:
        print(f"\n--- {title} ---")
        print(json.dumps(demo.analyze(smi, label=title), indent=2))


if __name__ == "__main__":
    main()
