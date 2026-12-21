"""
Demo 5 (Cycle 5): Blue-Ocean Wildcards — SaltForm-GNN + ShelfDecay-SurvNet + SynthonArbitrage-GNN
-------------------------------------------------------------------------------------------------
Demonstrates 3 Cycle 5 Blue-Ocean ML concepts on real eMolecules building blocks:
  1. SaltForm Counterion Recommender (HCl / Mesylate / Tosylate / Freebase) for crystallinity & SCX recovery.
  2. ShelfDecay-SurvNet Mechanistic Degradation Risk (hydrolysis, oxidation, Michael-acceptor, PROTAC-AE collapse).
  3. SynthonArbitrage-GNN (2 cheap Tier-1 BBs + $100-$121 Synple cartridge vs. $2,200+ Tier-4 custom compound).

Run via emolecules conda environment:
  conda run -n emolecules python playground/demo5_saltform_shelfdecay_and_arbitrage.py --demo
"""
import argparse
import json
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"


def saltform_recommender(mol):
    """Heuristic physics prior for SaltForm-GNN (#23): recommends optimal counterion for crystallinity & SCX."""
    has_basic_amine = mol.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)]"))
    has_pyridine = mol.HasSubstructMatch(Chem.MolFromSmarts("[nX2]1ccccc1"))
    has_acid = mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3](=O)[OX2H1]"))
    logp = Descriptors.MolLogP(mol)
    mw = Descriptors.MolWt(mol)

    if has_basic_amine and not has_acid:
        if mw < 200 and logp < 2.0:
            rec = "HCl salt (converts volatile/low-melting liquid amine into free-flowing crystalline powder; note: requires freebasing before A011/R001)"
        elif logp > 3.5:
            rec = "Mesylate or HCl salt (improves DMSO/aqueous dissolution while avoiding TFA-induced LC/MS ion suppression)"
        else:
            rec = "HCl or Tosylate salt (high crystallinity for Newark DE automated powder weighing)"
    elif has_pyridine and not has_acid:
        rec = "Freebase or HCl salt (avoid TFA salt to prevent hygroscopic gum formation)"
    elif has_acid and not has_basic_amine:
        rec = "Free acid (crystalline H-bonded dimer; Na+/K+ salt only if high-concentration aqueous stock needed)"
    else:
        rec = "Neutral freebase (no ionizable salt-forming center; crystallize from EtOAc/heptane)"
    return {"recommended_salt_form": rec, "MW": round(mw, 1), "cLogP": round(logp, 2)}


def shelfdecay_risk_triage(mol):
    """Mechanistic degradation survival risk triage for ShelfDecay-SurvNet (#24)."""
    labile_pats = {
        "Activated_Ester_or_PROTAC_AE (Weeks-long -20C half-life!)": "[CX3](=O)O[$(c1c(F)c(F)cc(F)c1F),$(N1C(=O)CCC1=O),$(c1ccc([N+](=O)[O-])cc1)]",
        "Moisture_Labile_AcidChloride_or_Anhydride": "[$([CX3](=O)Cl),$([CX3](=O)O[CX3](=O))]",
        "Oxidizable_Aniline_or_Catechol_in_DMSO": "[$([NX3H2]c1ccccc1),$(c1cc(O)c(O)cc1)]",
        "Hydrolyzable_Ester_or_Imine": "[$([CX3](=O)O[#6]),$([#6]=[NX2][#6])]",
        "Polymerizable_Michael_Acceptor_Acrylamide": "[CX3](=O)[NX3,OX2][CH1]=[CH2]",
        "Peroxide_Forming_Ether_or_Aldehyde": "[$([#6][CH1]=O),$([CX4][OX2][CX4])]",
    }
    flags = []
    for name, sm in labile_pats.items():
        p = Chem.MolFromSmarts(sm)
        if p is not None and mol.HasSubstructMatch(p):
            flags.append(name)
    if any("Activated_Ester" in f or "AcidChloride" in f for f in flags):
        tier = "CRITICAL (Half-life: weeks even at -20 C; dry N2 + single-use aliquot ONLY)"
    elif flags:
        tier = "ELEVATED (Re-QC LC/MS + qNMR mandatory after 6 months or 3 DMSO freeze-thaw cycles)"
    else:
        tier = "STABLE (Expected >24 month stability under dry N2 / -20 C)"
    return {"storage_stability_tier": tier, "degradation_pathways_flagged": flags or ["NONE"]}


def synthon_arbitrage_evaluator(mol, tier4_quote_usd=2400.0, tier4_lead_days=42):
    """Evaluate SynthonArbitrage-GNN (#25): 2 Tier-1 BBs + 1 Synple cartridge vs. Tier-4 custom quote."""
    frags = list(BRICS.BRICSDecompose(mol, minFragmentSize=5))
    has_amide = mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3](=O)[NX3]"))
    has_biaryl = mol.HasSubstructMatch(Chem.MolFromSmarts("c-c"))
    if len(frags) >= 2 and (has_amide or has_biaryl):
        cart = "SYNPLE-A011 ($121 est.)" if has_amide else "SYNPLE-C001 ($150 est.)"
        synple_total = 2 * 45.0 + 135.0 + 100.0  # 2 Tier-1 BBs + cartridge + LC/MS QC = ~$325
        savings_usd = tier4_quote_usd - synple_total
        return {
            "arbitrage_opportunity": True,
            "recommended_route": f"Buy 2 Tier-1 BBs (~$90, 1-5d) + run {cart} -> total ~${synple_total:.0f} in ~7 days",
            "vs_tier4_custom_quote": f"${tier4_quote_usd:.0f} / {tier4_lead_days} days",
            "estimated_savings": f"${savings_usd:.0f} ({100.0*savings_usd/tier4_quote_usd:.1f}% cheaper) & {tier4_lead_days - 7} days faster",
            "brics_synthon_count": len(frags),
        }
    return {
        "arbitrage_opportunity": False,
        "recommended_route": "No 1-step Synple arbitrage motif -> source via Tier-3/4 CRO",
        "brics_synthon_count": len(frags),
    }


def main():
    parser = argparse.ArgumentParser(description="Demo 5: SaltForm + ShelfDecay + SynthonArbitrage")
    parser.add_argument("--demo", action="store_true", help="Run Cycle 5 Blue-Ocean Wildcard demo")
    args = parser.parse_args()

    print("=" * 82)
    print(" DEMO 5: SaltForm-GNN (#23) + ShelfDecay-SurvNet (#24) + SynthonArbitrage-GNN (#25)")
    print("=" * 82)

    cases = [
        ("Low-MW Liquid Primary Amine BB (Needs HCl Salt for Newark Weigh-Out)", "NCCc1ccccc1"),
        ("Tfp Activated Ester (PROTAC-AE Weeks-Long -20C Shelf-Life Collapse)", "O=C(Oc1c(F)c(F)cc(F)c1F)CCOCCO"),
        ("Drug-Like Biaryl Amide (Prime Tier-1 + Synple Arbitrage vs. $2,400 Tier-4 Quote)", "COc1ccc(C(=O)Nc2ccc(-c3ccncc3)cc2)cc1"),
    ]
    for title, smi in cases:
        m = Chem.MolFromSmiles(smi)
        print(f"\n--- {title} ---")
        print(json.dumps({
            "smiles": smi,
            "saltform_gnn": saltform_recommender(m),
            "shelfdecay_survnet": shelfdecay_risk_triage(m),
            "synthon_arbitrage_gnn": synthon_arbitrage_evaluator(m),
        }, indent=2))


if __name__ == "__main__":
    main()
