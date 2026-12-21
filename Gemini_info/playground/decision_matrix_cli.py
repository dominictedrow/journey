"""
Interactive 26-Blueprint Decision Matrix CLI for Dom (Founder)
------------------------------------------------------------
Filter and rank all 26 verified Pure-ML blueprints (#1-#26 across Cycles 1-5) by:
  --focus   : synple | cms | supply-chain | security | venture | regulatory | all
  --horizon : weekend | 30d | 90d | all
  --exec    : Lester | Niko | Craig | Gorden | Avista | all
  --demo    : Print executive top-pick views non-interactively

Run via emolecules conda environment:
  conda run -n emolecules python playground/decision_matrix_cli.py --demo
  conda run -n emolecules python playground/decision_matrix_cli.py --focus synple --exec Lester
"""
import argparse

BLUEPRINTS = [
    # Cycle 1 Top 10 (#1-#10)
    (1, "CAP-ML-01", "CapSurv-GNN", "synple", "30d", ["Lester", "Craig"], 95, "Exp01 (56% BB collision, 78.6% Boc rescue)"),
    (2, "SC-ML-02", "PlateShield-CP", "supply-chain", "weekend", ["Lester", "Niko"], 94, "Exp04 (5.1%->97.2% 96-well; ACI 95%)"),
    (3, "CHEM_CYBER_01", "ChemChaff-DP", "security", "weekend", ["Niko", "Gorden"], 92, "Exp02 (96.7%->32.7% Top-1 at m=3)"),
    (4, "CAP-ML-02", "Synple-Conformal-QC", "synple", "weekend", ["Lester", "Craig"], 90, "Exp01 (Perera CQR 91.2%, -95.5% waste)"),
    (5, "CHEM_CYBER_02", "RetroReach-GNN", "security", "30d", ["Niko", "Gorden"], 87, "Exp05 (0%->98-100% recall @0.5% FPR)"),
    (6, "VQ-BP-02", "SynthonPulse-TGN", "venture", "30d", ["Niko", "Avista"], 86, "Exp05 (DP eps=2.0 retains 88.6% R@20)"),
    (7, "SC-ML-01", "PhantomHazard-CP", "supply-chain", "30d", ["Lester", "Niko"], 83, "Exp04 + VoC #1 customer pain"),
    (8, "VQ-BP-01", "SynthAudit-CP", "venture", "weekend", ["Niko", "Avista"], 82, "Cycle 1/2 VC & Biotech diligence"),
    (9, "CAP-ML-03", "CapsuleRetro-AL", "synple", "90d", ["Lester", "Craig"], 81, "Exp01 (78.6% A011 B001/B011 rescue)"),
    (10, "CHEM_CYBER_03", "CatGuard-GNN", "security", "30d", ["Craig", "Lester"], 78, "Exp03 (100% naive tautomer/salt split)"),
    # Cycle 2 Untouched Frontiers (#11-#16)
    (11, "FRN-ML-01", "CryoMeniscus-SurvGNN", "cms", "30d", ["Lester", "Niko"], 94, "Exp06 (AqSolDB 0.941 / DMSO 0.815 AUC)"),
    (12, "FRN-ML-02", "SpecMatch-XFormer", "cms", "90d", ["Lester", "Craig"], 91, "Exp10 (66.5% real MS1 isomer blind-spot)"),
    (13, "FRN-ML-03", "ChameleonPROTAC-EGNN", "synple", "30d", ["Lester", "Niko"], 89, "Exp07 (100% 2D fail vs 63.3% 3D fold)"),
    (14, "FRN-ML-05", "FTO-SynFlowNet", "venture", "30d", ["Niko", "Craig", "Avista"], 86, "Exp08 (2,490 qps; 5.1-6.3x FTO lift)"),
    (15, "FRN-ML-04", "DEL2Synth-GNN", "synple", "90d", ["Lester", "Niko"], 82, "Exp09a (72.0% -> 96.7% Top-1 snap)"),
    (16, "FRN-ML-06", "QuotePulse-CQR", "supply-chain", "weekend", ["Lester", "Avista"], 80, "Exp09b (CQR 93.0%, -18.1% CRO cost)"),
    # Cycle 3 Moonshots (#17-#22)
    (17, "FRN-ML-07", "GreenCapsule-ML", "regulatory", "30d", ["Lester", "Niko", "Avista"], 94, "Exp12 (EPA DCM Feb 2027 / EU REACH Dec 2026)"),
    (18, "FRN-ML-08", "SolidState-MPNN", "cms", "weekend", ["Lester"], 90, "Exp11 (Bradley Melting Point CQR)"),
    (19, "FRN-ML-09", "HazGuard-GNN", "regulatory", "30d", ["Lester", "Gorden"], 89, "Exp12 ($150+/pkg IATA EQ savings)"),
    (20, "FRN-ML-10", "MacroCov-EGNN", "synple", "90d", ["Lester", "Niko"], 84, "Exp12 (covalent/macrocycle modality)"),
    (21, "FRN-ML-11", "MakeTestLoop-BO", "venture", "30d", ["Niko", "Avista"], 83, "Async DMTA multi-fidelity BO"),
    (22, "FRN-ML-12", "PunchOutShield-ML", "supply-chain", "30d", ["Craig", "Gorden", "Lester"], 80, "cXML Ariba/Coupa/JAGGAER 3-way match"),
    # Cycle 5 Blue-Ocean Wildcards (#23-#26)
    (23, "FRN-ML-13", "SaltForm-GNN", "cms", "30d", ["Lester", "Craig"], 86, "Demo 5 (Newark powder crystallinity + SCX)"),
    (24, "FRN-ML-14", "ShelfDecay-SurvNet", "cms", "30d", ["Lester", "Avista"], 88, "Demo 5 (15M+ tube DMSO & PROTAC-AE decay)"),
    (25, "FRN-ML-15", "SynthonArbitrage-GNN", "supply-chain", "weekend", ["Niko", "Lester", "Avista"], 87, "Demo 5 (Tier-1+Synple vs Tier-4 5x savings)"),
    (26, "FRN-ML-16", "BatchBioisostere-Diff", "synple", "90d", ["Niko", "Craig"], 84, "Tier-1 stock-conditioned MMP bioisosteres"),
]


def print_table(title, rows):
    print(f"\n=== {title} ({len(rows)} blueprints) ===")
    print(f"{'#':>2} | {'ID':<13} | {'Name':<22} | {'Focus':<12} | {'MVP':<7} | {'Score':>5} | {'Evidence'}")
    print("-" * 105)
    for r in sorted(rows, key=lambda x: -x[6]):
        print(f"{r[0]:>2} | {r[1]:<13} | {r[2]:<22} | {r[3]:<12} | {r[4]:<7} | {r[6]:>5} | {r[7]}")


def main():
    parser = argparse.ArgumentParser(description="Interactive 26-Blueprint Decision Matrix CLI")
    parser.add_argument("--focus", default="all", help="synple|cms|supply-chain|security|venture|regulatory|all")
    parser.add_argument("--horizon", default="all", help="weekend|30d|90d|all")
    parser.add_argument("--exec", dest="target_exec", default="all", help="Lester|Niko|Craig|Gorden|Avista|all")
    parser.add_argument("--demo", action="store_true", help="Show curated executive views")
    args = parser.parse_args()

    if args.demo:
        print_table("TOP WEEKEND-BUILDABLE PROTOTYPES (48-Hour MVPs)", [b for b in BLUEPRINTS if b[4] == "weekend"])
        print_table("TOP PITCHES FOR DR. LESTER MARRISON (SVP OPS)", [b for b in BLUEPRINTS if "Lester" in b[5] and b[6] >= 89])
        print_table("TOP PITCHES FOR DR. NIKO GUBERNATOR & AVISTA EXIT MULTIPLE", [b for b in BLUEPRINTS if ("Avista" in b[5] or "Niko" in b[5]) and b[6] >= 86])
        return

    filtered = [
        b for b in BLUEPRINTS
        if (args.focus == "all" or b[3] == args.focus)
        and (args.horizon == "all" or b[4] == args.horizon)
        and (args.target_exec == "all" or args.target_exec in b[5])
    ]
    print_table(f"FILTERED BLUEPRINTS (focus={args.focus}, horizon={args.horizon}, exec={args.target_exec})", filtered)


if __name__ == "__main__":
    main()
