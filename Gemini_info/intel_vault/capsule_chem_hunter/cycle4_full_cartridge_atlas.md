# Complete Synple 2 / Synple Unity Cartridge Atlas & Multi-Step Telescoping Guide

**Agent:** `@capsule_chem_hunter` (Overnight Cycle 4 — eMolecules Deep ML Intelligence Swarm)  
**Companion Machine-Readable File:** [complete_synple_smarts_library.json](file:///c:/Users/blazi/AI_projects/emolecules/intel_vault/capsule_chem_hunter/complete_synple_smarts_library.json)  
**Primary Literature & Patent Anchors:**
- Jiang, Bordi, McMillan, Chen, Saito, Nichols, Wanner & Bode, *Chem. Sci.* **2021**, 12(20), 6977–6982 ([DOI: 10.1039/D1SC01048D](https://doi.org/10.1039/d1sc01048d)).
- Bordi, Jiang, Konopka, Coin, Nichols & Wanner, *Digital Discovery* **2023** ([DOI: 10.1039/D3DD00027C](https://doi.org/10.1039/d3dd00027c)).
- Ge, Luescher, Vo & Bode, *Nat. Chem.* **2014**, 6, 310–314 ([DOI: 10.1038/nchem.1878](https://doi.org/10.1038/nchem.1878)); Siau & Bode, *J. Am. Chem. Soc.* **2014**, 136(51), 17726–17729 ([DOI: 10.1021/ja511232b](https://doi.org/10.1021/ja511232b)); Vo, Luescher & Bode, *Aldrichim. Acta* **2015**, 48, 43.
- Core Patents (ETH Zurich): **WO2017121724A1**, **EP3402593**, **US11759760**, **US12508566**.
- Commercial Cartridge Datasheets: MilliporeSigma / Sigma-Aldrich (`SYNPLE-*`), Synple Chem AG, and eMolecules.

---

## 1. Master Synple Cartridge Atlas (27 Documented SKUs / Families Across 9 Reaction Classes)

> **Operational Timing Note:** Manual loading of a starting-material vial and RFID cartridge takes **≤5–10 minutes**; actual automated reaction cycling + inline SPE purification runs **1–12+ hours** depending on cartridge kinetics.

| SKU | Reaction Class | Max Scale | Fixed Solvent | Inline SPE Mechanism | Critical Collision IDs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`SYNPLE-A011`** | Amide Coupling (Supported Carbodiimide + Oxyma Pure) | 0.5 mmol | Anhydrous CH₂Cl₂ / low-viscosity organic | **Pass-through `SCX-2`** (scrubs amine; neutral amide elutes) | `COL-01`, `COL-01b`, `COL-02b`, `COL-05`, `COL-06b`, `COL-10` |
| **`SYNPLE-R001`** | Reductive Amination (`Si-BH₃CN` + PhCH₂COOH + supported PhCHO) | 0.5 mmol | CH₂Cl₂/HFIP (4:1) or toluene (40 °C) | **Catch-and-release `SCX`** (traps basic amine; NH₃/MeOH elutes) | `COL-03`, `COL-04`, `COL-05`, `COL-08`, `COL-10` |
| **`SYNPLE-M001`** | Mitsunobu (PS-PPh₃ + DTBAD) | 0.5 mmol | Anhydrous THF | **Pass-through `SCX` / silica** | `COL-01`, `COL-02`, `COL-02c`, `COL-06b`, `COL-09` |
| **`SYNPLE-C001`** | Suzuki–Miyaura (SiliaCat DPP-Pd + Cs₂CO₃/K₂CO₃) | 0.5 mmol | THF / EtOH / H₂O | **Pass-through filtration & Pd/salt scavenge** | `COL-06`, `COL-06b`, `COL-06c`, `COL-06d`, `COL-10b` |
| **`SYNPLE-F001`** | Deoxyfluorination (SulfoxFluor + DBU/Celite) | 0.2 mmol | Anhydrous toluene (~40 °C) | **Dual pass-through `SCX` + `Si-CO₃`** | `COL-01`, `COL-01b`, `COL-02`, `COL-02b`, `COL-02c`, `COL-05`, `COL-06b`, `COL-09`, `COL-10b` |
| **`SYNPLE-B001`/`B002`** | Boc Protection (`Boc₂O` + supported base) | 0.5 mmol | CH₂Cl₂ / MeOH or THF | **Pass-through `SCX`** | `COL-05`, `COL-06b`, `COL-15` |
| **`SYNPLE-B011`** | Boc Deprotection (TFA / strong acid) | 0.5 mmol | CH₂Cl₂ / protic cleavage | **Catch-and-release `SCX`** | `COL-03`, `COL-04`, `COL-05`, `COL-10` |
| **`SYNPLE-B021`** | Silyl Deprotection (TBAF / supported F⁻) | 0.5 mmol | THF | **Pass-through ion-exchange / silica** | `COL-01`, `COL-10b`, `COL-14` |
| **`SYNPLE-B031`** | Cbz Protection (Cbz-Cl/OSu + supported base) | 0.5 mmol | Anhydrous CH₂Cl₂ / THF | **Pass-through `SCX`** | `COL-02b`, `COL-05`, `COL-06b`, `COL-15` |
| **`SYNPLE-B032`** | Nosyl (`o`-Ns) Protection (`o`-NsCl + supported base) | 0.5 mmol | Anhydrous CH₂Cl₂ / THF | **Pass-through `SCX`** | `COL-02b`, `COL-05`, `COL-06b`, `COL-15` |
| **`SYNPLE-H001`** | SnAP Morpholine | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | `COL-03`, `COL-04`, `COL-05`, `COL-06b/c`, `COL-07/7b`, `COL-10` |
| **`SYNPLE-H002`** | SnAP 1,4-Oxazepane | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-H003`** | SnAP Benzoxazepane | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-H004`** | SnAP 2-Methylmorpholine | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-H005`** | SnAP Piperazine (*N*-Boc) | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-H006`** | SnAP 1,4-Diazepane (*N*-Boc) | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-H007`** | SnAP 3-Methylmorpholine | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-H010`** | SnAP Morpholine-2-spiro-(2-Pyrrolidine) | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-H011`** | SnAP Morpholine-2-spiro-(4-Piperidine) | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-H090`** | SnAP 9-OMe-Benzoxazepane (`H009` series) | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-H091`** | SnAP 7-Br-9-OMe-Benzoxazepane (Aryl-Br handle) | 0.5 mmol | CH₂Cl₂ / HFIP | **Catch-and-release `SCX` + Cu/Sn scavenge** | Same as `H001` |
| **`SYNPLE-P001–P005`** | PROTAC CRBN-PEG1..5 Conjugation | 0.1 mmol | DMF / CH₂Cl₂-HFIP bRo5 blend | **`SCX` / scavenger bRo5 isolation** | `COL-01`, `COL-04`, `COL-05`, `COL-10`, `COL-13` |
| **`SYNPLE-P021–P025`** | PROTAC VHL-PEG1..5 Conjugation | 0.1 mmol | DMF / CH₂Cl₂-HFIP bRo5 blend | **`SCX` / scavenger bRo5 isolation** | `COL-01`, `COL-04`, `COL-05`, `COL-10`, `COL-13` |
| **`SYNPLE-A001`/`A101`** | Azide Diazo-Transfer (`ImSO₂N₃·HBF₄` + `CuSO₄` + `KHCO₃`) | 0.5 mmol | MeCN / H₂O (MeOH wash) | **Pass-through `SCX` + Cu scavenge** | `COL-01`, `COL-05`, `COL-06b`, `COL-12` |
| **`SYNPLE-CLICK`** | CuAAC 1,2,3-Triazole Formation *(SKU varies by distributor)* | 0.5 mmol | MeCN / H₂O or THF / H₂O | **Pass-through Cu metal scavenge** | `COL-06b`, `COL-11` |
| **`SYNPLE-BT022–BT024`** | Biotin-PEG2..4-α-COOTfp Active Ester Tagging | 0.1 mmol | DMF / organic-aqueous | **Pass-through `Si-CO₃`** (scrubs Tfp-OH) | `COL-02`, `COL-02b`, `COL-05`, `COL-06b`, `COL-13` |
| **`SYNPLE-BT002–BT004`** | Biotin-PEG2..4-NH₂ Reductive Amination Tagging | 0.1 mmol | CH₂Cl₂/HFIP or DMF/MeOH | **Catch-and-release `SCX`** | `COL-03`, `COL-04`, `COL-05`, `COL-10`, `COL-13` |

---

## 2. Extended Collision Registry (`COL-01` through `COL-15`)

Building on the Wave 2–3 empirically validated collision set (`COL-01`..`COL-10`, where `exp01_capsule_collisions` proved **56.0%** of 6,000 real eMolecules BBs trigger ≥1 Synple collision/physchem flag), Cycle 4 adds **5 new cartridge-specific collision classes** for Azide, CuAAC Click, PROTAC, Silyl-Deprotection, and Cbz/Nosyl cartridges:

- **`COL-11` (CuAAC Cu-Chelator / Bis-Alkyne):** 2,2'-Bipyridine or strong bidentate chelators sequester Cu(I); multiple terminal alkynes cause bis-triazole oligomerization.
- **`COL-12` (Diazo-Transfer Bis-Amine & Energetic C:N Safety Hazard):** Substrates with >1 primary alkyl amine yield statistical bis-azides; low-MW products violating $(N_C + N_O)/N_N \ge 3$ pose energetic azide hazards inside sealed polyethylene cartridges.
- **`COL-13` (PROTAC bRo5 Aggregation & High-TPSA Frit Clogging):** `MW > 1000`, `TPSA > 180 Å²`, or `RotBonds > 18` drives micellar aggregation and poor elution recovery from fixed-bed SCX/scavengers in `P001–P025` and `BT002–BT024`.
- **`COL-14` (TBAF Base-Sensitive Ester / Michael Acceptor Degradation):** Wet TBAF in `B021` hydrolyzes labile methyl/ethyl esters and promotes β-elimination.
- **`COL-15` (Competing Aliphatic Alcohol in N-Protection):** Unhindered primary alcohols compete for `Cbz-Cl` (`B031`), `o-NsCl` (`B032`), or `Boc₂O/DMAP` (`B001`).

---

## 3. Multi-Step Cartridge Telescoping Rules (`TELE-01` through `TELE-06`)

Standard retrosynthesis treats each reaction independently, whereas `Synple Unity` enables **multi-step cartridge telescoping** where the SPE output state (free base vs. neutral eluate) and solvent directly gate the next cartridge:

```mermaid
flowchart LR
    H091["H091 (7-Br-Benzoxazepane)"] -->|"Free 2° NH"| B001["B001 (N-Boc Protect)"]
    B001 -->|"Neutral N-Boc"| C001["C001 (Suzuki DPP-Pd)"]
    C001 -->|"Coupled Biaryl"| B011["B011 (Boc Deprot + SCX)"]
    B011 -->|"Free Base"| A011["A011 / R001 / P001"]

    A001["A001/A101 (Diazo Transfer)"] -->|"Neutral Azide in MeCN/H2O"| CLICK["SYNPLE-CLICK (CuAAC)"]
    B021["B021 (Silyl Deprot in THF)"] -->|"Free 1°/2° OH"| F001["F001 (Deoxyfluorination) / M001"]
```

1. **`TELE-01` (SCX Pass-Through Rescue — Empirically Validated in Wave 3):** `B001 -> (A011 / F001 / M001) -> B011`. Temporarily neutralizes spectator aliphatic amines as *N*-Boc so they pass through `SCX`/`SCX-2` scrubbers without trapping (**78.6% rescue on `A011`**, **33.3% on `F001`** in `exp01`).
2. **`TELE-02` (Azide-to-Click Safe Telescoping):** `A001/A101 -> SYNPLE-CLICK`. Elutes neutral organic azide in MeCN/H₂O directly into CuAAC without ever isolating hazardous neat azides.
3. **`TELE-03` (SnAP Diversity-Oriented Elaboration):** `H001..H011/H090 -> A011 / R001`. SnAP SCX catch-and-release delivers clean free-base secondary NH heterocycles ready for immediate acylation or reductive amination.
4. **`TELE-04` (SnAP Bromo-Benzoxazepane Cross-Coupling):** `H091 -> B001 -> C001 -> B011`. Protects the secondary NH before heterogeneous `SiliaCat DPP-Pd` Suzuki coupling to prevent surface Pd coordination.
5. **`TELE-05` (Orthogonal Alcohol Unmasking):** `B021 -> F001 / M001`. Unmasks TBDMS/TIPS-protected alcohols in THF directly ahead of deoxyfluorination or Mitsunobu etherification.
6. **`TELE-06` (Orthogonal Diamine / PROTAC Assembly):** `H005/H006/H010/H011 (built-in N-Boc) -> A011/B031/B032 -> B011 -> R001 / P001–P025`. Enables regioselective dual-site elaboration without statistical bis-acylation or `R001` benzaldehyde-scavenger capture (`COL-08`).
