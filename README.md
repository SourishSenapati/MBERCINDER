# MBERCinder — Alchemistry 2027 Antiviral Blind Challenge

**Candidate:** Sourish Senapati (Jadavpur University, B.E. Chemical Engineering '27)  
**Target:** Dengue Virus Serotype 2 (DENV-2) NS2B-NS3 Serine Protease (`N = 54` congeneric 2-aminobenzimidazoles)  
**Repository:** [SourishSenapati/MBERCINDER](https://github.com/SourishSenapati/MBERCINDER)

## Architecture Summary

`MBERCinder` (`MBERCINDER`) is a dual-Hamiltonian, explicit-solvent relative binding free energy (RBFE) and 520 K HREX+REST2 pipeline built on OpenMM 8.6.1 (NVIDIA CUDA + AMD Radeon OpenCL), OpenFF Interchange 0.5.5, and PyMBAR / GPU Newton-MBAR, with formal invariant verification in Lean 4.36.0.

* **Simulations Completed:** `470` explicit-solvent alchemical runs (`262.591` cumulative GPU-hours)
* **Network Topology:** `67` microstates, `114` edges, `48` fundamental cycles, **`0` unprotected cut-bridges**
* **Dual-Force-Field Consensus:**
  * `H1`: Amber ff14SB + TIP3P-FB + OpenFF Sage 2.2.1
  * `H2`: Amber ff19SB + 4-point OPC + OpenFF Sage 2.3.0
* **Physical Corrections:**
  * Crystal-packing $\text{Zn}^{2+}$ stripped ($26.26\text{ \AA}$ from active site); missing NS3 loop 28–32 rebuilt against UniProt `P29990`
  * Canonical N2-H benzimidazole tautomer locked to Phe130:O; Wyman-Tanford micro-pKa ensemble at assay conditions ($\text{pH } 8.50$, $298.15\text{ K}$, $I = 0.020\text{ M}$)
  * Dual $0^\circ/180^\circ$ anilide Boltzmann rotamer audit (`A_048` 91.4% flipped state resolved)
  * Co-alchemical tethered $\text{Cl}^-$ charge-change neutralization ($|Q_{\text{total}}| < 10^{-13}\text{ e}$)
  * Shirts-Mobley analytical outer-shell dispersion tail correction ($r > 0.85\text{ nm}$)
* **Formal Verification:** `34` theorems kernel-verified in [src/AlchemistryInvariants.lean](src/AlchemistryInvariants.lean) (`0` `sorry`, `0` axioms)

## Verified Network Diagnostics (`470` Runs)

| Metric | Value |
| :--- | :---: |
| **Edge Residual RMSE** | `1.1523 kcal/mol` |
| **Cycle Closure RMSE** | `2.9032 kcal/mol` |
| **Cycle Closure MAE** | `2.0357 kcal/mol` |
| **Birge Factor** | `1.9555` |
| **Pure RBFE vs. Hybrid QSAR $\tau$** | `0.9930` ($\rho = 0.9996$) |
| **P1–P14 Invariants** | `0` failures |

## Key Deliverables & Full Paper

* **[PAPER.md](PAPER.md)** — Full end-to-end methodological paper with Lean 4 formal proofs (`34` theorems), campaign diagnostics (`470` runs), gated rejections (`AIMNet2`, low-overlap audit), and out-of-scaffold CV tables
* `results/MBERCINDER_Method_Paper.pdf` — Typeset technical report with embedded figures and formal verification summary
* `results/Alchemistry_2027_RBFE_Report.pdf` — Summary network & invariance report
* `results/submission_rbfe_relative_cuda.csv` — Alchemical-based track (`54` compounds, `0` NaN)
* `results/submission_rbfe_hybrid_qsar.csv` — Other / hybrid track
* `results/edges_rbfe_network.csv` — `100` compound-level perturbation edges
* `results/predicted_poses_54.zip` — `54` prepared, protonated complex PDBs (with `LIG` residue)
