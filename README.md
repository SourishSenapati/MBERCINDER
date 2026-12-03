# MBERCinder — Formally Verified Dual-Hamiltonian RBFE & HREX+REST2 Engine

**Author:** Sourish Senapati (Department of Chemical Engineering, Jadavpur University, Class of 2027)  
**Target:** Dengue Virus Serotype 2 (DENV-2) NS2B-NS3 Serine Protease (`N = 54` congeneric 2-aminobenzimidazoles)  
**Assay Conditions:** Enamine / Weizmann FRET assay ($\text{pH } 8.50$, $T = 298.15\text{ K}$, $I = 0.020\text{ M}$)  
**Repository:** [SourishSenapati/MBERCINDER](https://github.com/SourishSenapati/MBERCINDER)  
**Full End-to-End Paper:** **[paper.tex](paper.tex)** (LaTeX Q1 Manuscript) | **[results/MBERCINDER_Method_Paper.pdf](results/MBERCINDER_Method_Paper.pdf)** (11-Page Compiled PDF) | **[PAPER.md](PAPER.md)**

---

## Overview

`MBERCinder` (`MBERCINDER`) is an end-to-end explicit-solvent alchemical free energy pipeline engineered for the **OpenADMET / OMSF Alchemistry 2027 Antiviral Blind Challenge**. It combines dual-Hamiltonian relative binding free energy (`RBFE`) simulations across orthogonal force-field pairs, $520\text{ K}$ Hamiltonian Replica Exchange with Solute Tempering (`HREX+REST2`), analytical outer-shell dispersion & co-alchemical counterion neutrality (`max |Q_box| = 1.152e-14 e`), multi-accelerator workstation orchestration (`CUDA + AMD Radeon OpenCL + CPU`), and **34 machine-checked Lean 4.36.0 theorems** (`0 sorry`, `0` custom axioms).

Every claim separates (1) Lean 4 formal proofs, (2) internal simulation diagnostics across all **`470`** trajectories (`262.591` merged GPU-hours), (3) out-of-scaffold public ChEMBL 5-fold cross-validation (`N = 708`, `0` test overlap), and (4) uncalibrated prospective blind predictions (`N = 54`). **Negative controls (including `AIMNet2` end-state NNP reweighting failing Kish `ESS >= 15.0` at `0/67` accepted) are explicitly documented rather than forced.**

---

## System Architecture & Orchestration Flow

```mermaid
flowchart TD
    A["Blinded CXSMILES (N=54) &amp; Crystal 2.6 A Complex"] --> B["Receptor &amp; Ensemble Prep<br/>UniProt P29990 loop, HIS51-HID, Wyman-Tanford pH 8.50<br/>CORE_19 alignment, 0/180-deg dual-pose scan"]
    B --> C["2-Edge-Connected Graph Planner<br/>67 microstates, 114 edges, 48 cycles, 0 cut-bridges"]

    C --> D1["CUDA Worker (RTX 4050)<br/>H1 + 520K HREX+REST2 (94 runs)"]
    C --> D2["OpenCL Worker (Radeon 880M)<br/>H2 ff19SB+OPC (155 runs) + HREX spill"]
    C --> D3["CPU Worker (Ryzen AI 9 365)<br/>BELOW_NORMAL Priority, H1 Rep2"]
    G["SystemGuardian Daemon<br/>PDH Pageout (&lt;8192 p/s) &amp; CUDA (&lt;88.5 C)"] -.->|"pause_*.flag"| D1
    G -.->|"pause_*.flag"| D2
    G -.->|"pause_*.flag"| D3

    D1 --> E["FP64 GPU/PyMBAR Estimator<br/>Chodera g_t + Birge Calibrated Laplacian MLE"]
    D2 --> E
    D3 --> E

    E --> F1["Analytical State-Function Adjustments<br/>LRC Dispersion Tail (67/67) + Dual-Pose A_048 (-1.45 kcal/mol)"]
    E --> F2["Gated Negative Control<br/>AIMNet2 wB97M-D3 (ESS 1.0-5.3 &lt; 15 -&gt; 0/67 rejected)"]
    E --> F3["Similarity-Gated Hybrid Consensus<br/>Public ChEMBL N=708 (OOF tau=0.3907, max Sim 0.3833)"]

    F1 --> H["Formal &amp; Runtime Verification<br/>Lean 4.36 Kernel (34 Theorems, 0 sorry) + P1-P14 Suite"]
    F3 --> H
    H --> I["Submission Deliverables<br/>submission_rbfe_relative_cuda.csv (54) | edges_rbfe_network.csv (100)<br/>predicted_poses_54.zip (54/54 LIG) | submission_rbfe_hybrid_qsar.csv"]
```

---

## Verified Quantitative Summary (`470` Raw Runs)

| Category | Metric | Observed Value | Provenance File |
|---|---|---:|---|
| **Graph Topology** | Microstate Nodes / Edges | `67` / `114` | [final_verification_summary.json](results/final_verification_summary.json) |
| **Redundancy** | Fundamental Cycles / Cut-Bridges | `48` / `0` | [final_verification_summary.json](results/final_verification_summary.json) |
| **Force Fields** | `H1` (`ff14SB+TIP3P-FB+Sage2.2.1`) &amp; `H2` (`ff19SB+OPC+Sage2.3.0`) | `114 / 114` dual-FF | [finalize_rbfe_submissions.py](src/finalize_rbfe_submissions.py) |
| **Sampling** | `520 K` HREX+REST2 Edges / Raw Runs | `66` edges / `94` runs (`acc med = 0.3597`) | [fig4_orchestration_and_diagnostics.png](results/fig4_orchestration_and_diagnostics.png) |
| **Closure** | Edge Residual RMSE / Cycle Closure RMSE | `1.1523` / `2.9032 kcal/mol` | [final_verification_summary.json](results/final_verification_summary.json) |
| **Calibration** | Reduced $\chi^2$ / Birge Factor | `3.8241` / `1.9555` | [final_verification_summary.json](results/final_verification_summary.json) |
| **Neutrality (`P9`)** | Max $|Q_{\text{box}}(\lambda)|$ across all `470` runs | `1.152e-14 e` | [AlchemistryInvariants.lean](src/AlchemistryInvariants.lean) |
| **LRC Dispersion** | Analytical Outer Shell ($r > 0.85\text{ nm}$) | `67/67` nodes (`span 0.5176 kcal/mol`) | [lrc_dispersion_corrections.json](results/lrc_dispersion_corrections.json) |
| **Dual-Pose Audit** | $0^\circ/180^\circ$ GPU Free-Energy Perturbation | `35/35` (`A_048`: `91.37%` flipped, `-1.4517 kcal/mol`) | [dual_pose_audit.json](results/dual_pose_audit.json) |
| **NNP-MM Gate** | `AIMNet2` (`wB97M-D3`, `ESS >= 15.0`) | **`0/67` accepted** (`ESS 1.00-5.26`, gated out) | [nnp_aimnet2_corrections.json](results/nnp_aimnet2_corrections.json) |
| **Public QSAR CV** | ChEMBL `N=708` (`0` overlap) 5-Fold Scaffold OOF | `tau = 0.3907`, `R2 = 0.6066`, `MAE = 0.6254` | [public_sar_cv.json](results/public_sar_cv.json) |
| **Track Concordance** | Pure RBFE (`Track 1`) vs. Hybrid (`Track 2`) | `Kendall's tau = 0.9930` (`rho = 0.9996`) | [fig5_chiral_pose_and_concordance.png](results/fig5_chiral_pose_and_concordance.png) |
| **Lean 4 Proofs** | Native Kernel Verification (`Lean 4.36.0`) | `34 / 34` theorems (`0 sorry`, `0` custom axioms) | [lean_verification.json](results/lean_verification.json) |

---

## Heterogeneous Multi-Accelerator Orchestration

Running `470` explicit-solvent simulations (~19,500 atoms in complex boxes) on a single dual-accelerator mobile workstation (`RTX 4050 6 GB` + `AMD Radeon 880M` + `Ryzen AI 9 365`) required dedicated fault-tolerant scheduling in [src/run_sustained_470.py](src/run_sustained_470.py) and [src/system_guardian.py](src/system_guardian.py):

- **Non-Blocking 3+1 Worker Topology:** Decoupled `CUDA` (`520 K HREX+REST2`), `Radeon OpenCL` (`ff19SB+OPC` spilling into shared `HREX` work with `ALCHEM_NO_CUPY=1`), and `CPU` (`BELOW_NORMAL` 8-thread `H1` replicates) queues coordinated by an asynchronous finalizer refreshing MLE CSVs every `+4` completions.
- **Atomic Directory Locks:** Concurrent workers claim edge work via `mkdir(parents=False, exist_ok=False)` with PID/timestamp heartbeats and stale-lock recovery (`10800 s`).
- **Thermal & Commit Guardrails:** [system_guardian.py](src/system_guardian.py) monitors Windows PDH pageout rates (`8192 pages/s` gated on `< 1.25 GiB` physical / `< 2.50 GiB` page commit) and NVIDIA GPU temperature (`88.5 C`), toggling per-device pause flags (`pause_cuda.flag`, `pause_radeon.flag`, `pause_cpu.flag`) polled cleanly between $\lambda$ windows without corrupting trajectories.
- **OpenCL Numerical Stability:** Implemented `cKDTree`-vectorized solvent clash pruning and REST2 torsion scaling alongside a `0.25 * dt_ps` hydrogen-restraint recovery ramp to eliminate AMD OpenCL `OPC` rigid-water SHAKE/SETTLE NaNs.

---

## Repository Structure

```text
MBERCINDER/
├── paper.tex                              # Two-column LaTeX manuscript compiled with Tectonic 0.17.0
├── PAPER.md                               # Markdown technical companion + proof tables
├── README.md                              # Project architecture & reproduction index
├── LICENSE                                # Dual-layer MIT-with-attribution + upstream data notices
├── src/
│   ├── AlchemistryInvariants.lean         # 34 zero-sorry Lean 4.36 theorems over RealField R
│   ├── formal_invariants.py               # Runtime P1-P14 statistical & schema test suite
│   ├── chemistry_pka_stereo.py            # Wyman-Tanford pH 8.50 microstates & STEREO_AND racemates
│   ├── pose_and_strain_engine.py          # UniProt P29990 receptor rebuild & CORE_19 pose generation
│   ├── zika_water_hydration_audit.py      # 3U1I / 5YOD / 5ZMS cross-crystal water audit
│   ├── dual_pose_anilide_audit.py         # 35-compound 0/180-deg GPU Boltzmann flip scan
│   ├── explicit_rbfe_cuda_engine.py       # 3-stage OpenMM CUDA/OpenCL/CPU hybrid RBFE engine
│   ├── hrex_rest2_gpu_engine.py           # 520 K solute-tempered replica exchange engine
│   ├── gpu_mbar_mle.py                    # FP64 PyMBAR / CuPy Newton-MBAR solver
│   ├── lrc_dispersion_audit.py            # Analytical Shirts-Mobley-Chodera (2007) dispersion tail
│   ├── nnp_mm_aimnet2_engine.py           # 4-member AIMNet2 (wB97M-D3) gated NNP-MM reweighting
│   ├── hybrid_delta_ml_engine.py          # 5-fold Murcko-scaffold ChEMBL consensus QSAR
│   ├── dml_neural_delta_ml.py             # DirectML ONNX ResidualSARNet trainer & exporter
│   ├── run_sustained_470.py               # 3+1 heterogeneous CUDA/OpenCL/CPU campaign orchestrator
│   ├── system_guardian.py                 # Asynchronous thermal & Windows memory-commit guardian
│   ├── finalize_rbfe_submissions.py       # Birge-calibrated Laplacian MLE & deliverables builder
│   ├── generate_paper_figures.py          # Telemetry, parity, hysteresis, and concordance plot suite
│   └── generate_intermediate_lean4_pdf_report.py # Legacy ReportLab prototype (superseded by paper.tex)
├── data/
│   ├── datasets/                          # Blinded 54-compound CSV & 2.6 A crystal reference PDB
│   ├── chembl_flavivirus_ns2b_ns3_clean.csv # Public ChEMBL benchmark (N=708, 0 test overlap)
│   └── rbfe_*.json                        # Planned perturbation graphs (base, induced q+2, bridges)
└── results/
    ├── MBERCINDER_Method_Paper.pdf        # 11-page two-column LaTeX PDF compiled via Tectonic
    ├── submission_rbfe_relative_cuda.csv  # Primary submission track (54 compounds, 0 NaN)
    ├── submission_rbfe_hybrid_qsar.csv    # Secondary Other/hybrid track
    ├── edges_rbfe_network.csv             # 100 compound-level perturbation edges
    ├── predicted_poses_54.zip             # 54 protonated complex PDBs (LIG residue verified)
    ├── HF_SUBMIT_DISCLOSURES.txt          # Verified field values for challenge Submit tab
    ├── final_verification_summary.json    # Complete P1-P14 & MLE closure audit
    └── fig1..fig6_*.png                   # Network, SAR, overlap, telemetry, concordance & FF parity plots
```

---

## Reproduction & Verification

```powershell
# 1. Verify all 34 Lean 4 theorems with native compiler kernel (0 sorry, 0 axioms)
tools\elan\toolchains\leanprover--lean4---v4.36.tmp\bin\lean.exe src\AlchemistryInvariants.lean

# 2. Execute runtime invariant suite P1-P8 against blinded compound ensembles
.venv\Scripts\python.exe src\formal_invariants.py

# 3. Recompute Birge Laplacian MLE, LRC/dual-pose adjustments, hybrid QSAR, and P14 checks
.venv\Scripts\python.exe src\finalize_rbfe_submissions.py `
  --wave2-dir results/rbfe_wave2_reverse `
  --wave3-dir results/rbfe_wave3_ff19sb_opc `
  --hrex-dir results/rbfe_hrex_rest2 `
  --extra-network-json data/rbfe_induced_q2_edges.json `
  --extra-edges-dir results/rbfe_induced_q2 `
  --bridge-network-json data/rbfe_bridge_closures.json `
  --bridge-edges-dir results/rbfe_bridge_closures `
  --lrc-json results/lrc_dispersion_corrections.json `
  --aimnet2-json results/nnp_aimnet2_corrections.json `
  --dual-pose-json results/dual_pose_audit.json

# 4. Regenerate publication figures (fig4-fig6) and compile LaTeX PDF (paper.tex)
.venv\Scripts\python.exe src\generate_paper_figures.py
tools\tectonic\tectonic.exe -X compile --outdir results paper.tex
Move-Item -Force results\paper.pdf results\MBERCINDER_Method_Paper.pdf
```

---

## Licensing & Attribution

Original code, scripts, Lean 4 formal proofs, and documentation in this repository are released under the **[MBERCinder Dual-Layer Open Scientific License (MIT with Evidentiary Attribution)](LICENSE)**. Upstream simulation engines (`OpenMM`, `OpenFF`, `PyMBAR`, `RDKit`, `Lean 4`, `ONNX Runtime`, `LightGBM`, `XGBoost`, `CatBoost`) and external datasets (`ChEMBL` under CC BY-SA 3.0; `OpenADMET / OMSF Alchemistry 2027` & RCSB PDB assets under organizer/PDB terms) retain their respective licenses as enumerated in [LICENSE](LICENSE).
