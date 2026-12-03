# MBERCinder: Formally Verified Dual-Hamiltonian Explicit-Solvent RBFE and Heterogeneous GPU Orchestration for Prospective DENV-2 NS2B-NS3 Inhibition

**Author:** Sourish Senapati (Department of Chemical Engineering, Jadavpur University, Kolkata, India)  
**Target:** Dengue Virus Serotype 2 (DENV-2) NS2B-NS3 Serine Protease (`N = 54` congeneric 2-aminobenzimidazoles)  
**Assay Conditions:** Enamine / Weizmann FRET biochemical assay at $\text{pH } 8.50$, $T = 298.15\text{ K}$, ionic strength $I = 0.020\text{ M}$  
**Repository:** [SourishSenapati/MBERCINDER](https://github.com/SourishSenapati/MBERCINDER) | **License:** [MBERCinder Dual-Layer License](LICENSE)

---

## Abstract

We present **MBERCinder**, a dual-Hamiltonian explicit-solvent relative binding free energy (`RBFE`) and $520\text{ K}$ Hamiltonian replica-exchange solute-tempering (`HREX+REST2`) pipeline developed for the prospective OpenADMET / OMSF Alchemistry 2027 Antiviral Blind Challenge (`N = 54` congeneric 2-aminobenzimidazoles targeting DENV-2 NS2B-NS3 protease). Because experimental potencies for a blind challenge are unlabelled by design, all quantitative claims are strictly partitioned across four evidentiary tiers: (i) **34 machine-checked formal theorems** verified under the native **Lean 4.36.0** kernel (`src/AlchemistryInvariants.lean`, `0 sorry`, `0` custom axioms), (ii) **closed-loop statistical mechanics telemetry across 470 explicit-solvent simulations** (`262.591` merged GPU-hours; `265.341 h` raw wall time across heterogeneous `CUDA + Radeon OpenCL + CPU` streams), (iii) **5-fold Bemis-Murcko scaffold-grouped cross-validation** on $N = 708$ public ChEMBL Flavivirus records (`0` test-set InChIKey overlap, max Morgan Tanimoto `0.3833`), and (iv) **uncalibrated prospective predictions** (`N = 54`, median gauge `-9.0000 kcal/mol`).

The 2-edge-connected perturbation network spans `67` microstate nodes, `114` perturbation edges (`100` unique compound pairs), `48` fundamental thermodynamic cycles, and **`0` unprotected cut-bridges**. All co-alchemical transformations preserve periodic neutrality (`max |Q_box| = 1.1523e-14 e`), and analytical Shirts-Mobley-Chodera ($2007$) outer-shell dispersion tails (`67/67` nodes) plus 35 GPU-evaluated $0^\circ/180^\circ$ anilide Boltzmann flips (`A_048` resolved at `91.37%` flipped orientation, $\Delta G_{\text{flip}} = -1.4517\text{ kcal/mol}$) are folded directly as state-function terms. Conversely, end-state `AIMNet2` (`wB97M-D3`) reweighting failed pre-registered Kish effective sample size ($\text{ESS} \ge 15.0$) and standard error ($\text{SE} \le 0.65\text{ kcal/mol}$) criteria (`0/67` accepted; complex $\text{ESS} \in [1.00, 5.26]$) and was cleanly gated out.

---

## 1. End-to-End Pipeline Architecture & Evidentiary Standards

```mermaid
flowchart LR
    subgraph Prep["1. Chemical & Structural Prep"]
        P0["54 Blinded CXSMILES + 2.6 A PDB"] --> P1["UniProt P29990 loop + HIS51 HID<br/>3U1I/5YOD/5ZMS water audit"]
        P1 --> P2["Wyman-Tanford pH 8.50 microstates<br/>0/180-deg dual-pose scan (35 lig)"]
    end

    subgraph Orch["2. 3+1 Heterogeneous Compute"]
        P2 --> Q["Shared Work Queue<br/>67 nodes / 114 edges / 48 cycles"]
        Q -->|"mkdir atomic lock"| W1["CUDA RTX 4050<br/>HREX+REST2 (520 K)"]
        Q -->|"ALCHEM_NO_CUPY=1"| W2["OpenCL Radeon 880M<br/>H2 ff19SB+OPC -> HREX spill"]
        Q -->|"BELOW_NORMAL 8T"| W3["CPU Ryzen AI 9 365<br/>H1 TIP3P-FB Rep2"]
        SG["SystemGuardian Daemon<br/>PDH Pageout &amp; Thermal Watch"] -.->|"pause_*.flag"| W1
        SG -.->|"pause_*.flag"| W2
        SG -.->|"pause_*.flag"| W3
    end

    subgraph Infer["3. Statistical Inference & Verification"]
        W1 & W2 & W3 --> MBAR["FP64 Newton-MBAR + Chodera g_t<br/>Birge Laplacian MLE (b=1.9555)"]
        MBAR --> CORR["LRC Dispersion (67/67)<br/>Dual-Pose A_048 | AIMNet2 Gate (0/67)"]
        CORR --> HYB["Public ChEMBL QSAR Blend<br/>N=708 OOF tau=0.3907 (w in [0.05,0.22])"]
        CORR & HYB --> LEAN["Lean 4.36 Kernel (34 Theorems)<br/>+ Runtime P1-P14 Suite"]
    end
```

Every result reported below belongs to one of four disjoint evidentiary classes:
1. **Formal Kernel-Checked Proofs (Mathematics):** Exact algebraic theorems proved in `src/AlchemistryInvariants.lean` (`Lean 4.36.0`) over any axiomatized ordered real field `RealField R`.
2. **Internal Simulation Diagnostics (Statistical Mechanics):** Periodic neutrality, MBAR overlaps, HREX swap acceptance, reverse hysteresis, inter-Hamiltonian discrepancy, and 48-cycle Hess's Law closure residuals across `470` completed simulations.
3. **Out-of-Scaffold Public Benchmark (Retrospective Empirical):** Five-fold Murcko-scaffold GroupKFold OOF metrics on `N = 708` public ChEMBL Flavivirus protease compounds (`0` InChIKey overlap with the blind test set).
4. **Prospective Blind Estimates (`N = 54`):** Uncalibrated relative free energies anchored at median `-9.0000 kcal/mol`. Zero speculative or projected prospective $\tau$/MAE values are reported.

---

## 2. Receptor Preparation, Crystal Hydration & Microstate Chemistry

### 2.1 Receptor Architecture (`src/pose_and_strain_engine.py`, `src/zika_water_hydration_audit.py`)

Starting from `data/datasets/alchemistry-2027-challenge_reference_complex.pdb` ($2.6\text{ \AA}$, NS2B Chain A residues `50–87` + NS3 Chain B residues `17–172`):
- **Non-Catalytic Ion Removal & Loop Repair:** Crystal-packing $\text{Zn}^{2+}$ ions ($26.26\text{ \AA}$ from the catalytic triad) were removed, and the missing Chain B loop (`28–32`) was rebuilt with `PDBFixer` against UniProt `P29990`.
- **Assay Protonation State:** Parameterized at the FRET assay conditions ($\text{pH } 8.50$, $298.15\text{ K}$, $I = 0.020\text{ M}$). `His51` was fixed in its neutral $\text{N}\delta 1$-protonated (`HID`) tautomer alongside `Asp75` and `Ser135`, yielding net receptor charge `-1.0 e`.
- **Homologous Crystal Water Audit:** $\text{C}\alpha$ alignments against flavivirus structures `rcsb_3U1I.pdb` (`106` $\text{C}\alpha$, RMSD `0.605 A`), `rcsb_5YOD.pdb` (`83` $\text{C}\alpha$, RMSD `0.519 A`), and `rcsb_5ZMS.pdb` (`84` $\text{C}\alpha$, RMSD `0.562 A`) identified `19` pocket crystal waters (`< 6.0 A`, `17` unique clusters) and `2` conserved structural water sites present across $\ge 2$ crystals (`min_dist_to_a027 = 2.667 A` and `4.003 A`), both retained within $2.2\text{ \AA}$ across `51/67` and `46/67` audited MD snapshots (`results/crystal_water_audit.json`).

### 2.2 Micro-$\text{p}K_a$, Racemates & $0^\circ / 180^\circ$ Dual-Pose Audit

- **Wyman-Tanford Microstates (`src/chemistry_pka_stereo.py`):** Conserved `CORE_19_SMARTS` benzimidazole cores (`N2-H` locked toward `Phe130:O`) were aligned to `A_027` (`0.000 A` core RMSD) with coordinate-constrained `ETKDGv3` and dielectric-screened ($\varepsilon = 75.4$) `MMFF94s` refinement. Competing $+1/+2$ microstates at $\text{pH } 8.50$ (`I = 0.020 M`, calibrated to IUPAC/Perrin and Morgenthaler $\beta$-fluoroamine constants) and `STEREO_AND` racemates (`A_022`, `A_041`, `A_053` as `0.50:0.50` $(R)/(S)$ ensembles) were explicitly constructed, alongside `7` induced-fit $+2$ microstates across `14` $\Delta q = 0$ edges.
- **Dual-Pose Boltzmann Scan (`src/dual_pose_anilide_audit.py`, `results/dual_pose_audit.json`):** All `35` candidate ligands underwent GPU free-energy perturbation between `pose 0` ($0^\circ$) and `pose 1` ($180^\circ$ flipped ring):
  $$\Delta G_{\text{flip}} = -RT \ln\!\left(1 + \exp\left(-\frac{\Delta G_{0 \to 1}}{RT}\right)\right) \le 0$$
  `A_048` (`A_048_achiral_q2_s11_s21_c0`) exhibited strong preference for the $180^\circ$-flipped conformer (`p_pose1_boltzmann = 0.9137`, $\Delta G_{0 \to 1} = -1.3982 \pm 0.5103\text{ kcal/mol}$, `min_overlap_cplx = 0.1639`), contributing $\Delta G_{\text{flip}} = -1.4517\text{ kcal/mol}$.

---

## 3. Dual-Hamiltonian Physics & Heterogeneous Workstation Orchestration

### 3.1 Orthogonal Hamiltonians ($H_1, H_2$), Neutrality (`P9`), and `520 K HREX+REST2`

- **$H_1$ Parameterization:** `Amber ff14SB` + `TIP3P-FB` (`4.0 fs` HMR) + `OpenFF Sage 2.2.1` + `OpenFF NAGL AM1-BCC 1.0.0`.
- **$H_2$ Parameterization:** `Amber ff19SB` + 4-point `OPC` (`2.5 fs` HMR) + `OpenFF Sage 2.3.0` + `OpenFF NAGL AM1-BCC 1.0.0`.
- **Hybrid 3-Stage Alchemical Path (`src/explicit_rbfe_cuda_engine.py`):** Mapped shared core heavy atoms plus up to $\min(n_{\text{HA}}, n_{\text{HB}})$ shared hydrogens, decoupling unmapped substituents via Stage 1 electrostatic decharging $\to$ Stage 2 Beutler soft-core Lennard-Jones ($\alpha_{\text{LJ}} = 0.5$) $\to$ Stage 3 recharging in dodecahedral complex and cubic solvent boxes (`0.85 nm` PME cutoff, `0.020 M NaCl`, `LangevinMiddleIntegrator` `298.15 K`, `MonteCarloBarostat` `1 bar`).
- **Co-Alchemical $\text{Cl}^-$ Neutrality (`P9`):** Across all `11` $+2 \to +1$ bridge edges, a distant tethered $\text{Cl}^-$ counterion ($-1 \to 0\text{ e}$ synchronized to $\lambda_{\text{elec}}$ with fixed Lennard-Jones radius) maintained `max |Q_box(lambda)| = 1.1523e-14 e` across all `470` simulations.
- **`520 K HREX+REST2` (`src/hrex_rest2_gpu_engine.py`):** `94` runs (`66` unique edges) scaled solute torsions and nonbonded terms up to $T_{\max} = 520\text{ K}$, achieving a median adjacent-replica exchange acceptance of `0.3597` (`min = 0.1496`, `max = 0.5866`).

### 3.2 Multi-Accelerator Orchestration Architecture (`src/run_sustained_470.py`, `src/system_guardian.py`)

To sustain `470` explicit-solvent MD+MBAR runs on a single consumer dual-GPU laptop (`NVIDIA RTX 4050 6 GB` + `AMD Radeon 880M iGPU` + `AMD Ryzen AI 9 365`) without out-of-memory thrashing, GPU-driver hangs, or host responsiveness freezes, we designed a **3+1 non-blocking multi-accelerator orchestrator**:

```mermaid
sequenceDiagram
    participant Coord as Coordinator + Async Finalizer
    participant Guard as SystemGuardian Daemon
    participant Locks as Atomic Dir Locks (results/*.lock)
    participant CUDA as Worker 1: RTX 4050 CUDA
    participant OCL as Worker 2: Radeon 880M OpenCL
    participant CPU as Worker 3: Ryzen AI 9 CPU (8T)

    Coord->>Guard: Spawn thermal & Windows PDH commit watchdog
    Coord->>CUDA: Start continuous 520K HREX+REST2 stream
    Note over Coord,OCL: Staggered startup to prevent virtual commit spike
    Coord->>OCL: Start Wave-3 ff19SB+OPC (ALCHEM_NO_CUPY=1 -> HREX spill)
    Coord->>CPU: Start H1 Rep2 (BELOW_NORMAL priority, ALCHEM_NO_CUPY=1)

    loop Until completed >= 470 runs or stop_470.flag
        Guard-->>CUDA: Write/clear pause_cuda.flag if Temp >= 88.5 C or pageout
        Guard-->>OCL: Write/clear pause_radeon.flag if pageout >= 8192/s & low commit
        Guard-->>CPU: Write/clear pause_cpu.flag if memory pressure triggered
        CUDA->>Locks: mkdir(lock_dir) atomic claim (stale=10800s)
        CUDA-->>Locks: Polls _wait_if_paused() between lambda windows
        CUDA->>Coord: Write edge JSON -> trigger async MLE/DirectML refresh (+4 runs)
    end
```

Key systems-engineering mechanisms implemented and verified across the `470`-run campaign:
1. **Work Partitioning & Spillover:** Worker 1 (`CUDA`) prioritized high-priority untempered edges (`HREX+REST2`); Worker 2 (`Radeon 880M OpenCL`) drained remaining `ff19SB+OPC` (`H2`) reverses before spilling seamlessly into the shared `TIP3P-FB` `HREX+REST2` queue; Worker 3 (`CPU` 8 threads at Windows `BELOW_NORMAL` priority via `enforce_self_exam_safe_priority`) ran `dq=0` `H1` replicates (`rbfe_edges_rep2`).
2. **Lock-Free Atomic Claiming & Lazy Pose Caching:** Concurrent queue contention was eliminated via OS-atomic directory creation (`lock_dir.mkdir(parents=False, exist_ok=False)` storing `pid`/`timestamp`, `stale_sec = 10800.0`), paired with on-demand lazy 3D pose generation (`_LazyPoseStore`) and `EmptyWorkingSet` memory trimming (`psapi.dll`) on Windows.
3. **`ALCHEM_NO_CUPY=1` Accelerator Isolation (`src/gpu_mbar_mle.py`):** OpenCL and CPU worker environments exported `ALCHEM_NO_CUPY=1` so `OpenMM` could saturate the `Radeon 880M` and host CPU threads without `CuPy` CUDA initialization failures, cleanly routing `PyMBAR` `float64` Newton-MBAR solves to CPU.
4. **Hardware Watchdog (`src/system_guardian.py`):** Asynchronous telemetry polled Windows PDH paging counters (`PAGEOUT_PAUSE_PAGES_PER_SEC = 8192.0` gated strictly on `< 1.25 GiB` available physical RAM or `< 2.50 GiB` pagefile headroom) and NVIDIA thermal telemetry (`CUDA_PAUSE_TEMP_C = 88.5 C`), writing non-destructive `pause_cuda.flag` / `pause_radeon.flag` / `pause_cpu.flag` sentinels polled cleanly between lambda windows via `_wait_if_paused()`.
5. **Heterogeneous Numerical Hardening (`explicit_rbfe_cuda_engine.py`, `hrex_rest2_gpu_engine.py`):**
   - Vectorized `scipy.spatial.cKDTree` water-clash deletion and REST2 solute scaling eliminated $O(N^2)$ Python startup overhead on `~19,500`-atom periodic boxes.
   - Added a reduced-timestep recovery ramp (`0.25 * dt_ps`) eliminating rigid-water constraint NaNs on AMD `OpenCL` `OPC` trajectories, plus a densified intermediate schedule (`t2_sched`) for bulky/chiral perturbations.

![Campaign Orchestration Breakdown and MBAR SE / AIMNet2 ESS Rejection Audit](results/fig4_orchestration_and_diagnostics.png)

| Execution Wave / Directory | Runs | Wall Time (h) | Role in Network |
|---|---:|---:|---|
| `rbfe_edges` ($H_1$ forward) | `90` | `19.85` | Primary $+1$/$+2$ edge backbone |
| `rbfe_wave2_reverse` ($H_1$ $B \to A$) | `104` | `51.46` | Bidirectional hysteresis audit |
| `rbfe_induced_q2` | `14` | `4.94` | Induced-fit $+2$ ($\Delta q = 0$) nodes |
| `rbfe_bridge_closures` | `10` | `3.46` | 2-edge-connectivity bridge closures |
| `rbfe_edges_rep2` (CPU) | `3` | `22.77` | `BELOW_NORMAL` host replicate runs |
| `rbfe_wave3_ff19sb_opc` ($H_2$) | `155` | `138.85` | Orthogonal `ff19SB+OPC+Sage2.3.0` |
| `rbfe_hrex_rest2` ($520\text{ K}$) | `94` | `24.02` | Solute-tempered torsion/water sampling |
| **Raw Artifact Total** | **`470`** | **`265.341`** | Merged 114-edge GPU total: **`262.591 h`** |

---

## 4. Network Inference, Analytical Corrections & Negative Controls

### 4.1 Graph Topology & Birge-Calibrated Laplacian MLE (`src/finalize_rbfe_submissions.py`)

Projecting multi-wave replicates via inverse-variance empirical Bayes estimation yields a **1-component, 2-edge-connected perturbation network**:
- **Topology:** `67` microstate nodes, `114` microstate edges (`100` unordered compound pairs in `results/edges_rbfe_network.csv`), `48` fundamental cycles, **`0` cut-bridges**, `0` self-edges.
- **Weighted Laplacian Solve ($L x = b$):** Inverse-variance weights $w_e = \max(\sigma_e, 0.08)^{-2}$ produce:
  - Edge Residual RMSE: **`1.1523 kcal/mol`**
  - Cycle Closure RMSE / MAE (`48` cycles): **`2.9032` / `2.0357 kcal/mol`** (max single cycle residual `9.5829 kcal/mol`)
  - Reduced $\chi^2 / \nu$ ($\nu = 48$): **`3.8241`** $\implies$ **Birge inflation factor $b_{\text{Birge}} = 1.9555$**
  - Max bidirectional hysteresis: `11.0893 kcal/mol`; max inter-force-field discrepancy ($H_1$ vs $H_2$): `7.7249 kcal/mol`.

![Perturbation Network Topology and Cycle Closures](results/fig1_rbfe_network_and_cycles.png)

### 4.2 Analytical Dispersion Tail (`LRC`) & Rocklin Finite-Size Electrostatics

- **Shirts-Mobley-Chodera ($2007$) Dispersion Tail (`src/lrc_dispersion_audit.py`, `results/lrc_dispersion_corrections.json`):** Analytical outer-shell dispersion ($r \in [0.85, 2.00]\text{ nm}$, $\rho_{\text{water}} = 33.367\text{ nm}^{-3}$, $\sigma_{\text{OW}} = 0.317796\text{ nm}$, $\varepsilon_{\text{OW}} = 0.652144\text{ kJ/mol}$) evaluated on all `67` microstates yielded raw shifts in `[-1.8794, -1.3618]` kcal/mol (median `-1.6384 kcal/mol`, `std = 0.1147 kcal/mol`) and a centered relative size-gradient span of **`0.5176 kcal/mol`** (`46–60` ligand atoms).
- **Rocklin Finite-Size PME Audit (`results/finite_size_pme_corrections.json`):** Evaluating $\Delta G_{\text{NET}} = -\xi_{\text{EW}} \Delta(q^2)/(2 \varepsilon_0 \varepsilon_s L)$ yielded `-0.25106 kcal/mol` strictly on the `11` charge-changing (`q: +2 -> +1`, $\Delta(q^2) = -3.0$) edges (`0.00000 kcal/mol` on all `103` $\Delta q = 0$ edges).

### 4.3 Explicit Negative Controls: Gated NNP Rejection & Low-Overlap Audit

1. **AIMNet2 (`wB97M-D3`) End-State Reweighting (`src/nnp_mm_aimnet2_engine.py`, `results/nnp_aimnet2_corrections.json`):** All `67` microstates (`153`-atom pocket cluster on `RTX 4050`, mean `34.41 ms/eval`, mean epistemic $\sigma = 2.3411\text{ kcal/mol}$) suffered severe MM $\to$ QM phase-space mismatch (complex Kish $\text{ESS} \in [1.00, 1.27]$, polarization $\text{ESS} \le 5.26$), failing the pre-registered `ESS >= 15.0` and `SE <= 0.65 kcal/mol` acceptance gates. **`0 / 67` nodes were accepted** (`applied_weight = 0.0`, visualized in Figure 4 Panel B).
2. **Low-Overlap Legs (`P11` Audit):** `106 / 114` (`93.0%`) complex legs (median `0.1326`) and `110 / 114` (`96.5%`) solvent legs (median `0.1434`) satisfy $O[k, k+1] \ge 0.05$. Exactly `8` complex legs (`Q2EXT_008` `0.0093`, `RBFE_090` `0.0126`, `RBFE_076` `0.0127`, `Q2EXT_007` `0.0243`, `RBFE_043` `0.0352`, `Q2EXT_001` `0.0404`, `Q2EXT_002` `0.0437`, `RBFE_007` `0.0482`) and `4` solvent legs fell below `0.05`. Rather than pruning edges and breaking 2-edge connectivity, their large MBAR standard errors (`0.57–2.80 kcal/mol` vs median `0.3561 kcal/mol`) automatically downweight them ($w_e \propto \sigma_e^{-2}$) inside the Laplacian MLE and propagate transparently into Birge-scaled uncertainties.

---

## 5. Formal Verification in Lean 4.36.0 (`34` Machine-Checked Theorems) & Runtime Invariants (`P1–P14`)

All algebraic and statistical-mechanical invariants were encoded without `Mathlib` over an axiomatized ordered real field `RealField R` in `src/AlchemistryInvariants.lean` (SHA-256: `b4f0f15d67f4ec4bb25f3a8a7e6ef09f823aa590a856d2dce11c03f930229599`). Running the native compiler binary (`lean.exe src/AlchemistryInvariants.lean`) exited with code `0`, zero warnings, **`0` `sorry`**, and **`0` `sorryAx`**.

### 5.1 Axiomatized Algebraic Basis & Core Definitions (Lean 4)

```lean
namespace Alchemistry2027

class RealField (R : Type) where
  zero : R; one : R; two : R; half : R
  add : R → R → R; neg : R → R; mul : R → R → R; div : R → R → R
  le : R → R → Prop; exp : R → R; log : R → R; min2 : R → R → R
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_zero : ∀ a, add a zero = a; zero_add : ∀ a, add zero a = a
  add_neg : ∀ a, add a (neg a) = zero; neg_zero : neg zero = zero
  neg_add : ∀ a b, neg (add a b) = add (neg a) (neg b); neg_neg : ∀ a, neg (neg a) = a
  mul_comm : ∀ a b, mul a b = mul b a; mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_one : ∀ a, mul a one = a; one_mul : ∀ a, mul one a = a; mul_zero : ∀ a, mul a zero = zero
  mul_add : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c); mul_neg : ∀ a b, mul a (neg b) = neg (mul a b)
  div_def : ∀ a b, div a b = mul a (div one b)
  mul_div_cancel : ∀ a b, le zero b → b ≠ zero → mul b (div a b) = a
  div_zero : ∀ b, div zero b = zero; div_add : ∀ a b c, div (add a b) c = add (div a c) (div b c)
  div_neg : ∀ a b, div (neg a) b = neg (div a b)
  two_def : two = add one one; half_add_half : add half half = one; half_mul_two : mul half two = one
  le_refl : ∀ a, le a a; le_trans : ∀ {a b c}, le a b → le b c → le a c
  add_le_add_left : ∀ {a b} c, le a b → le (add c a) (add c b)
  add_le_add_right : ∀ {a b} c, le a b → le (add a c) (add b c)
  neg_le_neg : ∀ {a b}, le a b → le (neg b) (neg a)
  mul_le_mul_of_nonneg_left : ∀ {a b} c, le zero c → le a b → le (mul c a) (mul c b)
  div_le_div_of_pos_right : ∀ {a b} c, le zero c → c ≠ zero → le a b → le (div a c) (div b c)
  zero_le_one : le zero one; zero_le_half : le zero half; zero_le_two : le zero two
  min2_le_left : ∀ a b, le (min2 a b) a; min2_le_right : ∀ a b, le (min2 a b) b
  le_min2 : ∀ {c a b}, le c a → le c b → le c (min2 a b)
  min2_eq_left_or_right : ∀ a b, min2 a b = a ∨ min2 a b = b
  exp_zero : exp zero = one; exp_pos : ∀ x, le zero (exp x) ∧ exp x ≠ zero
  exp_add : ∀ x y, exp (add x y) = mul (exp x) (exp y); exp_mono : ∀ {x y}, le x y → le (exp x) (exp y)
  log_one : log one = zero; log_exp : ∀ x, log (exp x) = x
  log_mul : ∀ {x y}, le zero x → x ≠ zero → le zero y → y ≠ zero → log (mul x y) = add (log x) (log y)
  log_mono : ∀ {x y}, le zero x → x ≠ zero → le x y → le (log x) (log y)
  log_half : log half = neg (log two)
```

### 5.2 Complete Lean 4 Proof Suite (Selected Verbatim Kernel Proofs from `src/AlchemistryInvariants.lean`)

#### P1 & P2: Log-Sum-Exp Enclosure Bounds & Second-Law Partition Monotonicity
```lean
def boltzmannCombine (rt e : R) (xs : List R) : R :=
  let e0 := listMin e xs
  sub e0 (F.mul rt (F.log (partZShift rt e0 (e :: xs))))

theorem P1_boltzmann_upper (rt e : R) (xs : List R)
    (hrt : F.le F.zero rt) (hone_ne : F.one ≠ F.zero) :
    F.le (boltzmannCombine rt e xs) (listMin e xs) := by
  unfold boltzmannCombine; dsimp only
  let e0 := listMin e xs
  have hge1 := partZShift_ge_one_of_mem rt e0 (e :: xs) (listMin_mem e xs)
  have hlog : F.le F.zero (F.log (partZShift rt e0 (e :: xs))) := by
    have h := F.log_mono F.zero_le_one hone_ne hge1
    rw [F.log_one] at h; exact h
  have hmul := mul_nonneg hrt hlog
  have hsub := sub_le_sub_left e0 hmul
  rw [sub_zero] at hsub; exact hsub

theorem P1_boltzmann_lower (rt e : R) (xs : List R)
    (hrt : F.le F.zero rt) (hrt_ne : rt ≠ F.zero)
    (hz_ne : partZShift rt (listMin e xs) (e :: xs) ≠ F.zero) :
    F.le (sub (listMin e xs) (F.mul rt (F.log (ofNat (e :: xs).length))))
         (boltzmannCombine rt e xs) := by
  unfold boltzmannCombine; dsimp only
  let e0 := listMin e xs
  have hle_len := partZShift_le_len rt e0 hrt hrt_ne (e :: xs) (listMin_le_mem e xs)
  have hz_nn := partZShift_nonneg rt e0 (e :: xs)
  have hlog := F.log_mono hz_nn hz_ne hle_len
  exact sub_le_sub_left e0 (F.mul_le_mul_of_nonneg_left rt hrt hlog)

theorem P2_boltzmann_monotone (rt e_new : R) (xs : List R)
    (hrt : F.le F.zero rt) (hz_ne : partZ rt xs ≠ F.zero) :
    F.le (boltzmannUnshifted rt (e_new :: xs)) (boltzmannUnshifted rt xs) := by
  unfold boltzmannUnshifted; simp only [partZ]
  have hexp_nn := (F.exp_pos (F.div (F.neg e_new) rt)).1
  have hz_le : F.le (partZ rt xs) (F.add (F.exp (F.div (F.neg e_new) rt)) (partZ rt xs)) := by
    have h := F.add_le_add_right (partZ rt xs) hexp_nn; rw [F.zero_add] at h; exact h
  exact F.neg_le_neg (F.mul_le_mul_of_nonneg_left rt hrt (F.log_mono (partZ_nonneg rt xs) hz_ne hz_le))
```

#### P3 & P4: Exact 50:50 Racemate Thermodynamic Identity & Eutomer Dilution Bounds
```lean
def racemateZ (rt dG_R dG_S : R) : R :=
  F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
        (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))

def racemateFreeEnergy (rt dG_R dG_S : R) : R :=
  F.neg (F.mul rt (F.log (racemateZ rt dG_R dG_S)))

theorem P4_racemate_identity (rt dG_R dG_S : R) :
    racemateFreeEnergy rt dG_R dG_S =
      F.neg (F.mul rt (F.log (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                                    (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))))) := rfl

theorem P3_racemate_lower (rt dG_R dG_S : R)
    (hrt : F.le F.zero rt) (hrt_ne : rt ≠ F.zero) (hz_ne : racemateZ rt dG_R dG_S ≠ F.zero) :
    F.le (F.min2 dG_R dG_S) (racemateFreeEnergy rt dG_R dG_S) := by
  unfold racemateFreeEnergy racemateZ
  let m := F.min2 dG_R dG_S
  have hR := F.exp_mono (F.div_le_div_of_pos_right rt hrt hrt_ne (F.neg_le_neg (F.min2_le_left dG_R dG_S)))
  have hS := F.exp_mono (F.div_le_div_of_pos_right rt hrt hrt_ne (F.neg_le_neg (F.min2_le_right dG_R dG_S)))
  have hsum : F.le (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                          (F.mul F.half (F.exp (F.div (F.neg dG_S) rt))))
                   (F.exp (F.div (F.neg m) rt)) := by
    have h1 := add_le_add (F.mul_le_mul_of_nonneg_left F.half F.zero_le_half hR)
                          (F.mul_le_mul_of_nonneg_left F.half F.zero_le_half hS)
    have hdist : F.add (F.mul F.half (F.exp (F.div (F.neg m) rt)))
                       (F.mul F.half (F.exp (F.div (F.neg m) rt))) = F.exp (F.div (F.neg m) rt) := by
      rw [F.mul_comm F.half, ← F.mul_add, F.half_add_half, F.mul_one]
    rw [hdist] at h1; exact h1
  have hz_nn := nonneg_add (mul_nonneg F.zero_le_half (F.exp_pos _).1)
                           (mul_nonneg F.zero_le_half (F.exp_pos _).1)
  have hlog := F.log_mono hz_nn hz_ne hsum; rw [F.log_exp] at hlog
  have hmul := F.mul_le_mul_of_nonneg_left rt hrt hlog
  rw [F.mul_div_cancel (F.neg m) rt hrt hrt_ne] at hmul
  have hfin := F.neg_le_neg hmul; rw [F.neg_neg] at hfin; exact hfin

theorem P3_racemate_upper (rt dG_R dG_S : R)
    (hrt : F.le F.zero rt) (hrt_ne : rt ≠ F.zero) (hhalf_ne : F.half ≠ F.zero)
    (hmul_ne : F.mul F.half (F.exp (F.div (F.neg (F.min2 dG_R dG_S)) rt)) ≠ F.zero) :
    F.le (racemateFreeEnergy rt dG_R dG_S) (F.add (F.min2 dG_R dG_S) (F.mul rt (F.log F.two))) := by
  -- Full case split on min2_eq_left_or_right using F.log_half : log half = -(log two)
  unfold racemateFreeEnergy racemateZ; let m := F.min2 dG_R dG_S
  have hterm_le : F.le (F.mul F.half (F.exp (F.div (F.neg m) rt)))
                       (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                              (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))) := by
    cases F.min2_eq_left_or_right dG_R dG_S with
    | inl hm =>
      have h1 := F.add_le_add_left (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                   (mul_nonneg F.zero_le_half (F.exp_pos (F.div (F.neg dG_S) rt)).1)
      rw [F.add_zero] at h1; change F.le (F.mul F.half (F.exp (F.div (F.neg (F.min2 dG_R dG_S)) rt))) _
      rw [hm]; exact h1
    | inr hm =>
      have h1 := F.add_le_add_right (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))
                   (mul_nonneg F.zero_le_half (F.exp_pos (F.div (F.neg dG_R) rt)).1)
      rw [F.zero_add] at h1; change F.le (F.mul F.half (F.exp (F.div (F.neg (F.min2 dG_R dG_S)) rt))) _
      rw [hm]; exact h1
  have hlo_nn := mul_nonneg F.zero_le_half (F.exp_pos (F.div (F.neg m) rt)).1
  have hlog := F.log_mono hlo_nn hmul_ne hterm_le
  have hexp_pos := F.exp_pos (F.div (F.neg m) rt)
  rw [F.log_mul F.zero_le_half hhalf_ne hexp_pos.1 hexp_pos.2, F.log_half, F.log_exp] at hlog
  have hmul := F.mul_le_mul_of_nonneg_left rt hrt hlog
  rw [F.mul_add, F.mul_neg, F.mul_div_cancel (F.neg m) rt hrt hrt_ne] at hmul
  have hfin := F.neg_le_neg hmul
  rw [F.neg_add, F.neg_neg, F.neg_neg, F.add_comm (F.mul rt (F.log F.two)) m] at hfin; exact hfin
```

#### P5, P9, P12, P14 & Estimator Algebraic Identities
```lean
theorem P5_permutation_invariant (rt : R) {l1 l2 : List R} (hp : ListPerm l1 l2) :
    boltzmannUnshifted rt l1 = boltzmannUnshifted rt l2 := by
  unfold boltzmannUnshifted; rw [partZ_perm rt hp]

theorem P9_charge_conservation_exact (q_prot q_bg q_lig q_cl lam : R)
    (h_env : F.add q_prot q_bg = F.zero) (h_pair : F.add q_lig q_cl = F.zero) :
    totalBoxCharge q_prot q_bg q_lig q_cl lam = F.zero := by
  unfold totalBoxCharge; rw [h_env, h_pair, F.mul_zero, F.add_zero]

theorem P12_abfe_cycle_reconstruct (dg_solv dg_cplx dg_restr_in dg_restr_on : R) :
    F.add (abfeCycleBind dg_solv dg_cplx dg_restr_in dg_restr_on) (F.add dg_cplx dg_restr_on)
      = F.add dg_solv dg_restr_in := by
  unfold abfeCycleBind sub
  rw [F.add_assoc (F.add dg_solv (F.neg dg_cplx)),
      F.add_comm (F.add dg_restr_in (F.neg dg_restr_on)) (F.add dg_cplx dg_restr_on)]
  rw [← F.add_assoc, F.add_assoc dg_solv, ← F.add_assoc (F.neg dg_cplx),
      F.add_comm (F.neg dg_cplx) dg_cplx, F.add_neg, F.zero_add]
  rw [F.add_assoc dg_solv, F.add_comm dg_restr_on, F.add_assoc dg_restr_in,
      F.add_comm (F.neg dg_restr_on), F.add_neg, F.add_zero]

theorem P14_hess_law_cycle_closure {V : Type} (phi : V → R) (v0 : V) (mid : List V) :
    walkDiffSum phi v0 (mid ++ [v0]) = F.zero := by
  rw [walkDiffSum_telescope, sub_self]

theorem dual_pose_boltzmann_nonpositive (rt dg01 : R)
    (hrt : F.le F.zero rt) (hone_ne : F.one ≠ F.zero) :
    F.le (dualPoseFlipCorr rt dg01) F.zero := by
  unfold dualPoseFlipCorr
  have hge1 : F.le F.one (F.add F.one (F.exp (F.div (F.neg dg01) rt))) := by
    have h := F.add_le_add_left F.one (F.exp_pos (F.div (F.neg dg01) rt)).1
    rw [F.add_zero] at h; exact h
  have hlog : F.le F.zero (F.log (F.add F.one (F.exp (F.div (F.neg dg01) rt)))) := by
    have h := F.log_mono F.zero_le_one hone_ne hge1; rw [F.log_one] at h; exact h
  have hfin := F.neg_le_neg (mul_nonneg hrt hlog); rw [F.neg_zero] at hfin; exact hfin

theorem mle_gauge_invariance {V : Type} (phi : V → R) (c : R) (u v : V) :
    sub (gaugeShift phi c v) (gaugeShift phi c u) = sub (phi v) (phi u) := by
  unfold gaugeShift sub; rw [F.neg_add]
  have h := add_four (phi v) c (F.neg (phi u)) (F.neg c)
  rw [h, F.add_neg c, F.add_zero]

theorem ddg_pairwise_antisymmetry {V : Type} (phi : V → R) (u v : V) :
    sub (phi v) (phi u) = F.neg (sub (phi u) (phi v)) := by
  unfold sub; rw [F.neg_add, F.neg_neg, F.add_comm]
```

**Axiom Audit (`results/lean_verification.json`):** Zero custom axioms (`[]`) on `P1_boltzmann_upper`, `P1_boltzmann_lower`, `P2_boltzmann_monotone`, `P3_racemate_lower`, `P3_racemate_upper`, `P4_racemate_identity`, `P5_permutation_invariant`, `P9_charge_conservation_exact`, `P12_abfe_cycle_reconstruct`, `dual_pose_boltzmann_nonpositive`, `mle_gauge_invariance`, and `ddg_pairwise_antisymmetry`; core `propext` only in `P14_hess_law_cycle_closure`. All `21` supporting ordered-field lemmas likewise compile cleanly.

**Runtime Checks (`src/formal_invariants.py`):** `P1–P5` (`5,000` random trials each: `0` failures), `P6` (`0` violations across `54` compounds), `P7` (`0` schema errors on both tracks), `P8` (`0` achiral descriptor mismatches), `P9` (`1.1523e-14 e`), `P13` (`0.0000 kcal/mol` solvent parity across `5` $R \to S$ edges), `P14` (`100` edges, `1` component, `0` self-edges/duplicates).

---

## 6. Out-of-Scaffold Public SAR & Track Comparison

Public ChEMBL Flavivirus curation (`N = 708`, `405` DENV-2, `0` test overlap, median/max Morgan Tanimoto `0.2826` / `0.3833`) validated under 5-fold Bemis-Murcko scaffold GroupKFold (`results/public_sar_cv.json`):

| Model Architecture | OOF Kendall's $\tau$ | OOF Spearman's $\rho$ | OOF Pearson $R^2$ | OOF MAE (kcal/mol) |
|---|---:|---:|---:|---:|
| `ElasticNetCV` / `RidgeCV` | `0.2706` / `0.2738` | `0.3887` / `0.3925` | `0.3561` / `0.3677` | `0.7795` / `0.7728` |
| `RandomForest` / `XGBoost` | `0.3346` / `0.3433` | `0.4756` / `0.4857` | `0.4526` / `0.5318` | `0.7019` / `0.6692` |
| `CatBoost` / `DirectML_ResidualNet` | `0.3393` / `0.3693` | `0.4766` / `0.5185` | `0.5348` / `0.5428` | `0.6702` / `0.6781` |
| `LightGBM` | `0.3730` | `0.5292` | `0.5615` | `0.6596` |
| **`Ensemble_Top3`** (`0.40 LGBM + 0.30 CatBoost + 0.20 XGB + 0.10 RidgeCV`) | **`0.3907`** | **`0.5452`** | **`0.6066`** | **`0.6254`** |

Because max test similarity to public data is `0.3833`, Track 2 (`submission_rbfe_hybrid_qsar.csv`) keeps QSAR residual weights inside `w_qsar in [0.05, 0.22]`, yielding **Kendall's $\tau = 0.9930$ ($\rho = 0.9996$)** with Track 1.

![Ranked 54-Compound Potency Spectrum and C6 SAR](results/fig2_potency_predictions_and_sar.png)
![Phase-Space MBAR Overlap and Public ChEMBL 5-Fold Scaffold CV](results/fig3_mbar_overlap_and_hybrid_cv.png)
![Dual-Pose Audit, Enantiomer Selectivity, and Pure vs. Hybrid Track Concordance](results/fig5_chiral_pose_and_concordance.png)

- **Prospective Range:** Track 1 `[-16.5429, -5.5332]` kcal/mol (`SE in [0.3862, 2.0033]`); Track 2 `[-16.5470, -5.5451]` kcal/mol (`SE in [0.3562, 1.8575]`).
- **Chiral Discrimination:** `A_001 (R)` `-7.4534 +/- 1.5832` vs `A_010 (S)` `-5.7268 +/- 1.6437`; `A_017 (R)` `-8.2097 +/- 1.5951` vs `A_038 (S)` `-6.0812 +/- 1.6254`.

---

## 7. Engineering Limitations & Actionable Roadmap for Further Improvement

Grounded directly in observed telemetry bottlenecks (`Birge = 1.9555`, `cycle RMSE = 2.9032 kcal/mol`, `8/114` complex overlaps `< 0.05`, `AIMNet2 ESS = 1.00–5.26`), four targeted architectural upgrades follow immediately:

1. **Thermodynamic-Trailblazing Adaptive $\lambda$ Spacing:** Replace fixed static window schedules on large R/S mirror perturbations and flexible charged extensions (`Q2EXT_008` `0.0093`, `RBFE_090` `0.0126`, `RBFE_076` `0.0127`) with online MBAR Fisher-metric $\lambda$ spacing (`ds^2` equidistribution from short 100-ps trial sweeps) so every adjacent window maintains $O[k, k+1] \ge 0.10$.
2. **Non-Equilibrium Switching (`NEQ` / Jarzynski-Crooks) for NNP-MM Corrections:** Single-step equilibrium reweighting from `Sage` to `AIMNet2` suffers exponential variance collapse (`ESS = 1.0–5.3`). Short bidirectional `2–5 ps` Hamiltonian-switching trajectories between MM and NNP end-states with Crooks Gaussian-intersection or Bennett acceptance will bring variance under `0.15 kcal/mol` instead of triggering catastrophic gate rejection.
3. **Extended REST2 Solute Boundary & Multi-Seed Production on High-Hysteresis Hubs:** Expand the REST2 tempered region from ligand + immediate shells to include `His51/Asp75/Ser135` sidechain dihedrals and extend complex production windows to $\ge 5\text{ ns}$/replica on hubs contributing to the `11.09 kcal/mol` max directional hysteresis, targeting `reduced chi2 -> ~1.0` and `Birge -> ~1.0`.
4. **End-to-End Verified Numerics in Lean 4:** Extend `src/AlchemistryInvariants.lean` from axiomatized exact `RealField R` identities to verified IEEE-754 interval error bounds for the shifted Log-Sum-Exp MBAR accumulator and SPD condition-number guarantees for the weighted graph Laplacian.
