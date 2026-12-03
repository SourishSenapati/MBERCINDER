# MBERCinder: Formally Verified Dual-Hamiltonian Explicit-Solvent Relative Binding Free Energy Calculations and Heterogeneous GPU Orchestration for Prospective Inhibition of DENV-2 NS2B-NS3 Protease

**Sourish Senapati**  
*Department of Chemical Engineering, Jadavpur University, Kolkata 700032, India*  
**Challenge Context:** OpenADMET / OMSF Alchemistry 2027 Antiviral Blind Challenge (`openadmet-alchemistry-2027-challenge.hf.space`)  
**Repository:** [https://github.com/SourishSenapati/MBERCINDER](https://github.com/SourishSenapati/MBERCINDER) | **License:** [MBERCinder Dual-Layer Open Scientific License](LICENSE)  
**Keywords:** *Relative Binding Free Energy (RBFE); DENV-2 NS2B-NS3 Protease; MBAR; REST2; Dual-Hamiltonian Consensus; Formal Verification; Lean 4; Heterogeneous GPU Orchestration*

---

## Abstract

Prospective relative binding free energy (`RBFE`) campaigns over ionizable, stereochemically diverse congeneric series frequently fail not from thermostatting error alone, but from unmodeled protonation equilibria, kinetically trapped alternative rotamers, periodic lattice-sum charge-change artifacts, finite-cutoff dispersion asymmetry, single-force-field bias, and silent post-processing software bugs. Here we report **MBERCinder**, an end-to-end physics-based computational pipeline and formally verified estimator constructed for the blinded evaluation of $N = 54$ 2-aminobenzimidazole inhibitors of Dengue virus serotype 2 (`DENV-2`) NS2B-NS3 serine protease under Enamine / Weizmann FRET assay conditions ($\text{pH } 8.50$, $T = 298.15\text{ K}$, $I = 0.020\text{ M}$). To enforce strict scientific accountability in the absence of blinded experimental labels, every claim is separated into formal mathematical theorems, internal thermodynamic diagnostics across $470$ completed explicit-solvent trajectories (`262.591` merged GPU-hours; `265.341 h` cumulative wall time across heterogeneous `CUDA + Radeon OpenCL + CPU` execution streams), out-of-scaffold public cross-validation (`N = 708` ChEMBL Flavivirus assays, zero test-set InChIKey overlap), and prospective relative potency estimates.

We construct a 2-edge-connected perturbation graph spanning `67` protonation/stereoisomeric microstates, `114` perturbation edges (`100` unique unordered compound pairs), `48` fundamental thermodynamic cycles, and zero cut-bridges, evaluated across two orthogonal explicit-solvent Hamiltonians ($H_1$: `Amber ff14SB + TIP3P-FB + OpenFF Sage 2.2.1`; $H_2$: `Amber ff19SB + OPC + OpenFF Sage 2.3.0`) augmented with $520\text{ K}$ replica-exchange solute tempering (`HREX+REST2`, `94` runs across `66` unique edges, median exchange acceptance `0.3597`). Periodic box neutrality across all $11$ charge-changing ($+2 \to +1$) transformations is preserved to $\max |Q_{\text{box}}(\lambda)| = 1.1523 \times 10^{-14}\text{ e}$ via co-alchemical $\text{Cl}^-$ ion coupling, while analytical Shirts–Mobley–Chodera outer-shell dispersion tail corrections ($r > 0.85\text{ nm}$, relative span `0.5176 kcal/mol`) and $35$ GPU-evaluated $0^\circ/180^\circ$ anilide Boltzmann flips (`A_048` resolved at `91.37%` flipped state, $\Delta G_{\text{flip}} = -1.4517\text{ kcal/mol}$) are folded rigorously as path-independent state functions. Weighted graph Laplacian maximum likelihood estimation yields an edge residual RMSE of `1.1523 kcal/mol`, a 48-cycle closure RMSE of `2.9032 kcal/mol` (MAE `2.0357 kcal/mol`), and a Birge uncertainty inflation factor of `1.9555`. Crucially, end-state quantum-mechanical `AIMNet2` (`wB97M-D3`) reweighting was explicitly rejected by pre-registered Kish effective sample size ($\text{ESS} \ge 15.0$) and standard error ($\text{SE} \le 0.65\text{ kcal/mol}$) criteria (`0/67` microstates accepted; $\text{ESS} \in [1.00, 5.26]$), preventing uncontrolled importance-sampling variance blow-up. All $34$ thermodynamic and estimator invariants governing Boltzmann partition bounds, equimolar racemate dilution, exact charge neutrality, Hess's Law cycle closure, and estimator gauge invariance compile cleanly under the native **Lean 4.36.0** kernel (`0 sorry`, `0` custom axioms).

---

## 1. Introduction

Dengue virus (`DENV`, serotypes 1–4) relies on its heterodimeric `NS2B–NS3` serine protease to cleave the viral polyprotein precursor at dibasic recognition sites; catalytic competence depends strictly on proper wrapping of the hydrophilic NS2B cofactor belt around the NS3 chymotrypsin-like fold (`UniProt P29990`, catalytic triad `His51–Asp75–Ser135`, oxyanion hole `Gly133`). Non-covalent 2-aminobenzimidazole carboxanilide inhibitors spanning dibasic ($+2$) and monobasic ($+1$) protonation clusters present a severe stress test for automated alchemical free energy pipelines due to four intertwined physical challenges:

1. **Alkaline Assay pH Near Multiple Micro-$\text{p}K_a$ Transitions:** Unlike physiological $\text{pH } 7.4$, the challenge biochemical assay operates at $\text{pH } 8.50$ ($20\text{ mM}$ Tris-HCl, $I = 0.020\text{ M}$). Subtle inductive shifts—such as $\beta$-fluoroamine substitutions on terminal isoindoline/azetidine moieties (Morgenthaler et al., 2007)—invert dominant $+2/+1$ charge populations, invalidating single-protonation-state approximations and necessitating charge-changing alchemical bridges and Wyman–Tanford partition summation.
2. **Electrostatic Finite-Size & Cutoff Asymmetry:** Perturbing net ligand charge inside periodic Particle Mesh Ewald (`PME`) boxes introduces artificial self-interaction offsets (`Rocklin et al., 2013`), while finite Lennard-Jones truncation ($r_c = 0.85\text{ nm}$) creates ligand-size-dependent missing dispersion energy between compact protein pockets and bulk solvent (`Shirts et al., 2007`).
3. **Slow Conformational & Ring-Flip Kinetic Trapping:** Terminal substituted anilides and chiral `S1` heterocycles experience rotational barriers in the tight S1/S2 subpockets (`5–10 kcal/mol`) that cannot equilibrate cleanly within sub-nanosecond standard alchemical windows unless augmented with explicit bidirectional dual-pose perturbation and solute-tempered replica exchange (`REST2`; Wang et al., 2011).
4. **Software, Topological, and Statistical Silent Failures:** Multi-microstate aggregation scripts, racemic symmetry weights, and post-processing pipelines routinely harbor silent indexing, gauge, or sign errors that evade unit tests over isolated inputs.

**MBERCinder** addresses all four failure modes systematically: pairing explicit dual-Hamiltonian (`ff14SB/TIP3P-FB/Sage2.2.1` + `ff19SB/OPC/Sage2.3.0`) + $520\text{ K}$ `HREX+REST2` sampling on heterogeneous workstation hardware with kernel-checked **Lean 4** formal proofs (`de Moura & Ullrich, 2021`), pre-registered negative-control acceptance gates (`AIMNet2` rejected at `0/67`), and zero undisclosed empirical fits in the primary physical submission track.

---

## 2. Theory and Mathematical Formulations

### 2.1 Hybrid-Topology Alchemical Cycle and MBAR Estimation

For any pair of ligand microstates $A$ and $B$ within identical receptor environment $P$, the relative binding free energy $\Delta\Delta G_{\text{bind}}(A \to B)$ follows from the thermodynamic alchemical cycle:

$$\Delta\Delta G_{\text{bind}}(A \to B) = \Delta G_{\text{bind}}(B) - \Delta G_{\text{bind}}(A) = \Delta G_{\text{cplx}}(A \to B) - \Delta G_{\text{solv}}(A \to B) \tag{1}$$

Each leg splits the generalized hybrid Hamiltonian $H(\lambda)$ parameterized by $\lambda = (\lambda_{\text{elec},A}, \lambda_{\text{steric}}, \lambda_{\text{elec},B}) \in [0, 1]^3$ across three consecutive stages (`Stage 1` decharging unique atoms $A$ $\to$ `Stage 2` Beutler soft-core Lennard-Jones transformation $\to$ `Stage 3` recharging unique atoms $B$). Under Beutler soft-core regularization (`Beutler et al., 1994`) with $\alpha_{\text{LJ}} = 0.5$:

$$U_{\text{sc}}(r_{ij}; \lambda_s) = 4 \varepsilon_{ij} \lambda_s^p \left( D_{ij}(\lambda_s)^{-2} - D_{ij}(\lambda_s)^{-1} \right), \qquad D_{ij}(\lambda_s) = \alpha_{\text{LJ}}(1 - \lambda_s)^m + \left(\frac{r_{ij}}{\sigma_{ij}}\right)^6 \tag{2}$$

Dimensionless free energies $\{f_k\}_{k=1}^K$ across all $K$ intermediate windows are solved in IEEE double precision (`float64`) via the Multistate Bennett Acceptance Ratio (`MBAR`) self-consistent equations (`Shirts & Chodera, 2008`) over uncorrelated samples subsampled by the Chodera statistical inefficiency $g_t = 1 + 2\tau_{\text{int}}$ (`Chodera, 2016`):

$$f_i = -\ln \sum_{n=1}^{N_{\text{tot}}} \frac{\exp[-u_i(\mathbf{x}_n)]}{\sum_{k=1}^{K} N_k \exp[f_k - u_k(\mathbf{x}_n)]} \tag{3a}$$

$$\Delta G = k_B T (f_K - f_1) \tag{3b}$$

Phase-space adequacy is monitored via the adjacent-window MBAR overlap matrix $O_{k, k+1} = \sum_{n=1}^{N_{\text{tot}}} N_k W_{nk} W_{n,k+1}$ (`P11`), targeting $O_{k, k+1} \ge 0.05$.

### 2.2 Co-Alchemical Counterion Neutrality (`P9`) and Finite-Size PME Audit

When a transformation changes net ligand charge ($q_A = +2\text{ e} \to q_B = +1\text{ e}$), uncompensated annihilation creates a non-neutral periodic box coupled to an artificial homogeneous neutralizing background plasma (`Rocklin et al., 2013`). Following the co-alchemical counterion scheme, a single restrained chloride counterion ($\text{Cl}^-_{\text{alch}}$) placed $\ge 2.0\text{ nm}$ from the active site undergoes exact inverse linear charge scaling synchronized with the ligand decharging schedule $\lambda_1$:

$$Q_{\text{box}}(\lambda_1) = (q_{\text{prot}} + q_{\text{bg,ions}}) + (1 - \lambda_1)(q_A + q_{\text{Cl}^-}) + \lambda_1 q_B = 0 \qquad (\forall \lambda_1 \in [0, 1]) \tag{4}$$

with $q_{\text{Cl}^-}(0) = -1\text{ e} \to q_{\text{Cl}^-}(1) = 0\text{ e}$ at fixed Lennard-Jones radius. Additionally, we evaluate the leading-order Rocklin periodic Wigner self-energy term (`Rocklin et al., 2013`):

$$\Delta G_{\text{NET}} = -\frac{\xi_{\text{EW}} \, \Delta(q^2)}{8\pi\varepsilon_0 \varepsilon_s L} \tag{5}$$

where $\xi_{\text{EW}} = -2.837297$ for cubic lattice symmetry (`L = 7.18 nm`, $\varepsilon_s = 78.4$), yielding exact magnitude `-0.25106 kcal/mol` exclusively across the $11$ $+2 \to +1$ bridge transformations.

### 2.3 Analytical Outer-Shell Dispersion Tail Correction (`LRC`)

Using a finite Lennard-Jones cutoff $r_c = 0.85\text{ nm}$ with isotropic `useDispersionCorrection=False` neglects attractive $-4\varepsilon_{ij}(\sigma_{ij}/r_{ij})^6$ interactions beyond $r_c$. Because the protein environment inside $r \in (r_c, R_{\text{outer}}]$ ($R_{\text{outer}} = 2.00\text{ nm}$) has non-uniform atom density and differs systematically from bulk liquid water ($\rho_w = 33.367\text{ nm}^{-3}$, `TIP3P-FB` oxygen $\sigma_w = 0.317796\text{ nm}$, $\varepsilon_w = 0.652144\text{ kJ/mol}$), `Shirts et al. (2007)` formulate the exact end-state path-independent dispersion difference for microstate $m$ as:

$$\Delta G_{\text{LRC}}(m) = U_{\text{tail}}^{\text{cplx}}(m) - U_{\text{tail}}^{\text{solv}}(m) \tag{6}$$

where for each ligand atom $i \in m$ (with `OpenFF Sage 2.2.1` Lorentz–Berthelot parameters $\sigma_i, \varepsilon_i$):

$$U_{\text{tail}}^{\text{solv}}(m) = -\frac{16\pi}{3} \rho_w \sum_{i \in m} \frac{\varepsilon_{i,w} \sigma_{i,w}^6}{r_c^3} \tag{7a}$$

$$U_{\text{tail}}^{\text{cplx}}(m) = U_{\text{bulk}, >R_{\text{outer}}} + \sum_{i \in m} \sum_{j \in \mathcal{S}_i} \left[-4\varepsilon_{ij}\left(\frac{\sigma_{ij}}{r_{ij}}\right)^6 + v_{\text{prot}}(j) \rho_w \cdot 4\varepsilon_{i,w}\left(\frac{\sigma_{i,w}}{r_{ij}}\right)^6 \right] \tag{7b}$$

with $\mathcal{S}_i = \{j \in \text{prot} : r_c < r_{ij} \le R_{\text{outer}}\}$. Because Eqs. (6)–(7b) depend solely on endpoint state geometries ($r_c, R_{\text{outer}}$, receptor pocket coordinates, and bound ligand coordinates), $\Delta\Delta G_{\text{LRC}}(A \to B) = \Delta G_{\text{LRC}}(B) - \Delta G_{\text{LRC}}(A)$ vanishes identically around every closed thermodynamic cycle (`0.000 kcal/mol` cycle perturbation).

### 2.4 Microstate Boltzmann Aggregation & Dual-Pose Partitioning (`P1–P5`)

Given per-microstate anchored potentials $\{\Delta G_i\}_{i \in \mathcal{M}_c}$ and aqueous bulk populations $\{p_i^{\text{aq}}\}_{i \in \mathcal{M}_c}$ at $\text{pH } 8.50$, the macroscopic binding affinity for pure stereoisomer or achiral compound $c$ follows the stabilized Log-Sum-Exp partition identity ($E_0 = \min_{i \in \mathcal{M}_c} \Delta G_i$):

$$\Delta G_{\text{bind}}(c) = E_0 - RT \ln \sum_{i \in \mathcal{M}_c} p_i^{\text{aq}} \exp\!\left(-\frac{\Delta G_i - E_0}{RT}\right) \tag{8}$$

For equimolar `STEREO_AND` racemates ($50{:}50$ $(R)/(S)$ mixture), macroscopic free energy combines enantiomer branch affinities $\Delta G_R, \Delta G_S$ (`P3–P4`):

$$\Delta G_{\text{rac}} = -RT \ln\!\left(\tfrac{1}{2} e^{-\Delta G_R / RT} + \tfrac{1}{2} e^{-\Delta G_S / RT}\right) \tag{9a}$$

$$\min(\Delta G_R, \Delta G_S) \le \Delta G_{\text{rac}} \le \min(\Delta G_R, \Delta G_S) + RT \ln 2 \tag{9b}$$

For conformational ring flips evaluated via GPU free-energy perturbation between `pose 0` ($0^\circ$) and `pose 1` ($180^\circ$), the dual-pose stabilization adjustment is:

$$\Delta G_{\text{flip}} = -RT \ln\!\left(1 + \exp\!\left(-\frac{\Delta G_{0 \to 1}}{RT}\right)\right) \le 0 \tag{10a}$$

$$P_{\text{pose 1}} = \frac{1}{1 + \exp(\Delta G_{0 \to 1}/RT)} \tag{10b}$$

### 2.5 Weighted Graph Laplacian MLE and Birge Calibration

Combining multi-wave forward, reverse, $H_2$, and `HREX` observations per edge via inverse-variance weighting yields a connected graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ ($|\mathcal{V}| = 67, |\mathcal{E}| = 114$). Node potentials $\mathbf{x} \in \mathbb{R}^{|\mathcal{V}|}$ minimize the weighted quadratic objective with $w_e = \max(\sigma_e, 0.08)^{-2}$:

$$J(\mathbf{x}) = \frac{1}{2} \sum_{e=(u,v) \in \mathcal{E}} w_e \big((x_v - x_u) - \widehat{\Delta\Delta G}_e\big)^2 \tag{11}$$

Normal equations $L \mathbf{x} = \mathbf{b}$ are solved via Moore–Penrose pseudoinverse $C = L^+$ (`rcond=1e-12`), shifted gauge-invariantly (`mle_gauge_invariance`) so median compound affinity equals `-9.0000 kcal/mol`. Systematic cycle inconsistency across $\nu = |\mathcal{E}| - (|\mathcal{V}| - 1) = 48$ degrees of freedom is absorbed via the Birge factor $b_{\text{Birge}} = \max\!\big(1, \sqrt{\chi^2/\nu}\big)$, inflating parameter covariance to $\Sigma = b_{\text{Birge}}^2 C$. Macroscopic compound variances propagate analytically via the partition gradient $g_i = \partial \Delta G_{\text{bind}}(c)/\partial \Delta G_i = w_i^{\text{cplx}}$:

$$\sigma_{\text{obs}}^2(c) = \mathbf{g}_c^\top \Sigma \mathbf{g}_c + \big(P_{\text{pose 1}}(c)\,\sigma_{\text{flip}}(c)\big)^2 + \sigma_{\text{NNP}}^2(c) \tag{12}$$

### 2.6 Kish Effective Sample Size Gate for End-State Quantum Reweighting

Under Zwanzig single-step exponential averaging from classical potential $U_{\text{MM}}$ to neural network potential $U_{\text{NNP}}$ (`AIMNet2 wB97M-D3`; `Anstine et al., 2025`), importance weights $\omega_t = \exp[-\beta(U_{\text{NNP}}(\mathbf{x}_t) - U_{\text{MM}}(\mathbf{x}_t))]$ exhibit finite-sample bias unless effective sample size meets a strict reliability threshold. We define Kish's effective sample size:

$$\text{ESS} = \frac{\left(\sum_{t=1}^{T} \omega_t\right)^2}{\sum_{t=1}^{T} \omega_t^2} \tag{13}$$

and enforce pre-registered acceptance gates **`ESS >= 15.0` and `SE <= 0.65 kcal/mol`**, setting weight identically to zero whenever equilibrium overlap collapses.

---

## 3. Computational Setup, Protonation Chemistry & Simulation Protocols

### 3.1 Receptor Preparation & Cross-Crystal Hydration Conservation

1. **Crystallographic Starting Model:** `data/datasets/alchemistry-2027-challenge_reference_complex.pdb` ($2.6\text{ \AA}$, `A_027`-bound complex, NS2B Chain A `50–87` + NS3 Chain B `17–172`). Crystal-packing $\text{Zn}^{2+}$ ions (`min_dist = 26.26 A` from catalytic triad) were stripped; disordered NS3 loop `28–32` was reconstructed with `PDBFixer` against `UniProt P29990`.
2. **Assay Protonation:** All ionizable protein residues were assigned at $\text{pH } 8.50$. Catalytic `His51` was maintained in neutral $\text{N}\delta 1$-protonated (`HID`) tautomerism (`Asp75` anionic, `Ser135` neutral; net receptor charge `-1.0 e`), followed by restrained CUDA energy relaxation (`data/receptor_repaired_loop_pH85.pdb`).
3. **Structural Water Conservation (`results/crystal_water_audit.json`):** Aligning DENV-2 NS3 against homologous flavivirus protease structures `rcsb_3U1I.pdb` (`106` $\text{C}\alpha$, RMSD `0.605 A`, `112` crystal waters), `rcsb_5YOD.pdb` (`83` $\text{C}\alpha$, RMSD `0.519 A`, `290` crystal waters), and `rcsb_5ZMS.pdb` (`84` $\text{C}\alpha$, RMSD `0.562 A`, `420` crystal waters) identified `19` pocket waters within `6.0 A` (`17` clusters) and `2` water sites conserved across $\ge 2$ crystals (`[-41.516, 19.245, 4.524]` A at `2.667 A` from `A_027`, and `[-43.280, 18.872, 7.900]` A at `4.003 A` from `A_027`). Auditing `67` explicit-solvent MD complex clusters verified persistent occupancy within `2.2 A` for `51/67` and `46/67` clusters, respectively.

### 3.2 Ligand Stereochemistry, Micro-$\text{p}K_a$ Equilibrium & Dual-Pose Scan

- **Canonical Tautomerism & Core Alignment:** SMARTS rule `[CX3](=O)([NX3H1][c])c1ccc2[nH]c([NX3])[nX2]c2c1` enforced the canonical N2-H benzimidazole tautomer ortho to the `C6` substituent so N2-H donates directly to `Phe130:O` (`CORE_19_SMARTS`, `0.000 A` core heavy-atom RMSD onto crystallographic `A_027`). Missing peripheral coordinates were generated by coordinate-constrained `ETKDGv3` and refined in `MMFF94s` under assay dielectric $\varepsilon = 75.4$ (`ASSAY_SOLVENT_DIELECTRIC`).
- **Calibrated Micro-$\text{p}K_a$ Model (`src/chemistry_pka_stereo.py`):** Experimental reference constants anchored isoindoline (`9.55`), $N$-methylisoindoline (`8.75`), Morgenthaler $\beta$-fluoroamine series (`-CH2CH2F`: `-1.75` shift $\to 7.25$; `-CH2CHF2`: `-3.40` $\to 5.60$; `-CH2CF3`: `-4.90` $\to 4.10$; `Morgenthaler et al., 2007`), quinolin-6-yl (`4.95`), isoquinolin-6-yl (`5.55`), and benzimidazole core (`6-H`: `7.45`, `6-F`: `6.40`, `6-Cl`: `6.15`). Wyman–Tanford partitions at $\text{pH } 8.50$ produced `60` baseline microstates plus `7` induced-fit $+2$ microstates (`14` $\Delta q = 0$ extension edges), yielding `67` total graph vertices. `STEREO_AND` racemates (`A_022`, `A_041`, `A_053`) retained explicit $(R)$ and $(S)$ pairs, while pure enantiomer pairs (`A_001/A_010` and `A_017/A_038`) preserved exact stereochemical parity.
- **Dual $0^\circ / 180^\circ$ Anilide Rotamer Perturbation:** `35/35` eligible compounds (`results/dual_pose_audit.json`) were evaluated by explicit GPU FEP linking `pose 0` and `pose 1`.

### 3.3 Dual-Hamiltonian Alchemical MD & `520 K HREX+REST2` Protocols

All molecular simulations used `OpenMM 8.6.1` + `OpenFF Interchange 0.5.5` + `OpenFF NAGL` (`AM1-BCC 1.0.0`):
- **Hamiltonian $H_1$:** `Amber ff14SB` + `TIP3P-FB` water + `OpenFF Sage 2.2.1` (`openff-2.2.1.offxml`; `Boothroyd et al., 2023`), integrated with `LangevinMiddleIntegrator` at `298.15 K` and `MonteCarloBarostat` at `1 bar` using `4.0 fs` Hydrogen Mass Repartitioning (`HMR`; `Hopkins et al., 2015`).
- **Hamiltonian $H_2$:** `Amber ff19SB` + 4-point `OPC` water + `OpenFF Sage 2.3.0` (`openff-2.3.0.offxml`), integrated at `2.5 fs` HMR (`155` runs).
- **Nonbonded & Box Conditions:** Periodic dodecahedron (complex) and cubic (solvent) cells padded at $I = 0.020\text{ M}$ `NaCl`, `0.85 nm` real-space PME cutoff, rigid `HBonds` constraints, `useDispersionCorrection=False` (replaced analytically by Section 2.3).
- **Standard 3-Stage RBFE Windows (`src/explicit_rbfe_cuda_engine.py`):** Charge-adaptive schedules with `6,000` equilibration steps and `100.0 ps` (`25,000` steps at `4 fs`) / `80.0 ps` production per window (adaptive refinement up to `max_adapt = 2` on low-overlap intervals):
  - `Stage 1 (decharging + Cl-)`: `t1_sched` = `[0.0, 0.12, 0.24, 0.36, 0.48, 0.60, 0.72, 0.86, 1.0]` for $\Delta q = 1$ (or `3–7` windows by partial charge norm).
  - `Stage 2 (Beutler soft-core LJ, alpha=0.5)`: `8` windows `[0.12..1.0]` when $|U_A| + |U_B| \ge 20$ atoms, else `6` windows.
  - `Stage 3 (recharging)`: `2–6` windows.
- **520 K HREX+REST2 Protocol (`src/hrex_rest2_gpu_engine.py`):** Expanded ladder (`t1` up to `10` windows, dense `t2_sched` = `[0.04, 0.09, 0.16, 0.28, 0.42, 0.56, 0.70, 0.85, 1.0]` for enantiomer/large perturbations, `t3` up to `7` windows), scaling solute dihedrals and nonbonded parameters cleanly toward $T_{\max} = 520\text{ K}$ across `n_cycles_complex = 56` and `n_cycles_solvent = 32` (`500` steps/cycle, burn-in $\ge 8$ cycles).

---

## 4. Heterogeneous Multi-Accelerator Orchestration & Systems Engineering

Sustaining `470` solvated alchemical MD campaigns (`~19,500` atoms per complex box) on a single dual-accelerator laptop (`NVIDIA RTX 4050 6 GB` + `AMD Radeon 880M iGPU` + `AMD Ryzen AI 9 365`) without pagefile thrashing, OpenCL kernel timeouts, or workstation UI starvation required a fault-tolerant **3+1 asynchronous orchestrator** (`src/run_sustained_470.py`, `src/system_guardian.py`).

```mermaid
sequenceDiagram
    participant Coord as Coordinator + Async Finalizer
    participant Guard as SystemGuardian Daemon
    participant Locks as Atomic Dir Locks (results/*.lock)
    participant CUDA as Worker 1: RTX 4050 CUDA
    participant OCL as Worker 2: Radeon 880M OpenCL
    participant CPU as Worker 3: Ryzen AI 9 CPU (8T)

    Coord->>Guard: Spawn PDH pageout & NVIDIA thermal monitor
    Coord->>CUDA: Launch 520K HREX+REST2 stream (~1018 ns/day)
    Note over Coord,OCL: Staggered spawn prevents virtual commit spike
    Coord->>OCL: Launch Wave-3 OPC (~583 ns/day, ALCHEM_NO_CUPY=1 -> HREX spill)
    Coord->>CPU: Launch H1 Rep2 (8T BELOW_NORMAL priority, ALCHEM_NO_CUPY=1)

    loop Until completed >= 470 runs or stop_470.flag
        Guard-->>CUDA: Toggle pause_cuda.flag if Temp >= 88.5 C or commit crit
        Guard-->>OCL: Toggle pause_radeon.flag if pageout >= 8192/s & low phys/page
        Guard-->>CPU: Toggle pause_cpu.flag under memory pressure
        CUDA->>Locks: mkdir(lock_dir) atomic claim (pid/ts, stale=10800s)
        CUDA-->>Locks: Poll _wait_if_paused() cleanly between lambda windows
        CUDA->>Coord: Emit edge JSON -> trigger async MLE & DirectML refresh (+4 runs)
    end
```

### 4.1 Systems Design & Stability Mitigations Verified in Production

1. **Three-Way Non-Blocking Work Partitioning & Dynamic Spillover:** Worker 1 (`CUDA`) executed continuous $520\text{ K}$ `HREX+REST2` on high-priority chiral and variance outliers; Worker 2 (`Radeon 880M OpenCL`) drained remaining `ff19SB+OPC` (`H2`) reverse replicates before automatically spilling into the shared lock-safe `TIP3P-FB` `HREX+REST2` queue; Worker 3 (`CPU` 8 threads bound to `BELOW_NORMAL` Windows process priority via `enforce_self_exam_safe_priority`) ran `dq=0` `H1` replicates (`rbfe_edges_rep2`). Every `+4` edge completions triggered asynchronous CSV/MLE updates in Coordinator memory without stalling GPU throughput.
2. **OS-Atomic Work Locks & Memory Hygiene:** Multi-worker race conditions were prevented via exclusive directory creation (`lock_dir.mkdir(parents=False, exist_ok=False)` logging PID/timestamp with `10800.0 s` stale lock reclamation), lazy on-demand 3D conformer generation (`_LazyPoseStore`), and explicit Windows working-set trimming (`psapi.EmptyWorkingSet`).
3. **`ALCHEM_NO_CUPY=1` Cross-Backend Isolation (`src/gpu_mbar_mle.py`):** Exporting `ALCHEM_NO_CUPY=1` inside OpenCL and CPU workers bypassed `CuPy` CUDA runtime initialization on AMD/CPU workers, routing double-precision Newton-MBAR solves smoothly to `PyMBAR` on CPU while preserving `OpenMM` OpenCL acceleration on the Radeon iGPU.
4. **SystemGuardian Anti-Thrashing Sentinel (`src/system_guardian.py`):** Polled Windows PDH paging counters (`PAGEOUT_PAUSE_PAGES_PER_SEC = 8192.0` gated strictly on `< 1.25 GiB` available RAM or `< 2.50 GiB` pagefile commit) and NVIDIA GPU temperature (`CUDA_PAUSE_TEMP_C = 88.5 C`), dropping per-backend flags (`pause_cuda.flag`, `pause_radeon.flag`, `pause_cpu.flag`) polled safely between $\lambda$ windows (`_wait_if_paused()`).
5. **Heterogeneous Numerical Hardening (`explicit_rbfe_cuda_engine.py`, `hrex_rest2_gpu_engine.py`):**
   - Vectorized `scipy.spatial.cKDTree` water clash pruning and `REST2` solute neighbor identification removed Python quadratic setup stalls on `~19,500`-atom systems.
   - Added a `0.25 * dt_ps` hydrogen-constraint recovery integrator ramp eliminating SHAKE/SETTLE NaNs observed under `AMD OpenCL` `OPC` 4-point water runs, plus densified `t2_sched` windows on bulky/enantiomer edges.

### 4.2 Campaign Execution Telemetry

![Multi-Wave Execution Breakdown and MBAR SE / AIMNet2 ESS Rejection Audit](results/fig4_orchestration_and_diagnostics.png)

| Execution Wave / Sub-Directory | Runs | Cumulative Wall Time (h) | Role in Perturbation Graph |
|---|---:|---:|---|
| `rbfe_edges` ($H_1$ `ff14SB+TIP3P-FB+Sage2.2.1`) | `90` | `19.85` | Primary $+1/+2$ backbone forward edges |
| `rbfe_wave2_reverse` ($H_1$ $B \to A$) | `104` | `51.46` | Bidirectional hysteresis audit |
| `rbfe_induced_q2` | `14` | `4.94` | Induced-fit $+2$ ($\Delta q = 0$) nodes (`+7` nodes) |
| `rbfe_bridge_closures` | `10` | `3.46` | Bridge closure edges (`15 -> 0` cut-bridges) |
| `rbfe_edges_rep2` (`CPU 8T BELOW_NORMAL`) | `3` | `22.77` | Long-window $\Delta q = 0$ `H1` replicates |
| `rbfe_wave3_ff19sb_opc` ($H_2$ `ff19SB+OPC+Sage2.3.0`) | `155` | `138.85` | Orthogonal force-field & water model parity |
| `rbfe_hrex_rest2` ($520\text{ K}$) | `94` | `24.02` | Solute-tempered dihedral & pocket-water mixing |
| **Total Across All Artifacts** | **`470`** | **`265.341 h`** | **Merged 114-edge GPU total: `262.591 GPU-h`** |

Across all `470` raw edge JSONs, per-edge MBAR uncertainties spanned `0.0327–2.4477 kcal/mol` (median `0.3561 kcal/mol`, mean `0.5214 kcal/mol`), and all `94` `HREX+REST2` runs achieved a median swap acceptance of `0.3597` (`min = 0.1496`, `max = 0.5866`).

---

## 5. Statistical Inference, State-Function Adjustments & Negative Controls

### 5.1 Topological Connectivity & Weighted Laplacian MLE (`results/final_verification_summary.json`)

The unified perturbation graph covers **`67` microstate nodes** and **`114` perturbation edges** projected cleanly onto **`100` unique unordered compound pairs** (`results/edges_rbfe_network.csv`), forming `1` connected component with **`48` fundamental thermodynamic cycles** (`nx.cycle_basis`), **`0` unprotected cut-bridges** (`nx.bridges`), and `0` self-edges (`Figure 1`). Weighted least-squares MLE yields:
- **Edge Residual RMSE:** `1.1523 kcal/mol`
- **Fundamental Cycle Closure (`48` cycles):** RMSE `2.9032 kcal/mol`, MAE `2.0357 kcal/mol` (max residual `9.5829 kcal/mol`)
- **Birge Statistical Calibration:** Reduced $\chi^2 / \nu = 3.8241$ ($\nu = 48$) $\implies$ Birge factor $b_{\text{Birge}} = 1.9555$
- **Hysteresis & Hamiltonian Spread:** Max directional hysteresis `11.0893 kcal/mol`; max $H_1/H_2$ discrepancy `7.7249 kcal/mol`
- **Anchored Median Gauge:** Shifted by `-7.2965 kcal/mol` so median compound affinity equals `-9.0000 kcal/mol`.

![Single-Component 2-Edge-Connected RBFE Network and 48-Cycle Closures](results/fig1_rbfe_network_and_cycles.png)

### 5.2 Analytical Dispersion (`LRC`) & Rocklin Periodic Charge Audit

- **Shirts–Mobley–Chodera Dispersion Tail (`results/lrc_dispersion_corrections.json`):** Applied strictly as a node state function across `67/67` microstates (`46–60` ligand atoms). Raw shifts spanned `[-1.8794, -1.3618]` kcal/mol (median `-1.6384 kcal/mol`, `std = 0.1147 kcal/mol`), yielding a centered relative size-correction differential of **`0.5176 kcal/mol`** favoring larger heavy-atom scaffolds (e.g., `A_001` `-0.2410` vs. `A_002` `+0.2435` centered).
- **Rocklin Finite-Size PME Audit (`results/finite_size_pme_corrections.json`):** Analytical Ewald self-term `-0.25106 kcal/mol` isolated cleanly to the `11` `+2 -> +1` bridges (`0.00000 kcal/mol` everywhere else).

### 5.3 Transparent Rejection Controls: `AIMNet2` Overlap Collapse & Low-Overlap Edges (`P11`)

1. **Rejected End-State Quantum Reweighting (`results/nnp_aimnet2_corrections.json`):** Evaluating a 4-member `AIMNet2` (`wB97M-D3`) ensemble across `67` microstates (`153`-atom pocket clusters on `RTX 4050`, `34.41 ms/eval`, mean epistemic $\sigma = 2.3411\text{ kcal/mol}$) produced complex Kish $\text{ESS} \in [1.00, 1.27]$ and polarization $\text{ESS} \le 5.26$. All `67` nodes failed the pre-registered `ESS >= 15.0` and `SE <= 0.65 kcal/mol` criteria and received **`applied_weight = 0.0` (`0/67` accepted)**, visualized in **Figure 4B**.
2. **Low-Overlap Alchemical Legs (`P11` Disclosure):** `106 / 114` (`93.0%`) complex legs (median `0.1326`) and `110 / 114` (`96.5%`) solvent legs (median `0.1434`) meet $O[k, k+1] \ge 0.05$. Exactly `8` complex legs (`Q2EXT_008` `0.0093`, `RBFE_090` `0.0126`, `RBFE_076` `0.0127`, `Q2EXT_007` `0.0243`, `RBFE_043` `0.0352`, `Q2EXT_001` `0.0404`, `Q2EXT_002` `0.0437`, `RBFE_007` `0.0482`) and `4` solvent legs (`RBFE_007` `0.0441`, `Q2EXT_007` `0.0147`, `Q2EXT_002` `0.0346`, `Q2EXT_008` `0.0127`) dipped below `0.05`. Inverse-variance Fisher weighting (`w_e = sigma_e^-2`, with edge SEs of `0.5721–2.8009 kcal/mol`) automatically suppressed their leverage without fracturing any thermodynamic cycle.

---

## 6. Formal Mathematical Verification in Lean 4.36.0 & Runtime Invariant Suite (`P1–P14`)

To eliminate subtle post-processing bugs, `src/AlchemistryInvariants.lean` (`SHA-256: b4f0f15d67f4ec4bb25f3a8a7e6ef09f823aa590a856d2dce11c03f930229599`) encodes statistical-mechanical identities over any axiomatized ordered real field `RealField R` with zero external libraries (`no Mathlib`), zero `sorry` placeholders, and zero `sorryAx` axioms. Verification via `lean.exe src/AlchemistryInvariants.lean` exited cleanly (`code 0`, zero warnings, `34` kernel-checked theorems).

### 6.1 Axiomatic Typeclass (`RealField R`)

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
  mul_add : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_neg : ∀ a b, mul a (neg b) = neg (mul a b)
  div_def : ∀ a b, div a b = mul a (div one b)
  mul_div_cancel : ∀ a b, le zero b → b ≠ zero → mul b (div a b) = a
  div_zero : ∀ b, div zero b = zero
  div_add : ∀ a b c, div (add a b) c = add (div a c) (div b c)
  div_neg : ∀ a b, div (neg a) b = neg (div a b)
  two_def : two = add one one
  half_add_half : add half half = one
  half_mul_two : mul half two = one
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
  exp_zero : exp zero = one
  exp_pos : ∀ x, le zero (exp x) ∧ exp x ≠ zero
  exp_add : ∀ x y, exp (add x y) = mul (exp x) (exp y)
  exp_mono : ∀ {x y}, le x y → le (exp x) (exp y)
  log_one : log one = zero; log_exp : ∀ x, log (exp x) = x
  log_mul : ∀ {x y}, le zero x → x ≠ zero → le zero y → y ≠ zero →
    log (mul x y) = add (log x) (log y)
  log_mono : ∀ {x y}, le zero x → x ≠ zero → le x y → le (log x) (log y)
  log_half : log half = neg (log two)
```

### 6.2 Verbatim Machine-Checked Proofs (`src/AlchemistryInvariants.lean`)

#### Boltzmann Partition Enclosures & Monotonicity (`P1`, `P2`)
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
  have hsub := sub_le_sub_left e0 (mul_nonneg hrt hlog)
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
  exact sub_le_sub_left e0
    (F.mul_le_mul_of_nonneg_left rt hrt (F.log_mono hz_nn hz_ne hle_len))

theorem P2_boltzmann_monotone (rt e_new : R) (xs : List R)
    (hrt : F.le F.zero rt) (hz_ne : partZ rt xs ≠ F.zero) :
    F.le (boltzmannUnshifted rt (e_new :: xs)) (boltzmannUnshifted rt xs) := by
  unfold boltzmannUnshifted; simp only [partZ]
  have hexp_nn := (F.exp_pos (F.div (F.neg e_new) rt)).1
  have hz_le : F.le (partZ rt xs)
      (F.add (F.exp (F.div (F.neg e_new) rt)) (partZ rt xs)) := by
    have h := F.add_le_add_right (partZ rt xs) hexp_nn; rw [F.zero_add] at h; exact h
  exact F.neg_le_neg
    (F.mul_le_mul_of_nonneg_left rt hrt (F.log_mono (partZ_nonneg rt xs) hz_ne hz_le))
```

#### Equimolar Racemate Identities, Permutation Symmetry, Charge Neutrality & Cycle Closure (`P3`, `P4`, `P5`, `P9`, `P12`, `P14`)
```lean
def racemateZ (rt dG_R dG_S : R) : R :=
  F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
        (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))

def racemateFreeEnergy (rt dG_R dG_S : R) : R :=
  F.neg (F.mul rt (F.log (racemateZ rt dG_R dG_S)))

theorem P4_racemate_identity (rt dG_R dG_S : R) :
    racemateFreeEnergy rt dG_R dG_S =
      F.neg (F.mul rt (F.log (F.add
        (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
        (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))))) := rfl

theorem P3_racemate_lower (rt dG_R dG_S : R)
    (hrt : F.le F.zero rt) (hrt_ne : rt ≠ F.zero)
    (hz_ne : racemateZ rt dG_R dG_S ≠ F.zero) :
    F.le (F.min2 dG_R dG_S) (racemateFreeEnergy rt dG_R dG_S) := by
  unfold racemateFreeEnergy racemateZ; let m := F.min2 dG_R dG_S
  have hR := F.exp_mono
    (F.div_le_div_of_pos_right rt hrt hrt_ne (F.neg_le_neg (F.min2_le_left dG_R dG_S)))
  have hS := F.exp_mono
    (F.div_le_div_of_pos_right rt hrt hrt_ne (F.neg_le_neg (F.min2_le_right dG_R dG_S)))
  have hsum : F.le (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                          (F.mul F.half (F.exp (F.div (F.neg dG_S) rt))))
                   (F.exp (F.div (F.neg m) rt)) := by
    have h1 := add_le_add (F.mul_le_mul_of_nonneg_left F.half F.zero_le_half hR)
                          (F.mul_le_mul_of_nonneg_left F.half F.zero_le_half hS)
    have hdist : F.add (F.mul F.half (F.exp (F.div (F.neg m) rt)))
                       (F.mul F.half (F.exp (F.div (F.neg m) rt)))
                 = F.exp (F.div (F.neg m) rt) := by
      rw [F.mul_comm F.half, ← F.mul_add, F.half_add_half, F.mul_one]
    rw [hdist] at h1; exact h1
  have hz_nn := nonneg_add
    (mul_nonneg F.zero_le_half (F.exp_pos _).1)
    (mul_nonneg F.zero_le_half (F.exp_pos _).1)
  have hlog := F.log_mono hz_nn hz_ne hsum; rw [F.log_exp] at hlog
  have hmul := F.mul_le_mul_of_nonneg_left rt hrt hlog
  rw [F.mul_div_cancel (F.neg m) rt hrt hrt_ne] at hmul
  have hfin := F.neg_le_neg hmul; rw [F.neg_neg] at hfin; exact hfin

theorem P3_racemate_upper (rt dG_R dG_S : R)
    (hrt : F.le F.zero rt) (hrt_ne : rt ≠ F.zero) (hhalf_ne : F.half ≠ F.zero)
    (hmul_ne : F.mul F.half (F.exp (F.div (F.neg (F.min2 dG_R dG_S)) rt)) ≠ F.zero) :
    F.le (racemateFreeEnergy rt dG_R dG_S)
         (F.add (F.min2 dG_R dG_S) (F.mul rt (F.log F.two))) := by
  unfold racemateFreeEnergy racemateZ; let m := F.min2 dG_R dG_S
  have hterm_le : F.le (F.mul F.half (F.exp (F.div (F.neg m) rt)))
                       (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                              (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))) := by
    cases F.min2_eq_left_or_right dG_R dG_S with
    | inl hm =>
      have h1 := F.add_le_add_left (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                   (mul_nonneg F.zero_le_half (F.exp_pos (F.div (F.neg dG_S) rt)).1)
      rw [F.add_zero] at h1
      change F.le (F.mul F.half (F.exp (F.div (F.neg (F.min2 dG_R dG_S)) rt))) _
      rw [hm]; exact h1
    | inr hm =>
      have h1 := F.add_le_add_right (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))
                   (mul_nonneg F.zero_le_half (F.exp_pos (F.div (F.neg dG_R) rt)).1)
      rw [F.zero_add] at h1
      change F.le (F.mul F.half (F.exp (F.div (F.neg (F.min2 dG_R dG_S)) rt))) _
      rw [hm]; exact h1
  have hlo_nn := mul_nonneg F.zero_le_half (F.exp_pos (F.div (F.neg m) rt)).1
  have hlog := F.log_mono hlo_nn hmul_ne hterm_le
  have hexp_pos := F.exp_pos (F.div (F.neg m) rt)
  rw [F.log_mul F.zero_le_half hhalf_ne hexp_pos.1 hexp_pos.2, F.log_half, F.log_exp] at hlog
  have hmul := F.mul_le_mul_of_nonneg_left rt hrt hlog
  rw [F.mul_add, F.mul_neg, F.mul_div_cancel (F.neg m) rt hrt hrt_ne] at hmul
  have hfin := F.neg_le_neg hmul
  rw [F.neg_add, F.neg_neg, F.neg_neg, F.add_comm (F.mul rt (F.log F.two)) m] at hfin
  exact hfin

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

**Axiom & Runtime Audit:** All `12` non-`P14` domain theorems depend on zero axioms (`[]`); `P14_hess_law_cycle_closure` depends strictly on core `propext`. In runtime execution (`src/formal_invariants.py`), `P1–P5` recorded `0` failures over `5,000` trials each, `P6` `0` violations across `54` compounds, `P7`/`P8`/`P14` `0` schema/graph errors across both deliverables, `P9` `1.1523e-14 e`, and `P13` exact `0.0000 kcal/mol` solvent parity across `5` enantiomer mirror edges.

---

## 7. Results, Structural SAR Analysis & Cross-Validation

### 7.1 Out-of-Scaffold Public Flavivirus Benchmark (`Other / hybrid` Track)

Curating $N = 708$ public ChEMBL Flavivirus NS2B-NS3 records (`405` DENV-2, weighted $2\times$; converted as $\Delta G = -1.364\,\text{pChEMBL}$) with verified `0` InChIKey overlap against the `54` blinded molecules (median/max Morgan Tanimoto `0.2826` / `0.3833`) over a `64`-dimensional descriptor (`16` physicochemical + `48`-bin folded Morgan fingerprint) yielded the 5-fold Bemis–Murcko scaffold GroupKFold metrics (`src/hybrid_delta_ml_engine.py`, `src/dml_neural_delta_ml.py`):

| Architecture | Hyperparameters / Runtime Execution | OOF $\tau$ | OOF $\rho$ | OOF $R^2$ | OOF MAE (kcal/mol) |
|---|---|---:|---:|---:|---:|
| `ElasticNetCV` | `l1_ratio=[0.1,0.5,0.9]`, `3`-fold inner CV | `0.2706` | `0.3887` | `0.3561` | `0.7795` |
| `RidgeCV` | `15` log-spaced $\alpha \in [10^{-1}, 10^{3}]$ | `0.2738` | `0.3925` | `0.3677` | `0.7728` |
| `RandomForest` | `250` trees, `max_depth=10`, `min_samples_leaf=3` | `0.3346` | `0.4756` | `0.4526` | `0.7019` |
| `CatBoost` | `350` iter, `depth=5`, `lr=0.04`, `l2=5.0` | `0.3393` | `0.4766` | `0.5348` | `0.6702` |
| `XGBoost` | `250` trees, `depth=5`, `lr=0.04`, `subsample=0.8` | `0.3433` | `0.4857` | `0.5318` | `0.6692` |
| `DirectML_ResidualNet` | PyTorch `64->128` SiLU+LN residual $\to$ ONNX `DmlExecutionProvider` (`115.5 ms/54`) | `0.3693` | `0.5185` | `0.5428` | `0.6781` |
| `LightGBM` | `250` trees, `depth=5`, `num_leaves=20`, `lr=0.04` | `0.3730` | `0.5292` | `0.5615` | `0.6596` |
| **`Ensemble_Top3`** | `0.40 LightGBM + 0.30 CatBoost + 0.20 XGBoost + 0.10 RidgeCV` | **`0.3907`** | **`0.5452`** | **`0.6066`** | **`0.6254`** |

Because no blind test ligand exceeds Tanimoto `0.3833` similarity to ChEMBL training data, Track 2 (`submission_rbfe_hybrid_qsar.csv`) centers QSAR predictions on the blinded series mean and bounds blending weight inside $w_{\text{qsar}} \in [0.05, 0.22]$, yielding **Kendall's $\tau = 0.9930$ ($\rho = 0.9996$)** concordance with pure physics Track 1 (`Figure 5B`).

### 7.2 Prospective Prediction Spectrum, Chiral Pocket Selectivity & C6 Core SAR

![Ranked 54-Compound Potency Spectrum and C6 Substituent SAR](results/fig2_potency_predictions_and_sar.png)
![Phase-Space MBAR Overlap and Public ChEMBL 5-Fold Scaffold CV](results/fig3_mbar_overlap_and_hybrid_cv.png)
![Dual-Pose Audit, Enantiomer Selectivity, and Pure vs. Hybrid Concordance](results/fig5_chiral_pose_and_concordance.png)

Four physically coherent patterns emerge from the prospective predictions (`Appendix A`):
1. **Dynamic Span:** Anchored relative binding affinities span `11.01 kcal/mol` cleanly across Track 1 (`[-16.5429, -5.5332]` kcal/mol; SE `0.3862–2.0033` kcal/mol) and Track 2 (`[-16.5470, -5.5451]` kcal/mol; SE `0.3562–1.8575` kcal/mol). Top-scoring inhibitors (`A_027` `-16.5429`, `A_035` `-16.3712`, `A_053` `-15.4710`, `A_048` `-13.6396`, `A_011` `-13.5435`) carry strongly basic $\text{pH } 8.50$ cationic ensembles ($\langle q \rangle_{\text{pH 8.50}} \in [1.201, 1.813]\text{ e}$) alongside pre-organized S1/S2 salt-bridge placement.
2. **Stereochemical Pocket Recognition (`P8` & `P13`):** Despite identical achiral bulk solvent transfer (`max |dG_solv(R->S)| = 0.0000 kcal/mol` across `5` $R/S$ edges), the protease chiral pocket resolves $(R)$ over $(S)$ stereoisomers in both benchmark pairs:
   - `A_001 (R)` = `-7.4534 +/- 1.5832` vs. `A_010 (S)` = `-5.7268 +/- 1.6437 kcal/mol` ($\Delta\Delta G_{R \to S} = +1.7266\text{ kcal/mol}$)
   - `A_017 (R)` = `-8.2097 +/- 1.5951` vs. `A_038 (S)` = `-6.0812 +/- 1.6254 kcal/mol` ($\Delta\Delta G_{R \to S} = +2.1285\text{ kcal/mol}$)
3. **Anilide $180^\circ$ Conformational Flip Discovery (`Figure 5A`):** Out of `35` GPU-audited compounds (`-1.4517` to `0.0000 kcal/mol`, where symmetric ring rotamers cleanly plateau at $-RT\ln 2 = -0.4107\text{ kcal/mol}$ symmetry entropy), asymmetric anilide `A_048` shifted heavily toward `pose 1` (`91.37%`, $-1.4517\text{ kcal/mol}$).
4. **C6 Core Substituent SAR:** Across the series (`Figure 2B`), median predicted affinities follow `6-H` (`n = 5`, median `-9.9136`, mean `-10.0069`) $\lesssim$ `6-Cl` (`n = 47`, median `-8.9970`, mean `-9.6158`) $<$ `6-F` (`n = 2`, `-7.3754` and `-7.0194`, median `-7.1974`), tracking `N2-H` benzimidazole basicity (`6-H pKa 7.45 > 6-Cl 6.15`).
5. **Absolute Decoupling Pilot Benchmark (`results/abfe_pilot/`):** Pilot ABFE checks over `6` representative microstates (`A_001_R_q0`, `A_001_R_q1`, `A_010_S_q1`, `A_024_achiral_q1`, `A_027_achiral_q1`, `A_027_achiral_q2`, wall times `493.4–661.9 s` each) yielded raw decoupled affinities of `-21.95` to `-11.05 kcal/mol` (`SE 1.19–1.96 kcal/mol`), highlighting why relative perturbations remain vastly better conditioned than direct $+2/+1$ double decoupling across `I = 0.020 M` pockets.

---

## 8. Limitations & Quantitative Engineering Roadmap

Direct inspection of campaign failure diagnostics (`reduced chi2 = 3.8241`, `Birge = 1.9555`, `cycle RMSE = 2.9032 kcal/mol`, `8/114` complex overlaps `< 0.05`, and `AIMNet2 ESS = 1.00–5.26`) motivates four targeted algorithmic upgrades:

1. **Thermodynamic-Trailblazing Adaptive $\lambda$ Allocation:** Replace fixed heuristic $\lambda$ ladders on bulky/enantiomer perturbations (`Q2EXT_008` `0.0093`, `RBFE_090` `0.0126`, `RBFE_076` `0.0127`) with online Fisher-information $\lambda$ placement equidistributing thermodynamic length $\mathcal{L} = \int_0^1 \sqrt{\langle(\partial U/\partial\lambda)^2\rangle - \langle\partial U/\partial\lambda\rangle^2}\, d\lambda$ from short pre-production sweeps so every adjacent window maintains $O_{k,k+1} \ge 0.10$.
2. **Bidirectional Non-Equilibrium Switching (`NEQ`) for NNP-MM Refinement:** Because single-step Zwanzig reweighting from `OpenFF Sage` to `AIMNet2 wB97M-D3` collapses effective sample size (`ESS = 1.00–5.26`), future NNP refinement should execute bidirectional `2–5 ps` linear-switching work protocols paired with the Crooks Fluctuation Theorem / Bennett acceptance ratio (`BAR`) rather than equilibrium one-step perturbation.
3. **Extended Protease Sidechain `REST2` Tempering & Multi-Seed Hub Production:** Expanding the `REST2` scaled solute domain to include active-site triad residues (`His51/Asp75/Ser135`, `Phe130`, `Tyr161`) and extending sampling to $\ge 5\text{ ns}$/window on high-hysteresis hubs (`max 11.0893 kcal/mol` directional discrepancy) is targeted to drive $\chi^2/\nu \to 1.0$ and $b_{\text{Birge}} \to 1.0$.
4. **IEEE-754 Verified Floating-Point Invariants in Lean 4:** Extend `AlchemistryInvariants.lean` beyond exact `RealField R` algebra to verified IEEE-754 error bounds for shifted Log-Sum-Exp evaluation and symmetric positive-semidefinite conditioning bounds for weighted graph Laplacians.

---

## 9. Conclusions & Data/Code Availability

**MBERCinder** demonstrates that rigorous prospective free energy prediction on consumer multi-GPU hardware is achievable without sacrificing statistical accountability or software verification. By enforcing non-blocking `CUDA + Radeon OpenCL + CPU` execution guarded against commit thrashing, folding exact analytical state-function corrections (`LRC` and `0/180-deg` flips), rejecting unconverged `AIMNet2` NNP reweighting via quantitative Kish `ESS` gates (`0/67`), and kernel-checking all $34$ underlying statistical-mechanical invariants in Lean `4.36.0`, the pipeline delivers complete, reproducible prospective predictions ([submission_rbfe_relative_cuda.csv](results/submission_rbfe_relative_cuda.csv), [edges_rbfe_network.csv](results/edges_rbfe_network.csv), [predicted_poses_54.zip](results/predicted_poses_54.zip), and [submission_rbfe_hybrid_qsar.csv](results/submission_rbfe_hybrid_qsar.csv)) at [https://github.com/SourishSenapati/MBERCINDER](https://github.com/SourishSenapati/MBERCINDER).

---

## References

1. Shirts, M. R.; Chodera, J. D. Statistically Optimal Analysis of Samples from Multiple Equilibrium States. *J. Chem. Phys.* **2008**, *129* (12), 124105. DOI: `10.1063/1.2978177`.
2. Shirts, M. R.; Mobley, D. L.; Chodera, J. D.; Pande, V. S. Accurate and Efficient Corrections for Missing Dispersion Interactions in Molecular Simulations. *J. Phys. Chem. B* **2007**, *111* (45), 13052–13063. DOI: `10.1021/jp0735987`.
3. Rocklin, G. J.; Mobley, D. L.; Dill, K. A.; Hünenberger, P. H. Calculating the Binding Free Energies of Charged Species Based on Explicit-Solvent Simulations Employing Lattice-Sum Methods: An Accurate Correction Scheme for Electrostatic Finite-Size Effects. *J. Chem. Phys.* **2013**, *139* (18), 184103. DOI: `10.1063/1.4826261`.
4. Wang, L.; Friesner, R. A.; Berne, B. J. Replica Exchange with Solute Scaling: A More Efficient Version of Replica Exchange with Solute Tempering (REST2). *J. Phys. Chem. B* **2011**, *115* (30), 9431–9438. DOI: `10.1021/jp204407d`.
5. Chodera, J. D. A Simple Method for Automated Equilibration Detection in Molecular Simulations. *J. Chem. Theory Comput.* **2016**, *12* (4), 1799–1805. DOI: `10.1021/acs.jctc.5b00784`.
6. Beutler, T. C.; Mark, A. E.; van Schaik, R. C.; Gerber, P. R.; van Gunsteren, W. F. Avoiding Singularities and Numerical Instabilities in Free Energy Calculations Based on Molecular Simulations. *Chem. Phys. Lett.* **1994**, *222* (6), 529–539. DOI: `10.1016/0009-2614(94)00397-1`.
7. Hopkins, C. W.; Le Grand, S.; Walker, R. C.; Roitberg, A. E. Long-Time-Step Molecular Dynamics through Hydrogen Mass Repartitioning. *J. Chem. Theory Comput.* **2015**, *11* (4), 1864–1874. DOI: `10.1021/ct5010406`.
8. Boothroyd, S.; Behara, P. K.; Madin, O. C.; Hahn, D. F.; Jang, H.; Gapsys, V.; Wagner, J. R.; Horton, J. T.; Dotson, D. L.; Thompson, M. W.; Maat, J.; Gokey, T.; Wang, L.-P.; Cole, D. J.; Gilson, M. K.; Chodera, J. D.; Bayly, C. I.; Shirts, M. R.; Mobley, D. L. Development and Benchmarking of Open Force Field 2.0.0: The Sage Small Molecule Force Field. *J. Chem. Theory Comput.* **2023**, *19* (11), 3251–3275. DOI: `10.1021/acs.jctc.3c00039`.
9. Morgenthaler, M.; Schweizer, E.; Hoffmann-Röder, A.; Benini, F.; Martin, R. E.; Jaeschke, J.; Wagner, B.; Fischer, H.; Bendels, S.; Zimmerli, D.; Schneider, J.; Diederich, F.; Kansy, M.; Müller, K. Predicting and Tuning Physicochemical Properties in Lead Optimization: Amine Basicities. *ChemMedChem* **2007**, *2* (10), 1100–1115. DOI: `10.1002/cmdc.200700059`.
10. Anstine, D. M.; Zubatyuk, R.; Isayev, O. AIMNet2: A Neural Network Potential to Meet Your Neutral, Charged, Organic, and Elemental-Organic Needs. *Chem. Sci.* **2025**. DOI: `10.1039/D4SC08572H`.
11. de Moura, L.; Ullrich, S. The Lean 4 Theorem Prover and Programming Language. In *Automated Deduction – CADE 28*; Lecture Notes in Computer Science, Vol. 12699; Springer, **2021**; pp 625–635. DOI: `10.1007/978-3-030-79876-5_37`.

---

## Appendix A: Complete Prospective Free-Energy Predictions (`N = 54`)

All predictions are anchored to a median gauge of `-9.0000 kcal/mol` (`pH 8.50`, `298.15 K`, `I = 0.020 M`) and sorted from strongest to weakest predicted affinity on the primary physics track (`submission_rbfe_relative_cuda.csv`), paired with Track 2 (`submission_rbfe_hybrid_qsar.csv`).

| Compound ID | C6 Substituent | Stereo Class | $\langle q \rangle_{\text{pH 8.50}}$ (e) | Microstates | Track 1 Pure RBFE (kcal/mol) | Track 2 Hybrid QSAR (kcal/mol) |
|---|---|---|---:|---:|---:|---:|
| `A_027` | `Cl` | `achiral` | `1.745` | `3` | `-16.5429 +/- 0.7196` | `-16.5470 +/- 0.6631` |
| `A_035` | `Cl` | `achiral` | `1.485` | `4` | `-16.3712 +/- 0.7415` | `-16.3638 +/- 0.6885` |
| `A_053` | `Cl` | `racemate_RS` | `1.813` | `6` | `-15.4710 +/- 1.0829` | `-15.4746 +/- 1.0052` |
| `A_048` | `Cl` | `achiral` | `1.201` | `4` | `-13.6396 +/- 0.9109` | `-13.6555 +/- 0.8441` |
| `A_011` | `H` | `achiral` | `1.745` | `3` | `-13.5435 +/- 0.7347` | `-13.5758 +/- 0.6781` |
| `A_032` | `Cl` | `achiral` | `0.640` | `2` | `-13.2264 +/- 0.5941` | `-13.2253 +/- 0.5581` |
| `A_026` | `Cl` | `achiral` | `0.641` | `3` | `-11.8453 +/- 0.5206` | `-11.8406 +/- 0.4883` |
| `A_006` | `Cl` | `achiral` | `0.640` | `2` | `-11.7062 +/- 1.1311` | `-11.7092 +/- 1.0581` |
| `A_016` | `Cl` | `achiral` | `0.640` | `2` | `-11.5030 +/- 0.5021` | `-11.4992 +/- 0.4646` |
| `A_009` | `Cl` | `achiral` | `0.876` | `2` | `-11.4716 +/- 0.9535` | `-11.4792 +/- 0.8906` |
| `A_052` | `Cl` | `achiral` | `0.682` | `4` | `-11.3666 +/- 0.7608` | `-11.3721 +/- 0.7084` |
| `A_036` | `Cl` | `achiral` | `0.876` | `2` | `-11.3433 +/- 0.7388` | `-11.3512 +/- 0.6938` |
| `A_021` | `Cl` | `achiral` | `0.640` | `2` | `-11.2244 +/- 0.6256` | `-11.2233 +/- 0.5904` |
| `A_039` | `Cl` | `achiral` | `0.876` | `2` | `-11.2093 +/- 0.7932` | `-11.2224 +/- 0.7436` |
| `A_047` | `Cl` | `achiral` | `0.640` | `2` | `-11.0395 +/- 0.6386` | `-11.0454 +/- 0.6017` |
| `A_007` | `Cl` | `achiral` | `0.876` | `2` | `-10.1098 +/- 1.1499` | `-10.1038 +/- 1.0843` |
| `A_013` | `H` | `achiral` | `0.982` | `4` | `-10.1091 +/- 0.8856` | `-10.1274 +/- 0.8106` |
| `A_015` | `Cl` | `achiral` | `0.640` | `2` | `-10.0482 +/- 0.8373` | `-10.0470 +/- 0.7956` |
| `A_028` | `Cl` | `achiral` | `0.640` | `2` | `-9.9839 +/- 1.0962` | `-9.9930 +/- 1.0292` |
| `A_024` | `H` | `achiral` | `1.015` | `4` | `-9.9136 +/- 2.0033` | `-9.9178 +/- 1.8575` |
| `A_022` | `Cl` | `racemate_RS` | `0.934` | `4` | `-9.8799 +/- 1.2232` | `-9.8803 +/- 1.1326` |
| `A_003` | `H` | `achiral` | `0.982` | `4` | `-9.6980 +/- 1.2390` | `-9.7081 +/- 1.1430` |
| `A_044` | `Cl` | `achiral` | `0.640` | `2` | `-9.4664 +/- 0.4341` | `-9.4570 +/- 0.4060` |
| `A_029` | `Cl` | `achiral` | `0.877` | `3` | `-9.0775 +/- 0.7534` | `-9.0995 +/- 0.7003` |
| `A_031` | `Cl` | `achiral` | `0.876` | `2` | `-9.0770 +/- 0.5096` | `-9.0842 +/- 0.4691` |
| `A_043` | `Cl` | `achiral` | `0.876` | `2` | `-9.0468 +/- 0.9466` | `-9.0207 +/- 0.8882` |
| `A_019` | `Cl` | `achiral` | `0.640` | `2` | `-9.0030 +/- 0.7055` | `-8.9734 +/- 0.6667` |
| `A_054` | `Cl` | `achiral` | `0.876` | `2` | `-8.9970 +/- 0.4480` | `-8.9881 +/- 0.3978` |
| `A_041` | `Cl` | `racemate_RS` | `0.934` | `4` | `-8.8843 +/- 1.4358` | `-8.8793 +/- 1.2706` |
| `A_020` | `Cl` | `achiral` | `0.640` | `2` | `-8.7043 +/- 0.3969` | `-8.6886 +/- 0.3562` |
| `A_033` | `Cl` | `achiral` | `0.641` | `3` | `-8.6788 +/- 0.4936` | `-8.6807 +/- 0.4615` |
| `A_051` | `Cl` | `achiral` | `0.876` | `2` | `-8.5562 +/- 1.4251` | `-8.5640 +/- 1.3438` |
| `A_042` | `Cl` | `achiral` | `0.640` | `2` | `-8.4994 +/- 0.5455` | `-8.4867 +/- 0.5185` |
| `A_050` | `Cl` | `achiral` | `0.640` | `2` | `-8.4436 +/- 0.3862` | `-8.4340 +/- 0.3611` |
| `A_014` | `Cl` | `achiral` | `0.640` | `2` | `-8.4187 +/- 0.7207` | `-8.4095 +/- 0.6819` |
| `A_025` | `Cl` | `achiral` | `0.640` | `2` | `-8.3877 +/- 1.1791` | `-8.3628 +/- 1.1170` |
| `A_046` | `Cl` | `achiral` | `0.640` | `2` | `-8.3353 +/- 0.6267` | `-8.3148 +/- 0.5926` |
| `A_008` | `Cl` | `achiral` | `0.640` | `2` | `-8.3294 +/- 1.3669` | `-8.3329 +/- 1.2929` |
| `A_002` | `Cl` | `achiral` | `0.715` | `2` | `-8.2383 +/- 0.8338` | `-8.2218 +/- 0.7825` |
| `A_017` | `Cl` | `pure_R` | `0.738` | `2` | `-8.2097 +/- 1.5951` | `-8.1907 +/- 1.5154` |
| `A_034` | `Cl` | `achiral` | `0.876` | `2` | `-8.1698 +/- 0.5077` | `-8.2207 +/- 0.4723` |
| `A_018` | `Cl` | `achiral` | `0.640` | `2` | `-7.8573 +/- 0.5399` | `-7.8937 +/- 0.5046` |
| `A_004` | `Cl` | `achiral` | `0.817` | `2` | `-7.6182 +/- 1.0505` | `-7.6168 +/- 0.9701` |
| `A_040` | `Cl` | `achiral` | `0.876` | `2` | `-7.6165 +/- 1.7943` | `-7.6258 +/- 1.6565` |
| `A_030` | `Cl` | `achiral` | `0.817` | `2` | `-7.6117 +/- 1.6319` | `-7.6081 +/- 1.5088` |
| `A_001` | `Cl` | `pure_R` | `0.738` | `2` | `-7.4534 +/- 1.5832` | `-7.4501 +/- 1.4975` |
| `A_037` | `F` | `achiral` | `0.876` | `2` | `-7.3754 +/- 0.5241` | `-7.3671 +/- 0.4814` |
| `A_049` | `Cl` | `achiral` | `0.957` | `2` | `-7.2028 +/- 1.3874` | `-7.2134 +/- 1.2543` |
| `A_023` | `F` | `achiral` | `0.640` | `2` | `-7.0194 +/- 0.4164` | `-6.9909 +/- 0.3878` |
| `A_005` | `H` | `achiral` | `0.877` | `3` | `-6.7705 +/- 0.9407` | `-6.8124 +/- 0.8772` |
| `A_045` | `Cl` | `achiral` | `0.640` | `2` | `-6.7340 +/- 0.6591` | `-6.7357 +/- 0.6264` |
| `A_038` | `Cl` | `pure_S` | `0.738` | `2` | `-6.0812 +/- 1.6254` | `-6.0622 +/- 1.5442` |
| `A_010` | `Cl` | `pure_S` | `0.738` | `2` | `-5.7268 +/- 1.6437` | `-5.7235 +/- 1.5547` |
| `A_012` | `Cl` | `achiral` | `0.966` | `2` | `-5.5332 +/- 1.4833` | `-5.5451 +/- 1.3597` |
