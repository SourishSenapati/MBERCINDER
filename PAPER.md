# MBERCinder: Formally Verified Dual-Hamiltonian Explicit-Solvent RBFE and Solute-Tempered Free Energy Estimation for Prospective Inhibition of DENV-2 NS2B-NS3 Protease

**Author:** Sourish Senapati (Department of Chemical Engineering, Jadavpur University, Kolkata, India)  
**Target:** Dengue Virus Serotype 2 (DENV-2) NS2B-NS3 Serine Protease (`N = 54` congeneric 2-aminobenzimidazoles)  
**Assay Conditions:** Enamine / Weizmann FRET biochemical assay at $\text{pH } 8.50$, $T = 298.15\text{ K}$, ionic strength $I = 0.020\text{ M}$  
**Repository:** [SourishSenapati/MBERCINDER](https://github.com/SourishSenapati/MBERCINDER)

---

## Abstract

We present **MBERCinder**, a dual-Hamiltonian, explicit-solvent relative binding free energy (RBFE) and 520 K replica-exchange solute-tempering (`HREX+REST2`) computational chemistry pipeline built for the prospective OpenADMET / OMSF Alchemistry 2027 Antiviral Blind Challenge (`N = 54` 2-aminobenzimidazole inhibitors of DENV-2 NS2B-NS3 protease). Because prospective potency values in a blind challenge are unlabelled by design, we anchor methodological validity in three verifiable regimes: (i) **34 machine-checked algebraic theorems** kernel-verified with zero `sorry` placeholders in Lean 4.36.0 (`src/AlchemistryInvariants.lean`), (ii) **self-consistent statistical-mechanical diagnostics across 470 explicit-solvent simulations** (`262.591` cumulative GPU-hours over the merged 114-edge graph; `265.341 h` raw wall time across all artifacts), and (iii) **5-fold Bemis-Murcko scaffold-grouped cross-validation** on $N = 708$ public ChEMBL Flavivirus NS2B-NS3 records with zero InChIKey overlap against the blinded test set (max Morgan Tanimoto similarity `0.3833`).

The resulting 2-edge-connected perturbation network comprises `67` microstate nodes, `114` perturbation edges, `48` fundamental thermodynamic cycles, and **`0` unprotected cut-bridges**. All co-alchemical charge-changing transformations maintain exact periodic box neutrality (`max |Q_box| = 1.152e-14 e`), and analytical Shirts-Mobley-Chodera ($2007$) outer-shell dispersion tail corrections ($r > 0.85\text{ nm}$) and 35 GPU-evaluated $0^\circ/180^\circ$ anilide Boltzmann flips (`A_048` resolved at `91.37%` flipped state, $\Delta G_{\text{flip}} = -1.4517\text{ kcal/mol}$) are folded directly as state-function adjustments. Conversely, end-state `AIMNet2` (`wB97M-D3`) NNP-MM reweighting failed our strict Kish effective sample size ($\text{ESS} \ge 15.0$) and standard error ($\text{SE} \le 0.65\text{ kcal/mol}$) acceptance gates (`0 / 67` microstates accepted; complex $\text{ESS} = 1.00\text{–}5.26$) and was explicitly rejected to protect estimator variance.

---

## 1. Scope & Evidentiary Standards

To prevent mixing prospective hypotheses with verified evidence, every quantitative result reported in this manuscript is classified into one of four mutually distinct categories:

1. **Formal Kernel-Checked Proofs (Mathematics):** Algebraic identities and inequalities proved over any axiomatized ordered real field with exponential/logarithm maps in `src/AlchemistryInvariants.lean` (`Lean 4.36.0`).
2. **Prospective Molecular Simulation Diagnostics (Internal Physics):** Exact periodic neutrality, MBAR phase-space overlaps, replica-exchange acceptance probabilities, bidirectional hysteresis, inter-force-field discrepancy, and closed-loop Hess's Law residuals across the `470` completed OpenMM trajectories.
3. **Out-of-Scaffold Public Benchmark (Retrospective Empirical):** Five-fold Murcko-scaffold GroupKFold cross-validation metrics (`Ensemble_Top3` OOF Kendall's $\tau = 0.3907$, Spearman's $\rho = 0.5452$, Pearson $R^2 = 0.6066$, MAE $= 0.6254\text{ kcal/mol}$) measured strictly on public ChEMBL data prior to any similarity-gated blending (`Other / hybrid` track).
4. **Prospective Blind Predictions (`N = 54`):** Uncalibrated relative free-energy estimates anchored to a median gauge of $-9.0000\text{ kcal/mol}$ (shift-invariant under Kendall's $\tau$, Spearman's $\rho$, and Pearson $R^2$). **No prospective $\tau$, $\rho$, or MAE against blinded labels is claimed or extrapolated.**

---

## 2. Target Preparation & Micro-Chemical Ensemble Construction

### 2.1 Receptor Modeling (`src/pose_and_strain_engine.py`, `src/zika_water_hydration_audit.py`)

Starting from the crystallographic challenge structure (`data/datasets/alchemistry-2027-challenge_reference_complex.pdb`, $2.6\text{ \AA}$ resolution, NS2B cofactor Chain A residues `50–87` and NS3 protease domain Chain B residues `17–172`):

1. **Crystal-Packing Metal Removal:** Structural/packing $\text{Zn}^{2+}$ ions (nearest distance $26.26\text{ \AA}$ from the catalytic triad) were stripped to eliminate crystallization artifacts outside the active site.
2. **Loop Reconstruction:** Missing NS3 Chain B residues `28–32` were rebuilt via `PDBFixer` against UniProt `P29990`.
3. **Assay Protonation:** Ionizable receptor sidechains were assigned for the Enamine/Weizmann FRET assay conditions ($\text{pH } 8.50$, $298.15\text{ K}$, $I = 0.020\text{ M}$). Catalytic `His51` was locked in the neutral $\text{N}\delta 1$-protonated (`HID`) tautomeric state paired with `Asp75` and `Ser135`, yielding a net receptor charge of $-1.0\text{ e}$.
4. **Cross-Crystal Pocket Water Audit:** Structural $\text{C}\alpha$ alignment of DENV-2 NS3 against homologous flavivirus protease structures `3U1I` (`106` core $\text{C}\alpha$, RMSD $0.605\text{ \AA}$), `5YOD` (`83` core $\text{C}\alpha$, RMSD $0.519\text{ \AA}$), and `5ZMS` (`84` core $\text{C}\alpha$, RMSD $0.562\text{ \AA}$) identified `19` crystal waters within $6.0\text{ \AA}$ (`17` unique clusters) and `2` structural water sites conserved across $\ge 2$ crystal structures (`min_dist_to_a027 = 2.667 A` and `4.003 A`), which remained populated within $2.2\text{ \AA}$ across `51 / 67` and `46 / 67` audited MD cluster snapshots, respectively (`results/crystal_water_audit.json`).

### 2.2 Ligand Tautomers, Micro-$\text{p}K_a$ & Stereoisomers (`src/chemistry_pka_stereo.py`)

Each of the `54` congeneric 2-aminobenzimidazoles was resolved from `CXSMILES (CDD Compatible)` into an explicit microscopic chemical ensemble:

- **Core Placement & Tautomerism:** Conserved `CORE_19_SMARTS` scaffolds were aligned onto the crystallographic `A_027` reference coordinates (`0.000 A` heavy-atom core RMSD) with the canonical `N2-H` benzimidazole tautomer anchored toward `Phe130:O`, followed by coordinate-constrained `ETKDGv3` conformer generation and dielectric-screened ($\varepsilon = 75.4$) `MMFF94s` pocket refinement.
- **Wyman-Tanford Microstate Enumeration:** Micro-$\text{p}K_a$ values at $\text{pH } 8.50$ ($I = 0.020\text{ M}$) were calibrated against IUPAC/Perrin reference values and Morgenthaler $\beta$-fluoroamine inductive attenuations, enumerating competing $+1$ and $+2$ protonation states (extended with `7` induced-fit $+2$ nodes across `14` $\Delta q = 0$ edges).
- **Racemic Stereoisomers:** Compounds annotated with `STEREO_AND` (`A_022`, `A_041`, `A_053`) were decomposed into explicit $(R)$ and $(S)$ enantiomer pairs connected by internal inversion edges and combined at equal $0.50:0.50$ thermodynamic population weights.

### 2.3 Dual $0^\circ / 180^\circ$ Anilide Rotamer Audit (`src/dual_pose_anilide_audit.py`)

Symmetric/pseudosymmetric terminal anilide substituents can kinetically trap single-pose simulations behind $\sim 5\text{–}10\text{ kcal/mol}$ steric/amide barriers. All `35` eligible compounds (`results/dual_pose_audit.json`) underwent explicit GPU thermodynamic integration between `pose 0` ($0^\circ$) and `pose 1` ($180^\circ$), combined via exact canonical partition summation:

$$\Delta G_{\text{flip}} = -RT \ln \left(1 + \exp\left(-\frac{\Delta G_{0 \to 1}}{RT}\right)\right) \le 0$$

Whereas most substituents preferred the aligned crystallographic conformer, `A_048` (`A_048_achiral_q2_s11_s21_c0`) favored the $180^\circ$-flipped orientation (`p_pose1_boltzmann = 0.9137`, $\Delta G_{0 \to 1} = -1.3982 \pm 0.5103\text{ kcal/mol}$, `min_overlap_cplx = 0.1639`), contributing a stabilization correction of $\Delta G_{\text{flip}} = -1.4517\text{ kcal/mol}$.

---

## 3. Dual-Hamiltonian Alchemical Physics Engine

All molecular dynamics and free-energy evaluations were executed using `OpenMM 8.6.1` (`NVIDIA GeForce RTX 4050 Laptop GPU` CUDA mixed precision with FP64 accumulation + `AMD Radeon 880M` OpenCL mixed precision) and parameterized via `OpenFF Interchange 0.5.5` and `OpenFF NAGL` (`AM1-BCC 1.0.0`).

### 3.1 Orthogonal Hamiltonians ($H_1$ vs. $H_2$)

To suppress single-force-field bias in peptide loop solvation and heterocyclic electrostatics, edges were evaluated across two independent thermodynamic parameterizations:

- **Hamiltonian $H_1$:** `Amber ff14SB` (protein) + `TIP3P-FB` (water, `4.0 fs` hydrogen mass repartitioning) + `OpenFF Sage 2.2.1` (`openff-2.2.1.offxml`) + `NAGL AM1-BCC`.
- **Hamiltonian $H_2$:** `Amber ff19SB` (CMAP-corrected backbone) + 4-point `OPC` (water, `2.5 fs` HMR) + `OpenFF Sage 2.3.0` (`openff-2.3.0.offxml`) + `NAGL AM1-BCC`.

### 3.2 Hybrid Topology, Soft-Core Schedule & Exact Charge Neutrality

- **Core/Unique Mapping (`src/explicit_rbfe_cuda_engine.py`):** Hybrid topologies preserved shared heavy atoms and up to $\min(n_{\text{HA}}, n_{\text{HB}})$ nearest shared hydrogens identically coupled across states, while separating R/S chiral inversion centres onto dedicated mirror edges (`RBFE_043`, `RBFE_076`, `RBFE_090`, plus $H_2$/HREX counterparts).
- **3-Stage Protocol:** Stage 1 linear electrostatic decharging ($\lambda_{\text{elec}}$) $\to$ Stage 2 Beutler soft-core Lennard-Jones ($\alpha_{\text{LJ}} = 0.5$) $\to$ Stage 3 linear recharging in periodic dodecahedral complex and cubic solvent boxes ($0.85\text{ nm}$ PME cutoff, $0.020\text{ M}$ NaCl, `LangevinMiddleIntegrator` at $298.15\text{ K}$, `MonteCarloBarostat` at $1\text{ bar}$).
- **Co-Alchemical $\text{Cl}^-$ Counterion Coupling (`P9`):** Across `11` $+2 \to +1$ bridge transformations, a distant restrained $\text{Cl}^-$ ion ($-1 \to 0\text{ e}$ on Stage 1 with constant LJ sphere) maintained exact neutrality at every $\lambda$ window:
  $$\max_{\text{470 runs}, \lambda \in [0,1]} |Q_{\text{box}}(\lambda)| = 1.1523 \times 10^{-14}\text{ e}$$
- **520 K HREX + REST2 Tempering (`src/hrex_rest2_gpu_engine.py`):** `94` trajectory runs (`66` unique graph edges) deployed Hamiltonian replica exchange with solute tempering up to $T_{\max} = 520\text{ K}$ (torsion/nonbonded scaling via $\sqrt{T_0 / T_k}$), achieving a median adjacent-replica exchange acceptance rate of `0.3597` (`min = 0.1496`, `max = 0.5866`).
- **MBAR Free Energy Estimator (`src/gpu_mbar_mle.py`):** Double-precision (`float64`) Newton-Raphson / L-BFGS MBAR with Chodera statistical inefficiency ($g_t$) subsampling and GPU acceleration (with `ALCHEM_NO_CUPY=1` fallback verification).

### 3.3 Campaign Telemetry Across 470 Simulations

| Execution Wave / Directory | Runs | Wall Time (h) | Role in Network |
|---|---:|---:|---|
| `rbfe_edges` ($H_1$ forward) | `90` | `19.85` | Primary $+1$/$+2$ edge backbone |
| `rbfe_edges_rep2` | `3` | `22.77` | Extended replicate resampling |
| `rbfe_wave2_reverse` ($H_1$ $B \to A$) | `104` | `51.46` | Bidirectional hysteresis audit |
| `rbfe_induced_q2` | `14` | `4.94` | Induced-fit $+2$ ($\Delta q = 0$) nodes |
| `rbfe_bridge_closures` | `10` | `3.46` | 2-edge-connectivity bridge closures |
| `rbfe_wave3_ff19sb_opc` ($H_2$) | `155` | `138.85` | Orthogonal `ff19SB+OPC+Sage2.3.0` |
| `rbfe_hrex_rest2` ($520\text{ K}$) | `94` | `24.02` | Solute-tempered torsion/water sampling |
| **Raw Artifact Total** | **`470`** | **`265.341`** | Merged graph total: **`262.591` GPU-h** |

Per-edge `ddg_bind_se_kcal` across the `470` raw records spanned `0.0327–2.4477 kcal/mol` (median `0.3561 kcal/mol`, mean `0.5214 kcal/mol`).

---

## 4. Network Inference, Analytical Corrections & Gated Rejections

### 4.1 Graph Topology & Birge-Calibrated Laplacian MLE (`src/finalize_rbfe_submissions.py`)

Projecting all multi-wave replicates via inverse-variance empirical Bayes combination yields a **single-component, 2-edge-connected perturbation graph**:

- **Topology:** `67` microstate nodes, `114` microstate edges (`100` unique unordered compound-level pairs in `results/edges_rbfe_network.csv`), `48` fundamental cycles, **`0` cut-bridges**, `0` self-edges.
- **Weighted Least-Squares MLE:** Solved via Moore-Penrose pseudoinverse on the Fisher-information graph Laplacian $L x = b$ ($w_e = \max(\sigma_e, 0.08)^{-2}$):
  - Edge Residual RMSE: **`1.1523 kcal/mol`**
  - Fundamental Cycle Closure RMSE (`48` cycles): **`2.9032 kcal/mol`**
  - Fundamental Cycle Closure MAE (`48` cycles): **`2.0357 kcal/mol`** (max single cycle residual `9.5829 kcal/mol`)
  - Reduced $\chi^2 / \nu$ ($\nu = 114 - 66 = 48$): **`3.8241`** $\implies$ **Birge inflation factor $b_{\text{Birge}} = \sqrt{3.8241} = 1.9555$**
  - Maximum bidirectional hysteresis ($H_1$ $A \to B$ vs $B \to A$): `11.0893 kcal/mol` (automatically damped by replicate variance)
  - Maximum inter-force-field discrepancy ($H_1$ vs $H_2$): `7.7249 kcal/mol`

### 4.2 Analytical Shirts-Mobley-Chodera ($2007$) Dispersion Tail Correction

Because periodic truncation at $r_{\text{cut}} = 0.85\text{ nm}$ neglects attractive $r^{-6}$ dispersion interactions beyond the cutoff differently in protein complex vs. bulk water (`rho_water = 33.367 nm^-3`, `TIP3P-FB` $\sigma_{\text{OW}} = 0.317796\text{ nm}$, $\varepsilon_{\text{OW}} = 0.652144\text{ kJ/mol}$), an analytical outer-shell dispersion tail integration ($r \in [0.85, 2.00]\text{ nm}$) was evaluated as a strict state function at all `67` microstate nodes (`results/lrc_dispersion_corrections.json`):

- Raw $\Delta G_{\text{LRC}}$: min `-1.8794`, median `-1.6384`, max `-1.3618 kcal/mol` (`std = 0.1147 kcal/mol`).
- Centered relative dispersion span across the congeneric size gradient (`46–60` ligand atoms): **`0.5176 kcal/mol`** (all `67/67` microstates corrected).

### 4.3 Rocklin Finite-Size PME Audit vs. Co-Alchemical Neutrality

To verify that charge-changing perturbations introduced zero residual finite-size Ewald artifacts, analytical Rocklin periodic-image shifts $\Delta G_{\text{NET}} = -\xi_{\text{EW}}\Delta(q^2)/(2\varepsilon_0\varepsilon_s L)$ ($\Delta(q^2) = -3.0$ for $+2 \to +1$ edges) were evaluated across all `114` edges (`results/finite_size_pme_corrections.json`): exact magnitude `-0.25106 kcal/mol` isolated to the `11` `+2 -> +1` bridges (`0.00000 kcal/mol` elsewhere), bounded cleanly within the cycle-closed co-alchemical $\text{Cl}^-$ framework.

### 4.4 Explicit Negative Control: Rejection of Unconverged End-State NNP Reweighting & Overlap Reporting

Scientific integrity requires documenting failed or gated components rather than hiding or forcing them into predictions:

1. **AIMNet2 (`wB97M-D3`) End-State Reweighting (`src/nnp_mm_aimnet2_engine.py`, `results/nnp_aimnet2_corrections.json`):** A 4-member `AIMNet2` NNP ensemble evaluated `67` microstates (`153`-atom QM/cluster region on `RTX 4050`, mean `34.41 ms/eval`), measuring mean epistemic spread `2.3411 kcal/mol`. However, single-step MM $\to$ NNP reweighting exhibited severe phase-space mismatch: complex-leg Kish $\text{ESS} \in [1.00, 1.27]$ and polarization $\text{ESS} \le 5.26$ failed our pre-registered gate ($\text{ESS} \ge 15.0$, $\text{SE} \le 0.65\text{ kcal/mol}$). **Result: `0 / 67` microstates accepted (`applied_weight = 0.0`).**
2. **Low-Overlap Alchemical Legs (`P11` Audit):** Out of `114` merged edges, `106 / 114` (`93.0%`) in complex and `110 / 114` (`96.5%`) in solvent met $O[k, k+1] \ge 0.05$ (median complex `0.1326`, median solvent `0.1434`). Exactly `8` complex legs (`Q2EXT_008` `0.0093`, `RBFE_090` `0.0126`, `RBFE_076` `0.0127`, `Q2EXT_007` `0.0243`, `RBFE_043` `0.0352`, `Q2EXT_001` `0.0404`, `Q2EXT_002` `0.0437`, `RBFE_007` `0.0482`) and `4` solvent legs fell below `0.05`. Rather than discarding edges and fracturing cycles, their elevated MBAR standard errors (`0.57–2.80 kcal/mol`, $1.6\text{–}7.9\times$ the median edge SE) automatically downweight them ($w_e \propto \sigma_e^{-2}$) inside the Laplacian MLE and propagate transparently into compound uncertainties.

---

## 5. Machine-Checked Lean 4 Formal Proofs & Runtime Invariants (`P1–P14`)

Core thermodynamic laws governing ensemble combination, racemic entropy, neutralization, Hess's Law, and estimator gauge invariance were formalized in **Lean 4.36.0** with **zero external library dependencies (no `Mathlib`)**, parameterized over an arbitrary ordered real field `RealField R` equipped with monotonic `exp`/`log` axioms (`src/AlchemistryInvariants.lean`, SHA-256 `b4f0f15d67f4ec4bb25f3a8a7e6ef09f823aa590a856d2dce11c03f930229599`). Execution against the native compiler binary (`lean.exe src/AlchemistryInvariants.lean`) exited cleanly with **code `0`**, **zero warnings**, **`0` `sorry`**, and **`0` `sorryAx`**.

### 5.1 Complete Lean 4 Theorem Registry (`34` Kernel-Checked Theorems)

- **Foundational Ordered-Field & Partition Lemmas (`21` theorems):** `ofNat_one`, `ofNat_two`, `sub_self`, `sub_zero`, `add_le_add`, `sub_le_sub_left`, `nonneg_add`, `zero_le_sub_of_le`, `sub_nonpos_of_le`, `neg_sub`, `mul_nonneg`, `listMin_le_head`, `listMin_le_mem`, `listMin_mem`, `partZShift_nonneg`, `partZ_nonneg`, `partZShift_ge_one_of_mem`, `partZShift_le_len`, `partZ_perm`, `add_four`, `walkDiffSum_telescope`.
- **Thermodynamic & Statistical-Mechanical Invariant Theorems (`13` named domain theorems):**

| Lean Theorem Identifier | Exact Formal Mathematical Statement | Axiom Dependency Audit |
|---|---|---|
| `P1_boltzmann_upper` | $\text{boltzmannCombine}(RT, e, xs) \le \min(e::xs)$ | Zero axioms (`[]`) |
| `P1_boltzmann_lower` | $\min(e::xs) - RT \ln |e::xs| \le \text{boltzmannCombine}(RT, e, xs)$ | Zero axioms (`[]`) |
| `P2_boltzmann_monotone` | $\text{boltzmannUnshifted}(RT, e_{\text{new}} :: xs) \le \text{boltzmannUnshifted}(RT, xs)$ | Zero axioms (`[]`) |
| `P4_racemate_identity` | $\Delta G_{\text{rac}} = -RT \ln\!\left(\tfrac{1}{2} e^{-\Delta G_R/RT} + \tfrac{1}{2} e^{-\Delta G_S/RT}\right)$ | Zero axioms (`[]`) |
| `P3_racemate_lower` | $\min(\Delta G_R, \Delta G_S) \le \Delta G_{\text{rac}}$ | Zero axioms (`[]`) |
| `P3_racemate_upper` | $\Delta G_{\text{rac}} \le \min(\Delta G_R, \Delta G_S) + RT \ln 2$ | Zero axioms (`[]`) |
| `P5_permutation_invariant` | $\text{ListPerm } l_1\ l_2 \implies \text{boltzmannUnshifted}(l_1) = \text{boltzmannUnshifted}(l_2)$ | Zero axioms (`[]`) |
| `P9_charge_conservation_exact` | $q_{\text{prot}}+q_{\text{bg}}=0 \land q_{\text{lig}}+q_{\text{Cl}}=0 \implies Q_{\text{box}}(\lambda) = 0$ | Zero axioms (`[]`) |
| `P12_abfe_cycle_reconstruct` | $(\Delta G_{\text{solv}}-\Delta G_{\text{cplx}}) + (\Delta G_{\text{restr,in}}-\Delta G_{\text{restr,on}}) + \Delta G_{\text{cplx}}+\Delta G_{\text{restr,on}} = \Delta G_{\text{solv}}+\Delta G_{\text{restr,in}}$ | Zero axioms (`[]`) |
| `P14_hess_law_cycle_closure` | $\text{walkDiffSum}(\phi, v_0, \text{mid} \mathbin{+\!\!+} [v_0]) = 0$ | Core `propext` only |
| `dual_pose_boltzmann_nonpositive` | $-RT \ln(1 + e^{-\Delta G_{01}/RT}) \le 0$ | Zero axioms (`[]`) |
| `mle_gauge_invariance` | $(\phi(v)+c) - (\phi(u)+c) = \phi(v) - \phi(u)$ | Zero axioms (`[]`) |
| `ddg_pairwise_antisymmetry` | $\phi(v)-\phi(u) = -(\phi(u)-\phi(v))$ | Zero axioms (`[]`) |

> Note on `P3`/`P4`: For an equimolar ($50{:}50$) racemate, $\frac{1}{2}(e^{-\Delta G_R/RT} + e^{-\Delta G_S/RT}) \le e^{-\min(\Delta G_R,\Delta G_S)/RT}$, so $-RT \ln Z_{\text{rac}}$ strictly satisfies $\min(\Delta G_R,\Delta G_S) \le \Delta G_{\text{rac}} \le \min(\Delta G_R,\Delta G_S) + RT\ln 2$ (equal affinity yields a $+RT\ln 2$ concentration-dilution free-energy penalty relative to the active enantiomer; when only one enantiomer binds tightly, $\Delta G_{\text{rac}} \approx \min(\Delta G_R, \Delta G_S) + RT \ln 2 \approx +0.4107\text{ kcal/mol}$).

### 5.2 Runtime Property & Submission Invariants (`src/formal_invariants.py`, `P1–P14`)

- `P1 / P2 / P5`: `5,000` randomized trials each $\to$ **`0` failures**.
- `P3 / P4`: `5,000` randomized trials each $\to$ **`0` failures**.
- `P6` (Microstate aqueous weights sum to $[0.95, 1.0]$ per enantiomer): **`0` violations** across all `54` compounds.
- `P7` (Schema integrity for `submission_rbfe_relative_cuda.csv` and `submission_rbfe_hybrid_qsar.csv`: exact 4 columns, 54 rows, byte-identical `Molecule_Name`/`CXSMILES`, finite values, $\sigma \ge 0$): **`0` errors**.
- `P8` (Enantiomer pairs `A_001`/`A_010` and `A_017`/`A_038` match identically on achiral descriptors and differ in $\{R, S\}$): **`0` errors**.
- `P9`: `max |Q_box| = 1.1523e-14 e` ($< 10^{-5}\text{ e}$).
- `P13` (O(3) achiral solvent parity across `5` $R \to S$ edges): $\max |\Delta G_{\text{solv}}(R \to S)| = 0.0000\text{ kcal/mol}$.
- `P14` (Compound network CSV `edges_rbfe_network.csv`: `100` edges, `54` compounds, `1` component, `0` self-edges, `0` duplicates): **`True` (`0` errors)**.

---

## 6. Out-of-Scaffold Public SAR Validation & Hybrid Consensus (`Other / hybrid` Track)

To build a strictly physics-dominant hybrid estimator for the secondary `Other / hybrid` submission track without leaking proprietary data:

1. **Dataset Curation (`data/chembl_flavivirus_ns2b_ns3_clean.csv`):** $N = 708$ public ChEMBL Flavivirus NS2B-NS3 biochemical records (`405` DENV-2). Exact InChIKey deduplication verified **`0` test-set overlap** against the `54` challenge molecules (`median` Morgan Tanimoto `0.2826`, `max` Tanimoto **`0.3833`**).
2. **5-Fold Bemis-Murcko Scaffold-Grouped Cross-Validation (`results/public_sar_cv.json`, `src/hybrid_delta_ml_engine.py`, `src/dml_neural_delta_ml.py`):**

| Model Architecture | OOF Kendall's $\tau$ | OOF Spearman's $\rho$ | OOF Pearson $R^2$ | OOF MAE (kcal/mol) |
|---|---:|---:|---:|---:|
| `RidgeCV` | `0.2738` | `0.3925` | `0.3677` | `0.7728` |
| `ElasticNetCV` | `0.2706` | `0.3887` | `0.3561` | `0.7795` |
| `RandomForest` | `0.3346` | `0.4756` | `0.4526` | `0.7019` |
| `CatBoost` | `0.3393` | `0.4766` | `0.5348` | `0.6702` |
| `XGBoost` | `0.3433` | `0.4857` | `0.5318` | `0.6692` |
| `DirectML_ResidualNet` (ONNX `DmlExecutionProvider`) | `0.3693` | `0.5185` | `0.5428` | `0.6781` |
| `LightGBM` | `0.3730` | `0.5292` | `0.5615` | `0.6596` |
| **`Ensemble_Top3`** (`0.40 LGBM + 0.30 CatBoost + 0.20 XGB + 0.10 RidgeCV`) | **`0.3907`** | **`0.5452`** | **`0.6066`** | **`0.6254`** |

Because max Tanimoto to the blinded series never exceeds `0.3833`, QSAR residuals are mean-centered around the blinded series mean and weighted by Tanimoto-gated mixing $w_{\text{qsar}} \in [0.05, 0.22]$, yielding **Kendall's $\tau = 0.9930$ ($\rho = 0.9996$)** agreement with pure explicit RBFE.

---

## 7. Prospective Results Summary & Reproducibility

### 7.1 Prediction Spectra & Stereochemical Discrimination (`N = 54`)

- **Primary Track (`results/submission_rbfe_relative_cuda.csv`):** Prediction range **`[-16.5429, -5.5332]` kcal/mol** (`SE` range `[0.3862, 2.0033]` kcal/mol, median gauge `-9.0000` kcal/mol).
- **Hybrid Track (`results/submission_rbfe_hybrid_qsar.csv`):** Prediction range **`[-16.5470, -5.5451]` kcal/mol** (`SE` range `[0.3562, 1.8575]` kcal/mol).
- **Prepared Complex Poses (`results/predicted_poses_54.zip`):** `54 / 54` full protonated protein-ligand PDB complexes matching exact blinded IDs with residue name `LIG`.
- **Top-Ranked Candidates:** `A_027` (`-16.5429 +/- 0.7196`), `A_035` (`-16.3712 +/- 0.7415`), `A_053` (`-15.4710 +/- 1.0829`), `A_048` (`-13.6396 +/- 0.9109`), `A_011` (`-13.5435 +/- 0.7347`).
- **Resolved Enantiomer Pairs (Chiral Pocket Discrimination):**
  - `A_001` $(R)$ `-7.4534 +/- 1.5832` vs. `A_010` $(S)$ `-5.7268 +/- 1.6437` ($\Delta\Delta G = +1.7266\text{ kcal/mol}$)
  - `A_017` $(R)$ `-8.2097 +/- 1.5951` vs. `A_038` $(S)$ `-6.0812 +/- 1.6254` ($\Delta\Delta G = +2.1285\text{ kcal/mol}$)
- **C6 Core Substituent Group Medians:** `6-H` (`n = 5`, median `-9.9136`), `6-Cl` (`n = 47`, median `-8.9970`), `6-F` (`n = 2`, median `-7.1974`).

![Perturbation Network Topology and Cycle Closures](results/fig1_rbfe_network_and_cycles.png)
![Ranked 54-Compound Potency Spectrum and C6 SAR](results/fig2_potency_predictions_and_sar.png)
![Phase-Space MBAR Overlap and Public ChEMBL 5-Fold Scaffold CV](results/fig3_mbar_overlap_and_hybrid_cv.png)

### 7.2 Reproducibility & Open-Source Attributions

All final CSV, Parquet, pose archive, verification summary, and formal Lean 4 proofs are reproducible from the repository:

```powershell
# 1. Verify Lean 4 formal proofs (zero sorry, zero custom axioms)
tools\elan\toolchains\leanprover--lean4---v4.36.tmp\bin\lean.exe src\AlchemistryInvariants.lean

# 2. Run runtime invariant suite P1-P8
.venv\Scripts\python.exe src\formal_invariants.py

# 3. Recompute final MLE, physical state-function adjustments, deliverables, and diagnostics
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
```

**Open-Source & Data Licenses:** `RDKit` (BSD-3-Clause), `OpenMM` (MIT/LGPL), `OpenFF Toolkit / Interchange / NAGL` (MIT), `PyMBAR` (MIT), `NetworkX / Scikit-Learn / NumPy / SciPy` (BSD), `LightGBM / XGBoost / CatBoost` (MIT / Apache-2.0), `ONNX Runtime` (MIT), `Lean 4` (Apache-2.0), and public ChEMBL bioactivity data (CC BY-SA).
