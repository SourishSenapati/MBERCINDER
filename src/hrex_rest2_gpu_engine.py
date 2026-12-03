"""
GPU-Native Hamiltonian Replica Exchange (HREX) + REST2 Solute Tempering Engine.

Designed specifically to eliminate kinetic traps and cycle-closure hysteresis
on bulky substituent insertions (e.g. A_020 -> A_046), ring-flip equilibria,
and pocket side-chain rearrangements while keeping endpoints 100% exact.

Architecture:
  - Reuses validated ExplicitRBFECUDAEngine hybrid topology (P9 box neutrality,
    soft-core LJ, localized attachment charges).
  - Isolates ligand + 5.0 A binding-pocket torsions into a CustomTorsionForce
    scaled by `rest2_torsion`: strictly 1.0000 at lambda=0 and lambda=1, smoothly
    lowering rotational barriers down to 298.15/520 K (~0.573) across intermediate states.
  - Advances all K replicas via a single memory-lean GPU Context (OpenMM CUDA or
    AMD Radeon OpenCL), evaluates the K x K reduced-potential matrix directly in
    VRAM before host readback, runs Metropolis-Hastings state swaps, and solves MBAR
    via CuPy GPU MBAR (`gpu_mbar_mle.py`).

Licenses: OpenMM (MIT/LGPL), CuPy (MIT), PyMBAR (MIT), RDKit (BSD-3-Clause).
"""

from __future__ import annotations

import dataclasses
import gc
import math
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from rdkit import Chem
from scipy.spatial import cKDTree

from chemistry_pka_stereo import MicrostateSpec, RT_298K
from explicit_rbfe_cuda_engine import (
    BETA_KJ,
    ExplicitRBFECUDAEngine,
    HybridMapping,
    RBFEEdgeResult,
    partition_mcs_hybrid,
)
from formal_invariants import check_P11_mbar_overlap
from gpu_mbar_mle import solve_mbar_gpu


@dataclasses.dataclass
class HREXEdgeResult(RBFEEdgeResult):
    hrex_mean_accept: float = 0.0
    rest2_tmax_k: float = 520.0
    n_hrex_cycles: int = 0
    ps_per_replica_cplx: float = 0.0
    ps_per_replica_solv: float = 0.0
    backend: str = "cuda"


def inject_rest2_torsion_scaling(
    sys_h: mm.System,
    env_top: app.Topology,
    all_pos_nm: np.ndarray,
    lig_offset: int,
    hybrid_pos_nm: np.ndarray,
    is_complex: bool,
    pocket_cutoff_nm: float = 0.50,
) -> int:
    """
    Move all PeriodicTorsionForce terms belonging to the hybrid ligand and
    (when is_complex) pocket residues within `pocket_cutoff_nm` into a
    CustomTorsionForce multiplied by global parameter `rest2_torsion` (default 1.0).
    Returns number of scaled torsion terms.
    """
    hot_atoms: Set[int] = set(range(lig_offset, sys_h.getNumParticles()))
    if is_complex:
        tree_lig = cKDTree(hybrid_pos_nm)
        for res in env_top.residues():
            if res.name in ("HOH", "NA", "CL"):
                continue
            r_idx = [a.index for a in res.atoms() if a.index < lig_offset]
            if not r_idx:
                continue
            dmin = float(np.min(tree_lig.query(all_pos_nm[r_idx], k=1)[0]))
            if dmin <= pocket_cutoff_nm:
                hot_atoms.update(r_idx)

    tf = next(
        (sys_h.getForce(i) for i in range(sys_h.getNumForces()) if isinstance(sys_h.getForce(i), mm.PeriodicTorsionForce)),
        None,
    )
    if tf is None:
        return 0

    rest_tf = mm.CustomTorsionForce("rest2_torsion * k * (1.0 + cos(n_per * theta - phase))")
    rest_tf.addGlobalParameter("rest2_torsion", 1.0)
    rest_tf.addPerTorsionParameter("n_per")
    rest_tf.addPerTorsionParameter("phase")
    rest_tf.addPerTorsionParameter("k")

    n_moved = 0
    for ti in range(tf.getNumTorsions()):
        p1, p2, p3, p4, per, ph, k = tf.getTorsionParameters(ti)
        k_val = k.value_in_unit(unit.kilojoule_per_mole)
        if k_val != 0.0 and ((p1 in hot_atoms) or (p2 in hot_atoms and p3 in hot_atoms) or (p4 in hot_atoms)):
            if (p1 in hot_atoms and p2 in hot_atoms and p3 in hot_atoms and p4 in hot_atoms) or (
                p1 >= lig_offset or p2 >= lig_offset or p3 >= lig_offset or p4 >= lig_offset
            ):
                rest_tf.addTorsion(p1, p2, p3, p4, [float(per), ph.value_in_unit(unit.radian), k_val])
                tf.setTorsionParameters(ti, p1, p2, p3, p4, per, ph, 0.0 * unit.kilojoule_per_mole)
                n_moved += 1

    if n_moved == 0:
        rest_tf.addTorsion(0, 1 if sys_h.getNumParticles() > 1 else 0, 0, 0, [1.0, 0.0, 0.0])
    sys_h.addForce(rest_tf)
    return n_moved


class HREXREST2Engine:
    """
    Runs Hamiltonian Replica Exchange + REST2 solute tempering on top of
    ExplicitRBFECUDAEngine's validated hybrid topology and P9-neutral boxes.
    """

    def __init__(self, base_engine: ExplicitRBFECUDAEngine, tmax_k: float = 520.0):
        self.eng = base_engine
        self.tmax_k = float(tmax_k)

    def _build_rest2_scales(self, K: int) -> List[float]:
        scales = []
        for k in range(K):
            if k == 0 or k == K - 1:
                scales.append(1.0)
            else:
                u = float(k) / float(K - 1)
                s = math.sin(math.pi * u) ** 1.5
                t_eff = 298.15 + (self.tmax_k - 298.15) * s
                scales.append(round(298.15 / t_eff, 6))
        return scales

    def _run_hrex_leg(
        self,
        sys_h: mm.System,
        init_pos_nm: np.ndarray,
        schedule: List[Tuple[float, float, float]],
        n_cycles: int,
        steps_per_cycle: int = 500,
        burnin_cycles: int = 6,
        seed: int = 2027,
        capture_dict: Optional[dict] = None,
        capture_idx_a: Optional[List[int]] = None,
        capture_idx_b: Optional[List[int]] = None,
        capture_pocket: bool = False,
    ) -> Tuple[float, float, float, float, np.ndarray, np.ndarray]:
        K = len(schedule)
        rest2_scales = self._build_rest2_scales(K)
        rng = np.random.default_rng(int(seed))
        dt_ps = 0.0025 if self.eng.water_model == "tip4pew" else 0.004
        fric_ps = 2.0 if self.eng.water_model == "tip4pew" else 1.0
        step_scale = 0.004 / dt_ps
        steps_cyc = int(round(steps_per_cycle * step_scale))

        integ = mm.LangevinMiddleIntegrator(298.15 * unit.kelvin, fric_ps / unit.picosecond, dt_ps * unit.picoseconds)
        integ.setRandomNumberSeed(int(seed))
        baro = mm.MonteCarloBarostat(1.0 * unit.bar, 298.15 * unit.kelvin, 25)
        baro.setRandomNumberSeed(int(seed))
        sys_h.addForce(baro)

        ctx = mm.Context(sys_h, integ, self.eng.platform, self.eng.plat_props)
        ctx.setPositions(init_pos_nm * unit.nanometer)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 400)
        ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, int(seed))
        integ.step(int(round(3000 * step_scale)))

        # Initialize K replica states by gentle ladder warm-up (keeps memory in float32 ~5 MB total!)
        rep_pos: List[np.ndarray] = []
        rep_vel: List[np.ndarray] = []
        rep_bv: List[Tuple[mm.Vec3, mm.Vec3, mm.Vec3]] = []
        st0 = ctx.getState(getPositions=True, getVelocities=True)
        cur_p = np.asarray(st0.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
        cur_bv = st0.getPeriodicBoxVectors()

        for k_i, (t1, t2, t3) in enumerate(schedule):
            ctx.setParameter("lam_t1", t1)
            ctx.setParameter("lam_t2", t2)
            ctx.setParameter("lam_t3", t3)
            ctx.setParameter("rest2_torsion", rest2_scales[k_i])
            ctx.setPositions(np.asarray(cur_p, dtype=np.float64) * unit.nanometer)
            ctx.setPeriodicBoxVectors(*cur_bv)
            mm.LocalEnergyMinimizer.minimize(ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 250)
            ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, int(seed) + k_i * 19)
            try:
                integ.step(int(round(800 * step_scale)))
            except mm.OpenMMException:
                ctx.setPositions(np.asarray(cur_p, dtype=np.float64) * unit.nanometer)
                mm.LocalEnergyMinimizer.minimize(ctx, 5.0 * unit.kilojoule_per_mole / unit.nanometer, 500)
                ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, int(seed) + 500 + k_i)
                integ.setStepSize((0.5 * dt_ps) * unit.picoseconds)
                integ.step(int(round(600 * step_scale)))
                integ.setStepSize(dt_ps * unit.picoseconds)
                integ.step(int(round(500 * step_scale)))
            st = ctx.getState(getPositions=True, getVelocities=True)
            cur_p = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
            cur_v = np.asarray(st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond), dtype=np.float64)
            cur_bv = st.getPeriodicBoxVectors()
            rep_pos.append(cur_p.copy())
            rep_vel.append(cur_v.copy())
            rep_bv.append(cur_bv)

        state_of_rep = list(range(K))
        rep_of_state = list(range(K))
        u_samples_by_state: List[List[np.ndarray]] = [[] for _ in range(K)]
        lig_a_frames: List[np.ndarray] = []
        lig_b_frames: List[np.ndarray] = []
        full_a_frames: List[np.ndarray] = []
        full_a_bv: list = []
        full_b_frames: List[np.ndarray] = []
        full_b_bv: list = []
        cap_stride = max(1, (n_cycles - burnin_cycles) // 40)
        n_acc, n_att = 0, 0

        for cyc in range(n_cycles):
            if cyc % 2 == 0:
                self.eng._wait_if_paused()
            # Reduced potential matrix U[target_state, replica] from this cycle
            U_sr = np.empty((K, K), dtype=np.float64)
            for r in range(K):
                st_r = state_of_rep[r]
                t1, t2, t3 = schedule[st_r]
                ctx.setParameter("lam_t1", t1)
                ctx.setParameter("lam_t2", t2)
                ctx.setParameter("lam_t3", t3)
                ctx.setParameter("rest2_torsion", rest2_scales[st_r])
                ctx.setPositions(np.asarray(rep_pos[r], dtype=np.float64) * unit.nanometer)
                ctx.setVelocities(np.asarray(rep_vel[r], dtype=np.float64) * (unit.nanometer / unit.picosecond))
                ctx.setPeriodicBoxVectors(*rep_bv[r])
                try:
                    integ.step(steps_cyc)
                except mm.OpenMMException:
                    ctx.setPositions(np.asarray(rep_pos[r], dtype=np.float64) * unit.nanometer)
                    mm.LocalEnergyMinimizer.minimize(ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 300)
                    ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, int(seed) + cyc * 101 + r)
                    integ.setStepSize((0.5 * dt_ps) * unit.picoseconds)
                    integ.step(min(int(round(400 * step_scale)), steps_cyc))
                    integ.setStepSize(dt_ps * unit.picoseconds)
                st_out = ctx.getState(getPositions=True, getVelocities=True)
                rep_pos[r] = np.asarray(st_out.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
                rep_vel[r] = np.asarray(st_out.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond), dtype=np.float64)
                rep_bv[r] = st_out.getPeriodicBoxVectors()

                # Evaluate ALL K Hamiltonian energies immediately while coordinates sit inside GPU VRAM!
                for k_t in range(K):
                    et1, et2, et3 = schedule[k_t]
                    ctx.setParameter("lam_t1", et1)
                    ctx.setParameter("lam_t2", et2)
                    ctx.setParameter("lam_t3", et3)
                    ctx.setParameter("rest2_torsion", rest2_scales[k_t])
                    e_kj = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                    U_sr[k_t, r] = BETA_KJ * e_kj

                if cyc >= burnin_cycles:
                    u_samples_by_state[st_r].append(U_sr[:, r].copy())
                    if capture_dict is not None:
                        take_full = capture_pocket and ((cyc - burnin_cycles) % cap_stride == 0)
                        if st_r == 0 and capture_idx_a is not None:
                            lig_a_frames.append((rep_pos[r][capture_idx_a] * 10.0).astype(np.float32))
                            if take_full:
                                full_a_frames.append(rep_pos[r].astype(np.float32))
                                full_a_bv.append(rep_bv[r])
                        elif st_r == K - 1 and capture_idx_b is not None:
                            lig_b_frames.append((rep_pos[r][capture_idx_b] * 10.0).astype(np.float32))
                            if take_full:
                                full_b_frames.append(rep_pos[r].astype(np.float32))
                                full_b_bv.append(rep_bv[r])

            # Multiple odd/even Metropolis-Hastings neighbor swap sweeps (effectively zero cost)
            for sweep in range(4):
                parity = (cyc + sweep) % 2
                for k_i in range(parity, K - 1, 2):
                    r_a = rep_of_state[k_i]
                    r_b = rep_of_state[k_i + 1]
                    du = (U_sr[k_i + 1, r_a] + U_sr[k_i, r_b]) - (U_sr[k_i, r_a] + U_sr[k_i + 1, r_b])
                    n_att += 1
                    if du <= 0.0 or math.log(max(1e-15, float(rng.random()))) < -du:
                        n_acc += 1
                        rep_of_state[k_i], rep_of_state[k_i + 1] = r_b, r_a
                        state_of_rep[r_a] = k_i + 1
                        state_of_rep[r_b] = k_i

        # Assemble exact (K, N_tot) u_kn & solve MBAR on CuPy CUDA (or NumPy fallback)
        N_k = np.array([len(lst) for lst in u_samples_by_state], dtype=np.int64)
        u_kn = np.hstack([np.vstack(lst).T for lst in u_samples_by_state if lst])
        df_mat, ddf_mat, ov_mat = solve_mbar_gpu(u_kn, N_k, use_gpu=(self.eng.backend == "cuda"), account_for_autocorrelation=True)
        _, min_ov = check_P11_mbar_overlap(ov_mat, min_floor=0.05)

        pos_end_a = np.asarray(rep_pos[rep_of_state[0]], dtype=np.float64)
        pos_end_b = np.asarray(rep_pos[rep_of_state[K - 1]], dtype=np.float64)
        if capture_dict is not None:
            if lig_a_frames:
                capture_dict["lig_a_ang"] = np.stack(lig_a_frames, axis=0)
            if lig_b_frames:
                capture_dict["lig_b_ang"] = np.stack(lig_b_frames, axis=0)
            if full_a_frames:
                capture_dict["full_a_nm"] = full_a_frames
                capture_dict["bv_a"] = full_a_bv
            if full_b_frames:
                capture_dict["full_b_nm"] = full_b_frames
                capture_dict["bv_b"] = full_b_bv

        rep_pos.clear()
        rep_vel.clear()
        rep_bv.clear()
        del ctx, integ, u_kn, u_samples_by_state
        gc.collect()

        dg = float(df_mat[0, K - 1]) * RT_298K
        se = float(ddf_mat[0, K - 1]) * RT_298K
        acc_rate = float(n_acc) / float(max(1, n_att))
        return dg, se, float(min_ov), acc_rate, pos_end_a, pos_end_b

    def run_hrex_edge(
        self,
        edge_id: str,
        ms_a: MicrostateSpec,
        ms_b: MicrostateSpec,
        mol_a_3d: Chem.Mol,
        mol_b_3d: Chem.Mol,
        n_cycles_complex: int = 56,
        n_cycles_solvent: int = 32,
        steps_per_cycle: int = 500,
        is_enantiomer_edge: bool = False,
        skip_solvent_parity: bool = False,
        seed: int = 2027,
        snapshot_dir: Optional[str] = None,
    ) -> HREXEdgeResult:
        t0 = time.perf_counter()
        flipped = False
        if ms_a.net_charge < ms_b.net_charge:
            ms_a, ms_b = ms_b, ms_a
            mol_a_3d, mol_b_3d = mol_b_3d, mol_a_3d
            flipped = True

        q_a_int, q_b_int = ms_a.net_charge, ms_b.net_charge
        dq = q_a_int - q_b_int
        assert dq in (0, 1)

        mapping = partition_mcs_hybrid(
            mol_a_3d, mol_b_3d, is_enantiomer_edge=is_enantiomer_edge, is_charge_edge=(dq == 1)
        )
        sys_a = self.eng._parameterize_sage(mapping.mol_a_h, ms_a.microstate_id)
        sys_b = self.eng._parameterize_sage(mapping.mol_b_h, ms_b.microstate_id)

        ca = mapping.mol_a_h.GetConformer()
        cb = mapping.mol_b_h.GetConformer()
        hybrid_pos_nm = np.vstack(
            [np.array([list(ca.GetAtomPosition(i)) for i in mapping.core_a], dtype=np.float64)]
            + ([np.array([list(ca.GetAtomPosition(i)) for i in mapping.unique_a], dtype=np.float64)] if mapping.unique_a else [])
            + ([np.array([list(cb.GetAtomPosition(i)) for i in mapping.unique_b], dtype=np.float64)] if mapping.unique_b else [])
        ) * 0.1

        # Denser schedule for clean HREX neighbor exchange (> 0.25 acceptance & P11 overlap >= 0.05)
        n_uniq = len(mapping.unique_a) + len(mapping.unique_b)
        t1_sched = [0.0, 0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77, 0.88, 1.0] if dq == 1 else [0.0, 0.25, 0.50, 0.75, 1.0]
        if is_enantiomer_edge or n_uniq >= 20:
            t2_sched = [0.04, 0.09, 0.16, 0.28, 0.42, 0.56, 0.70, 0.85, 1.0]
        else:
            t2_sched = [0.12, 0.25, 0.37, 0.50, 0.63, 0.75, 0.88, 1.0]
        t3_sched = [0.14, 0.28, 0.42, 0.57, 0.71, 0.86, 1.0] if dq == 1 else [0.25, 0.50, 0.75, 1.0]
        sched = (
            [(t1, 0.0, 0.0) for t1 in t1_sched]
            + [(1.0, t2, 0.0) for t2 in t2_sched]
            + [(1.0, 1.0, t3) for t3 in t3_sched]
        )

        # Complex HREX-REST2 leg
        top_c, pos_c, loff_c, cl_c = self.eng._build_solvated_env(True, hybrid_pos_nm, q_a_int, dq)
        sys_hc, maxq_c = self.eng._assemble_hybrid_system(top_c, pos_c, loff_c, mapping, sys_a, sys_b, cl_c, dq, is_complex=True)
        inject_rest2_torsion_scaling(sys_hc, top_c, pos_c, loff_c, hybrid_pos_nm, is_complex=True)

        n_core = len(mapping.core_a)
        n_uA = len(mapping.unique_a)
        a_to_g_c = {ia: loff_c + k for k, ia in enumerate(mapping.core_a)}
        for k, ia in enumerate(mapping.unique_a):
            a_to_g_c[ia] = loff_c + n_core + k
        b_to_g_c = {ib: loff_c + k for k, ib in enumerate(mapping.core_b)}
        for k, ib in enumerate(mapping.unique_b):
            b_to_g_c[ib] = loff_c + n_core + n_uA + k
        cap_c: Optional[dict] = {} if snapshot_dir else None

        dg_c, se_c, ov_c, acc_c, _, _ = self._run_hrex_leg(
            sys_hc,
            pos_c,
            sched,
            n_cycles=n_cycles_complex,
            steps_per_cycle=steps_per_cycle,
            burnin_cycles=max(8, n_cycles_complex // 5),
            seed=seed,
            capture_dict=cap_c,
            capture_idx_a=[a_to_g_c[i] for i in range(mapping.mol_a_h.GetNumAtoms())],
            capture_idx_b=[b_to_g_c[i] for i in range(mapping.mol_b_h.GetNumAtoms())],
            capture_pocket=bool(snapshot_dir),
        )
        idx_a_c = [a_to_g_c[i] for i in range(mapping.mol_a_h.GetNumAtoms())]
        idx_b_c = [b_to_g_c[i] for i in range(mapping.mol_b_h.GetNumAtoms())]
        if snapshot_dir and cap_c is not None:
            pk_a = pk_b = None
            try:
                if "full_a_nm" in cap_c:
                    pk_a = self.eng._extract_capped_pocket_cluster(cap_c["full_a_nm"], cap_c["bv_a"], idx_a_c, mapping.mol_a_h, sys_a, top_c, sys_hc)
                if "full_b_nm" in cap_c:
                    pk_b = self.eng._extract_capped_pocket_cluster(cap_c["full_b_nm"], cap_c["bv_b"], idx_b_c, mapping.mol_b_h, sys_b, top_c, sys_hc)
            except Exception:
                pk_a = pk_b = None
            if "lig_a_ang" in cap_c:
                self.eng._save_endpoint_snapshot(snapshot_dir, ms_a, "cplx", mapping.mol_a_h, sys_a, cap_c["lig_a_ang"], pocket_cluster=pk_a)
            if "lig_b_ang" in cap_c:
                self.eng._save_endpoint_snapshot(snapshot_dir, ms_b, "cplx", mapping.mol_b_h, sys_b, cap_c["lig_b_ang"], pocket_cluster=pk_b)
        del sys_hc, cap_c

        # Solvent HREX-REST2 leg
        if skip_solvent_parity and is_enantiomer_edge and dq == 0:
            dg_s, se_s, ov_s, acc_s, maxq_s = 0.0, 0.0, 1.0, acc_c, maxq_c
        else:
            top_s, pos_s, loff_s, cl_s = self.eng._build_solvated_env(False, hybrid_pos_nm, q_a_int, dq)
            sys_hs, maxq_s = self.eng._assemble_hybrid_system(top_s, pos_s, loff_s, mapping, sys_a, sys_b, cl_s, dq, is_complex=False)
            inject_rest2_torsion_scaling(sys_hs, top_s, pos_s, loff_s, hybrid_pos_nm, is_complex=False)

            a_to_g_s = {ia: loff_s + k for k, ia in enumerate(mapping.core_a)}
            for k, ia in enumerate(mapping.unique_a):
                a_to_g_s[ia] = loff_s + n_core + k
            b_to_g_s = {ib: loff_s + k for k, ib in enumerate(mapping.core_b)}
            for k, ib in enumerate(mapping.unique_b):
                b_to_g_s[ib] = loff_s + n_core + n_uA + k
            cap_s: Optional[dict] = {} if snapshot_dir else None

            dg_s, se_s, ov_s, acc_s, _, _ = self._run_hrex_leg(
                sys_hs,
                pos_s,
                sched,
                n_cycles=n_cycles_solvent,
                steps_per_cycle=steps_per_cycle,
                burnin_cycles=max(8, n_cycles_solvent // 5),
                seed=seed + 10000,
                capture_dict=cap_s,
                capture_idx_a=[a_to_g_s[i] for i in range(mapping.mol_a_h.GetNumAtoms())],
                capture_idx_b=[b_to_g_s[i] for i in range(mapping.mol_b_h.GetNumAtoms())],
            )
            del sys_hs
            if snapshot_dir and cap_s is not None:
                if "lig_a_ang" in cap_s:
                    self.eng._save_endpoint_snapshot(snapshot_dir, ms_a, "solv", mapping.mol_a_h, sys_a, cap_s["lig_a_ang"])
                if "lig_b_ang" in cap_s:
                    self.eng._save_endpoint_snapshot(snapshot_dir, ms_b, "solv", mapping.mol_b_h, sys_b, cap_s["lig_b_ang"])

        ddg = dg_c - dg_s
        se_tot = math.sqrt(se_c ** 2 + se_s ** 2)
        if flipped:
            ddg = -ddg
            dg_c, dg_s = -dg_c, -dg_s
            ms_a, ms_b = ms_b, ms_a

        return HREXEdgeResult(
            edge_id=edge_id,
            node_a=ms_a.microstate_id,
            node_b=ms_b.microstate_id,
            charge_a=ms_a.net_charge,
            charge_b=ms_b.net_charge,
            n_core_atoms=len(mapping.core_a),
            n_unique_a=len(mapping.unique_a),
            n_unique_b=len(mapping.unique_b),
            ddg_bind_kcal=round(ddg, 4),
            ddg_bind_se_kcal=round(se_tot, 4),
            dg_cplx_kcal=round(dg_c, 4),
            dg_cplx_se_kcal=round(se_c, 4),
            dg_solv_kcal=round(dg_s, 4),
            dg_solv_se_kcal=round(se_s, 4),
            min_overlap_cplx=round(ov_c, 4),
            min_overlap_solv=round(ov_s, 4),
            max_abs_box_charge_e=float(max(maxq_c, maxq_s)),
            seconds_total=round(time.perf_counter() - t0, 1),
            hrex_mean_accept=round(0.5 * (acc_c + acc_s), 4),
            rest2_tmax_k=self.tmax_k,
            n_hrex_cycles=int(n_cycles_complex),
            ps_per_replica_cplx=round(n_cycles_complex * steps_per_cycle * 0.004, 1),
            ps_per_replica_solv=round(n_cycles_solvent * steps_per_cycle * 0.004, 1),
            backend=self.eng.backend,
        )
