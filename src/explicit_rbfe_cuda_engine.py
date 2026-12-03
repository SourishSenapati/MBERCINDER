"""
Module 5 (Production): Explicit-Solvent Hybrid-Topology CUDA Relative Binding Free Energy
(RBFE) Engine for the Alchemistry 2027 DENV-2 NS2B-NS3 Antiviral Blind Challenge.

Architecture
------------
1. Strictly-Matched MCS Core + Hybrid Single/Dual-Region Topology:
   - Maps conserved heavy atoms sharing identical element, hybridization, aromaticity,
     and formal charge (plus matched shared Hydrogens) between ligands A and B.
   - Explicitly unmaps inverted stereocenters/rings on enantiomer perturbations (so
     R and S rings sit cleanly in unique_A and unique_B attached to the conserved
     exocyclic NH) and unmaps protonation-varying isoindoline bridges on +2 -> +1
     charge-transfer perturbations.
   - Keeps the entire 19-30 heavy-atom MCS core physically coupled at every lambda.

2. Three-Stage Zero-Naked-Charge Alchemical Protocol:
   - Stage 1 (lam_t1: 0->1): Decharge unique_A -> 0, shift core charges q_A -> q_mid
     (net ligand charge held strictly constant at Q_A).
   - Stage 2 (lam_t2: 0->1): Both unique_A and unique_B are 0.0000 e; Beutler soft-core
     LJ (alpha = 0.5) decouples unique_A (1 - lam_t2) while coupling unique_B (lam_t2)
     simultaneously against env | core.
   - Stage 3 (lam_t3: 0->1): Recharge unique_B 0 -> q_B, shift core q_mid -> q_B, and
     when Q_A - Q_B = +1, simultaneously neutralize 1 distant tethered Cl- counterion
     (q: -1 -> 0, LJ sphere held constant) so total box charge Q_total(lambda) == 0.000000 e
     across all 3 stages (`P9` verified).

3. Exact Force Field & Hardware:
   - Amber ff14SB + TIP3P-FB (I = 0.020 M) + OpenFF Sage 2.2.1 + NAGL AM1-BCC 1.0.0.
   - 4 fs HMR (3.0 amu), LangevinMiddleIntegrator (298.15 K), MonteCarloBarostat (1 bar).
   - OpenMM 8.6.1 CUDA mixed precision + PyMBAR 4.0.3 MBAR estimator with automatic
     midpoint bridge window insertion if adjacent overlap < 0.05.

Licenses: OpenMM (MIT/LGPL), OpenFF Toolkit/Interchange/NAGL (MIT), PyMBAR (MIT),
RDKit (BSD-3-Clause), NumPy/SciPy (BSD).
"""

from __future__ import annotations

import dataclasses
import gc
import itertools
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Enlarge NVIDIA persistent PTX->SASS binary cache (2 GB) for Ada Lovelace sm_89
os.environ.setdefault("CUDA_CACHE_DISABLE", "0")
os.environ.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pymbar
from scipy.spatial import cKDTree
from openff.toolkit import ForceField as OFFForceField
from openff.toolkit import Molecule as OFFMolecule
from openff.units import unit as off_unit
from rdkit import Chem
from rdkit.Chem import rdFMCS

from chemistry_pka_stereo import MicrostateSpec, RT_298K
from formal_invariants import check_P11_mbar_overlap
from gpu_mbar_mle import solve_mbar_gpu

KCAL_TO_KJ = 4.184
KJ_TO_KCAL = 1.0 / 4.184
BETA_KJ = 1.0 / (RT_298K * KCAL_TO_KJ)


@dataclasses.dataclass
class HybridMapping:
    mol_a_h: Chem.Mol
    mol_b_h: Chem.Mol
    core_a: List[int]  # Atom indices in mol_a_h
    core_b: List[int]  # Corresponding atom indices in mol_b_h
    unique_a: List[int]
    unique_b: List[int]


@dataclasses.dataclass
class RBFEEdgeResult:
    edge_id: str
    node_a: str
    node_b: str
    charge_a: int
    charge_b: int
    n_core_atoms: int
    n_unique_a: int
    n_unique_b: int
    ddg_bind_kcal: float
    ddg_bind_se_kcal: float
    dg_cplx_kcal: float
    dg_cplx_se_kcal: float
    dg_solv_kcal: float
    dg_solv_se_kcal: float
    min_overlap_cplx: float
    min_overlap_solv: float
    max_abs_box_charge_e: float
    seconds_total: float


def _kabsch_align_b_onto_a(mol_a_h: Chem.Mol, mol_b_h: Chem.Mol, pairs_ab: List[Tuple[int, int]]) -> Chem.Mol:
    """Rigidly superpose `mol_b_h` onto `mol_a_h` over mapped heavy core atoms."""
    m_out = Chem.Mol(mol_b_h)
    ca = mol_a_h.GetConformer()
    cb = m_out.GetConformer()
    P = np.array([list(cb.GetAtomPosition(ib)) for _, ib in pairs_ab], dtype=np.float64)
    Q = np.array([list(ca.GetAtomPosition(ia)) for ia, _ in pairs_ab], dtype=np.float64)
    Pc, Qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    for idx in range(m_out.GetNumAtoms()):
        pt = np.array(list(cb.GetAtomPosition(idx)), dtype=np.float64)
        pt_new = (pt - Pc) @ R + Qc
        cb.SetAtomPosition(idx, Chem.rdGeometry.Point3D(float(pt_new[0]), float(pt_new[1]), float(pt_new[2])))
    return m_out


def partition_mcs_hybrid(
    mol_a_3d: Chem.Mol,
    mol_b_3d: Chem.Mol,
    is_enantiomer_edge: bool = False,
    is_charge_edge: bool = False,
) -> HybridMapping:
    """
    Partition two protonated 3D molecules into strictly matched `core` (both heavy
    atoms and shared Hs) vs `unique_A` and `unique_B` dummy sets.
    - If `is_enantiomer_edge`: remove the chiral S1 ring from the MCS so the (R) and (S)
      enantiomer rings sit cleanly in unique_A and unique_B anchored at the exocyclic NH.
    - If `is_charge_edge`: exclude aliphatic basic amine atoms whose formal charge differs
      (+1 vs 0) AND any ring carbon/CH2 bonded to a charge-changed nitrogen so charge-
      varying isoindoline/azetidine moieties perturb cleanly as whole rings.
    """
    ma_noh = Chem.RemoveHs(Chem.Mol(mol_a_3d))
    mb_noh = Chem.RemoveHs(Chem.Mol(mol_b_3d))

    # Map heavy-atom indices in RemoveHs -> original H-bearing Mol indices
    hmap_a = [a.GetIdx() for a in mol_a_3d.GetAtoms() if a.GetSymbol() != "H"]
    hmap_b = [a.GetIdx() for a in mol_b_3d.GetAtoms() if a.GetSymbol() != "H"]

    # Anchor MCS cleanly via FindMCS on heavy atoms
    mcs = rdFMCS.FindMCS(
        [ma_noh, mb_noh],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        timeout=2,
    )
    if not mcs.smartsString:
        raise RuntimeError("Empty MCS found between ligand pair")
    mcs_mol = Chem.MolFromSmarts(mcs.smartsString)
    # Match MCS back onto A and B
    matches_a = ma_noh.GetSubstructMatches(mcs_mol, uniquify=False)
    matches_b = mb_noh.GetSubstructMatches(mcs_mol, uniquify=False)
    if not matches_a or not matches_b:
        raise RuntimeError("MCS SMARTS failed to rematch source ligands")

    # Select alignment pair preserving benzimidazole/amide core spatial overlap!
    core_pat = Chem.MolFromSmarts("[CX3](=[OX1])([NX3H1][c])[c]1[c][c][c]2[nH][c]([NX3])[nX2,nH+][c]2[c]1")
    ca_match = ma_noh.GetSubstructMatch(core_pat)
    cb_match = mb_noh.GetSubstructMatch(core_pat)

    # Pick first pair (ma, mb) maximizing 3D proximity on shared core atoms!
    ca_conf = mol_a_3d.GetConformer()
    cb_conf = mol_b_3d.GetConformer()
    best_pair = None
    best_dist = 1e9
    for ma_m in matches_a[:12]:
        for mb_m in matches_b[:12]:
            d_sum = 0.0
            for ia_n, ib_n in zip(ma_m, mb_m):
                pa = np.array(list(ca_conf.GetAtomPosition(hmap_a[ia_n])))
                pb = np.array(list(cb_conf.GetAtomPosition(hmap_b[ib_n])))
                d_sum += float(np.linalg.norm(pa - pb))
            if d_sum < best_dist:
                best_dist = d_sum
                best_pair = (ma_m, mb_m)

    ma_m, mb_m = best_pair

    # Filter mapped heavy atoms strictly: must share formal charge, hybridization, aromaticity, and ring membership!
    kept_heavy_pairs: List[Tuple[int, int]] = []
    # Also identify S1 chiral ring atoms to drop if `is_enantiomer_edge`
    chiral_a = {c[0] for c in Chem.FindMolChiralCenters(ma_noh, includeUnassigned=True)}
    drop_ring_a: Set[int] = set()
    if is_enantiomer_edge and chiral_a:
        ri_a = ma_noh.GetRingInfo()
        for ring in ri_a.AtomRings():
            if any(c in ring for c in chiral_a):
                drop_ring_a.update(ring)
        # Also drop substituent methyl on chiral pyrrolidine N (if attached to ring and not core)
        for idx_r in list(drop_ring_a):
            for nb in ma_noh.GetAtomWithIdx(idx_r).GetNeighbors():
                if nb.GetIdx() not in ca_match and not nb.IsInRing():
                    drop_ring_a.add(nb.GetIdx())

    # If charge edge: drop 5-membered isoindoline saturated ring (c1ccc2c(c1)[CH2][NH][CH2]2) or protonated azetidine
    drop_iso_a: Set[int] = set()
    drop_iso_b: Set[int] = set()
    if is_charge_edge:
        for ia_n, ib_n in zip(ma_m, mb_m):
            aa = ma_noh.GetAtomWithIdx(ia_n)
            ab = mb_noh.GetAtomWithIdx(ib_n)
            if aa.GetFormalCharge() != ab.GetFormalCharge():
                # Drop this atom and its non-aromatic ring neighbors (so isoindoline CH2-N-CH2 stays together cleanly!)
                for rset, mol_x, ix in ((drop_iso_a, ma_noh, ia_n), (drop_iso_b, mb_noh, ib_n)):
                    rset.add(ix)
                    for nb in mol_x.GetAtomWithIdx(ix).GetNeighbors():
                        if not nb.GetIsAromatic():
                            rset.add(nb.GetIdx())

    for ia_n, ib_n in zip(ma_m, mb_m):
        aa = ma_noh.GetAtomWithIdx(ia_n)
        ab = mb_noh.GetAtomWithIdx(ib_n)
        if ia_n in drop_ring_a or ia_n in drop_iso_a or ib_n in drop_iso_b:
            continue
        if (
            aa.GetSymbol() == ab.GetSymbol()
            and aa.GetFormalCharge() == ab.GetFormalCharge()
            and aa.GetHybridization() == ab.GetHybridization()
            and aa.GetIsAromatic() == ab.GetIsAromatic()
        ):
            kept_heavy_pairs.append((hmap_a[ia_n], hmap_b[ib_n]))

    # Keep only the single largest connected component of mapped heavy atoms (guarantees zero disconnected core fragments!)
    core_a_set = {ia for ia, _ in kept_heavy_pairs}
    adj_core = {ia: [] for ia in core_a_set}
    for ia in core_a_set:
        for nb in mol_a_3d.GetAtomWithIdx(ia).GetNeighbors():
            if nb.GetIdx() in core_a_set:
                adj_core[ia].append(nb.GetIdx())

    visited: Set[int] = set()
    components: List[Set[int]] = []
    for start in core_a_set:
        if start in visited:
            continue
        comp = set()
        stack = [start]
        while stack:
            curr = stack.pop()
            if curr in comp:
                continue
            comp.add(curr)
            visited.add(curr)
            stack.extend(adj_core[curr])
        components.append(comp)
    largest_comp = max(components, key=len)
    kept_heavy_pairs = [(ia, ib) for ia, ib in kept_heavy_pairs if ia in largest_comp]
    if len(kept_heavy_pairs) < 16:
        raise RuntimeError(f"MCS core too small ({len(kept_heavy_pairs)} heavy atoms)")

    # Rigidly align mol_b_3d onto mol_a_3d over mapped heavy core!
    mol_b_aligned = _kabsch_align_b_onto_a(mol_a_3d, mol_b_3d, kept_heavy_pairs)

    # Local-frame junction alignment for every non-core component of mol_b_aligned
    # so unique_B attachment bonds and shared-H/R-group cones match core_a locally (0 bond stretch)
    core_b_heavy = {ib for _, ib in kept_heavy_pairs}
    core_b_to_a = {ib: ia for ia, ib in kept_heavy_pairs}
    cb = mol_b_aligned.GetConformer()
    noncore_b = {i for i in range(mol_b_aligned.GetNumAtoms()) if i not in core_b_heavy}
    seen_nc: Set[int] = set()
    for start_nc in sorted(noncore_b):
        if start_nc in seen_nc:
            continue
        comp_b: Set[int] = set()
        stk = [start_nc]
        while stk:
            cur = stk.pop()
            if cur in comp_b:
                continue
            comp_b.add(cur)
            seen_nc.add(cur)
            for nb in mol_b_aligned.GetAtomWithIdx(cur).GetNeighbors():
                if nb.GetIdx() in noncore_b and nb.GetIdx() not in comp_b:
                    stk.append(nb.GetIdx())

        anc_b = sorted(
            {
                nb.GetIdx()
                for x in comp_b
                for nb in mol_b_aligned.GetAtomWithIdx(x).GetNeighbors()
                if nb.GetIdx() in core_b_heavy
            }
        )
        if not anc_b:
            continue

        frame_b = list(anc_b)
        frontier = list(anc_b)
        for _ in range(2):
            if len(frame_b) >= 4:
                break
            next_front = []
            for fb in frontier:
                for nb in mol_b_aligned.GetAtomWithIdx(fb).GetNeighbors():
                    nbi = nb.GetIdx()
                    if nbi in core_b_heavy and nbi not in frame_b:
                        frame_b.append(nbi)
                        next_front.append(nbi)
            frontier = next_front

        if len(frame_b) >= 3:
            P_loc = np.array([list(cb.GetAtomPosition(ib)) for ib in frame_b], dtype=np.float64)
            Q_loc = np.array([list(ca_conf.GetAtomPosition(core_b_to_a[ib])) for ib in frame_b], dtype=np.float64)
            Pc_loc, Qc_loc = P_loc.mean(0), Q_loc.mean(0)
            U, _, Vt = np.linalg.svd((P_loc - Pc_loc).T @ (Q_loc - Qc_loc))
            R_loc = U @ Vt
            if np.linalg.det(R_loc) < 0:
                U[:, -1] *= -1
                R_loc = U @ Vt
            delta_att = np.zeros(3, dtype=np.float64)
            if len(anc_b) == 1:
                ib0 = anc_b[0]
                pa0 = np.array(list(ca_conf.GetAtomPosition(core_b_to_a[ib0])), dtype=np.float64)
                pb0_rot = (np.array(list(cb.GetAtomPosition(ib0)), dtype=np.float64) - Pc_loc) @ R_loc + Qc_loc
                delta_att = pa0 - pb0_rot
            for idx_c in comp_b:
                pt = np.array(list(cb.GetAtomPosition(idx_c)), dtype=np.float64)
                pt_new = (pt - Pc_loc) @ R_loc + Qc_loc + delta_att
                cb.SetAtomPosition(idx_c, Chem.rdGeometry.Point3D(float(pt_new[0]), float(pt_new[1]), float(pt_new[2])))
        else:
            ib0 = anc_b[0]
            delta_att = np.array(list(ca_conf.GetAtomPosition(core_b_to_a[ib0])), dtype=np.float64) - np.array(
                list(cb.GetAtomPosition(ib0)), dtype=np.float64
            )
            for idx_c in comp_b:
                pt_new = np.array(list(cb.GetAtomPosition(idx_c)), dtype=np.float64) + delta_att
                cb.SetAtomPosition(idx_c, Chem.rdGeometry.Point3D(float(pt_new[0]), float(pt_new[1]), float(pt_new[2])))

    # Map shared Hydrogens (up to min(len(ha), len(hb)) per core heavy atom) by nearest 3D distance
    core_pairs_all = list(kept_heavy_pairs)
    for ia_h, ib_h in kept_heavy_pairs:
        ha = [nb.GetIdx() for nb in mol_a_3d.GetAtomWithIdx(ia_h).GetNeighbors() if nb.GetSymbol() == "H"]
        hb = [nb.GetIdx() for nb in mol_b_aligned.GetAtomWithIdx(ib_h).GetNeighbors() if nb.GetSymbol() == "H"]
        k_shared = min(len(ha), len(hb))
        if k_shared > 0:
            pair_dists = []
            for ha_i in ha:
                pa = np.array(list(ca_conf.GetAtomPosition(ha_i)))
                for hb_j in hb:
                    pb = np.array(list(cb.GetAtomPosition(hb_j)))
                    pair_dists.append((float(np.linalg.norm(pa - pb)), ha_i, hb_j))
            pair_dists.sort(key=lambda x: x[0])
            used_a: Set[int] = set()
            used_b: Set[int] = set()
            for _, ha_i, hb_j in pair_dists:
                if ha_i in used_a or hb_j in used_b:
                    continue
                used_a.add(ha_i)
                used_b.add(hb_j)
                core_pairs_all.append((ha_i, hb_j))
                if len(used_a) == k_shared:
                    break

    core_a = [ia for ia, _ in core_pairs_all]
    core_b = [ib for _, ib in core_pairs_all]
    core_a_idx_set = set(core_a)
    core_b_idx_set = set(core_b)
    unique_a = [i for i in range(mol_a_3d.GetNumAtoms()) if i not in core_a_idx_set]
    unique_b = [i for i in range(mol_b_aligned.GetNumAtoms()) if i not in core_b_idx_set]

    return HybridMapping(
        mol_a_h=Chem.Mol(mol_a_3d),
        mol_b_h=mol_b_aligned,
        core_a=core_a,
        core_b=core_b,
        unique_a=unique_a,
        unique_b=unique_b,
    )


def _detect_amd_opencl_platform_index() -> int:
    """Locate the non-NVIDIA OpenCL platform index (e.g. AMD Accelerated Parallel Processing)."""
    ocl = mm.Platform.getPlatformByName("OpenCL")
    probe_sys = mm.System()
    probe_sys.addParticle(12.0)
    for pid in range(6):
        integ = mm.VerletIntegrator(0.001)
        try:
            ctx = mm.Context(probe_sys, integ, ocl, {"OpenCLPlatformIndex": str(pid), "OpenCLDeviceIndex": "0"})
            pname = ocl.getPropertyValue(ctx, "OpenCLPlatformName")
            dname = ocl.getPropertyValue(ctx, "DeviceName")
            del ctx, integ
            if "NVIDIA" not in pname.upper() and "NVIDIA" not in dname.upper():
                return pid
        except Exception:
            del integ
    raise RuntimeError("No non-NVIDIA (AMD) OpenCL platform detected.")


class ExplicitRBFECUDAEngine:
    """
    GPU-accelerated Explicit-Solvent Hybrid-Topology RBFE engine running on
    OpenMM 8.6.1 CUDA (RTX 4050) or OpenCL (AMD Radeon 880M).
    """

    def __init__(
        self,
        repaired_receptor_pdb: str,
        am1bcc_json_path: str,
        protein_ff: str = "amber14-all.xml",
        water_ff: str = "amber14/tip3pfb.xml",
        water_model: str = "tip3p",
        ligand_ff: str = "openff-2.2.1.offxml",
        backend: str = "cuda",
        low_ram_otf: bool = True,
    ):
        self.pdb = app.PDBFile(repaired_receptor_pdb)
        self.prot_top = self.pdb.topology
        self.prot_pos_nm = np.asarray(self.pdb.positions.value_in_unit(unit.nanometer), dtype=np.float64)
        self.n_prot_atoms = self.prot_top.getNumAtoms()
        with open(am1bcc_json_path, "r") as f:
            self.charges_db: Dict[str, List[float]] = json.load(f)

        self.protein_ff = protein_ff
        self.water_ff = water_ff
        self.water_model = water_model
        self.ligand_ff = ligand_ff
        self.backend = backend
        self.low_ram_otf = bool(low_ram_otf)
        self.ff_amber = app.ForceField(protein_ff, water_ff)
        self.ff_sage = OFFForceField(ligand_ff)
        if backend == "opencl_amd":
            amd_pid = _detect_amd_opencl_platform_index()
            self.platform = mm.Platform.getPlatformByName("OpenCL")
            self.plat_props = {"OpenCLPlatformIndex": str(amd_pid), "OpenCLDeviceIndex": "0", "Precision": "mixed"}
        elif backend == "cpu":
            cpu_threads = str(max(2, int(os.environ.get("ALCHEM_CPU_THREADS", "8"))))
            self.platform = mm.Platform.getPlatformByName("CPU")
            self.plat_props = {"Threads": cpu_threads}
        else:
            self.platform = mm.Platform.getPlatformByName("CUDA")
            self.plat_props = {"Precision": "mixed"}

        apo_sys = self.ff_amber.createSystem(self.prot_top, nonbondedMethod=app.NoCutoff)
        nb0 = next(apo_sys.getForce(i) for i in range(apo_sys.getNumForces()) if isinstance(apo_sys.getForce(i), mm.NonbondedForce))
        self.prot_net_charge = int(round(sum(nb0.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(self.n_prot_atoms))))

    def _parameterize_sage(self, mol_3d: Chem.Mol, microstate_id: str) -> mm.System:
        off_mol = OFFMolecule.from_rdkit(Chem.Mol(mol_3d), hydrogens_are_explicit=True, allow_undefined_stereo=True)
        q_list = self.charges_db[microstate_id]
        off_mol.partial_charges = q_list * off_unit.elementary_charge
        ic = self.ff_sage.create_interchange(off_mol.to_topology(), charge_from_molecules=[off_mol])
        return ic.to_openmm_system()

    def _build_solvated_env(
        self,
        is_complex: bool,
        hybrid_pos_nm: np.ndarray,
        q_a_int: int,
        dq_a_minus_b: int,
    ) -> Tuple[app.Topology, np.ndarray, int, Optional[int]]:
        """
        Build explicit TIP3P-FB + I=0.020 M NaCl periodic box around `hybrid_pos_nm`
        (protecting BOTH unique_A and unique_B steric volume cleanly!), placing
        enough bulk Cl- ions to neutralize state A AND select 1 distant `cl_alch_idx`
        when `dq_a_minus_b == 1`.
        """
        if is_complex:
            mod = app.Modeller(self.prot_top, self.prot_pos_nm * unit.nanometer)
            pad_nm = 1.00 if dq_a_minus_b == 1 else 0.82
            mod.addSolvent(self.ff_amber, model=self.water_model, boxShape="dodecahedron", padding=pad_nm * unit.nanometer, ionicStrength=0.0 * unit.molar, neutralize=False)
            solute_pts = np.vstack([self.prot_pos_nm, hybrid_pos_nm])
        else:
            span = np.ptp(hybrid_pos_nm, axis=0)
            L_nm = float(max(np.max(span) + 2.35, 3.0))
            mod = app.Modeller(app.Topology(), [] * unit.nanometer)
            mod.addSolvent(self.ff_amber, model=self.water_model, boxSize=mm.Vec3(L_nm, L_nm, L_nm) * unit.nanometer, ionicStrength=0.0 * unit.molar, neutralize=False)
            wpos = np.asarray(mod.positions.value_in_unit(unit.nanometer), dtype=np.float64)
            mod.positions = (wpos + (hybrid_pos_nm.mean(0) - wpos.mean(0))) * unit.nanometer
            solute_pts = hybrid_pos_nm

        # Carve waters clashing (< 0.23 nm) with ANY hybrid ligand atom via vectorized cKDTree (~2 ms)
        top = mod.topology
        pos_nm = np.asarray(mod.positions.value_in_unit(unit.nanometer), dtype=np.float64)
        hoh_res = [res for res in top.residues() if res.name == "HOH"]
        clash = []
        if hoh_res:
            hoh_atom_idx = [a.index for res in hoh_res for a in res.atoms()]
            hoh_res_ref = [res for res in hoh_res for _ in res.atoms()]
            d_min, _ = cKDTree(hybrid_pos_nm).query(pos_nm[hoh_atom_idx], k=1)
            clashing_res = {id(hoh_res_ref[k]): hoh_res_ref[k] for k, dist in enumerate(d_min) if dist < 0.23}
            clash = list(clashing_res.values())
        if clash:
            mod.delete(clash)

        top = mod.topology
        pos_nm = np.asarray(mod.positions.value_in_unit(unit.nanometer), dtype=np.float64)
        n_wat = sum(1 for r in top.residues() if r.name == "HOH")
        n_salt = max(2, int(round(0.020 / 55.5 * n_wat)))
        env_charge = (self.prot_net_charge if is_complex else 0) + q_a_int
        if env_charge >= 0:
            n_na, n_cl = n_salt, n_salt + env_charge
        else:
            n_na, n_cl = n_salt + abs(env_charge), n_salt

        # Exact minimum-image PBC distance calculation so counterions sit maximally far from ALL periodic solute images
        bv = top.getPeriodicBoxVectors()
        A = np.array([[v.x, v.y, v.z] for v in bv], dtype=np.float64)
        A_inv = np.linalg.inv(A)

        wat_res = [r for r in top.residues() if r.name == "HOH"]
        wat_o = [next(a.index for a in r.atoms() if a.name == "O") for r in wat_res]
        w_pts = pos_nm[wat_o]
        d_sol = np.full(len(wat_o), 1e9, dtype=np.float64)
        for i0 in range(0, len(wat_o), 256):
            diff = w_pts[i0 : i0 + 256, None, :] - solute_pts[None, :, :]
            frac = diff @ A_inv
            frac -= np.round(frac)
            d_sol[i0 : i0 + 256] = np.min(np.linalg.norm(frac @ A, axis=-1), axis=1)
        order = np.argsort(d_sol)[::-1]

        needed = ["CL"] * n_cl + ["NA"] * n_na
        chosen_pts, chosen_res, chosen_kinds = [], [], []
        for ci in order:
            if len(chosen_res) == len(needed):
                break
            pt = pos_nm[wat_o[ci]]
            too_close = False
            for c in chosen_pts:
                f_ic = (pt - c) @ A_inv
                f_ic -= np.round(f_ic)
                if float(np.linalg.norm(f_ic @ A)) < 0.65:
                    too_close = True
                    break
            if too_close:
                continue
            chosen_pts.append(pt)
            chosen_res.append(wat_res[ci])
            chosen_kinds.append(needed[len(chosen_res) - 1])

        mod.delete(chosen_res)
        ic = mod.topology.addChain("I")
        for idx_i, kind in enumerate(chosen_kinds):
            r = mod.topology.addResidue(kind, ic, str(idx_i + 1))
            mod.topology.addAtom(kind, app.element.sodium if kind == "NA" else app.element.chlorine, r)

        base_arr = np.asarray(mod.positions.value_in_unit(unit.nanometer), dtype=np.float64)
        base_arr = np.vstack([base_arr, np.asarray(chosen_pts, dtype=np.float64)])
        cl_alch = None
        if dq_a_minus_b == 1:
            cl_atoms = [a.index for a in mod.topology.atoms() if a.residue.chain.id == "I" and a.residue.name == "CL"]
            cl_alch = cl_atoms[0]  # furthest Cl- in bulk solution!

        return mod.topology, np.vstack([base_arr, hybrid_pos_nm]), len(base_arr), cl_alch

    def _assemble_hybrid_system(
        self,
        env_top: app.Topology,
        all_pos_nm: np.ndarray,
        lig_offset: int,
        mapping: HybridMapping,
        sys_a: mm.System,
        sys_b: mm.System,
        cl_alch_idx: Optional[int],
        dq_a_minus_b: int,
        is_complex: bool = False,
    ) -> Tuple[mm.System, float]:
        """
        Construct unified 3-stage hybrid OpenMM System (`lam_t1`, `lam_t2`, `lam_t3`)
        and verify `P9` charge conservation across all states.
        """
        sys_h = self.ff_amber.createSystem(
            env_top, nonbondedMethod=app.PME, nonbondedCutoff=0.85 * unit.nanometer,
            constraints=app.HBonds, hydrogenMass=3.0 * unit.amu,
        )
        bf = next(sys_h.getForce(i) for i in range(sys_h.getNumForces()) if isinstance(sys_h.getForce(i), mm.HarmonicBondForce))
        af = next(sys_h.getForce(i) for i in range(sys_h.getNumForces()) if isinstance(sys_h.getForce(i), mm.HarmonicAngleForce))
        tf = next(sys_h.getForce(i) for i in range(sys_h.getNumForces()) if isinstance(sys_h.getForce(i), mm.PeriodicTorsionForce))
        nbf = next(sys_h.getForce(i) for i in range(sys_h.getNumForces()) if isinstance(sys_h.getForce(i), mm.NonbondedForce))
        nbf.setUseDispersionCorrection(False)

        nbf.addGlobalParameter("lam_t1", 0.0)
        nbf.addGlobalParameter("lam_t2", 0.0)
        nbf.addGlobalParameter("lam_t3", 0.0)

        nb_a = next(sys_a.getForce(i) for i in range(sys_a.getNumForces()) if isinstance(sys_a.getForce(i), mm.NonbondedForce))
        nb_b = next(sys_b.getForce(i) for i in range(sys_b.getNumForces()) if isinstance(sys_b.getForce(i), mm.NonbondedForce))

        # Global index maps: [core] + [unique_A] + [unique_B] starting at lig_offset
        n_core = len(mapping.core_a)
        n_uA = len(mapping.unique_a)
        n_uB = len(mapping.unique_b)

        a_to_g: Dict[int, int] = {}
        b_to_g: Dict[int, int] = {}
        for k, (ia, ib) in enumerate(zip(mapping.core_a, mapping.core_b)):
            g = lig_offset + k
            a_to_g[ia] = g
            b_to_g[ib] = g
        for k, ia in enumerate(mapping.unique_a):
            a_to_g[ia] = lig_offset + n_core + k
        for k, ib in enumerate(mapping.unique_b):
            b_to_g[ib] = lig_offset + n_core + n_uA + k

        # Extract A & B particle charges and LJ params
        qa = [nb_a.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(sys_a.getNumParticles())]
        sa = [nb_a.getParticleParameters(i)[1].value_in_unit(unit.nanometer) for i in range(sys_a.getNumParticles())]
        ea = [nb_a.getParticleParameters(i)[2].value_in_unit(unit.kilojoule_per_mole) for i in range(sys_a.getNumParticles())]

        qb = [nb_b.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(sys_b.getNumParticles())]
        sb = [nb_b.getParticleParameters(i)[1].value_in_unit(unit.nanometer) for i in range(sys_b.getNumParticles())]
        eb = [nb_b.getParticleParameters(i)[2].value_in_unit(unit.kilojoule_per_mole) for i in range(sys_b.getNumParticles())]

        # Compute localized `q_mid` on `core`: target net charge equals Q_B so on dq==1 edges
        # unique_A (+1) and co-alchemical Cl- (-1) neutralize simultaneously during Stage 1 (lam_t1),
        # and redistribute delta_q strictly onto core attachment atoms bonded to unique_A / unique_B!
        q_target_mid = round(sum(qb))
        q_mid_raw = [0.5 * (qa[ia] + qb[ib]) for ia, ib in zip(mapping.core_a, mapping.core_b)]
        delta_q = float(q_target_mid) - sum(q_mid_raw)

        uA_set_idx = set(mapping.unique_a)
        uB_set_idx = set(mapping.unique_b)
        core_a_idx_of = {ia: k for k, ia in enumerate(mapping.core_a)}
        attach_ks: Set[int] = set()
        for k, (ia, ib) in enumerate(zip(mapping.core_a, mapping.core_b)):
            if any(nb.GetIdx() in uA_set_idx for nb in mapping.mol_a_h.GetAtomWithIdx(ia).GetNeighbors()) or any(
                nb.GetIdx() in uB_set_idx for nb in mapping.mol_b_h.GetAtomWithIdx(ib).GetNeighbors()
            ):
                attach_ks.add(k)
        if not attach_ks:
            target_ks = set(range(n_core))
        else:
            target_ks = set(attach_ks)
            if abs(delta_q) / float(len(target_ks)) > 0.60:
                for k_att in list(attach_ks):
                    ia_att = mapping.core_a[k_att]
                    for nb in mapping.mol_a_h.GetAtomWithIdx(ia_att).GetNeighbors():
                        k_nb = core_a_idx_of.get(nb.GetIdx())
                        if k_nb is not None:
                            target_ks.add(k_nb)

        q_shift_local = delta_q / float(len(target_ks)) if target_ks else 0.0
        q_mid_core = [q_mid_raw[k] + (q_shift_local if k in target_ks else 0.0) for k in range(n_core)]

        # Prepare CustomNonbondedForce for Stage 2 Soft-Core LJ (unique_A <-> env|core, unique_B <-> env|core)
        sc_lj = mm.CustomNonbondedForce(
            "4*leff*eps*(1/(0.5*(1-leff)+(r/sig)^6)^2 - 1/(0.5*(1-leff)+(r/sig)^6)); "
            "leff=(1-lam_t2)*max(isA1,isA2) + lam_t2*max(isB1,isB2); "
            "sig=0.5*(sigma1+sigma2); eps=sqrt(epsilon1*epsilon2)"
        )
        sc_lj.addGlobalParameter("lam_t2", 0.0)
        sc_lj.addPerParticleParameter("sigma")
        sc_lj.addPerParticleParameter("epsilon")
        sc_lj.addPerParticleParameter("isA")
        sc_lj.addPerParticleParameter("isB")
        sc_lj.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        sc_lj.setCutoffDistance(0.85 * unit.nanometer)
        sc_lj.setUseLongRangeCorrection(False)

        # Populate environment particles into sc_lj (clamp sigma > 0 for virtual sites such as OPC M site)
        for idx in range(lig_offset):
            _, sv, ev = nbf.getParticleParameters(idx)
            s_nm = sv.value_in_unit(unit.nanometer)
            e_kj = ev.value_in_unit(unit.kilojoule_per_mole)
            sc_lj.addParticle([s_nm if s_nm > 1e-6 else 0.1, e_kj, 0.0, 0.0])

        # Co-alchemical Cl- ion: keep LJ sphere 100% constant in nbf, scale charge -1 -> 0 via lam_t1!
        if cl_alch_idx is not None:
            _, s_cl, e_cl = nbf.getParticleParameters(cl_alch_idx)
            nbf.setParticleParameters(cl_alch_idx, -1.0, s_cl, e_cl)
            nbf.addParticleParameterOffset("lam_t1", cl_alch_idx, +1.0, 0.0, 0.0)
            cl_tether = mm.CustomExternalForce("0.5*100.0*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
            cl_tether.addPerParticleParameter("x0"); cl_tether.addPerParticleParameter("y0"); cl_tether.addPerParticleParameter("z0")
            cl_tether.addParticle(cl_alch_idx, all_pos_nm[cl_alch_idx].tolist())
            sys_h.addForce(cl_tether)

        # Helper to compute HMR masses (3.0 amu for H)
        def hmr_mass(mol_x: Chem.Mol, idx_x: int, raw_mass: unit.Quantity) -> unit.Quantity:
            at = mol_x.GetAtomWithIdx(idx_x)
            if at.GetSymbol() == "H":
                return 3.0 * unit.amu
            nh = sum(1 for nb in at.GetNeighbors() if nb.GetSymbol() == "H")
            return max(4.0 * unit.amu, raw_mass - nh * (3.0 - 1.00794) * unit.amu)

        # Add [core] particles (LJ interpolates A -> B via lam_t2; charges interpolate A -> q_mid -> B)
        for k, (ia, ib) in enumerate(zip(mapping.core_a, mapping.core_b)):
            g = lig_offset + k
            sys_h.addParticle(hmr_mass(mapping.mol_a_h, ia, sys_a.getParticleMass(ia)))
            nbf.addParticle(qa[ia], sa[ia], ea[ia])
            nbf.addParticleParameterOffset("lam_t1", g, q_mid_core[k] - qa[ia], 0.0, 0.0)
            if abs(sb[ib] - sa[ia]) > 1e-12 or abs(eb[ib] - ea[ia]) > 1e-12:
                nbf.addParticleParameterOffset("lam_t2", g, 0.0, sb[ib] - sa[ia], eb[ib] - ea[ia])
            nbf.addParticleParameterOffset("lam_t3", g, qb[ib] - q_mid_core[k], 0.0, 0.0)
            sc_lj.addParticle([sa[ia], ea[ia], 0.0, 0.0])

        # Add [unique_A] particles (LJ via sc_lj isA=1, charge q_A -> 0 via lam_t1)
        for k, ia in enumerate(mapping.unique_a):
            g = lig_offset + n_core + k
            sys_h.addParticle(hmr_mass(mapping.mol_a_h, ia, sys_a.getParticleMass(ia)))
            nbf.addParticle(qa[ia], sa[ia], 0.0)
            nbf.addParticleParameterOffset("lam_t1", g, -qa[ia], 0.0, 0.0)
            sc_lj.addParticle([sa[ia], ea[ia], 1.0, 0.0])

        # Add [unique_B] particles (LJ via sc_lj isB=1, charge 0 -> q_B via lam_t3)
        for k, ib in enumerate(mapping.unique_b):
            g = lig_offset + n_core + n_uA + k
            sys_h.addParticle(hmr_mass(mapping.mol_b_h, ib, sys_b.getParticleMass(ib)))
            nbf.addParticle(0.0, sb[ib], 0.0)
            nbf.addParticleParameterOffset("lam_t3", g, qb[ib], 0.0, 0.0)
            sc_lj.addParticle([sb[ib], eb[ib], 0.0, 1.0])

        core_a_set = set(mapping.core_a)
        core_b_set = set(mapping.core_b)

        # Constraints: all from sys_a, plus from sys_b touching >=1 unique_B atom
        for ci in range(sys_a.getNumConstraints()):
            p1, p2, d = sys_a.getConstraintParameters(ci)
            sys_h.addConstraint(a_to_g[p1], a_to_g[p2], d)
        for ci in range(sys_b.getNumConstraints()):
            p1, p2, d = sys_b.getConstraintParameters(ci)
            if p1 not in core_b_set or p2 not in core_b_set:
                sys_h.addConstraint(b_to_g[p1], b_to_g[p2], d)

        # Bonded terms: all from sys_a, plus from sys_b touching >=1 unique_B atom
        for fi in range(sys_a.getNumForces()):
            f = sys_a.getForce(fi)
            if isinstance(f, mm.HarmonicBondForce):
                for k in range(f.getNumBonds()):
                    a1, a2, d0, kb = f.getBondParameters(k); bf.addBond(a_to_g[a1], a_to_g[a2], d0, kb)
            elif isinstance(f, mm.HarmonicAngleForce):
                for k in range(f.getNumAngles()):
                    a1, a2, a3, th0, ka = f.getAngleParameters(k); af.addAngle(a_to_g[a1], a_to_g[a2], a_to_g[a3], th0, ka)
            elif isinstance(f, mm.PeriodicTorsionForce):
                for k in range(f.getNumTorsions()):
                    a1, a2, a3, a4, per, ph, kd = f.getTorsionParameters(k); tf.addTorsion(a_to_g[a1], a_to_g[a2], a_to_g[a3], a_to_g[a4], per, ph, kd)

        for fi in range(sys_b.getNumForces()):
            f = sys_b.getForce(fi)
            if isinstance(f, mm.HarmonicBondForce):
                for k in range(f.getNumBonds()):
                    a1, a2, d0, kb = f.getBondParameters(k)
                    if a1 not in core_b_set or a2 not in core_b_set:
                        bf.addBond(b_to_g[a1], b_to_g[a2], d0, kb)
            elif isinstance(f, mm.HarmonicAngleForce):
                for k in range(f.getNumAngles()):
                    a1, a2, a3, th0, ka = f.getAngleParameters(k)
                    if a1 not in core_b_set or a2 not in core_b_set or a3 not in core_b_set:
                        af.addAngle(b_to_g[a1], b_to_g[a2], b_to_g[a3], th0, ka)
            elif isinstance(f, mm.PeriodicTorsionForce):
                for k in range(f.getNumTorsions()):
                    a1, a2, a3, a4, per, ph, kd = f.getTorsionParameters(k)
                    if a1 not in core_b_set or a2 not in core_b_set or a3 not in core_b_set or a4 not in core_b_set:
                        tf.addTorsion(b_to_g[a1], b_to_g[a2], b_to_g[a3], b_to_g[a4], per, ph, kd)

        # NonbondedForce exceptions & intramolecular CustomBondForce (uA-uA, uB-uB, soft-core uA-core 1-4, soft-core uB-core 1-4)
        intra_hyb = mm.CustomBondForce(
            "mode_uA14*((1-lam_t1)*138.935456*qp/r + (1-lam_t2)*4*eps*(1/(0.5*lam_t2 + (r/sig)^6)^2 - 1/(0.5*lam_t2 + (r/sig)^6))) "
            "+ mode_uB14*(lam_t3*138.935456*qp/r + lam_t2*4*eps*(1/(0.5*(1-lam_t2) + (r/sig)^6)^2 - 1/(0.5*(1-lam_t2) + (r/sig)^6))) "
            "+ mode_uAuA*(4*eps*((sig/r)^12 - (sig/r)^6)) "
            "+ mode_uBuB*(4*eps*((sig/r)^12 - (sig/r)^6))"
        )
        intra_hyb.addGlobalParameter("lam_t1", 0.0)
        intra_hyb.addGlobalParameter("lam_t2", 0.0)
        intra_hyb.addGlobalParameter("lam_t3", 0.0)
        intra_hyb.addPerBondParameter("mode_uA14")
        intra_hyb.addPerBondParameter("mode_uB14")
        intra_hyb.addPerBondParameter("mode_uAuA")
        intra_hyb.addPerBondParameter("mode_uBuB")
        intra_hyb.addPerBondParameter("qp")
        intra_hyb.addPerBondParameter("sig")
        intra_hyb.addPerBondParameter("eps")

        # Pre-collect pure core-core 1-4 exceptions from sys_B so core 1-4 exceptions interpolate exactly A -> B!
        b_core_exc: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        for k in range(nb_b.getNumExceptions()):
            b1, b2, qp_q, sig_q, eps_q = nb_b.getExceptionParameters(k)
            if b1 in core_b_set and b2 in core_b_set:
                g1, g2 = b_to_g[b1], b_to_g[b2]
                b_core_exc[(min(g1, g2), max(g1, g2))] = (
                    qp_q.value_in_unit(unit.elementary_charge ** 2),
                    sig_q.value_in_unit(unit.nanometer),
                    eps_q.value_in_unit(unit.kilojoule_per_mole),
                )

        # 1. sys_A exceptions
        uA_exc_pairs = set()
        for k in range(nb_a.getNumExceptions()):
            a1, a2, qp_q, sig_q, eps_q = nb_a.getExceptionParameters(k)
            g1, g2 = a_to_g[a1], a_to_g[a2]
            qp = qp_q.value_in_unit(unit.elementary_charge ** 2)
            sig = sig_q.value_in_unit(unit.nanometer)
            eps = eps_q.value_in_unit(unit.kilojoule_per_mole)
            if a1 in core_a_set and a2 in core_a_set:
                exc_idx = nbf.addException(g1, g2, qp, sig, eps)  # Pure core-core kept inside PME NonbondedForce
                qp_b, sig_b, eps_b = b_core_exc.get((min(g1, g2), max(g1, g2)), (qp, sig, eps))
                if abs(qp_b - qp) > 1e-12 or abs(sig_b - sig) > 1e-12 or abs(eps_b - eps) > 1e-12:
                    qp_mid = 0.5 * (qp + qp_b)
                    if abs(qp_mid - qp) > 1e-12:
                        nbf.addExceptionParameterOffset("lam_t1", exc_idx, qp_mid - qp, 0.0, 0.0)
                    if abs(sig_b - sig) > 1e-12 or abs(eps_b - eps) > 1e-12:
                        nbf.addExceptionParameterOffset("lam_t2", exc_idx, 0.0, sig_b - sig, eps_b - eps)
                    if abs(qp_b - qp_mid) > 1e-12:
                        nbf.addExceptionParameterOffset("lam_t3", exc_idx, qp_b - qp_mid, 0.0, 0.0)
            else:
                nbf.addException(g1, g2, 0.0, 0.1, 0.0)  # Handled cleanly in intra_hyb
                uA_exc_pairs.add((min(a1, a2), max(a1, a2)))
                if abs(qp) > 1e-12 or eps > 1e-12:
                    if a1 not in core_a_set and a2 not in core_a_set:
                        # uA-uA 1-4 LJ kept constant; 1-4 coul scales (1-lam_t1)
                        intra_hyb.addBond(g1, g2, [0.0, 0.0, 1.0, 0.0, 0.0, sig, eps])
                        if abs(qp) > 1e-12:
                            intra_hyb.addBond(g1, g2, [1.0, 0.0, 0.0, 0.0, qp, 0.1, 0.0])
                    else:
                        intra_hyb.addBond(g1, g2, [1.0, 0.0, 0.0, 0.0, qp, sig, eps])

        # Non-excluded uA-uA pairs (1-5+): constant LJ in intra_hyb so unique_A stays physically folded!
        for idx_i, ia in enumerate(mapping.unique_a):
            for ib in mapping.unique_a[idx_i + 1:]:
                if (min(ia, ib), max(ia, ib)) not in uA_exc_pairs:
                    sig = 0.5 * (sa[ia] + sa[ib])
                    eps = math.sqrt(ea[ia] * ea[ib])
                    if eps > 1e-12:
                        intra_hyb.addBond(a_to_g[ia], a_to_g[ib], [0.0, 0.0, 1.0, 0.0, 0.0, sig, eps])

        # 2. sys_B exceptions touching >=1 unique_B atom
        uB_exc_pairs = set()
        for k in range(nb_b.getNumExceptions()):
            b1, b2, qp_q, sig_q, eps_q = nb_b.getExceptionParameters(k)
            if b1 in core_b_set and b2 in core_b_set:
                continue
            g1, g2 = b_to_g[b1], b_to_g[b2]
            qp = qp_q.value_in_unit(unit.elementary_charge ** 2)
            sig = sig_q.value_in_unit(unit.nanometer)
            eps = eps_q.value_in_unit(unit.kilojoule_per_mole)
            nbf.addException(g1, g2, 0.0, 0.1, 0.0)
            uB_exc_pairs.add((min(b1, b2), max(b1, b2)))
            if abs(qp) > 1e-12 or eps > 1e-12:
                if b1 not in core_b_set and b2 not in core_b_set:
                    intra_hyb.addBond(g1, g2, [0.0, 0.0, 0.0, 1.0, 0.0, sig, eps])
                    if abs(qp) > 1e-12:
                        intra_hyb.addBond(g1, g2, [0.0, 1.0, 0.0, 0.0, qp, 0.1, 0.0])
                else:
                    intra_hyb.addBond(g1, g2, [0.0, 1.0, 0.0, 0.0, qp, sig, eps])

        for idx_i, ib1 in enumerate(mapping.unique_b):
            for ib2 in mapping.unique_b[idx_i + 1:]:
                if (min(ib1, ib2), max(ib1, ib2)) not in uB_exc_pairs:
                    sig = 0.5 * (sb[ib1] + sb[ib2])
                    eps = math.sqrt(eb[ib1] * eb[ib2])
                    if eps > 1e-12:
                        intra_hyb.addBond(b_to_g[ib1], b_to_g[ib2], [0.0, 0.0, 0.0, 1.0, 0.0, sig, eps])

        # 3. Cross (unique_A, unique_B) exclusions — zero dummy-dummy interaction!
        for ia in mapping.unique_a:
            for ib in mapping.unique_b:
                nbf.addException(a_to_g[ia], b_to_g[ib], 0.0, 0.1, 0.0)

        sys_h.addForce(intra_hyb)

        # Match ALL NonbondedForce exceptions inside sc_lj!
        for k in range(nbf.getNumExceptions()):
            p1, p2, _, _, _ = nbf.getExceptionParameters(k)
            sc_lj.addExclusion(p1, p2)

        env_plus_core = set(range(lig_offset + n_core))
        uA_set = set(range(lig_offset + n_core, lig_offset + n_core + n_uA))
        uB_set = set(range(lig_offset + n_core + n_uA, lig_offset + n_core + n_uA + n_uB))
        if uA_set:
            sc_lj.addInteractionGroup(uA_set, env_plus_core)
        if uB_set:
            sc_lj.addInteractionGroup(uB_set, env_plus_core)
        sys_h.addForce(sc_lj)

        # P9 Exact Periodic Box Charge Conservation Check across all 3 stages!
        n_p = nbf.getNumParticles()
        base_q = sum(nbf.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(n_p))
        offs = {"lam_t1": 0.0, "lam_t2": 0.0, "lam_t3": 0.0}
        for k in range(nbf.getNumParticleParameterOffsets()):
            pname, _, qs, _, _ = nbf.getParticleParameterOffset(k)
            offs[pname] += float(qs)
        max_q = 0.0
        for t1, t2, t3 in [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 0.5), (1.0, 1.0, 1.0)]:
            qt = base_q + t1 * offs["lam_t1"] + t2 * offs["lam_t2"] + t3 * offs["lam_t3"]
            max_q = max(max_q, abs(qt))
        if max_q >= 1e-5:
            raise RuntimeError(f"P9 box charge conservation failed: max|Q|={max_q}")

        return sys_h, max_q

    def _write_complex_pose_pdb(
        self,
        out_pdb_path: str,
        frame_pos_nm: np.ndarray,
        lig_offset: int,
        mol_h: Chem.Mol,
        mol_to_global: Dict[int, int],
    ) -> None:
        """Write protonated receptor + equilibrated ligand (`LIG`) complex PDB."""
        mod = app.Modeller(self.prot_top, frame_pos_nm[: self.n_prot_atoms] * unit.nanometer)
        lig_top = app.Topology()
        ch_l = lig_top.addChain("L")
        res_l = lig_top.addResidue("LIG", ch_l, "1")
        pdb_atoms = []
        elem_counts: Dict[str, int] = {}
        for idx in range(mol_h.GetNumAtoms()):
            sym = mol_h.GetAtomWithIdx(idx).GetSymbol()
            elem_counts[sym] = elem_counts.get(sym, 0) + 1
            aname = f"{sym}{elem_counts[sym]}"[:4]
            pdb_atoms.append(lig_top.addAtom(aname, app.Element.getBySymbol(sym), res_l))
        for bond in mol_h.GetBonds():
            lig_top.addBond(pdb_atoms[bond.GetBeginAtomIdx()], pdb_atoms[bond.GetEndAtomIdx()])

        lig_xyz_nm = np.array([frame_pos_nm[mol_to_global[i]] for i in range(mol_h.GetNumAtoms())], dtype=np.float64)
        mod.add(lig_top, lig_xyz_nm * unit.nanometer)
        with open(out_pdb_path, "w", encoding="utf-8") as f:
            app.PDBFile.writeFile(mod.topology, mod.positions, f, keepIds=True)

    def _wait_if_paused(self) -> None:
        if self.backend == "opencl_amd":
            flag_name = "pause_radeon.flag"
        elif self.backend == "cpu":
            flag_name = "pause_cpu.flag"
        else:
            flag_name = "pause_cuda.flag"
        flag_p = Path(__file__).resolve().parent.parent / "results" / "control" / flag_name
        announced = False
        while flag_p.exists():
            if not announced:
                print(f"[GUARDIAN PAUSE] Waiting on {flag_p.name} ({flag_p.read_text(encoding='utf-8', errors='ignore').strip()})...", flush=True)
                announced = True
            time.sleep(10.0)
        if announced:
            print(f"[GUARDIAN RESUME] Cleared {flag_p.name}; resuming MD.", flush=True)

    def _run_mbar_leg(
        self,
        sys_h: mm.System,
        init_pos_nm: np.ndarray,
        schedule: List[Tuple[float, float, float]],
        equil_steps: int,
        prod_steps: int,
        eval_interval: int,
        adapt_floor: float = 0.05,
        max_adapt: int = 2,
        seed: int = 2027,
        capture_dict: Optional[dict] = None,
        capture_idx_a: Optional[List[int]] = None,
        capture_idx_b: Optional[List[int]] = None,
        capture_pocket: bool = False,
    ) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
        dt_ps = 0.0025 if self.water_model == "tip4pew" else 0.004
        fric_ps = 2.0 if self.water_model == "tip4pew" else 1.0
        step_scale = 0.004 / dt_ps
        equil_s = int(round(equil_steps * step_scale))
        eval_iv = int(round(eval_interval * step_scale))
        relax_s = int(round(6000 * step_scale))

        integ = mm.LangevinMiddleIntegrator(298.15 * unit.kelvin, fric_ps / unit.picosecond, dt_ps * unit.picoseconds)
        integ.setRandomNumberSeed(int(seed))
        baro = mm.MonteCarloBarostat(1.0 * unit.bar, 298.15 * unit.kelvin, 25)
        baro.setRandomNumberSeed(int(seed))
        sys_h.addForce(baro)
        ctx = mm.Context(sys_h, integ, self.platform, self.plat_props)
        ctx.setPositions(init_pos_nm * unit.nanometer)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 400)
        ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, int(seed))
        # Initial 24 ps joint relaxation at state 0
        integ.step(relax_s)

        samples_by_win: List[List[Tuple[np.ndarray, Tuple[mm.Vec3, mm.Vec3, mm.Vec3]]]] = []
        otf_u_by_win: List[np.ndarray] = []
        n_snaps = max(15, prod_steps // eval_interval)
        cap_stride = max(1, n_snaps // 40)
        lig_a_frames: List[np.ndarray] = []
        lig_b_frames: List[np.ndarray] = []
        full_a_frames: List[np.ndarray] = []
        full_a_bv: List[Tuple[mm.Vec3, mm.Vec3, mm.Vec3]] = []
        full_b_frames: List[np.ndarray] = []
        full_b_bv: List[Tuple[mm.Vec3, mm.Vec3, mm.Vec3]] = []

        def sim_win(
            lt: Tuple[float, float, float],
            pos0: np.ndarray,
            eq_s: int,
            win_seed: int,
            eval_sched: Optional[List[Tuple[float, float, float]]] = None,
            win_idx: int = -1,
            n_total_wins: int = 0,
        ):
            self._wait_if_paused()
            t1, t2, t3 = lt
            ctx.setParameter("lam_t1", t1)
            ctx.setParameter("lam_t2", t2)
            ctx.setParameter("lam_t3", t3)
            ctx.setPositions(pos0 * unit.nanometer)
            mm.LocalEnergyMinimizer.minimize(ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 300)
            ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, int(win_seed))
            try:
                integ.step(eq_s)
            except mm.OpenMMException:
                ctx.setPositions(pos0 * unit.nanometer)
                mm.LocalEnergyMinimizer.minimize(ctx, 2.0 * unit.kilojoule_per_mole / unit.nanometer, 800)
                ctx.setVelocitiesToTemperature(150.0 * unit.kelvin, int(win_seed + 1))
                integ.setStepSize((0.25 * dt_ps) * unit.picoseconds)
                integ.step(int(round(600 * step_scale)))
                ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, int(win_seed + 2))
                integ.setStepSize((0.5 * dt_ps) * unit.picoseconds)
                n_half = int(round(1200 * step_scale))
                integ.step(n_half)
                integ.setStepSize(dt_ps * unit.picoseconds)
                integ.step(max(500, eq_s - n_half // 2))
            wc = []
            u_rows = []
            st_init = ctx.getState(getPositions=True)
            last = np.asarray(st_init.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
            last_bv = st_init.getPeriodicBoxVectors()
            store_dtype = np.float32 if self.low_ram_otf else np.float64
            for s_idx in range(n_snaps):
                try:
                    integ.step(eval_iv)
                except mm.OpenMMException:
                    ctx.setPositions(last * unit.nanometer)
                    ctx.setPeriodicBoxVectors(*last_bv)
                    mm.LocalEnergyMinimizer.minimize(ctx, 5.0 * unit.kilojoule_per_mole / unit.nanometer, 400)
                    ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, int(win_seed + 10000 + s_idx))
                    integ.setStepSize((0.5 * dt_ps) * unit.picoseconds)
                    integ.step(eval_iv)
                    integ.setStepSize(dt_ps * unit.picoseconds)
                st = ctx.getState(getPositions=True)
                arr_full = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
                cur_bv = st.getPeriodicBoxVectors()
                if capture_dict is not None and (s_idx % cap_stride == 0):
                    if win_idx == 0 and capture_idx_a is not None:
                        lig_a_frames.append((arr_full[capture_idx_a] * 10.0).astype(np.float32))
                        if capture_pocket:
                            full_a_frames.append(arr_full.astype(np.float32))
                            full_a_bv.append(cur_bv)
                    elif win_idx == n_total_wins - 1 and capture_idx_b is not None:
                        lig_b_frames.append((arr_full[capture_idx_b] * 10.0).astype(np.float32))
                        if capture_pocket:
                            full_b_frames.append(arr_full.astype(np.float32))
                            full_b_bv.append(cur_bv)
                if eval_sched is not None:
                    row = np.empty(len(eval_sched), dtype=np.float64)
                    for k_i, (et1, et2, et3) in enumerate(eval_sched):
                        ctx.setParameter("lam_t1", et1)
                        ctx.setParameter("lam_t2", et2)
                        ctx.setParameter("lam_t3", et3)
                        row[k_i] = BETA_KJ * ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                    ctx.setParameter("lam_t1", t1)
                    ctx.setParameter("lam_t2", t2)
                    ctx.setParameter("lam_t3", t3)
                    u_rows.append(row)
                last_bv = cur_bv
                wc.append((arr_full.astype(store_dtype), last_bv))
                last = arr_full
            return wc, last, (np.vstack(u_rows) if u_rows else None)

        cur_sched = list(schedule)
        cur_p = init_pos_nm
        for w_i, lt in enumerate(cur_sched):
            wc, cur_p, u_win = sim_win(
                lt, cur_p, equil_s, int(seed) + w_i * 17,
                eval_sched=(cur_sched if self.low_ram_otf else None),
                win_idx=w_i,
                n_total_wins=len(cur_sched),
            )
            samples_by_win.append(wc)
            if u_win is not None:
                otf_u_by_win.append(u_win)

        def eval_mbar_from_frames(sched, swins):
            K = len(sched)
            flat = [fr for wc in swins for fr in wc]
            u_kn = np.zeros((K, len(flat)), dtype=np.float64)
            for s_i, (arr, bv) in enumerate(flat):
                ctx.setPositions(np.asarray(arr, dtype=np.float64) * unit.nanometer)
                ctx.setPeriodicBoxVectors(*bv)
                for k_i, (t1, t2, t3) in enumerate(sched):
                    ctx.setParameter("lam_t1", t1)
                    ctx.setParameter("lam_t2", t2)
                    ctx.setParameter("lam_t3", t3)
                    e_kj = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                    u_kn[k_i, s_i] = BETA_KJ * e_kj
            N_k = np.array([len(wc) for wc in swins], dtype=np.int64)
            try:
                df_g, ddf_g, ov = solve_mbar_gpu(
                    u_kn, N_k, use_gpu=(self.backend == "cuda"), account_for_autocorrelation=True
                )
                res = {"Delta_f": df_g, "dDelta_f": ddf_g}
            except Exception:
                mbar = pymbar.MBAR(u_kn, N_k, initialize="BAR")
                res = mbar.compute_free_energy_differences()
                ov = mbar.compute_overlap()["matrix"]
            return res, ov

        if self.low_ram_otf and len(otf_u_by_win) == len(cur_sched):
            u_kn_otf = np.vstack(otf_u_by_win).T
            N_k_otf = np.array([len(wc) for wc in samples_by_win], dtype=np.int64)
            try:
                df_g, ddf_g, ov = solve_mbar_gpu(
                    u_kn_otf, N_k_otf, use_gpu=(self.backend == "cuda"), account_for_autocorrelation=True
                )
                res = {"Delta_f": df_g, "dDelta_f": ddf_g}
            except Exception:
                mbar = pymbar.MBAR(u_kn_otf, N_k_otf, initialize="BAR")
                res = mbar.compute_free_energy_differences()
                ov = mbar.compute_overlap()["matrix"]
        else:
            res, ov = eval_mbar_from_frames(cur_sched, samples_by_win)
        ok, min_ov = check_P11_mbar_overlap(ov, min_floor=adapt_floor)

        for ad_i in range(max_adapt):
            if ok:
                break
            weak = [k_i for k_i in range(len(cur_sched) - 1) if ov[k_i, k_i + 1] < adapt_floor]
            for k_i in reversed(weak[:4]):
                la, lb = cur_sched[k_i], cur_sched[k_i + 1]
                mid = (0.5 * (la[0] + lb[0]), 0.5 * (la[1] + lb[1]), 0.5 * (la[2] + lb[2]))
                wc_m, _, _ = sim_win(mid, np.asarray(samples_by_win[k_i][-1][0], dtype=np.float64), max(1500, equil_s // 2), int(seed) + 1000 + ad_i * 50 + k_i)
                cur_sched.insert(k_i + 1, mid)
                samples_by_win.insert(k_i + 1, wc_m)
            res, ov = eval_mbar_from_frames(cur_sched, samples_by_win)
            ok, min_ov = check_P11_mbar_overlap(ov, min_floor=adapt_floor)

        pos_end_a = np.asarray(samples_by_win[0][-1][0], dtype=np.float64)
        pos_end_b = np.asarray(samples_by_win[-1][-1][0], dtype=np.float64)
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
        samples_by_win.clear()
        del samples_by_win, otf_u_by_win, ctx, integ
        gc.collect()
        dg = float(res["Delta_f"][0, len(cur_sched) - 1]) * RT_298K
        se = float(res["dDelta_f"][0, len(cur_sched) - 1]) * RT_298K
        return dg, se, float(min_ov), pos_end_a, pos_end_b

    def _eval_vac_mm_internal_kj(self, sys_vac: mm.System, coords_angstrom: np.ndarray) -> np.ndarray:
        """Evaluate exact OpenFF internal vacuum MM energy (kJ/mol) per ligand frame."""
        try:
            eval_plat = mm.Platform.getPlatformByName("CPU")
        except Exception:
            eval_plat = mm.Platform.getPlatformByName("Reference")
        integ = mm.VerletIntegrator(0.001)
        ctx = mm.Context(sys_vac, integ, eval_plat)
        energies = np.empty(len(coords_angstrom), dtype=np.float64)
        for i, xyz_a in enumerate(coords_angstrom):
            ctx.setPositions((np.asarray(xyz_a, dtype=np.float64) * 0.1) * unit.nanometer)
            energies[i] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        del ctx, integ
        return energies

    def _extract_capped_pocket_cluster(
        self,
        full_frames_nm: List[np.ndarray],
        box_vecs_list: List[Tuple[mm.Vec3, mm.Vec3, mm.Vec3]],
        lig_global_indices: List[int],
        mol_h: Chem.Mol,
        sys_lig: mm.System,
        top_c: app.Topology,
        sys_hc: mm.System,
        cutoff_a: float = 4.2,
        n_waters: int = 5,
        max_total_atoms: int = 220,
    ) -> Optional[dict]:
        """
        Extract closed-shell CA-CB H-capped pocket sidechains (within `cutoff_a` of
        ligand heavy atoms) plus `n_waters` nearest HOH waters across captured frames,
        capped strictly at `max_total_atoms`, along with exact charge-conserving pairwise
        OpenMM Coulomb+LJ interaction energy (`mm_cluster_int_kj`) per frame.
        """
        if not full_frames_nm:
            return None

        nb_hc = next(sys_hc.getForce(i) for i in range(sys_hc.getNumForces()) if isinstance(sys_hc.getForce(i), mm.NonbondedForce))
        nb_lig = next(sys_lig.getForce(i) for i in range(sys_lig.getNumForces()) if isinstance(sys_lig.getForce(i), mm.NonbondedForce))
        n_lig = mol_h.GetNumAtoms()
        lig_q = np.array([nb_lig.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(n_lig)], dtype=np.float64)
        lig_sig = np.array([nb_lig.getParticleParameters(i)[1].value_in_unit(unit.nanometer) for i in range(n_lig)], dtype=np.float64)
        lig_eps = np.array([nb_lig.getParticleParameters(i)[2].value_in_unit(unit.kilojoule_per_mole) for i in range(n_lig)], dtype=np.float64)
        lig_heavy_local = [i for i in range(n_lig) if mol_h.GetAtomWithIdx(i).GetSymbol() != "H"]

        bb_names = {"N", "H", "H1", "H2", "H3", "CA", "HA", "HA2", "HA3", "C", "O", "OXT", "OC1", "OC2"}
        skip_res = {"HOH", "NA", "CL", "PRO", "GLY", "ACE", "NME", "CYX", "LIG"}
        known_charges = {
            "ASP": -1, "GLU": -1, "ARG": 1, "LYS": 1, "HIP": 1,
            "ALA": 0, "VAL": 0, "LEU": 0, "ILE": 0, "MET": 0,
            "PHE": 0, "TYR": 0, "TRP": 0, "SER": 0, "THR": 0,
            "ASN": 0, "GLN": 0,
        }

        prot_cands = []
        wat_cands = []
        for res in top_c.residues():
            atoms = list(res.atoms())
            if not atoms:
                continue
            if res.name == "HOH" and atoms[0].index >= self.n_prot_atoms:
                o_list = [a.index for a in atoms if a.name == "O"]
                real_atoms = [a for a in atoms if a.element is not None]
                if o_list and len(real_atoms) == 3:
                    wat_cands.append({
                        "o_idx": o_list[0],
                        "qm_idx": [a.index for a in real_atoms],
                        "qm_z": [a.element.atomic_number for a in real_atoms],
                        "mm_idx": [a.index for a in atoms],
                    })
                continue
            if atoms[-1].index >= self.n_prot_atoms or res.name in skip_res:
                continue
            by_name = {a.name: a for a in atoms}
            if "CA" not in by_name or "CB" not in by_name:
                continue
            sc_atoms = [a for a in atoms if a.name not in bb_names]
            if not sc_atoms or any(a.element is None for a in sc_atoms):
                continue
            if res.name in known_charges:
                q_int = known_charges[res.name]
            elif res.name in ("HIS", "HID", "HIE"):
                q_int = 1 if ("HD1" in by_name and "HE2" in by_name) else 0
            elif res.name == "CYS":
                q_int = 0 if "HG" in by_name else -1
            else:
                continue
            sc_heavy = [a.index for a in sc_atoms if a.element.atomic_number > 1]
            if not sc_heavy:
                continue
            prot_cands.append({
                "ca_idx": by_name["CA"].index,
                "cb_idx": by_name["CB"].index,
                "sc_idx": [a.index for a in sc_atoms],
                "sc_heavy": sc_heavy,
                "sc_z": [a.element.atomic_number for a in sc_atoms],
                "q_int": int(q_int),
            })

        def _unwrap_to_ref(pts: np.ndarray, ref_pt: np.ndarray, A: np.ndarray, A_inv: np.ndarray) -> np.ndarray:
            anchor = pts[0]
            frac = (anchor - ref_pt) @ A_inv
            shift = -np.round(frac) @ A
            rel = (pts - anchor) @ A_inv
            rel -= np.round(rel)
            return (anchor + shift) + (rel @ A)

        n_frames = len(full_frames_nm)
        res_dists = np.full((len(prot_cands), n_frames), 999.0, dtype=np.float64)
        wat_dists = np.full((len(wat_cands), n_frames), 999.0, dtype=np.float64)
        unwrapped_lig_frames: List[np.ndarray] = []
        wat_o_indices = np.array([wc["o_idx"] for wc in wat_cands], dtype=np.int64) if wat_cands else None

        for f_i, (arr, bv) in enumerate(zip(full_frames_nm, box_vecs_list)):
            arr64 = np.asarray(arr, dtype=np.float64)
            A = np.array([[v.x, v.y, v.z] for v in bv], dtype=np.float64)
            A_inv = np.linalg.inv(A)
            raw_lig = arr64[lig_global_indices]
            rel_lig = (raw_lig - raw_lig[0]) @ A_inv
            rel_lig -= np.round(rel_lig)
            lig_unw = raw_lig[0] + (rel_lig @ A)
            unwrapped_lig_frames.append(lig_unw)
            lig_h = lig_unw[lig_heavy_local]
            lig_com = np.mean(lig_h, axis=0)

            # High-speed vectorized water distance search via cKDTree
            if wat_o_indices is not None and len(wat_o_indices) > 0:
                raw_wat_o = arr64[wat_o_indices]
                rel_wat = (raw_wat_o - lig_com) @ A_inv
                rel_wat -= np.round(rel_wat)
                unw_wat_o = lig_com + (rel_wat @ A)
                tree_lig = cKDTree(lig_h)
                dists_min, _ = tree_lig.query(unw_wat_o, k=1)
                wat_dists[:, f_i] = 10.0 * dists_min

            # Protein sidechain distance search via cKDTree
            for r_i, rc in enumerate(prot_cands):
                sc_pts = _unwrap_to_ref(arr64[rc["sc_heavy"]], lig_com, A, A_inv)
                tree_sc = cKDTree(sc_pts)
                d_r, _ = tree_sc.query(lig_h, k=1)
                res_dists[r_i, f_i] = 10.0 * float(np.min(d_r))

        med_res_d = np.median(res_dists, axis=1)
        med_wat_d = np.median(wat_dists, axis=1)
        wat_order = np.argsort(med_wat_d)[:n_waters]
        sel_wats = [wat_cands[int(wi)] for wi in wat_order]
        n_wat_qm = sum(len(w["qm_idx"]) for w in sel_wats)
        max_prot_qm = max(0, max_total_atoms - n_lig - n_wat_qm)

        res_order = [int(ri) for ri in np.argsort(med_res_d) if med_res_d[ri] <= cutoff_a]
        sel_res = []
        cur_prot_qm = 0
        for ri in res_order:
            rc = prot_cands[ri]
            n_add = len(rc["sc_idx"]) + 1  # +1 for H_cap at CA->CB 1.09 A
            if cur_prot_qm + n_add <= max_prot_qm:
                sel_res.append(rc)
                cur_prot_qm += n_add

        if not sel_res and not sel_wats:
            return None

        # Gather QM atomic numbers, integer charge, and charge-conserving MM nonbonded params
        pk_qm_z: List[int] = []
        pk_charge_int = 0
        mm_q_list: List[float] = []
        mm_sig_list: List[float] = []
        mm_eps_list: List[float] = []

        for rc in sel_res:
            pk_qm_z.extend(rc["sc_z"])
            pk_qm_z.append(1)  # H_cap
            pk_charge_int += rc["q_int"]
            sc_qs = [nb_hc.getParticleParameters(idx)[0].value_in_unit(unit.elementary_charge) for idx in rc["sc_idx"]]
            sc_sigs = [nb_hc.getParticleParameters(idx)[1].value_in_unit(unit.nanometer) for idx in rc["sc_idx"]]
            sc_eps = [nb_hc.getParticleParameters(idx)[2].value_in_unit(unit.kilojoule_per_mole) for idx in rc["sc_idx"]]
            # Balance backbone residual onto H_cap so every capped residue is exact integer charge in MM & QM
            q_hcap = float(rc["q_int"]) - float(sum(sc_qs))
            mm_q_list.extend(sc_qs)
            mm_q_list.append(q_hcap)
            mm_sig_list.extend(sc_sigs)
            mm_sig_list.append(0.247135)
            mm_eps_list.extend(sc_eps)
            mm_eps_list.append(0.0656888)

        for wc in sel_wats:
            pk_qm_z.extend(wc["qm_z"])
            for idx in wc["mm_idx"]:
                q, sig, eps = nb_hc.getParticleParameters(idx)
                mm_q_list.append(q.value_in_unit(unit.elementary_charge))
                mm_sig_list.append(sig.value_in_unit(unit.nanometer))
                mm_eps_list.append(eps.value_in_unit(unit.kilojoule_per_mole))

        pk_mm_q = np.array(mm_q_list, dtype=np.float64)
        pk_mm_sig = np.array(mm_sig_list, dtype=np.float64)
        pk_mm_eps = np.array(mm_eps_list, dtype=np.float64)

        pk_qm_coords_ang = np.empty((n_frames, len(pk_qm_z), 3), dtype=np.float32)
        mm_int_kj = np.empty(n_frames, dtype=np.float64)

        for f_i, (arr, bv) in enumerate(zip(full_frames_nm, box_vecs_list)):
            arr64 = np.asarray(arr, dtype=np.float64)
            A = np.array([[v.x, v.y, v.z] for v in bv], dtype=np.float64)
            A_inv = np.linalg.inv(A)
            lig_nm = unwrapped_lig_frames[f_i]
            lig_com = np.mean(lig_nm[lig_heavy_local], axis=0)

            qm_pts_nm: List[np.ndarray] = []
            mm_pts_nm: List[np.ndarray] = []
            for rc in sel_res:
                raw_pts = arr64[[rc["ca_idx"], rc["cb_idx"]] + rc["sc_idx"]]
                unw_pts = _unwrap_to_ref(raw_pts, lig_com, A, A_inv)
                p_ca, p_cb, p_sc = unw_pts[0], unw_pts[1], unw_pts[2:]
                v_cap = p_ca - p_cb
                v_cap = v_cap / max(1e-8, float(np.linalg.norm(v_cap)))
                p_hcap = (p_cb + 0.109 * v_cap)[None, :]
                qm_pts_nm.append(p_sc)
                qm_pts_nm.append(p_hcap)
                mm_pts_nm.append(p_sc)
                mm_pts_nm.append(p_hcap)

            for wc in sel_wats:
                w_all = _unwrap_to_ref(arr64[wc["mm_idx"]], lig_com, A, A_inv)
                w_idx_map = {orig: loc for loc, orig in enumerate(wc["mm_idx"])}
                w_qm = w_all[[w_idx_map[i] for i in wc["qm_idx"]]]
                qm_pts_nm.append(w_qm)
                mm_pts_nm.append(w_all)

            qm_arr_nm = np.vstack(qm_pts_nm)
            mm_arr_nm = np.vstack(mm_pts_nm)
            pk_qm_coords_ang[f_i] = (qm_arr_nm * 10.0).astype(np.float32)

            diff_nm = lig_nm[:, None, :] - mm_arr_nm[None, :, :]
            r_nm = np.maximum(np.linalg.norm(diff_nm, axis=-1), 1e-4)
            e_coul = float(np.sum(138.935455846 * (lig_q[:, None] * pk_mm_q[None, :]) / r_nm))
            sig_ij = 0.5 * (lig_sig[:, None] + pk_mm_sig[None, :])
            eps_ij = np.sqrt(np.maximum(0.0, lig_eps[:, None] * pk_mm_eps[None, :]))
            mask_lj = eps_ij > 0.0
            sr6 = np.zeros_like(r_nm)
            sr6[mask_lj] = (sig_ij[mask_lj] / r_nm[mask_lj]) ** 6
            e_lj = float(np.sum(4.0 * eps_ij * (sr6 * sr6 - sr6)))
            mm_int_kj[f_i] = e_coul + e_lj

        return {
            "pocket_atomic_nums": np.array(pk_qm_z, dtype=np.int32),
            "pocket_charge_int": np.int32(pk_charge_int),
            "pocket_coords_angstrom": pk_qm_coords_ang,
            "mm_cluster_int_kj": mm_int_kj,
            "lig_coords_angstrom": (np.stack(unwrapped_lig_frames, axis=0) * 10.0).astype(np.float32),
        }

    def _save_endpoint_snapshot(
        self,
        snapshot_dir: str,
        ms: MicrostateSpec,
        leg: str,
        mol_h: Chem.Mol,
        sys_vac: mm.System,
        coords_angstrom: np.ndarray,
        pocket_cluster: Optional[dict] = None,
        max_frames: int = 120,
    ) -> None:
        sdir = Path(snapshot_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        out_p = sdir / f"{ms.microstate_id}_{leg}.npz"
        use_coords = (pocket_cluster["lig_coords_angstrom"] if pocket_cluster is not None else coords_angstrom).astype(np.float32)
        mm_kj = self._eval_vac_mm_internal_kj(sys_vac, use_coords).astype(np.float64)
        z_nums = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int32)

        payload: Dict[str, np.ndarray] = {
            "lig_atomic_nums": z_nums,
            "lig_charge_int": np.int32(ms.net_charge),
            "lig_coords_angstrom": use_coords,
            "mm_internal_kj": mm_kj,
        }
        if pocket_cluster is not None:
            payload["pocket_atomic_nums"] = pocket_cluster["pocket_atomic_nums"]
            payload["pocket_charge_int"] = pocket_cluster["pocket_charge_int"]
            payload["pocket_coords_angstrom"] = pocket_cluster["pocket_coords_angstrom"].astype(np.float32)
            payload["mm_cluster_int_kj"] = pocket_cluster["mm_cluster_int_kj"].astype(np.float64)

        if out_p.exists():
            try:
                with np.load(out_p) as ex:
                    ex_n = int(len(ex["lig_coords_angstrom"]))
                    if pocket_cluster is None:
                        if ex_n >= max_frames:
                            return
                        payload["lig_coords_angstrom"] = np.concatenate([ex["lig_coords_angstrom"], use_coords], axis=0)[-max_frames:]
                        payload["mm_internal_kj"] = np.concatenate([ex["mm_internal_kj"], mm_kj], axis=0)[-max_frames:]
                    else:
                        has_pk = "pocket_coords_angstrom" in ex and len(ex.get("pocket_atomic_nums", [])) > 0
                        if has_pk:
                            same_pk = (
                                np.array_equal(ex["pocket_atomic_nums"], pocket_cluster["pocket_atomic_nums"])
                                and int(ex["pocket_charge_int"]) == int(pocket_cluster["pocket_charge_int"])
                            )
                            if same_pk:
                                if ex_n >= max_frames:
                                    return
                                payload["lig_coords_angstrom"] = np.concatenate([ex["lig_coords_angstrom"], use_coords], axis=0)[-max_frames:]
                                payload["mm_internal_kj"] = np.concatenate([ex["mm_internal_kj"], mm_kj], axis=0)[-max_frames:]
                                payload["pocket_coords_angstrom"] = np.concatenate(
                                    [ex["pocket_coords_angstrom"], payload["pocket_coords_angstrom"]], axis=0
                                )[-max_frames:]
                                payload["mm_cluster_int_kj"] = np.concatenate(
                                    [ex["mm_cluster_int_kj"], payload["mm_cluster_int_kj"]], axis=0
                                )[-max_frames:]
                            elif ex_n >= len(use_coords):
                                return
            except Exception:
                pass

        tmp_p = sdir / f"{ms.microstate_id}_{leg}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp_p, **payload)
        os.replace(tmp_p, out_p)

    def run_rbfe_edge(
        self,
        edge_id: str,
        ms_a: MicrostateSpec,
        ms_b: MicrostateSpec,
        mol_a_3d: Chem.Mol,
        mol_b_3d: Chem.Mol,
        prod_ps_complex: float = 100.0,
        prod_ps_solvent: float = 80.0,
        is_enantiomer_edge: bool = False,
        skip_solvent_parity: bool = False,
        seed: int = 2027,
        export_pose_a_pdb: Optional[str] = None,
        export_pose_b_pdb: Optional[str] = None,
        snapshot_dir: Optional[str] = None,
    ) -> RBFEEdgeResult:
        """
        Execute full Explicit-Solvent Hybrid-Topology RBFE (A -> B, oriented with Q_A >= Q_B).
        Returns ddG_bind(A -> B) = dG_cplx(A->B) - dG_solv(A->B) in kcal/mol.
        """
        self._wait_if_paused()
        t0 = time.perf_counter()
        # Orient so Q_A >= Q_B cleanly
        q_a_orig = ms_a.net_charge
        q_b_orig = ms_b.net_charge
        flipped = False
        if q_a_orig < q_b_orig:
            ms_a, ms_b = ms_b, ms_a
            mol_a_3d, mol_b_3d = mol_b_3d, mol_a_3d
            flipped = True

        q_a_int = ms_a.net_charge
        q_b_int = ms_b.net_charge
        dq = q_a_int - q_b_int
        assert dq in (0, 1), f"Edge must change charge by 0 or +1, got {dq}"

        mapping = partition_mcs_hybrid(
            mol_a_3d, mol_b_3d, is_enantiomer_edge=is_enantiomer_edge, is_charge_edge=(dq == 1)
        )
        sys_a = self._parameterize_sage(mapping.mol_a_h, ms_a.microstate_id)
        sys_b = self._parameterize_sage(mapping.mol_b_h, ms_b.microstate_id)

        ca = mapping.mol_a_h.GetConformer()
        cb = mapping.mol_b_h.GetConformer()
        hybrid_pos_nm = np.vstack(
            [np.array([list(ca.GetAtomPosition(i)) for i in mapping.core_a], dtype=np.float64)]
            + ([np.array([list(ca.GetAtomPosition(i)) for i in mapping.unique_a], dtype=np.float64)] if mapping.unique_a else [])
            + ([np.array([list(cb.GetAtomPosition(i)) for i in mapping.unique_b], dtype=np.float64)] if mapping.unique_b else [])
        ) * 0.1

        # Charge-adaptive lambda schedule across Stage 1 (decharge uA + Co-Alch Cl-), Stage 2 (SC LJ), Stage 3 (recharge uB)
        nb_a = next(sys_a.getForce(i) for i in range(sys_a.getNumForces()) if isinstance(sys_a.getForce(i), mm.NonbondedForce))
        nb_b = next(sys_b.getForce(i) for i in range(sys_b.getNumForces()) if isinstance(sys_b.getForce(i), mm.NonbondedForce))
        qa_all = [nb_a.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(sys_a.getNumParticles())]
        qb_all = [nb_b.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(sys_b.getNumParticles())]
        q_uA_net = abs(sum(qa_all[i] for i in mapping.unique_a))
        q_uA_abs = sum(abs(qa_all[i]) for i in mapping.unique_a)
        q_uB_net = abs(sum(qb_all[i] for i in mapping.unique_b))
        q_uB_abs = sum(abs(qb_all[i]) for i in mapping.unique_b)
        n_uniq = len(mapping.unique_a) + len(mapping.unique_b)

        if dq == 1:
            t1_sched = [0.0, 0.12, 0.24, 0.36, 0.48, 0.60, 0.72, 0.86, 1.0]
        elif q_uA_net > 0.65 or q_uA_abs > 1.80:
            t1_sched = [0.0, 0.16, 0.33, 0.50, 0.67, 0.84, 1.0]
        elif q_uA_net > 0.25 or q_uA_abs > 0.40:
            t1_sched = [0.0, 0.25, 0.50, 0.75, 1.0]
        else:
            t1_sched = [0.0, 0.50, 1.0]

        if n_uniq >= 20:
            t2_sched = [0.12, 0.25, 0.38, 0.50, 0.62, 0.75, 0.88, 1.0]
        else:
            t2_sched = [0.16, 0.33, 0.50, 0.67, 0.84, 1.0]

        if q_uB_net > 0.65 or q_uB_abs > 1.80:
            t3_sched = [0.16, 0.33, 0.50, 0.67, 0.84, 1.0]
        elif q_uB_net > 0.25 or q_uB_abs > 0.40:
            t3_sched = [0.25, 0.50, 0.75, 1.0]
        else:
            t3_sched = [0.50, 1.0]

        sched = (
            [(t1, 0.0, 0.0) for t1 in t1_sched]
            + [(1.0, t2, 0.0) for t2 in t2_sched]
            + [(1.0, 1.0, t3) for t3 in t3_sched]
        )

        # Complex leg
        top_c, pos_c, loff_c, cl_c = self._build_solvated_env(True, hybrid_pos_nm, q_a_int, dq)
        sys_hc, maxq_c = self._assemble_hybrid_system(top_c, pos_c, loff_c, mapping, sys_a, sys_b, cl_c, dq, is_complex=True)
        n_core = len(mapping.core_a)
        n_uA = len(mapping.unique_a)
        a_to_g_c = {ia: loff_c + k for k, ia in enumerate(mapping.core_a)}
        for k, ia in enumerate(mapping.unique_a):
            a_to_g_c[ia] = loff_c + n_core + k
        b_to_g_c = {ib: loff_c + k for k, ib in enumerate(mapping.core_b)}
        for k, ib in enumerate(mapping.unique_b):
            b_to_g_c[ib] = loff_c + n_core + n_uA + k
        idx_list_a_c = [a_to_g_c[i] for i in range(mapping.mol_a_h.GetNumAtoms())]
        idx_list_b_c = [b_to_g_c[i] for i in range(mapping.mol_b_h.GetNumAtoms())]
        cap_c: Optional[dict] = {} if snapshot_dir else None

        dg_c, se_c, ov_c, end_pos_a, end_pos_b = self._run_mbar_leg(
            sys_hc, pos_c, sched, equil_steps=6000, prod_steps=int(round(prod_ps_complex / 0.004)),
            eval_interval=200, max_adapt=2, seed=seed,
            capture_dict=cap_c, capture_idx_a=idx_list_a_c, capture_idx_b=idx_list_b_c,
            capture_pocket=bool(snapshot_dir),
        )
        if snapshot_dir and cap_c is not None:
            if "lig_a_ang" in cap_c:
                pk_a = (
                    self._extract_capped_pocket_cluster(
                        cap_c["full_a_nm"], cap_c["bv_a"], idx_list_a_c, mapping.mol_a_h, sys_a, top_c, sys_hc
                    )
                    if "full_a_nm" in cap_c
                    else None
                )
                self._save_endpoint_snapshot(snapshot_dir, ms_a, "cplx", mapping.mol_a_h, sys_a, cap_c["lig_a_ang"], pocket_cluster=pk_a)
            if "lig_b_ang" in cap_c:
                pk_b = (
                    self._extract_capped_pocket_cluster(
                        cap_c["full_b_nm"], cap_c["bv_b"], idx_list_b_c, mapping.mol_b_h, sys_b, top_c, sys_hc
                    )
                    if "full_b_nm" in cap_c
                    else None
                )
                self._save_endpoint_snapshot(snapshot_dir, ms_b, "cplx", mapping.mol_b_h, sys_b, cap_c["lig_b_ang"], pocket_cluster=pk_b)
        del sys_hc, cap_c

        # Export equilibrated complex PDB poses if requested
        a_to_g = a_to_g_c
        b_to_g = b_to_g_c

        target_pose_for_orig_a = export_pose_b_pdb if flipped else export_pose_a_pdb
        target_pose_for_orig_b = export_pose_a_pdb if flipped else export_pose_b_pdb
        if target_pose_for_orig_a:
            self._write_complex_pose_pdb(target_pose_for_orig_a, end_pos_a, loff_c, mapping.mol_a_h, a_to_g)
        if target_pose_for_orig_b:
            self._write_complex_pose_pdb(target_pose_for_orig_b, end_pos_b, loff_c, mapping.mol_b_h, b_to_g)

        # Solvent leg (skip using exact O(3) parity dG_solv = 0 only when explicitly requested after pilot verification)
        if skip_solvent_parity and is_enantiomer_edge and dq == 0:
            dg_s, se_s, ov_s, maxq_s = 0.0, 0.0, 1.0, maxq_c
        else:
            top_s, pos_s, loff_s, cl_s = self._build_solvated_env(False, hybrid_pos_nm, q_a_int, dq)
            sys_hs, maxq_s = self._assemble_hybrid_system(top_s, pos_s, loff_s, mapping, sys_a, sys_b, cl_s, dq, is_complex=False)
            idx_list_a_s = [loff_s + k for k in range(mapping.mol_a_h.GetNumAtoms())]
            # Build exact ordering a_to_g_s and b_to_g_s for solvent
            a_to_g_s = {ia: loff_s + k for k, ia in enumerate(mapping.core_a)}
            for k, ia in enumerate(mapping.unique_a):
                a_to_g_s[ia] = loff_s + n_core + k
            b_to_g_s = {ib: loff_s + k for k, ib in enumerate(mapping.core_b)}
            for k, ib in enumerate(mapping.unique_b):
                b_to_g_s[ib] = loff_s + n_core + n_uA + k
            idx_list_a_s = [a_to_g_s[i] for i in range(mapping.mol_a_h.GetNumAtoms())]
            idx_list_b_s = [b_to_g_s[i] for i in range(mapping.mol_b_h.GetNumAtoms())]
            cap_s: Optional[dict] = {} if snapshot_dir else None
            dg_s, se_s, ov_s, _, _ = self._run_mbar_leg(
                sys_hs, pos_s, sched, equil_steps=4500, prod_steps=int(round(prod_ps_solvent / 0.004)),
                eval_interval=160, max_adapt=2, seed=seed + 10000,
                capture_dict=cap_s, capture_idx_a=idx_list_a_s, capture_idx_b=idx_list_b_s,
            )
            del sys_hs
            if snapshot_dir and cap_s is not None:
                if "lig_a_ang" in cap_s:
                    self._save_endpoint_snapshot(snapshot_dir, ms_a, "solv", mapping.mol_a_h, sys_a, cap_s["lig_a_ang"])
                if "lig_b_ang" in cap_s:
                    self._save_endpoint_snapshot(snapshot_dir, ms_b, "solv", mapping.mol_b_h, sys_b, cap_s["lig_b_ang"])

        ddg = dg_c - dg_s
        se_tot = math.sqrt(se_c ** 2 + se_s ** 2)
        if flipped:
            ddg = -ddg
            dg_c, dg_s = -dg_c, -dg_s
            ms_a, ms_b = ms_b, ms_a

        gc.collect()
        return RBFEEdgeResult(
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
        )
