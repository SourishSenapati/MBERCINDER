"""
Module 2: Crystallographic Core-Constrained 3D Pose & Multi-Orientation Ensemble Engine
for the Alchemistry 2027 DENV-2 NS2B-NS3 Antiviral Blind Challenge.

Implements:
1. Exact heavy-atom coordinate & bond-order reconstruction of reference ligand A_027
   from `alchemistry-2027-challenge_reference_complex.pdb` (0.000 A core RMSD).
2. Explicit enumeration of BOTH asymmetric anilide ring-flip orientations (0 deg vs
   180 deg around N_amide-C_ipso) and multiple S1 amine puckers/rotamers using
   crystallographic coordinate-locked ETKDGv3 embedding.
3. Pocket-excluded-volume + H-bond/salt-bridge (ASP129, PHE130:O, GLY159:O, ASP81,
   GLY82:O, ASP75, ASN152, SER135) pre-ranking and MMFF94s constrained refinement
   prior to full OpenMM 8.6.1 CUDA flexible-pocket simulation.

Licenses: Uses RDKit (BSD-3-Clause).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdFMCS, rdMolAlign, rdMolTransforms

from chemistry_pka_stereo import CompoundEnsemble, MicrostateSpec


@dataclasses.dataclass
class PoseCandidate:
    """Represents a 3D bound pose of a specific ligand microstate in the DENV-2 pocket."""

    microstate_id: str
    orientation_idx: int  # 0 or 1 for anilide flip
    conformer_idx: int
    mol_3d: Chem.Mol  # Single-conformer protonated RDKit Mol in exact PDB coordinate frame
    core_rmsd_a: float
    mmff_internal_kcal: float
    mmff_strain_kcal: float
    pocket_clash_score: float
    pocket_hbond_elec_score: float


def load_reference_crystal_ligand_a027(pdb_path: str, a027_smiles: str) -> Chem.Mol:
    """
    Reconstruct the 27-heavy-atom crystallographic A_027 ligand with exact X-ray
    3D coordinates and sanitized aromatic/amide bond orders.
    """
    lig_lines = []
    with open(pdb_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("HETATM") and line[17:20].strip() == "LIG":
                lig_lines.append(line)
    pdb_block = "".join(lig_lines)
    raw_pdb_mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True, proximityBonding=True)
    tmpl = Chem.MolFromSmiles(a027_smiles)
    ref_mol = AllChem.AssignBondOrdersFromTemplate(tmpl, raw_pdb_mol)
    Chem.SanitizeMol(ref_mol)
    return ref_mol


def load_pocket_environment(repaired_receptor_pdb: str, ref_lig_mol: Chem.Mol, cutoff_a: float = 8.5) -> Dict[str, np.ndarray]:
    """
    Extract heavy-atom coordinates, approximate Amber partial charges, and key H-bond
    acceptor/donor anchors within `cutoff_a` of the reference ligand for fast steric
    and directional H-bond pre-filtering of 24+ rotamer candidates per microstate.
    """
    lig_conf = ref_lig_mol.GetConformer()
    lig_xyz = np.array([list(lig_conf.GetAtomPosition(i)) for i in range(ref_lig_mol.GetNumAtoms())])

    env_xyz = []
    env_radii = []
    env_q = []
    key_anchors = {}

    vdw_map = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "H": 1.10}

    with open(repaired_receptor_pdb, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            aname = line[12:16].strip()
            resn = line[17:20].strip()
            ch = line[21]
            resi = int(line[22:26])
            elem = line[76:78].strip() or aname[0]
            if elem == "H":
                continue
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            min_d = float(np.min(np.linalg.norm(lig_xyz - xyz, axis=1)))
            if min_d <= cutoff_a:
                env_xyz.append(xyz)
                env_radii.append(vdw_map.get(elem, 1.70))
                # Heuristic formal/polar partial charge for fast rotamer pre-screen
                q = 0.0
                if resn in ("ASP", "GLU") and aname in ("OD1", "OD2", "OE1", "OE2"):
                    q = -0.65
                elif resn in ("LYS", "ARG") and aname in ("NZ", "NH1", "NH2", "NE"):
                    q = +0.50
                elif aname == "O":
                    q = -0.50
                elif elem == "O":
                    q = -0.40
                elif elem == "N":
                    q = -0.30
                env_q.append(q)

            # Record key crystallographic subsite anchors (in original PDB numbering or PDBFixer sequential numbering)
            key_anchors[(ch, resn, resi, aname)] = xyz

    return {
        "xyz": np.array(env_xyz, dtype=np.float64),
        "radii": np.array(env_radii, dtype=np.float64),
        "q": np.array(env_q, dtype=np.float64),
        "anchors": key_anchors,
    }


# 19-heavy-atom conserved scaffold common to all 54 test molecules:
# 2-aminobenzimidazole-5-carboxanilide with [nH] locked on the C7a side (2-CH bridge from C=O),
# allowing both neutral [nX2] and protonated [nH+] on the N5 core nitrogen.
CORE_19_SMARTS = Chem.MolFromSmarts("[CX3](=O)([NX3H1]c1ccccc1)c1ccc2[nH]c([NX3])[nX2,nH+]c2c1")
S1_RING4_SMARTS = Chem.MolFromSmarts("[nH]c([NX3H1][CH1]1[CH2][#7,#6][CH2]1)[nX2,nH+]")
S2_ISOIND_SMARTS = Chem.MolFromSmarts("[CX3](=O)[NX3H1]c1ccc2c(c1)[CH2][#7][CH2]2")


def _get_unique_core_mappings(ref_mol: Chem.Mol, probe_mol_no_h: Chem.Mol) -> List[Dict[int, Chem.rdGeometry.Point3D]]:
    """
    Generate coordinate maps from `ref_mol` (A_027 crystal pose) onto `probe_mol_no_h`.
    1. Always locks the 19-atom 2-aminobenzimidazole-5-carboxanilide core + C6-Cl/F
       onto PDB coordinates, enumerating both 0-deg and 180-deg anilide flips.
    2. Also locks crystallographic S1 4-membered ring (40/54 compounds) and Orientation-0
       S2 isoindoline ring (14/54 compounds) directly onto X-ray A_027 coordinates so
       congeneric RBFE perturbations start from identical bound ring rotamers.
    """
    ref_conf = ref_mol.GetConformer()
    ref_match = ref_mol.GetSubstructMatch(CORE_19_SMARTS)
    if not ref_match:
        raise RuntimeError("Reference crystal A_027 failed to match CORE_19_SMARTS")

    ref_s1 = ref_mol.GetSubstructMatch(S1_RING4_SMARTS)
    ref_s2 = ref_mol.GetSubstructMatch(S2_ISOIND_SMARTS)

    # Also find Cl atom in ref_mol to lock C6-Cl / C6-F position when present
    ref_cl_idx = next((a.GetIdx() for a in ref_mol.GetAtoms() if a.GetSymbol() == "Cl"), None)

    probe_matches = probe_mol_no_h.GetSubstructMatches(CORE_19_SMARTS, uniquify=False)
    if not probe_matches:
        raise RuntimeError(f"Probe failed to match CORE_19_SMARTS: {Chem.MolToSmiles(probe_mol_no_h)}")

    ref_c6_pos_in_pat = None
    if ref_cl_idx is not None:
        for pos_i, r_idx in enumerate(ref_match):
            if any(nb.GetIdx() == ref_cl_idx for nb in ref_mol.GetAtomWithIdx(r_idx).GetNeighbors()):
                ref_c6_pos_in_pat = pos_i
                break

    coord_maps: List[Dict[int, Chem.rdGeometry.Point3D]] = []
    seen_tuples = set()

    for pm in probe_matches:
        if pm in seen_tuples:
            continue
        seen_tuples.add(pm)
        cmap: Dict[int, Chem.rdGeometry.Point3D] = {}
        for pos_i, p_idx in enumerate(pm):
            r_idx = ref_match[pos_i]
            cmap[p_idx] = ref_conf.GetAtomPosition(r_idx)

        # If probe has Cl or F at C6, map it toward ref Cl direction (scaled for C-F vs C-Cl bond length)
        if ref_c6_pos_in_pat is not None and ref_cl_idx is not None:
            p_c6_idx = pm[ref_c6_pos_in_pat]
            r_c6_idx = ref_match[ref_c6_pos_in_pat]
            p_c6_atom = probe_mol_no_h.GetAtomWithIdx(p_c6_idx)
            for nb in p_c6_atom.GetNeighbors():
                if nb.GetSymbol() in ("Cl", "F"):
                    c_pt = np.array(list(ref_conf.GetAtomPosition(r_c6_idx)))
                    cl_pt = np.array(list(ref_conf.GetAtomPosition(ref_cl_idx)))
                    vec = cl_pt - c_pt
                    vec = vec / np.linalg.norm(vec)
                    bond_len = 1.73 if nb.GetSymbol() == "Cl" else 1.35
                    target_pt = c_pt + bond_len * vec
                    cmap[nb.GetIdx()] = Chem.rdGeometry.Point3D(float(target_pt[0]), float(target_pt[1]), float(target_pt[2]))

        # S1 4-membered ring crystallographic anchor (positions 3,4,5,6 = CH1-CH2-N/C-CH2)
        if ref_s1 and probe_mol_no_h.HasSubstructMatch(S1_RING4_SMARTS):
            for p_s1 in probe_mol_no_h.GetSubstructMatches(S1_RING4_SMARTS, uniquify=False):
                # Check exocyclic N anchor consistency (position 2 = NX3H1)
                if p_s1[2] in cmap:
                    p_ref2 = np.array(list(ref_conf.GetAtomPosition(ref_s1[2])))
                    p_cur2 = np.array([cmap[p_s1[2]].x, cmap[p_s1[2]].y, cmap[p_s1[2]].z])
                    if np.linalg.norm(p_ref2 - p_cur2) > 0.15:
                        continue
                for k_s1 in (3, 4, 5, 6):
                    if p_s1[k_s1] not in cmap:
                        cmap[p_s1[k_s1]] = ref_conf.GetAtomPosition(ref_s1[k_s1])
                break

        # S2 isoindoline crystallographic anchor (only on Orientation 0 where benzene atoms align < 0.15 A!)
        if ref_s2 and probe_mol_no_h.HasSubstructMatch(S2_ISOIND_SMARTS):
            for p_s2 in probe_mol_no_h.GetSubstructMatches(S2_ISOIND_SMARTS, uniquify=False):
                overlap_ok = True
                n_checked = 0
                for k_s2 in range(9):
                    if p_s2[k_s2] in cmap:
                        n_checked += 1
                        p_refk = np.array(list(ref_conf.GetAtomPosition(ref_s2[k_s2])))
                        p_curk = np.array([cmap[p_s2[k_s2]].x, cmap[p_s2[k_s2]].y, cmap[p_s2[k_s2]].z])
                        if np.linalg.norm(p_refk - p_curk) > 0.15:
                            overlap_ok = False
                            break
                if overlap_ok and n_checked >= 6:
                    for k_s2 in (9, 10, 11):
                        if p_s2[k_s2] not in cmap:
                            cmap[p_s2[k_s2]] = ref_conf.GetAtomPosition(ref_s2[k_s2])
                    break

        coord_maps.append(cmap)

    return coord_maps


def _score_pose_in_pocket(mol_3d: Chem.Mol, conf_id: int, pocket_env: Dict[str, np.ndarray]) -> Tuple[float, float]:
    """
    Fast steric-clash + Coulomb/H-bond complementarity score for ranking candidate
    rotamers before full CUDA OpenMM flexible-pocket minimization.
    Lower (more negative) is better.
    """
    conf = mol_3d.GetConformer(conf_id)
    vdw_map = {"C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "Cl": 1.75, "S": 1.80, "H": 1.05}

    lig_heavy_idx = [a.GetIdx() for a in mol_3d.GetAtoms() if a.GetSymbol() != "H"]
    lig_xyz = np.array([list(conf.GetAtomPosition(i)) for i in lig_heavy_idx])
    lig_r = np.array([vdw_map.get(mol_3d.GetAtomWithIdx(i).GetSymbol(), 1.70) for i in lig_heavy_idx])
    lig_q = np.array([float(mol_3d.GetAtomWithIdx(i).GetFormalCharge()) for i in lig_heavy_idx])

    p_xyz = pocket_env["xyz"]
    p_r = pocket_env["radii"]
    p_q = pocket_env["q"]

    # Pairwise distance matrix (N_lig, N_prot)
    diff = lig_xyz[:, None, :] - p_xyz[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    r_sum = lig_r[:, None] + p_r[None, :]

    # Soft-core clash penalty for d < 0.82 * (R_i + R_j)
    overlap = np.maximum(0.0, 0.82 * r_sum - dist)
    clash_score = float(np.sum(25.0 * (overlap ** 2)))

    # Attractive dispersion + distance-dependent electrostatic salt-bridge/H-bond score
    disp_mask = (dist >= 0.80 * r_sum) & (dist <= 4.8)
    disp_score = -0.08 * float(np.sum(disp_mask))

    elec_score = 0.0
    for i_l in range(len(lig_heavy_idx)):
        if abs(lig_q[i_l]) > 0.1:
            # Screened Coulomb interaction with nearby Asp129, Asp81, Asp75, backbone carbonyls
            d_row = np.maximum(dist[i_l], 2.5)
            elec_score += float(np.sum(332.06 * lig_q[i_l] * p_q / (4.0 * d_row * d_row)))

    return clash_score, disp_score + 0.15 * elec_score


def generate_poses_for_microstate(
    ms: MicrostateSpec,
    ref_a027_mol: Chem.Mol,
    pocket_env: Dict[str, np.ndarray],
    n_confs_per_orient: int = 12,
    max_poses_keep: int = 2,
) -> List[PoseCandidate]:
    """
    Generate, align, torsional-sample, and MMFF94s-compute strain for `ms` directly in
    the crystallographic DENV-2 NS2B-NS3 binding pocket frame.
    """
    probe_no_h = Chem.RemoveHs(ms.mol_protonated)
    coord_maps = _get_unique_core_mappings(ref_a027_mol, probe_no_h)

    # Compute unconstrained global minimum internal steric/torsional energy on the NEUTRALIZED
    # graph (eliminating gas-phase intramolecular NH+...O=C hairpin collapse artifacts in vacuum MMFF94s!)
    mol_neut_base = Chem.Mol(probe_no_h)
    for at in mol_neut_base.GetAtoms():
        if at.GetFormalCharge() > 0 and at.GetSymbol() == "N" and at.GetTotalNumHs() > 0:
            at.SetFormalCharge(0)
            at.SetNumExplicitHs(at.GetTotalNumHs() - 1)
    Chem.SanitizeMol(mol_neut_base)
    mol_free = Chem.AddHs(mol_neut_base)
    params_free = AllChem.ETKDGv3()
    params_free.randomSeed = 2027
    params_free.useSmallRingTorsions = True
    cids_free = list(AllChem.EmbedMultipleConfs(mol_free, numConfs=20, params=params_free))
    if not cids_free:
        AllChem.EmbedMolecule(mol_free, useRandomCoords=True, randomSeed=2027)
        cids_free = [0]

    mp_free = AllChem.MMFFGetMoleculeProperties(mol_free, mmffVariant="MMFF94s")
    if mp_free is not None:
        mp_free.SetMMFFDielectricConstant(75.4)
    e_global_min = 0.0
    if mp_free is not None:
        free_energies = []
        for cid in cids_free:
            ff = AllChem.MMFFGetMoleculeForceField(mol_free, mp_free, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=300)
                free_energies.append(ff.CalcEnergy())
        if free_energies:
            e_global_min = min(free_energies)

    candidates: List[PoseCandidate] = []

    for o_idx, cmap in enumerate(coord_maps):
        mol_work = Chem.AddHs(Chem.Mol(probe_no_h))
        params = AllChem.ETKDGv3()
        params.randomSeed = 202700 + o_idx * 37
        params.useSmallRingTorsions = True
        params.SetCoordMap(cmap)
        cids = list(AllChem.EmbedMultipleConfs(mol_work, numConfs=n_confs_per_orient, params=params))
        if not cids:
            p2 = AllChem.ETKDGv3()
            p2.useRandomCoords = True
            p2.randomSeed = 202700 + o_idx * 37
            p2.SetCoordMap(cmap)
            cids = list(AllChem.EmbedMultipleConfs(mol_work, numConfs=n_confs_per_orient, params=p2))

        mp = AllChem.MMFFGetMoleculeProperties(mol_work, mmffVariant="MMFF94s")
        if mp is not None:
            mp.SetMMFFDielectricConstant(75.4)

        for cid in cids:
            # Rigidly align mapped core heavy atoms back onto exact crystallographic coordinates
            conf = mol_work.GetConformer(cid)
            P = np.array([list(conf.GetAtomPosition(p_idx)) for p_idx in cmap.keys()])
            Q = np.array([[cmap[p_idx].x, cmap[p_idx].y, cmap[p_idx].z] for p_idx in cmap.keys()])
            Pc, Qc = P.mean(0), Q.mean(0)
            U, _, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
            R = U @ Vt
            if np.linalg.det(R) < 0:
                U[:, -1] *= -1
                R = U @ Vt
            # Apply rigid transformation to ALL atoms in mol_work conformer cid
            for a_i in range(mol_work.GetNumAtoms()):
                pt = np.array(list(conf.GetAtomPosition(a_i)))
                pt_new = (pt - Pc) @ R + Qc
                conf.SetAtomPosition(a_i, Chem.rdGeometry.Point3D(float(pt_new[0]), float(pt_new[1]), float(pt_new[2])))

            # Constrained dielectric-screened MMFF94s relaxation holding mapped core heavy atoms tethered
            if mp is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol_work, mp, confId=cid)
                if ff is not None:
                    for p_idx in cmap.keys():
                        ff.MMFFAddPositionConstraint(p_idx, 0.15, 80.0)
                    ff.Minimize(maxIts=250)

            # Evaluate neutralized dielectric-screened internal energy of this exact heavy-atom geometry vs e_global_min
            mol_eval_n = Chem.Mol(mol_neut_base)
            conf_n = Chem.Conformer(mol_eval_n.GetNumAtoms())
            for h_i in range(mol_eval_n.GetNumAtoms()):
                conf_n.SetAtomPosition(h_i, conf.GetAtomPosition(h_i))
            mol_eval_n.AddConformer(conf_n, assignId=True)
            mol_eval_nh = Chem.AddHs(mol_eval_n, addCoords=True)
            e_bound = e_global_min
            if mp_free is not None:
                ff_b = AllChem.MMFFGetMoleculeForceField(mol_eval_nh, mp_free, confId=0)
                if ff_b is not None:
                    # Relax only H atoms holding heavy atoms fixed
                    for h_i in range(mol_neut_base.GetNumAtoms()):
                        ff_b.MMFFAddPositionConstraint(h_i, 0.02, 500.0)
                    ff_b.Minimize(maxIts=80)
                    ff_b_clean = AllChem.MMFFGetMoleculeForceField(mol_eval_nh, mp_free, confId=0)
                    if ff_b_clean is not None:
                        e_bound = ff_b_clean.CalcEnergy()

            # Compute exact core RMSD after relaxation
            P_post = np.array([list(conf.GetAtomPosition(p_idx)) for p_idx in cmap.keys()])
            core_rmsd = float(np.sqrt(np.mean(np.sum((P_post - Q) ** 2, axis=1))))

            clash_s, hbond_s = _score_pose_in_pocket(mol_work, cid, pocket_env)
            strain_kcal = max(0.0, e_bound - e_global_min)

            # Extract single-conformer Mol
            single_mol = Chem.Mol(mol_work)
            single_mol.RemoveAllConformers()
            single_mol.AddConformer(Chem.Conformer(conf), assignId=True)

            candidates.append(
                PoseCandidate(
                    microstate_id=ms.microstate_id,
                    orientation_idx=o_idx,
                    conformer_idx=cid,
                    mol_3d=single_mol,
                    core_rmsd_a=round(core_rmsd, 4),
                    mmff_internal_kcal=round(e_bound, 3),
                    mmff_strain_kcal=round(strain_kcal, 3),
                    pocket_clash_score=round(clash_s, 3),
                    pocket_hbond_elec_score=round(hbond_s, 3),
                )
            )

    # Sort by composite pocket + internal strain score, ensuring diversity across anilide orientations if competitive
    candidates.sort(key=lambda c: c.pocket_clash_score + c.pocket_hbond_elec_score + 0.35 * c.mmff_strain_kcal)

    selected: List[PoseCandidate] = []
    seen_orients = set()
    for c in candidates:
        if len(selected) == 0:
            selected.append(c)
            seen_orients.add(c.orientation_idx)
        elif c.orientation_idx not in seen_orients and len(selected) < max_poses_keep:
            # Keep best opposite anilide ring-flip pose if within 8.0 kcal/mol pre-score so OpenMM CUDA decides!
            best_tot = selected[0].pocket_clash_score + selected[0].pocket_hbond_elec_score + 0.35 * selected[0].mmff_strain_kcal
            cur_tot = c.pocket_clash_score + c.pocket_hbond_elec_score + 0.35 * c.mmff_strain_kcal
            if cur_tot - best_tot <= 8.0:
                selected.append(c)
                seen_orients.add(c.orientation_idx)
    if len(selected) < max_poses_keep:
        for c in candidates[1:]:
            if c not in selected:
                selected.append(c)
                if len(selected) >= max_poses_keep:
                    break

    return selected
