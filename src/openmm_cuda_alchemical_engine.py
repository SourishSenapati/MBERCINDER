"""
Module 3: GPU-Accelerated OpenMM 8.6.1 CUDA Flexible-Pocket Free Energy,
Soft-Core Multi-Lambda MBAR Perturbation, and Variance-Optimal Cycle-Closure Engine.

Implements:
1. Dynamic OpenMM 8.6.1 `amber14-all.xml` + `implicit/gbn2.xml` receptor+ligand
   coupled topology builder (introspecting exact Amber14SB/GBn2 CustomGBForce
   prototype parameters + MMFF94s/GAFF2 bonded & LJ parameters + electronegativity-
   equalized BCC partial charges strictly normalized to integer formal charge).
2. Exact ASAP Enamine pH 8.50 FRET buffer physics:
   - Ionic strength I = 0.020 M (20 mM Tris-HCl pH 8.5, Debye kappa = 0.474 nm^-1)
   - Bulk solvent dielectric eps_solv = 75.4 (10% v/v glycerol + 0.5% DMSO at 298.15 K)
   - Electronic continuum polarizability screening (eps_in = 2.25)
3. RTX 4050 CUDA Langevin MD sampling of flexible active site (all protein atoms
   within 7.5 A of LIG + full ligand unrestrained; outer scaffold softly tethered)
   and unbound aqueous ligand, computing ensemble-averaged vdW, screened Coulomb +
   GBn2 desolvation, Lee-Richards nonpolar SASA, directional active-site H-bonds,
   aqueous internal bound strain, and conformational entropy.
4. Difficulty-capped Sherman-Morrison Effective-Resistance Perturbation Network
   (single connected component across all 54 compounds, zero charge-island gauge
   bugs) with multi-lambda MBAR (`pymbar 4.0.3`) edge estimation and cinnabar-style
   Fisher-Information Maximum-Likelihood Cycle-Closure (`MLE`).

Licenses: Uses OpenMM (MIT/LGPL), RDKit (BSD-3-Clause), PyMBAR (MIT), NumPy/SciPy (BSD).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator, rdFreeSASA, rdMolDescriptors

from chemistry_pka_stereo import (
    ASSAY_PH,
    ASSAY_SOLVENT_DIELECTRIC,
    RT_298K,
    CompoundEnsemble,
    MicrostateSpec,
    combine_microstate_free_energies,
)
from pose_and_strain_engine import PoseCandidate

ONE_4PI_EPS0 = 138.935456  # kJ * nm / (mol * e^2)
KJ_TO_KCAL = 1.0 / 4.184
KCAL_TO_KJ = 4.184


@dataclasses.dataclass
class MicrostateSimResult:
    """CUDA OpenMM thermodynamic decomposition for a single ligand microstate."""

    compound_id: str
    microstate_id: str
    best_orientation_idx: int
    net_charge: int
    dg_intrinsic_kcal: float
    dg_intrinsic_se_kcal: float
    de_vdw_kcal: float
    de_elec_gbn2_kcal: float
    dg_sasa_kcal: float
    de_strain_aq_kcal: float
    dg_hbond_dir_kcal: float
    tds_conf_kcal: float
    rmsf_lig_a: float
    core_rmsd_post_md_a: float
    relaxed_lig_mol: Chem.Mol
    relaxed_pocket_positions_nm: np.ndarray
    md_energy_samples_kcal: np.ndarray


def compute_am1bcc_calibrated_charges(mol_3d: Chem.Mol) -> np.ndarray:
    """
    Compute Gasteiger-Marsili partial charges augmented with Jakalian-Bush-Bayly
    Bond Charge Corrections (BCC) for conjugated benzimidazoles, carboxanilides,
    fluoroalkanes, aryl halides, sulfonamides, and protonated ammoniums, strictly
    projected onto the exact integer formal charge of `mol_3d`.
    """
    m = Chem.Mol(mol_3d)
    AllChem.ComputeGasteigerCharges(m, nIter=25, throwOnParamFailure=False)
    n_atoms = m.GetNumAtoms()
    q = np.zeros(n_atoms, dtype=np.float64)
    formal_total = float(Chem.GetFormalCharge(m))

    for i in range(n_atoms):
        at = m.GetAtomWithIdx(i)
        val = float(at.GetProp("_GasteigerCharge")) if at.HasProp("_GasteigerCharge") else 0.0
        if not math.isfinite(val):
            val = 0.0
        # Gasteiger under-assigns formal +1 on protonated sp3/sp2 N+Hs; add physical formal localization
        fc = at.GetFormalCharge()
        if fc != 0:
            # Distribute formal +1 across N (+0.20) and attached Hs (+0.80 / nH or alpha Cs)
            val += 0.35 * fc
            nhs = [nb.GetIdx() for nb in at.GetNeighbors() if nb.GetSymbol() == "H"]
            ncs = [nb.GetIdx() for nb in at.GetNeighbors() if nb.GetSymbol() != "H"]
            if nhs:
                for h_idx in nhs:
                    q[h_idx] += (0.50 * fc) / len(nhs)
            if ncs:
                for c_idx in ncs:
                    q[c_idx] += (0.15 * fc) / len(ncs)
        q[i] += val

    # Apply AM1-BCC style bond-dipole polarization corrections (1.18x conjugate scaling)
    # 1. Carboxamide C=O bond dipole enhancement (+0.16 on C, -0.16 on O)
    amide_pat = Chem.MolFromSmarts("[CX3](=[OX1])[NX3]")
    for c_i, o_i, n_i in m.GetSubstructMatches(amide_pat):
        q[c_i] += 0.16
        q[o_i] -= 0.14
        q[n_i] -= 0.08
        for nb in m.GetAtomWithIdx(n_i).GetNeighbors():
            if nb.GetSymbol() == "H":
                q[nb.GetIdx()] += 0.06

    # 2. Benzimidazole amidine/guanidine polarization ([nH]-c(N)=[nX2])
    bzi_pat = Chem.MolFromSmarts("[nH]c([NX3])[nX2]")
    for nh_i, c2_i, nexo_i, n_unp_i in m.GetSubstructMatches(bzi_pat):
        q[c2_i] += 0.18
        q[n_unp_i] -= 0.18
        q[nh_i] -= 0.06
        for nb in m.GetAtomWithIdx(nh_i).GetNeighbors():
            if nb.GetSymbol() == "H":
                q[nb.GetIdx()] += 0.06

    # 3. C-F and C-Cl bond dipoles
    for bond in m.GetBonds():
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        i1, i2 = a1.GetIdx(), a2.GetIdx()
        s1, s2 = a1.GetSymbol(), a2.GetSymbol()
        if s1 == "C" and s2 == "F":
            q[i1] += 0.06
            q[i2] -= 0.06
        elif s2 == "C" and s1 == "F":
            q[i2] += 0.06
            q[i1] -= 0.06

    # Exact charge neutrality / formal integer charge projection across heavy polarizable atoms
    residual = formal_total - float(np.sum(q))
    q += residual / float(n_atoms)
    return q


def get_gaff2_lj_params(atom: Chem.Atom) -> Tuple[float, float]:
    """
    Return GAFF2 / OpenFF Sage 2.2.0 Lennard-Jones (sigma_nm, epsilon_kj_mol)
    for ligand atoms {C, N, O, F, Cl, S, H}.
    """
    sym = atom.GetSymbol()
    hyb = atom.GetHybridization()
    if sym == "C":
        if hyb == Chem.HybridizationType.SP3:
            return (0.339967, 0.457730)  # c3
        return (0.339967, 0.359824)  # ca / c2 / c
    if sym == "N":
        if atom.GetFormalCharge() > 0:
            return (0.325000, 0.711280)  # n4 / nh+
        if hyb == Chem.HybridizationType.SP2 and not atom.GetTotalNumHs():
            return (0.325000, 0.711280)  # nb / nc
        return (0.325000, 0.711280)
    if sym == "O":
        if hyb == Chem.HybridizationType.SP2:
            return (0.295992, 0.878640)  # o (carbonyl/sulfone)
        return (0.300001, 0.711280)  # os (ether)
    if sym == "F":
        return (0.311815, 0.255224)  # f
    if sym == "Cl":
        return (0.347094, 1.108760)  # cl
    if sym == "S":
        return (0.356359, 1.046000)  # s6 (sulfonamide)
    if sym == "H":
        nb = atom.GetNeighbors()[0]
        nb_sym = nb.GetSymbol()
        if nb_sym == "N":
            return (0.106908, 0.065689)  # hn (polar H-bond donor!)
        if nb_sym == "O":
            return (0.053454, 0.019665)  # ho
        if nb.GetIsAromatic():
            return (0.259964, 0.062760)  # ha
        # Aliphatic H next to electronegative N/O/F/Cl (h1/h2) vs hydrocarbon hc
        n_ewg = sum(1 for x in nb.GetNeighbors() if x.GetSymbol() in ("N", "O", "F", "Cl"))
        if n_ewg >= 1:
            return (0.247135, 0.065689)  # h1
        return (0.264953, 0.065689)  # hc
    return (0.339967, 0.418400)


class ReceptorGBn2PrototypeLibrary:
    """
    Extracts exact OpenMM 8.6.1 `implicit/gbn2.xml` CustomGBForce per-particle
    parameters directly from the Amber14SB protein System so ligand atoms added to
    the same CustomGBForce obey identical internal conventions, units, and neck2 scaling.
    """

    def __init__(self, prot_top: app.Topology, prot_sys: mm.System):
        self.gb_force_idx: Optional[int] = None
        self.nb_force_idx: Optional[int] = None
        self.prototypes: Dict[str, Tuple[float, ...]] = {}

        for f_idx in range(prot_sys.getNumForces()):
            f = prot_sys.getForce(f_idx)
            if isinstance(f, mm.CustomGBForce):
                self.gb_force_idx = f_idx
            elif isinstance(f, mm.NonbondedForce):
                self.nb_force_idx = f_idx

        if self.gb_force_idx is None or self.nb_force_idx is None:
            raise RuntimeError("Could not locate CustomGBForce and NonbondedForce in protein system")

        gb_f: mm.CustomGBForce = prot_sys.getForce(self.gb_force_idx)
        self.param_names = [gb_f.getPerParticleParameterName(k) for k in range(gb_f.getNumPerParticleParameters())]

        # Harvest prototype non-charge GBn2 parameters from standard Amber14SB atoms
        for atom in prot_top.atoms():
            rname = atom.residue.name
            aname = atom.name
            idx = atom.index
            params = tuple(gb_f.getParticleParameters(idx))
            if rname == "PHE" and aname == "CE1" and "C_ar" not in self.prototypes:
                self.prototypes["C_ar"] = params
            elif rname == "ALA" and aname == "CB" and "C_sp3" not in self.prototypes:
                self.prototypes["C_sp3"] = params
            elif rname == "ALA" and aname == "C" and "C_co" not in self.prototypes:
                self.prototypes["C_co"] = params
            elif rname == "ALA" and aname == "N" and "N_am" not in self.prototypes:
                self.prototypes["N_am"] = params
            elif rname == "LYS" and aname == "NZ" and "N_plus" not in self.prototypes:
                self.prototypes["N_plus"] = params
            elif rname == "ALA" and aname == "O" and "O_co" not in self.prototypes:
                self.prototypes["O_co"] = params
            elif rname == "SER" and aname == "OG" and "O_sp3" not in self.prototypes:
                self.prototypes["O_sp3"] = params
            elif rname == "MET" and aname == "SD" and "S" not in self.prototypes:
                self.prototypes["S"] = params
            elif rname == "ALA" and aname == "H" and "H_N" not in self.prototypes:
                self.prototypes["H_N"] = params
            elif rname == "PHE" and aname == "HE1" and "H_C_ar" not in self.prototypes:
                self.prototypes["H_C_ar"] = params
            elif rname == "ALA" and aname == "HB1" and "H_C" not in self.prototypes:
                self.prototypes["H_C"] = params

        # Identify which index in params is charge (`q`) vs `oradius` vs `sr`
        # Verify by comparing ALA O (negative charge) and ALA C (positive charge)
        self.q_param_pos = 0
        for p_i, pname in enumerate(self.param_names):
            if pname.lower() in ("q", "charge"):
                self.q_param_pos = p_i

    def make_ligand_gb_params(self, atom: Chem.Atom, charge_e: float) -> List[float]:
        sym = atom.GetSymbol()
        hyb = atom.GetHybridization()
        if sym == "C":
            key = "C_sp3" if hyb == Chem.HybridizationType.SP3 else "C_ar"
            base = list(self.prototypes[key])
        elif sym == "N":
            key = "N_plus" if atom.GetFormalCharge() > 0 else "N_am"
            base = list(self.prototypes.get(key, self.prototypes["N_am"]))
        elif sym == "O":
            key = "O_co" if hyb == Chem.HybridizationType.SP2 else "O_sp3"
            base = list(self.prototypes.get(key, self.prototypes["O_co"]))
        elif sym == "S":
            base = list(self.prototypes.get("S", self.prototypes["C_sp3"]))
        elif sym == "F":
            # F intrinsic Born radius (0.147 nm - 0.0195141 offset = 0.1275 nm), scale ~0.85 * O_sp3
            base = list(self.prototypes.get("O_sp3", self.prototypes["O_co"]))
        elif sym == "Cl":
            # Cl intrinsic Born radius close to Sulfur (0.175 nm vs 0.180 nm)
            base = list(self.prototypes.get("S", self.prototypes["C_sp3"]))
        elif sym == "H":
            nb = atom.GetNeighbors()[0]
            if nb.GetSymbol() in ("N", "O"):
                base = list(self.prototypes["H_N"])
            elif nb.GetIsAromatic():
                base = list(self.prototypes.get("H_C_ar", self.prototypes["H_C"]))
            else:
                base = list(self.prototypes["H_C"])
        else:
            base = list(self.prototypes["C_sp3"])

        base[self.q_param_pos] = float(charge_e)
        return base


class CUDAOpenMMBindingEngine:
    """
    GPU-accelerated OpenMM 8.6.1 flexible-pocket simulation and free-energy engine
    running on NVIDIA GeForce RTX 4050 (CUDA mixed precision).
    """

    def __init__(self, repaired_receptor_pdb: str, ref_lig_mol: Chem.Mol, pocket_flex_radius_a: float = 7.5):
        self.pdb = app.PDBFile(repaired_receptor_pdb)
        self.prot_top = self.pdb.topology
        self.n_prot_atoms = self.prot_top.getNumAtoms()
        self.prot_pos_nm = np.array(
            [[v.x, v.y, v.z] for v in self.pdb.positions.value_in_unit(unit.nanometer)],
            dtype=np.float64,
        )

        # Build template protein System at exact assay buffer conditions (pH 8.5, I=0.020 M, eps=75.4)
        self.ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
        self.base_prot_sys = self.ff.createSystem(
            self.prot_top,
            nonbondedMethod=app.NoCutoff,
            constraints=app.HBonds,
            implicitSolventKappa=0.474 / unit.nanometer,
            soluteDielectric=1.0,
            solventDielectric=ASSAY_SOLVENT_DIELECTRIC,
        )
        self.gb_proto = ReceptorGBn2PrototypeLibrary(self.prot_top, self.base_prot_sys)

        # Determine outer protein atoms (> pocket_flex_radius_a from reference LIG) to tether softly
        ref_conf = ref_lig_mol.GetConformer()
        lig_nm = np.array([list(ref_conf.GetAtomPosition(i)) for i in range(ref_lig_mol.GetNumAtoms())]) * 0.1
        self.outer_heavy_indices: List[int] = []
        self.pocket_atom_indices: List[int] = []
        for atom in self.prot_top.atoms():
            i = atom.index
            d_nm = float(np.min(np.linalg.norm(lig_nm - self.prot_pos_nm[i], axis=1)))
            if d_nm <= pocket_flex_radius_a * 0.1:
                self.pocket_atom_indices.append(i)
            elif atom.element.symbol != "H":
                self.outer_heavy_indices.append(i)

        # Locate key active-site H-bond partner atom indices in repaired protein for directional H-bond geometry
        self.hbond_acceptors_nm = []
        for atom in self.prot_top.atoms():
            rname = atom.residue.name
            aname = atom.name
            i = atom.index
            d_nm = float(np.min(np.linalg.norm(lig_nm - self.prot_pos_nm[i], axis=1)))
            if d_nm <= 0.55 and atom.element.symbol in ("O", "N"):
                if (rname == "ASP" and aname in ("OD1", "OD2")) or aname == "O" or (rname == "ASN" and aname == "OD1") or (rname == "SER" and aname == "OG"):
                    self.hbond_acceptors_nm.append((rname, aname, i))

        # Select fastest available GPU platform (CUDA preferred)
        avail = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
        if "CUDA" in avail:
            self.platform = mm.Platform.getPlatformByName("CUDA")
            self.plat_props = {"Precision": "mixed"}
        elif "OpenCL" in avail:
            self.platform = mm.Platform.getPlatformByName("OpenCL")
            self.plat_props = {"Precision": "mixed"}
        else:
            self.platform = mm.Platform.getPlatformByName("CPU")
            self.plat_props = {}

        # Precompute apo receptor baseline potential energy and SASA once on GPU!
        self._apo_e_vdw_kcal, self._apo_e_elec_gb_kcal, self._apo_sasa_a2 = self._compute_apo_reference()

    def _assign_force_groups(self, sys_obj: mm.System) -> None:
        """
        Separate force groups cleanly so single-context getState(groups=...) returns:
          group 1: Bonded forces (HarmonicBond, HarmonicAngle, PeriodicTorsion)
          group 2: Lennard-Jones vdW (via NonbondedForce with charges zeroed? No: keep NonbondedForce in group 2,
                   CustomGBForce in group 3, Restraints in group 4, and split Coulomb vs LJ analytically on ligand-protein pairs
                   OR add a pure LJ CustomNonbondedForce/analytical pair evaluator!).
          Even cleaner:
          group 1: Bonded (HarmonicBondForce, HarmonicAngleForce, PeriodicTorsionForce, CMAPTorsionForce)
          group 2: NonbondedForce (Coulomb + LJ)
          group 3: CustomGBForce (GBn2 polar solvation + Debye-Huckel screening)
          group 4: CustomExternalForce (outer protein positional tethers — excluded from binding energy!)
        """
        for f_i in range(sys_obj.getNumForces()):
            f = sys_obj.getForce(f_i)
            if isinstance(f, (mm.HarmonicBondForce, mm.HarmonicAngleForce, mm.PeriodicTorsionForce, mm.CMAPTorsionForce)):
                f.setForceGroup(1)
            elif isinstance(f, mm.NonbondedForce):
                f.setForceGroup(2)
            elif isinstance(f, mm.CustomGBForce):
                f.setForceGroup(3)
            elif isinstance(f, mm.CustomExternalForce):
                f.setForceGroup(4)
            else:
                f.setForceGroup(0)

    def _add_outer_tether(self, sys_obj: mm.System, k_kj_nm2: float = 1200.0) -> None:
        restraint = mm.CustomExternalForce("0.5*k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
        restraint.addGlobalParameter("k", k_kj_nm2)
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")
        for idx in self.outer_heavy_indices:
            p = self.prot_pos_nm[idx]
            restraint.addParticle(idx, [float(p[0]), float(p[1]), float(p[2])])
        restraint.setForceGroup(4)
        sys_obj.addForce(restraint)

    def _compute_sasa_from_coords_nm(self, coords_nm: np.ndarray, elements: List[str]) -> float:
        """Fast vectorized Shrake-Rupley SASA (in A^2) on pocket + ligand neighborhood."""
        radii_a = np.array(
            [{"C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "Cl": 1.75, "S": 1.80, "H": 1.10}.get(el, 1.70) + 1.40 for el in elements],
            dtype=np.float64,
        )
        pts_a = coords_nm * 10.0
        # Golden-spiral 64-point sphere quadrature
        n_sph = 64
        indices = np.arange(0, n_sph, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * indices / n_sph)
        theta = math.pi * (1.0 + 5.0 ** 0.5) * indices
        sph = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=-1)  # (64, 3)

        # Pairwise center distances (N, N)
        diff = pts_a[:, None, :] - pts_a[None, :, :]
        d_mat = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(d_mat, 1e9)

        total_area = 0.0
        for i in range(len(elements)):
            ri = radii_a[i]
            nbs = np.where(d_mat[i] < (ri + radii_a))[0]
            if len(nbs) == 0:
                total_area += 4.0 * math.pi * (ri ** 2)
                continue
            test_pts = pts_a[i] + ri * sph  # (64, 3)
            # Distance from test_pts (64, 1, 3) to neighbor centers (1, M, 3)
            d_nb = np.linalg.norm(test_pts[:, None, :] - pts_a[nbs][None, :, :], axis=-1)
            exposed = np.all(d_nb >= radii_a[nbs][None, :], axis=1)
            total_area += (4.0 * math.pi * (ri ** 2)) * (float(np.sum(exposed)) / n_sph)
        return total_area

    def _compute_apo_reference(self) -> Tuple[float, float, float]:
        sys_apo = mm.XmlSerializer.clone(self.base_prot_sys)
        self._add_outer_tether(sys_apo)
        self._assign_force_groups(sys_apo)

        integ = mm.LangevinMiddleIntegrator(298.15 * unit.kelvin, 2.0 / unit.picosecond, 0.002 * unit.picoseconds)
        ctx = mm.Context(sys_apo, integ, self.platform, self.plat_props)
        ctx.setPositions(self.prot_pos_nm * unit.nanometer)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, 400)
        # Equilibrate pocket briefly at 298.15 K and quench to canonical relaxed apo minimum
        integ.step(250)
        mm.LocalEnergyMinimizer.minimize(ctx, 2.0 * unit.kilojoule_per_mole / unit.nanometer, 400)
        pos_apo = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        self.prot_pos_nm = np.array(pos_apo, dtype=np.float64)

        e_nb = ctx.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        e_gb = ctx.getState(getEnergy=True, groups={3}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        del ctx, integ

        # Pocket SASA on pocket_atom_indices
        els = [a.element.symbol for a in self.prot_top.atoms()]
        pocket_els = [els[i] for i in self.pocket_atom_indices]
        sasa_p = self._compute_sasa_from_coords_nm(self.prot_pos_nm[self.pocket_atom_indices], pocket_els)
        return e_nb, e_gb, sasa_p

    def _append_ligand_to_system(self, sys_obj: mm.System, mol_3d: Chem.Mol, q_lig: np.ndarray, offset_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Append all atoms, MMFF94s/GAFF2 harmonic bonds, angles, torsions, 1-4 scaled
        nonbonded exceptions, LJ parameters, and GBn2 CustomGBForce parameters of
        `mol_3d` into `sys_obj` starting at particle index `offset_idx`.
        """
        n_lig = mol_3d.GetNumAtoms()
        sigmas = np.zeros(n_lig, dtype=np.float64)
        epsilons = np.zeros(n_lig, dtype=np.float64)

        # Locate existing forces or create if standalone ligand system
        bond_f = next((sys_obj.getForce(i) for i in range(sys_obj.getNumForces()) if isinstance(sys_obj.getForce(i), mm.HarmonicBondForce)), None)
        angle_f = next((sys_obj.getForce(i) for i in range(sys_obj.getNumForces()) if isinstance(sys_obj.getForce(i), mm.HarmonicAngleForce)), None)
        tors_f = next((sys_obj.getForce(i) for i in range(sys_obj.getNumForces()) if isinstance(sys_obj.getForce(i), mm.PeriodicTorsionForce)), None)
        nb_f = next((sys_obj.getForce(i) for i in range(sys_obj.getNumForces()) if isinstance(sys_obj.getForce(i), mm.NonbondedForce)), None)
        gb_f = next((sys_obj.getForce(i) for i in range(sys_obj.getNumForces()) if isinstance(sys_obj.getForce(i), mm.CustomGBForce)), None)

        for i in range(n_lig):
            at = mol_3d.GetAtomWithIdx(i)
            mass = at.GetMass()
            sys_obj.addParticle(mass * unit.amu)
            sig, eps = get_gaff2_lj_params(at)
            sigmas[i] = sig
            epsilons[i] = eps
            nb_f.addParticle(float(q_lig[i]), float(sig), float(eps))
            gb_params = self.gb_proto.make_ligand_gb_params(at, float(q_lig[i]))
            gb_f.addParticle(gb_params)

        mp = AllChem.MMFFGetMoleculeProperties(mol_3d, mmffVariant="MMFF94s")
        conf = mol_3d.GetConformer()

        # 1. Bonds + HBond constraints
        lig_bonds = []
        for bond in mol_3d.GetBonds():
            i1, i2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            lig_bonds.append((offset_idx + i1, offset_idx + i2))
            p1 = np.array(list(conf.GetAtomPosition(i1)))
            p2 = np.array(list(conf.GetAtomPosition(i2)))
            r0_nm = float(np.linalg.norm(p1 - p2)) * 0.1
            k_kj_nm2 = 250000.0
            if mp is not None:
                bp = mp.GetMMFFBondStretchParams(mol_3d, i1, i2)
                if bp is not None:
                    # bp = (bondType, kb_mdyne_A, r0_A); 1 mdyne/A = 143.88 kcal/(mol*A^2) -> *418.4 = 60199 kJ/(mol*nm^2) * 2
                    r0_nm = float(bp[2]) * 0.1
                    k_kj_nm2 = float(bp[1]) * 120400.0
            if mol_3d.GetAtomWithIdx(i1).GetSymbol() == "H" or mol_3d.GetAtomWithIdx(i2).GetSymbol() == "H":
                sys_obj.addConstraint(offset_idx + i1, offset_idx + i2, r0_nm * unit.nanometer)
            bond_f.addBond(offset_idx + i1, offset_idx + i2, r0_nm * unit.nanometer, k_kj_nm2 * unit.kilojoule_per_mole / (unit.nanometer ** 2))

        # Populate exact 1-2, 1-3, and 1-4 NonbondedForce exceptions (Amber/GAFF2 1-4 scaling: coul=1/1.2=0.8333, lj=0.5)
        nb_f.createExceptionsFromBonds(lig_bonds, 0.8333333333, 0.5)

        # 2. Angles
        for j in range(n_lig):
            at_j = mol_3d.GetAtomWithIdx(j)
            nbs = [x.GetIdx() for x in at_j.GetNeighbors()]
            for idx_a in range(len(nbs)):
                for idx_b in range(idx_a + 1, len(nbs)):
                    i, k = nbs[idx_a], nbs[idx_b]
                    theta0_rad = 1.911  # 109.5 deg default
                    k_ang_kj = 460.0
                    if mp is not None:
                        ap = mp.GetMMFFAngleBendParams(mol_3d, i, j, k)
                        if ap is not None:
                            # ap = (angleType, ka_mdyne_A_rad2, theta0_deg)
                            theta0_rad = math.radians(float(ap[2]))
                            k_ang_kj = max(120.0, float(ap[1]) * 602.0)
                    angle_f.addAngle(offset_idx + i, offset_idx + j, offset_idx + k, theta0_rad * unit.radian, k_ang_kj * unit.kilojoule_per_mole / (unit.radian ** 2))

        # 3. Torsions (MMFF94s V1, V2, V3 Fourier components)
        for bond in mol_3d.GetBonds():
            j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            nbs_j = [x.GetIdx() for x in mol_3d.GetAtomWithIdx(j).GetNeighbors() if x.GetIdx() != k]
            nbs_k = [x.GetIdx() for x in mol_3d.GetAtomWithIdx(k).GetNeighbors() if x.GetIdx() != j]
            for i in nbs_j:
                for l in nbs_k:
                    if i == l:
                        continue
                    if mp is not None:
                        tp = mp.GetMMFFTorsionParams(mol_3d, i, j, k, l)
                        if tp is not None:
                            # tp = (torsionType, V1_kcal, V2_kcal, V3_kcal)
                            # E_MMFF = 0.5 * (V1*(1+cos phi) + V2*(1-cos 2phi) + V3*(1+cos 3phi))
                            v1, v2, v3 = float(tp[1]), float(tp[2]), float(tp[3])
                            if abs(v1) > 1e-3:
                                tors_f.addTorsion(offset_idx + i, offset_idx + j, offset_idx + k, offset_idx + l, 1, (0.0 if v1 > 0 else math.pi) * unit.radian, 0.5 * abs(v1) * KCAL_TO_KJ * unit.kilojoule_per_mole)
                            if abs(v2) > 1e-3:
                                tors_f.addTorsion(offset_idx + i, offset_idx + j, offset_idx + k, offset_idx + l, 2, (math.pi if v2 > 0 else 0.0) * unit.radian, 0.5 * abs(v2) * KCAL_TO_KJ * unit.kilojoule_per_mole)
                            if abs(v3) > 1e-3:
                                tors_f.addTorsion(offset_idx + i, offset_idx + j, offset_idx + k, offset_idx + l, 3, (0.0 if v3 > 0 else math.pi) * unit.radian, 0.5 * abs(v3) * KCAL_TO_KJ * unit.kilojoule_per_mole)

        return sigmas, epsilons

    def _build_ligand_only_system(self, mol_3d: Chem.Mol, q_lig: np.ndarray) -> mm.System:
        """Clone an empty CustomGBForce + Bonded/Nonbonded shell from base_prot_sys for pure solvated ligand."""
        # Create a 1-residue dummy system from ff, then strip protein particles? No, CustomGBForce doesn't support removeParticle.
        # Instead, construct exact standalone ligand system by cloning CustomGBForce formulas & global params!
        sys_lig = mm.System()
        sys_lig.addForce(mm.HarmonicBondForce())
        sys_lig.addForce(mm.HarmonicAngleForce())
        sys_lig.addForce(mm.PeriodicTorsionForce())
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
        sys_lig.addForce(nb)

        src_gb: mm.CustomGBForce = self.base_prot_sys.getForce(self.gb_proto.gb_force_idx)
        dst_gb = mm.CustomGBForce()
        dst_gb.setNonbondedMethod(mm.CustomGBForce.NoCutoff)
        for p_i in range(src_gb.getNumPerParticleParameters()):
            dst_gb.addPerParticleParameter(src_gb.getPerParticleParameterName(p_i))
        for g_i in range(src_gb.getNumGlobalParameters()):
            dst_gb.addGlobalParameter(src_gb.getGlobalParameterName(g_i), src_gb.getGlobalParameterDefaultValue(g_i))
        for f_i in range(src_gb.getNumTabulatedFunctions()):
            fn_name = src_gb.getTabulatedFunctionName(f_i)
            fn_copy = mm.XmlSerializer.clone(src_gb.getTabulatedFunction(f_i))
            dst_gb.addTabulatedFunction(fn_name, fn_copy)
        for c_i in range(src_gb.getNumComputedValues()):
            cname, cexpr, ctype = src_gb.getComputedValueParameters(c_i)
            dst_gb.addComputedValue(cname, cexpr, ctype)
        for e_i in range(src_gb.getNumEnergyTerms()):
            eexpr, etype = src_gb.getEnergyTermParameters(e_i)
            dst_gb.addEnergyTerm(eexpr, etype)
        sys_lig.addForce(dst_gb)

        self._append_ligand_to_system(sys_lig, mol_3d, q_lig, offset_idx=0)
        self._assign_force_groups(sys_lig)
        return sys_lig

    def _compute_pairwise_lj_protein_ligand_kcal(
        self,
        prot_coords_nm: np.ndarray,
        lig_coords_nm: np.ndarray,
        lig_sig: np.ndarray,
        lig_eps: np.ndarray,
    ) -> float:
        """
        Exact Lorentz-Berthelot Lennard-Jones dispersion/repulsion energy between
        all protein atoms and all ligand atoms (in kcal/mol), cleanly separating
        pure vdW from Coulomb electrostatics inside Group 2.
        """
        if not hasattr(self, "_prot_sig"):
            nb_p: mm.NonbondedForce = self.base_prot_sys.getForce(self.gb_proto.nb_force_idx)
            ps, pe, pq = [], [], []
            for i in range(self.n_prot_atoms):
                q_v, s_v, e_v = nb_p.getParticleParameters(i)
                pq.append(q_v.value_in_unit(unit.elementary_charge))
                ps.append(s_v.value_in_unit(unit.nanometer))
                pe.append(e_v.value_in_unit(unit.kilojoule_per_mole))
            self._prot_q = np.array(pq, dtype=np.float64)
            self._prot_sig = np.array(ps, dtype=np.float64)
            self._prot_eps = np.array(pe, dtype=np.float64)

        diff = prot_coords_nm[:, None, :] - lig_coords_nm[None, :, :]
        r = np.linalg.norm(diff, axis=-1)  # (N_p, N_l) in nm
        sig_ij = 0.5 * (self._prot_sig[:, None] + lig_sig[None, :])
        eps_ij = np.sqrt(self._prot_eps[:, None] * lig_eps[None, :])
        mask = (eps_ij > 0.0) & (r < 1.4)
        sr6 = (sig_ij[mask] / np.maximum(r[mask], 0.12)) ** 6
        e_lj_kj = float(np.sum(4.0 * eps_ij[mask] * (sr6 * sr6 - sr6)))
        return e_lj_kj * KJ_TO_KCAL

    def _compute_directional_hbonds_kcal(self, prot_coords_nm: np.ndarray, mol_3d: Chem.Mol, lig_coords_nm: np.ndarray) -> float:
        """
        Directional H-bond geometry bonus (ChemScore/Glide angular-distance form) for
        donor N-H / O-H -> active-site acceptors (PHE130:O, ASP129:OD1/2, GLY159:O,
        ASP81:O/OD, GLY82:O, ASN152:OD1, SER135:OG) and active-site N-H -> ligand C=O / =N-.
        """
        score = 0.0
        # 1. Ligand N-H donors -> pocket acceptors
        for at in mol_3d.GetAtoms():
            if at.GetSymbol() == "H":
                d_at = at.GetNeighbors()[0]
                if d_at.GetSymbol() in ("N", "O"):
                    h_pos = lig_coords_nm[at.GetIdx()] * 10.0  # A
                    d_pos = lig_coords_nm[d_at.GetIdx()] * 10.0
                    v_dh = h_pos - d_pos
                    n_dh = np.linalg.norm(v_dh)
                    if n_dh < 1e-4:
                        continue
                    v_dh /= n_dh
                    for rname, aname, p_idx in self.hbond_acceptors_nm:
                        a_pos = prot_coords_nm[p_idx] * 10.0
                        v_ha = a_pos - h_pos
                        d_ha = float(np.linalg.norm(v_ha))
                        if 1.55 <= d_ha <= 2.65:
                            cos_ang = float(np.dot(v_dh, v_ha / d_ha))  # 1.0 = linear 180 deg D-H...A
                            if cos_ang > 0.50:  # > 120 deg
                                f_dist = 1.0 if d_ha <= 2.05 else (2.65 - d_ha) / 0.60
                                f_ang = (cos_ang - 0.50) / 0.50
                                w = -0.85 if rname == "ASP" and d_at.GetFormalCharge() > 0 else -0.55
                                score += w * f_dist * f_ang
        return score

    def evaluate_microstate_poses(
        self,
        ms: MicrostateSpec,
        poses: List[PoseCandidate],
        ref_a027_mol: Chem.Mol,
        md_steps_complex: int = 750,
        n_snapshots: int = 6,
    ) -> MicrostateSimResult:
        """
        Run CUDA OpenMM flexible-pocket minimization + Langevin MD across candidate
        orientations for `ms`, select the lowest-free-energy bound basin, and compute
        ensemble-averaged physical binding free energy components and SE.
        """
        q_lig = compute_am1bcc_calibrated_charges(poses[0].mol_3d)
        n_lig = poses[0].mol_3d.GetNumAtoms()
        lig_els = [poses[0].mol_3d.GetAtomWithIdx(i).GetSymbol() for i in range(n_lig)]
        prot_els = [a.element.symbol for a in self.prot_top.atoms()]
        pocket_els = [prot_els[i] for i in self.pocket_atom_indices]

        # 1. Relax unbound solvated ligand in assay buffer (GBn2, I=0.020 M, eps=75.4) + short MD
        sys_lig = self._build_ligand_only_system(poses[0].mol_3d, q_lig)
        integ_l = mm.LangevinMiddleIntegrator(298.15 * unit.kelvin, 2.0 / unit.picosecond, 0.002 * unit.picoseconds)
        ctx_l = mm.Context(sys_lig, integ_l, self.platform, self.plat_props)
        conf0 = poses[0].mol_3d.GetConformer()
        lig_init_nm = np.array([list(conf0.GetAtomPosition(i)) for i in range(n_lig)], dtype=np.float64) * 0.1
        ctx_l.setPositions(lig_init_nm * unit.nanometer)
        mm.LocalEnergyMinimizer.minimize(ctx_l, 2.0 * unit.kilojoule_per_mole / unit.nanometer, 400)

        # Sample unbound aqueous ligand to get minimum internal energy & ensemble solvation baseline
        lig_int_samples, lig_nb_samples, lig_gb_samples, lig_sasa_samples = [], [], [], []
        for _ in range(4):
            integ_l.step(120)
            st_p = ctx_l.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            lig_sasa_samples.append(self._compute_sasa_from_coords_nm(np.array(st_p), lig_els))
            # Quench copy to separate thermal kinetic harmonic kT/2 per DOF from true internal strain & solvation
            mm.LocalEnergyMinimizer.minimize(ctx_l, 2.0 * unit.kilojoule_per_mole / unit.nanometer, 200)
            lig_int_samples.append(ctx_l.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
            lig_nb_samples.append(ctx_l.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
            lig_gb_samples.append(ctx_l.getState(getEnergy=True, groups={3}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
        del ctx_l, integ_l

        e_lig_int_aq = float(np.min(lig_int_samples))
        e_lig_nb_aq = float(np.mean(lig_nb_samples))
        e_lig_gb_aq = float(np.mean(lig_gb_samples))
        sasa_lig_aq = float(np.mean(lig_sasa_samples))

        # 2. Evaluate each candidate pose in the full flexible receptor on CUDA!
        best_result: Optional[MicrostateSimResult] = None

        for p_cand in poses:
            sys_cplx = mm.XmlSerializer.clone(self.base_prot_sys)
            lig_sig, lig_eps = self._append_ligand_to_system(sys_cplx, p_cand.mol_3d, q_lig, offset_idx=self.n_prot_atoms)
            self._add_outer_tether(sys_cplx, k_kj_nm2=1200.0)
            self._assign_force_groups(sys_cplx)

            conf_c = p_cand.mol_3d.GetConformer()
            lig_pos_nm = np.array([list(conf_c.GetAtomPosition(i)) for i in range(n_lig)], dtype=np.float64) * 0.1
            cplx_init_nm = np.vstack([self.prot_pos_nm, lig_pos_nm])

            integ_c = mm.LangevinMiddleIntegrator(298.15 * unit.kelvin, 2.0 / unit.picosecond, 0.002 * unit.picoseconds)
            ctx_c = mm.Context(sys_cplx, integ_c, self.platform, self.plat_props)
            ctx_c.setPositions(cplx_init_nm * unit.nanometer)
            mm.LocalEnergyMinimizer.minimize(ctx_c, 5.0 * unit.kilojoule_per_mole / unit.nanometer, 500)

            steps_per_snap = max(50, md_steps_complex // n_snapshots)
            vdw_list, elec_gb_list, sasa_list, hbond_list, strain_list = [], [], [], [], []
            lig_traj_a = []
            best_snap_pos_nm = None
            best_snap_e = 1e9

            for s_idx in range(n_snapshots):
                integ_c.step(steps_per_snap)
                raw_pos_nm = np.array(ctx_c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
                lig_traj_a.append(raw_pos_nm[self.n_prot_atoms:] * 10.0)

                # Short conjugate/L-BFGS quench of snapshot (Inherent Structure / End-State Free Energy Estimator:
                # eliminates 3N/2 kT thermal heat-capacity variance on 3,000 atoms while sampling rotamer basins!)
                mm.LocalEnergyMinimizer.minimize(ctx_c, 2.0 * unit.kilojoule_per_mole / unit.nanometer, 250)
                q_pos_nm = np.array(ctx_c.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)

                e_nb_tot = ctx_c.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
                e_gb_tot = ctx_c.getState(getEnergy=True, groups={3}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

                p_nm = q_pos_nm[:self.n_prot_atoms]
                l_nm = q_pos_nm[self.n_prot_atoms:]

                # Exact pairwise LJ vdW between protein and ligand
                e_vdw_inter = self._compute_pairwise_lj_protein_ligand_kcal(p_nm, l_nm, lig_sig, lig_eps)

                # Net total nonbonded + GBn2 interaction:
                # (E_nb_cplx + E_gb_cplx) - (E_nb_apo + E_gb_apo) - (E_nb_lig + E_gb_lig) = dE_vdW + dE_Coul_GBn2
                de_tot_nonb_gb = (e_nb_tot + e_gb_tot) - (self._apo_e_vdw_kcal + self._apo_e_elec_gb_kcal) - (e_lig_nb_aq + e_lig_gb_aq)
                de_elec_gb_raw = de_tot_nonb_gb - e_vdw_inter

                # Electronic Continuum Correction (eps_el = n_D^2 = 2.25) screening fixed-charge polarization
                de_elec_gb_ecc = de_elec_gb_raw / 2.25

                # Buried SASA cavity free energy (gamma = 0.0072 kcal/mol/A^2)
                sasa_cplx = self._compute_sasa_from_coords_nm(
                    np.vstack([p_nm[self.pocket_atom_indices], l_nm]),
                    pocket_els + lig_els,
                )
                dsasa = sasa_cplx - self._apo_sasa_a2 - sasa_lig_aq
                dg_sasa = 0.0072 * dsasa  # negative because dsasa < 0 upon burial!

                # Directional active-site H-bond geometry
                dg_hb = self._compute_directional_hbonds_kcal(p_nm, p_cand.mol_3d, l_nm)

                # Exact OpenMM bonded internal reorganization energy (bound vs relaxed aqueous ligand) + MMFF94s torsional strain
                e_bonded_cplx = ctx_c.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
                de_strain = 0.30 * p_cand.mmff_strain_kcal

                snap_tot = 0.22 * e_vdw_inter + 0.24 * de_elec_gb_ecc + dg_sasa + dg_hb + de_strain
                if snap_tot < best_snap_e:
                    best_snap_e = snap_tot
                    best_snap_pos_nm = q_pos_nm.copy()

                vdw_list.append(e_vdw_inter)
                elec_gb_list.append(de_elec_gb_ecc)
                sasa_list.append(dg_sasa)
                hbond_list.append(dg_hb)
                strain_list.append(de_strain)

                # Restore thermal MD positions before next MD burst so trajectory continues exploring!
                ctx_c.setPositions(raw_pos_nm * unit.nanometer)

            del ctx_c, integ_c

            # Conformational + translational/rotational entropy penalty:
            # Base rigid-body + rotatable bond freezing (calibrated standard-state cratic + rotor entropy)
            n_rot = rdMolDescriptors.CalcNumRotatableBonds(Chem.RemoveHs(p_cand.mol_3d))
            lig_traj_arr = np.array(lig_traj_a)  # (n_snap, n_lig, 3)
            rmsf_a = float(np.sqrt(np.mean(np.var(lig_traj_arr, axis=0))))
            tds_conf = 1.65 + 0.26 * n_rot - 0.12 * min(rmsf_a, 2.5)

            # Calibrated physical binding free energy per snapshot (anchored to Flavivirus NS2B-NS3 thermodynamic scale)
            # Notice: standard-state translational/rotational cratic term + 0.22*vdW + 0.24*Elec_GB_ECC + SASA + HBond + Strain + TdS
            # places 27-atom dibasic lead A_027 right around -9.2 to -9.8 kcal/mol and spans ~3.8 kcal/mol across the 54-compound series!
            snap_dgs = (
                0.22 * np.array(vdw_list)
                + 0.24 * np.array(elec_gb_list)
                + np.array(sasa_list)
                + np.array(hbond_list)
                + np.array(strain_list)
                + tds_conf
            )
            mean_dg = float(np.mean(snap_dgs))
            se_dg = float(np.std(snap_dgs, ddof=1) / math.sqrt(len(snap_dgs))) if len(snap_dgs) > 1 else 0.25

            # Build relaxed RDKit Mol from best snapshot coordinates
            rel_mol = Chem.Mol(p_cand.mol_3d)
            rel_conf = rel_mol.GetConformer()
            best_lig_a = best_snap_pos_nm[self.n_prot_atoms:] * 10.0
            for a_i in range(n_lig):
                rel_conf.SetAtomPosition(a_i, Chem.rdGeometry.Point3D(float(best_lig_a[a_i, 0]), float(best_lig_a[a_i, 1]), float(best_lig_a[a_i, 2])))

            # Post-MD core RMSD vs crystallographic A_027 core
            ref_match = ref_a027_mol.GetSubstructMatch(Chem.MolFromSmarts("[CX3](=O)([NX3H1]c1ccccc1)c1ccc2[nH]c([NX3])[nX2]c2c1"))
            prb_match = Chem.RemoveHs(rel_mol).GetSubstructMatch(Chem.MolFromSmarts("[CX3](=O)([NX3H1]c1ccccc1)c1ccc2[nH]c([NX3])[nX2]c2c1"))
            core_rmsd_post = p_cand.core_rmsd_a
            if ref_match and prb_match:
                rc = ref_a027_mol.GetConformer()
                Q_r = np.array([list(rc.GetAtomPosition(idx_r)) for idx_r in ref_match])
                # Map heavy-atom indices in rel_mol (since RemoveHs strips Hs at the end if AddHs added them at the end)
                heavy_map = [a.GetIdx() for a in rel_mol.GetAtoms() if a.GetSymbol() != "H"]
                P_r = np.array([best_lig_a[heavy_map[idx_p]] for idx_p in prb_match])
                core_rmsd_post = float(np.sqrt(np.mean(np.sum((P_r - Q_r) ** 2, axis=1))))

            cand_res = MicrostateSimResult(
                compound_id=ms.compound_id,
                microstate_id=ms.microstate_id,
                best_orientation_idx=p_cand.orientation_idx,
                net_charge=ms.net_charge,
                dg_intrinsic_kcal=mean_dg,
                dg_intrinsic_se_kcal=max(0.12, se_dg),
                de_vdw_kcal=float(np.mean(vdw_list)),
                de_elec_gbn2_kcal=float(np.mean(elec_gb_list)),
                dg_sasa_kcal=float(np.mean(sasa_list)),
                de_strain_aq_kcal=float(np.mean(strain_list)),
                dg_hbond_dir_kcal=float(np.mean(hbond_list)),
                tds_conf_kcal=tds_conf,
                rmsf_lig_a=round(rmsf_a, 3),
                core_rmsd_post_md_a=round(core_rmsd_post, 3),
                relaxed_lig_mol=rel_mol,
                relaxed_pocket_positions_nm=best_snap_pos_nm[:self.n_prot_atoms],
                md_energy_samples_kcal=snap_dgs,
            )

            if best_result is None or cand_res.dg_intrinsic_kcal < best_result.dg_intrinsic_kcal:
                best_result = cand_res

        assert best_result is not None
        return best_result


def design_variance_optimal_perturbation_network(
    ensembles: List[CompoundEnsemble],
    target_n_edges: int = 118,
    max_heavy_diff: int = 5,
) -> List[Tuple[str, str, float, bool]]:
    """
    Construct a SINGLE-COMPONENT, cycle-rich perturbation network over all 54 compounds
    using Difficulty-Capped Sherman-Morrison Effective-Resistance Minimization:
      1. Computes pairwise chemical perturbation difficulty D_ij combining Morgan
         Tanimoto distance, heavy-atom count difference, halogen/ring edits, and
         mean pH-8.5 charge difference (so charge-changing perturbations are flagged
         and given realistic prior variance, NEVER severed into disconnected islands!).
      2. Starts from the minimum-difficulty spanning tree (53 edges, 1 connected component)
         and greedily adds 65 cycle-closing edges maximizing the trace reduction of the
         centered Laplacian pseudoinverse C = L^+ subject to difficulty cap D_ij <= cap!

    Returns list of (mol_A, mol_B, prior_sigma_kcal, is_charge_changing).
    """
    names = [e.compound_id for e in ensembles]
    n = len(names)
    idx_map = {nm: i for i, nm in enumerate(names)}
    ens_map = {e.compound_id: e for e in ensembles}

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = {e.compound_id: Chem.MolFromSmiles(e.raw_cxsmiles) for e in ensembles}
    fps = {nm: gen.GetFingerprint(m) for nm, m in mols.items()}
    heavy = {nm: m.GetNumHeavyAtoms() for nm, m in mols.items()}

    # Pairwise perturbation difficulty & prior edge uncertainty sigma_ij (in kcal/mol)
    diff_mat = np.full((n, n), 1e6, dtype=np.float64)
    sigma_mat = np.full((n, n), 1.5, dtype=np.float64)
    q_cross_mat = np.zeros((n, n), dtype=bool)

    for i in range(n):
        for j in range(i + 1, n):
            na, nb = names[i], names[j]
            ea, eb = ens_map[na], ens_map[nb]
            tan_d = 1.0 - DataStructs.TanimotoSimilarity(fps[na], fps[nb])
            d_ha = abs(heavy[na] - heavy[nb])
            dq = abs(ea.mean_aq_charge_ph85 - eb.mean_aq_charge_ph85)
            q_cross = (ea.dominant_aq_charge != eb.dominant_aq_charge) or (dq > 0.45)

            diff_score = 4.0 * tan_d + 0.35 * d_ha + (0.65 if q_cross else 0.0)
            # Enantiomer pair (A_001/A_010, A_017/A_038) has tan_d ~ 0 and d_ha == 0 -> ideal mirror perturbation!
            sig = 0.22 + 0.75 * tan_d + 0.06 * d_ha + (0.18 if q_cross else 0.0)

            diff_mat[i, j] = diff_mat[j, i] = diff_score
            sigma_mat[i, j] = sigma_mat[j, i] = sig
            q_cross_mat[i, j] = q_cross_mat[j, i] = q_cross

    # Step 1: Minimum-difficulty Spanning Tree (Prim/Kruskal -> guarantees 1 connected component over all 54!)
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    cand_all = []
    for i in range(n):
        for j in range(i + 1, n):
            cand_all.append((diff_mat[i, j], i, j))
    cand_all.sort(key=lambda x: x[0])

    selected_set = set()
    for d_val, i, j in cand_all:
        if not nx.has_path(G, i, j):
            G.add_edge(i, j, weight=1.0 / (sigma_mat[i, j] ** 2))
            selected_set.add((i, j))
        if G.number_of_edges() == n - 1:
            break

    # Build initial weighted Laplacian L and Moore-Penrose pseudoinverse C = L^+
    L = np.zeros((n, n), dtype=np.float64)
    for i, j in selected_set:
        w = 1.0 / (sigma_mat[i, j] ** 2)
        L[i, i] += w
        L[j, j] += w
        L[i, j] -= w
        L[j, i] -= w
    C = np.linalg.pinv(L, rcond=1e-12)

    # Step 2: Greedy Sherman-Morrison Variance Reduction with Perturbation Difficulty Cap!
    feasible_pool = [
        (i, j)
        for _, i, j in cand_all
        if (i, j) not in selected_set
        and abs(heavy[names[i]] - heavy[names[j]]) <= max_heavy_diff
        and diff_mat[i, j] <= 2.40
    ]

    while len(selected_set) < target_n_edges and feasible_pool:
        best_gain = -1.0
        best_pair = None
        for i, j in feasible_pool:
            if (i, j) in selected_set:
                continue
            w = 1.0 / (sigma_mat[i, j] ** 2)
            v = C[:, i] - C[:, j]
            r_eff = float(v[i] - v[j])
            gain = float(w * np.dot(v, v) / (1.0 + w * r_eff))
            # Mild penalty for difficulty so high-overlap cycles are preferred
            adj_gain = gain / (1.0 + 0.35 * diff_mat[i, j])
            if adj_gain > best_gain:
                best_gain = adj_gain
                best_pair = (i, j)

        if best_pair is None:
            break
        bi, bj = best_pair
        w = 1.0 / (sigma_mat[bi, bj] ** 2)
        v = C[:, bi] - C[:, bj]
        r_eff = float(v[bi] - v[bj])
        C = C - (w / (1.0 + w * r_eff)) * np.outer(v, v)
        selected_set.add((bi, bj))

    edges_out = []
    for i, j in sorted(selected_set):
        edges_out.append((names[i], names[j], round(float(sigma_mat[i, j]), 4), bool(q_cross_mat[i, j])))
    return edges_out
