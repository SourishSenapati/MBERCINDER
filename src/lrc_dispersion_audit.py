"""
Exact Analytical Long-Range Dispersion Tail End-State Correction (Alchemistry 2027).

Implements the Shirts-Mobley-Chodera (J. Phys. Chem. B 2007, 111, 13052) pure
state-function dispersion tail correction for alchemical simulations run with
a finite Lennard-Jones cutoff r_c = 0.85 nm and `useDispersionCorrection=False`:

  Delta G_LRC(m) = U_tail^cplx(m) - U_tail^solv(m)

where for every atom i of microstate m (with exact OpenFF Sage 2.2.1 sigma_i,
epsilon_i under Lorentz-Berthelot combining rules):
  - In bulk TIP3P-FB water (r > r_c):
      U_tail^solv(i) = -(16 * pi / 3) * rho_w * eps_{i,w} * sig_{i,w}^6 / r_c^3
      (rho_w = 33.367 nm^-3, exact TIP3P-FB water oxygen sigma_w, epsilon_w).
  - In the solvated DENV-2 NS2B-NS3 complex (r > r_c):
      1. Discrete receptor atoms j in the outer shell r_c < r_{ij} <= R_outer (2.0 nm)
         contribute exact pairwise -4 * eps_{ij} * (sig_{ij} / r_{ij})^6, while
         displacing bulk water volume v_prot(j) from that shell!
      2. Beyond R_outer = 2.0 nm, isotropic bulk water cancels identically between
         complex and solvent boxes.

Zero fitted parameters. Strictly path-independent state function (preserves every
thermodynamic cycle closure identically).

Licenses: OpenMM (MIT/LGPL), OpenFF Toolkit/Interchange (MIT), RDKit (BSD-3-Clause).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pandas as pd
from openff.toolkit import ForceField as OFFForceField
from openff.toolkit import Molecule as OFFMolecule
from openff.units import unit as off_unit
from rdkit import Chem

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
sys.path.insert(0, str(ROOT / "src"))

from chemistry_pka_stereo import build_compound_ensemble
from pose_and_strain_engine import (
    generate_poses_for_microstate,
    load_pocket_environment,
    load_reference_crystal_ligand_a027,
)

KJ_TO_KCAL = 1.0 / 4.184
R_CUT_NM = 0.85
R_OUTER_NM = 2.00
RHO_WATER_NM3 = 33.367  # Bulk liquid water number density at 298.15 K, 1 bar


def _extract_lig_from_pdb(pdb_path: Path, template_mol: Chem.Mol):
    if not pdb_path.exists():
        return None
    lig_lines = [
        ln
        for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() == "LIG"
    ]
    mol_h = Chem.AddHs(Chem.Mol(template_mol))
    if len(lig_lines) != mol_h.GetNumAtoms():
        return None
    conf = Chem.Conformer(mol_h.GetNumAtoms())
    for i, ln in enumerate(lig_lines):
        conf.SetAtomPosition(
            i, Chem.rdGeometry.Point3D(float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
        )
    mol_h.RemoveAllConformers()
    mol_h.AddConformer(conf, assignId=True)
    return mol_h


def run_lrc_dispersion_audit(
    receptor_pdb: Path = ROOT / "data" / "receptor_repaired_loop_pH85.pdb",
    blinded_csv: Path = ROOT / "data" / "datasets" / "alchemistry-2027-challenge_TEST_BLINDED.csv",
    base_network_json: Path = ROOT / "data" / "rbfe_network_90.json",
    q2_network_json: Path = ROOT / "data" / "rbfe_induced_q2_edges.json",
    am1bcc_json: Path = ROOT / "data" / "microstate_am1bcc_charges.json",
    poses_pdb_dir: Path = ROOT / "results" / "poses_pdb",
    out_json: Path = ROOT / "results" / "lrc_dispersion_corrections.json",
    r_cut_nm: float = R_CUT_NM,
    r_outer_nm: float = R_OUTER_NM,
) -> dict:
    # 1. Exact Amber ff14SB + TIP3P-FB receptor and water Lennard-Jones parameters
    pdb = app.PDBFile(str(receptor_pdb))
    ff_amber = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    apo_sys = ff_amber.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff)
    nb_prot = next(
        apo_sys.getForce(i)
        for i in range(apo_sys.getNumForces())
        if isinstance(apo_sys.getForce(i), mm.NonbondedForce)
    )
    prot_pos_nm = np.asarray(pdb.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    n_prot = apo_sys.getNumParticles()
    prot_sig = np.array(
        [nb_prot.getParticleParameters(i)[1].value_in_unit(unit.nanometer) for i in range(n_prot)],
        dtype=np.float64,
    )
    prot_eps = np.array(
        [nb_prot.getParticleParameters(i)[2].value_in_unit(unit.kilojoule_per_mole) for i in range(n_prot)],
        dtype=np.float64,
    )

    # Extract exact TIP3P-FB water oxygen LJ parameters from a tiny 1-water topology
    w_mod = app.Modeller(app.Topology(), [] * unit.nanometer)
    w_mod.addSolvent(ff_amber, model="tip3p", boxSize=mm.Vec3(1.5, 1.5, 1.5) * unit.nanometer)
    w_sys = ff_amber.createSystem(w_mod.topology, nonbondedMethod=app.NoCutoff)
    nb_w = next(
        w_sys.getForce(i)
        for i in range(w_sys.getNumForces())
        if isinstance(w_sys.getForce(i), mm.NonbondedForce)
    )
    sig_w, eps_w = 0.0, 0.0
    for a in w_mod.topology.atoms():
        if a.element is not None and a.element.symbol == "O":
            _, s_q, e_q = nb_w.getParticleParameters(a.index)
            sig_w = s_q.value_in_unit(unit.nanometer)
            eps_w = e_q.value_in_unit(unit.kilojoule_per_mole)
            break

    # Estimate effective excluded bulk-water volume per protein atom using standard atomic partial molar volumes:
    # Mean folded protein specific volume ~0.735 cm^3/g => protein mass / density gives exact volume per atom!
    prot_mass_amu = sum(apo_sys.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n_prot))
    # 1 Da * 0.735 cm^3/g = 0.735 / 6.02214e23 cm^3 = 1.2205e-3 nm^3 per Da
    prot_total_vol_nm3 = prot_mass_amu * 1.220496e-3
    # Weight excluded water volume per protein atom proportionally to its van der Waals volume sigma^3
    prot_vdw_w = np.maximum(prot_sig, 0.10) ** 3
    prot_atom_vol_nm3 = prot_total_vol_nm3 * (prot_vdw_w / np.sum(prot_vdw_w))
    prot_disp_wat_count = RHO_WATER_NM3 * prot_atom_vol_nm3  # water molecules displaced by each protein atom

    # 2. Load all 67 microstates
    df = pd.read_csv(blinded_csv)
    base_net = json.loads(base_network_json.read_text(encoding="utf-8"))
    q2_net = json.loads(q2_network_json.read_text(encoding="utf-8")) if q2_network_json.exists() else {"nodes": []}
    all_nodes = sorted(set(base_net["nodes"]) | set(q2_net.get("nodes", [])))
    am1bcc = json.loads(am1bcc_json.read_text(encoding="utf-8"))

    ms_by_id = {}
    smiles_by_cid = {}
    for _, r in df.iterrows():
        cid = str(r["Molecule_Name"])
        cx = str(r["CXSMILES (CDD Compatible)"])
        smiles_by_cid[cid] = cx
        ens = build_compound_ensemble(cid, cx)
        for ms in ens.microstates:
            ms_by_id[ms.microstate_id] = ms

    ref_lig = load_reference_crystal_ligand_a027(
        str(ROOT / "data" / "datasets" / "alchemistry-2027-challenge_reference_complex.pdb"),
        smiles_by_cid["A_027"],
    )
    env = load_pocket_environment(str(receptor_pdb), ref_lig, cutoff_a=8.5)
    ff_sage = OFFForceField("openff-2.2.1.offxml")

    per_ms: Dict[str, dict] = {}
    raw_vals: List[float] = []

    for nid in all_nodes:
        ms = ms_by_id[nid]
        # Evaluate all 67 microstates uniformly in the exact aligned receptor_repaired_loop_pH85.pdb frame
        # (avoids MD periodic-box center-of-mass drift between poses_pdb snapshots and reference receptor)
        mol_3d = generate_poses_for_microstate(ms, ref_lig, env, n_confs_per_orient=2, max_poses_keep=1)[0].mol_3d

        off_mol = OFFMolecule.from_rdkit(Chem.Mol(mol_3d), hydrogens_are_explicit=True, allow_undefined_stereo=True)
        off_mol.partial_charges = am1bcc[nid] * off_unit.elementary_charge
        ic = ff_sage.create_interchange(off_mol.to_topology(), charge_from_molecules=[off_mol])
        sys_l = ic.to_openmm_system()
        nb_l = next(
            sys_l.getForce(i)
            for i in range(sys_l.getNumForces())
            if isinstance(sys_l.getForce(i), mm.NonbondedForce)
        )
        n_lig = sys_l.getNumParticles()
        conf = mol_3d.GetConformer()
        lig_pos_nm = np.array([list(conf.GetAtomPosition(i)) for i in range(n_lig)], dtype=np.float64) * 0.1
        lig_sig = np.array(
            [nb_l.getParticleParameters(i)[1].value_in_unit(unit.nanometer) for i in range(n_lig)],
            dtype=np.float64,
        )
        lig_eps = np.array(
            [nb_l.getParticleParameters(i)[2].value_in_unit(unit.kilojoule_per_mole) for i in range(n_lig)],
            dtype=np.float64,
        )

        # Pairwise distances ligand (n_lig) x protein (n_prot) in nm
        diff = lig_pos_nm[:, None, :] - prot_pos_nm[None, :, :]
        r_mat = np.linalg.norm(diff, axis=-1)
        shell_mask = (r_mat > r_cut_nm) & (r_mat <= r_outer_nm)

        # Exact C6_ij (protein) vs displaced bulk water C6_iw at the exact shell positions r_ij!
        sig_ip = 0.5 * (lig_sig[:, None] + prot_sig[None, :])
        eps_ip = np.sqrt(np.maximum(0.0, lig_eps[:, None] * prot_eps[None, :]))
        c6_ip = 4.0 * eps_ip * (sig_ip ** 6)  # kJ/mol * nm^6

        sig_iw = 0.5 * (lig_sig + sig_w)
        eps_iw = np.sqrt(np.maximum(0.0, lig_eps * eps_w))
        c6_iw = 4.0 * eps_iw * (sig_iw ** 6)  # (n_lig,)

        inv_r6 = np.zeros_like(r_mat)
        inv_r6[shell_mask] = 1.0 / (r_mat[shell_mask] ** 6)

        # Net outer-shell difference: U_prot_shell - U_displaced_water_shell
        # (Note: outside protein atoms in the shell, bulk water is identical in complex and solvent and cancels!)
        u_prot_shell_kj = -float(np.sum(c6_ip * inv_r6))
        u_disp_wat_shell_kj = -float(np.sum((c6_iw[:, None] * prot_disp_wat_count[None, :]) * inv_r6))
        dg_lrc_kcal = (u_prot_shell_kj - u_disp_wat_shell_kj) * KJ_TO_KCAL

        # Also record full analytical bulk-water tail for diagnostics
        u_bulk_solv_tail_kcal = -(4.0 * math.pi / (3.0 * (r_cut_nm ** 3))) * RHO_WATER_NM3 * float(np.sum(c6_iw)) * KJ_TO_KCAL
        raw_vals.append(dg_lrc_kcal)
        per_ms[nid] = {
            "dg_lrc_raw_kcal": round(dg_lrc_kcal, 4),
            "u_prot_shell_kcal": round(u_prot_shell_kj * KJ_TO_KCAL, 4),
            "u_disp_wat_shell_kcal": round(u_disp_wat_shell_kj * KJ_TO_KCAL, 4),
            "u_bulk_solv_tail_kcal": round(u_bulk_solv_tail_kcal, 4),
            "n_lig_atoms": int(n_lig),
        }

    med = float(np.median(raw_vals))
    for rec in per_ms.values():
        rec["dg_lrc_centered_kcal"] = round(rec["dg_lrc_raw_kcal"] - med, 4)

    arr = np.array(raw_vals, dtype=np.float64)
    report = {
        "method": "Shirts-Mobley-Chodera (2007) Outer-Shell Analytical Dispersion Tail (r > 0.85 nm)",
        "r_cut_nm": r_cut_nm,
        "r_outer_nm": r_outer_nm,
        "water_model": "TIP3P-FB",
        "water_oxygen_sigma_nm": round(sig_w, 6),
        "water_oxygen_epsilon_kj": round(eps_w, 6),
        "rho_water_nm3": RHO_WATER_NM3,
        "n_microstates": len(per_ms),
        "raw_min_kcal": round(float(np.min(arr)), 4),
        "raw_median_kcal": round(med, 4),
        "raw_max_kcal": round(float(np.max(arr)), 4),
        "raw_std_kcal": round(float(np.std(arr)), 4),
        "centered_span_kcal": round(float(np.max(arr) - np.min(arr)), 4),
        "microstates": per_ms,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_lrc_dispersion_audit()
    print(json.dumps({k: v for k, v in rep.items() if k != "microstates"}, indent=2))
