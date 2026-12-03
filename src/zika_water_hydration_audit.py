"""
Structural Water Hydration Site Audit across Flavivirus NS2B-NS3 Crystals (3U1I, 5YOD, 5ZMS).

Aligns all chains of `data/rcsb_3U1I.pdb`, `data/rcsb_5YOD.pdb`, and `data/rcsb_5ZMS.pdb`
onto the exact catalytic NS3 protease frame of `data/receptor_repaired_loop_pH85.pdb`
by sequence-matched CA Kabsch superposition, identifies conserved crystallographic
waters within 6.0 A of reference A_027, and cross-audits those conserved hydration
sites against explicit-solvent MD water clusters when present in `results/nnp_snapshots/`.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
sys.path.insert(0, str(ROOT / "src"))

from pose_and_strain_engine import load_reference_crystal_ligand_a027
import pandas as pd

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "CYX": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HID": "H", "HIE": "H",
    "HIP": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _parse_pdb_ca_and_waters(pdb_path: Path) -> Tuple[Dict[str, List[Tuple[int, str, np.ndarray]]], List[Tuple[str, int, np.ndarray]]]:
    ca_by_chain: Dict[str, List[Tuple[int, str, np.ndarray]]] = {}
    waters: List[Tuple[str, int, np.ndarray]] = []
    seen_ca = set()
    seen_w = set()
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            rec = ln[:6].strip()
            if rec == "ATOM" and ln[12:16].strip() == "CA":
                ch = ln[21]
                resi = int(ln[22:26])
                resn = ln[17:20].strip()
                key = (ch, resi)
                if key in seen_ca or resn not in AA3_TO_1:
                    continue
                seen_ca.add(key)
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
                ca_by_chain.setdefault(ch, []).append((resi, AA3_TO_1[resn], xyz))
            elif rec == "HETATM" and ln[17:20].strip() == "HOH":
                aname = ln[12:16].strip()
                if aname in ("O", "OW"):
                    ch = ln[21]
                    resi = int(ln[22:26])
                    if (ch, resi) in seen_w:
                        continue
                    seen_w.add((ch, resi))
                    xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
                    waters.append((ch, resi, xyz))
    return ca_by_chain, waters


def _kabsch_align(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    Pc = P.mean(axis=0)
    Qc = Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    P_al = (P - Pc) @ R + Qc
    rmsd = float(np.sqrt(np.mean(np.sum((P_al - Q) ** 2, axis=1))))
    return Pc, Qc, R, rmsd


def _nw_align_pairs(seq1: str, seq2: str) -> List[Tuple[int, int]]:
    """Fast Needleman-Wunsch identity alignment for DENV/Zika flavivirus NS3 chains."""
    n, m = len(seq1), len(seq2)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        dp[i, 0] = -i
        bt[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = -j
        bt[0, j] = 2
    for i in range(1, n + 1):
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            sc_diag = dp[i - 1, j - 1] + (2 if c1 == seq2[j - 1] else -1)
            sc_up = dp[i - 1, j] - 1
            sc_left = dp[i, j - 1] - 1
            if sc_diag >= sc_up and sc_diag >= sc_left:
                dp[i, j] = sc_diag
                bt[i, j] = 0
            elif sc_up >= sc_left:
                dp[i, j] = sc_up
                bt[i, j] = 1
            else:
                dp[i, j] = sc_left
                bt[i, j] = 2
    pairs: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        b = bt[i, j]
        if b == 0:
            if seq1[i - 1] == seq2[j - 1]:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif b == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _best_chain_alignment(ref_ca: List[Tuple[int, str, np.ndarray]], mob_by_chain: Dict[str, List[Tuple[int, str, np.ndarray]]]):
    ref_seq = "".join(t[1] for t in ref_ca)
    best = None
    for ch, mob_ca in mob_by_chain.items():
        if len(mob_ca) < 80:
            continue
        mob_seq = "".join(t[1] for t in mob_ca)
        matched = _nw_align_pairs(ref_seq, mob_seq)
        if len(matched) < 40:
            continue
        Q = np.array([ref_ca[i][2] for i, _ in matched], dtype=np.float64)
        P = np.array([mob_ca[j][2] for _, j in matched], dtype=np.float64)
        Pc, Qc, R, rmsd = _kabsch_align(P, Q)
        # Iteratively prune flexible surface loops (> 2.5 A) to lock exact catalytic core
        for _ in range(2):
            dists = np.linalg.norm(((P - Pc) @ R + Qc) - Q, axis=1)
            core_mask = dists <= 2.5
            if int(np.sum(core_mask)) >= 35:
                Pc, Qc, R, rmsd = _kabsch_align(P[core_mask], Q[core_mask])
                n_core = int(np.sum(core_mask))
            else:
                n_core = len(matched)
        score = rmsd - 0.015 * n_core
        if best is None or score < best[0]:
            best = (score, ch, n_core, rmsd, Pc, Qc, R)
    return best


def run_hydration_audit(
    receptor_pdb: Path = ROOT / "data" / "receptor_repaired_loop_pH85.pdb",
    ref_complex_pdb: Path = ROOT / "data" / "datasets" / "alchemistry-2027-challenge_reference_complex.pdb",
    blinded_csv: Path = ROOT / "data" / "datasets" / "alchemistry-2027-challenge_TEST_BLINDED.csv",
    crystal_pdbs: Tuple[str, ...] = ("rcsb_3U1I.pdb", "rcsb_5YOD.pdb", "rcsb_5ZMS.pdb"),
    snap_dir: Path = ROOT / "results" / "nnp_snapshots",
    out_json: Path = ROOT / "results" / "crystal_water_audit.json",
    cutoff_a: float = 6.0,
) -> dict:
    df = pd.read_csv(blinded_csv)
    a027_cx = str(df.loc[df["Molecule_Name"] == "A_027", "CXSMILES (CDD Compatible)"].iloc[0])
    ref_lig = load_reference_crystal_ligand_a027(str(ref_complex_pdb), a027_cx)
    conf = ref_lig.GetConformer()
    lig_xyz = np.array([list(conf.GetAtomPosition(i)) for i in range(ref_lig.GetNumAtoms())], dtype=np.float64)

    ref_chains, _ = _parse_pdb_ca_and_waters(receptor_pdb)
    ref_ns3 = ref_chains["B"]

    alignments = []
    pocket_waters: List[Tuple[str, np.ndarray, float]] = []

    for fname in crystal_pdbs:
        p = ROOT / "data" / fname
        if not p.exists():
            continue
        mob_chains, mob_wats = _parse_pdb_ca_and_waters(p)
        best = _best_chain_alignment(ref_ns3, mob_chains)
        if best is None:
            continue
        _, best_ch, n_core, rmsd, Pc, Qc, R = best
        alignments.append({
            "pdb": fname,
            "aligned_ns3_chain": best_ch,
            "n_core_ca": n_core,
            "core_ca_rmsd_a": round(rmsd, 3),
            "total_crystal_waters": len(mob_wats),
        })
        if mob_wats:
            w_xyz = np.array([w[2] for w in mob_wats], dtype=np.float64)
            w_al = (w_xyz - Pc) @ R + Qc
            d_lig = np.min(np.linalg.norm(w_al[:, None, :] - lig_xyz[None, :, :], axis=-1), axis=1)
            for idx_w, dval in enumerate(d_lig):
                if dval <= cutoff_a:
                    pocket_waters.append((fname, w_al[idx_w], float(dval)))

    # Cluster crystal waters within 1.5 A across independent structures -> conserved sites
    clusters: List[dict] = []
    used = [False] * len(pocket_waters)
    for i, (src_i, xyz_i, d_i) in enumerate(pocket_waters):
        if used[i]:
            continue
        used[i] = True
        members = [(src_i, xyz_i, d_i)]
        for j in range(i + 1, len(pocket_waters)):
            if not used[j] and float(np.linalg.norm(pocket_waters[j][1] - xyz_i)) <= 1.5:
                used[j] = True
                members.append(pocket_waters[j])
        pdbs_hit = sorted({m[0] for m in members})
        centroid = np.mean([m[1] for m in members], axis=0)
        clusters.append({
            "centroid_a": [round(float(v), 3) for v in centroid],
            "n_crystal_hits": len(members),
            "n_structures_conserved": len(pdbs_hit),
            "structures": pdbs_hit,
            "min_dist_to_a027_a": round(min(m[2] for m in members), 3),
        })
    clusters.sort(key=lambda c: (-c["n_structures_conserved"], c["min_dist_to_a027_a"]))
    conserved_sites = [c for c in clusters if c["n_structures_conserved"] >= 2]

    # Cross-audit against explicit-solvent MD water clusters if present in nnp_snapshots
    md_water_occupancy: Dict[str, int] = {}
    n_md_clusters = 0
    if snap_dir.exists() and conserved_sites:
        cons_pts = np.array([c["centroid_a"] for c in conserved_sites], dtype=np.float64)
        hits_per_site = np.zeros(len(conserved_sites), dtype=np.int64)
        for npz_p in sorted(snap_dir.glob("*_cplx.npz")):
            with np.load(npz_p) as npz:
                if "pocket_coords_angstrom" not in npz or "pocket_atomic_nums" not in npz:
                    continue
                pk_z = npz["pocket_atomic_nums"]
                # Water oxygens are the last oxygen atoms (in HOH blocks)
                o_mask = pk_z == 8
                if not np.any(o_mask):
                    continue
                n_md_clusters += 1
                o_pts = npz["pocket_coords_angstrom"][:, o_mask, :]
                d_mat = np.linalg.norm(o_pts[:, :, None, :] - cons_pts[None, None, :, :], axis=-1)
                min_per_site = np.min(d_mat, axis=(0, 1))
                hits_per_site += (min_per_site <= 2.2).astype(np.int64)
        for idx_s, c in enumerate(conserved_sites):
            c["md_snapshot_clusters_within_2p2A"] = int(hits_per_site[idx_s])
            md_water_occupancy[f"site_{idx_s + 1}"] = int(hits_per_site[idx_s])

    report = {
        "alignments": alignments,
        "pocket_water_cutoff_a": cutoff_a,
        "total_crystal_waters_within_cutoff": len(pocket_waters),
        "total_unique_water_clusters": len(clusters),
        "n_conserved_sites_2plus_crystals": len(conserved_sites),
        "md_pocket_clusters_audited": n_md_clusters,
        "conserved_sites": conserved_sites[:20],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff-a", type=float, default=6.0)
    args = ap.parse_args()
    rep = run_hydration_audit(cutoff_a=args.cutoff_a)
    print(json.dumps({k: v for k, v in rep.items() if k != "conserved_sites"}, indent=2))
