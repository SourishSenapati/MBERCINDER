"""
2-Edge-Connected Graph Bridge-Closure Network Patch (Alchemistry 2027).

Audits the combined 67-node / 104-edge RBFE network (`data/rbfe_network_90.json`
+ `data/rbfe_induced_q2_edges.json`) for topological cut-bridges (`nx.bridges(G)`),
which have zero thermodynamic cycle-closure protection and inflate node uncertainties.
Iteratively adds minimum-perturbation, charge-preserving (`dq = 0`), MCS-verified
closing edges until `len(nx.bridges(G)) == 0`, turning the entire 67-node network
into a 2-edge-connected graph where every compound sits inside a closed cycle.

Licenses: RDKit (BSD-3-Clause), NetworkX (BSD-3), Pandas/NumPy (BSD).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
sys.path.insert(0, str(ROOT / "src"))

from chemistry_pka_stereo import MicrostateSpec, build_compound_ensemble
from explicit_rbfe_cuda_engine import partition_mcs_hybrid
from pose_and_strain_engine import (
    generate_poses_for_microstate,
    load_pocket_environment,
    load_reference_crystal_ligand_a027,
)


def _extract_lig_from_complex_pdb(pdb_path: Path, template_mol: Chem.Mol) -> Optional[Chem.Mol]:
    """Fast load of LIG coordinates from an already-equilibrated complex PDB if atom counts match."""
    if not pdb_path.exists():
        return None
    lig_lines = [ln for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() == "LIG"]
    if not lig_lines:
        return None
    mol_h = Chem.AddHs(Chem.Mol(template_mol))
    if len(lig_lines) != mol_h.GetNumAtoms():
        return None
    conf = Chem.Conformer(mol_h.GetNumAtoms())
    for i, ln in enumerate(lig_lines):
        x = float(ln[30:38])
        y = float(ln[38:46])
        z = float(ln[46:54])
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(x, y, z))
    mol_h.RemoveAllConformers()
    mol_h.AddConformer(conf, assignId=True)
    return mol_h


def build_bridge_closure_network(
    blinded_csv: Path = ROOT / "data" / "datasets" / "alchemistry-2027-challenge_TEST_BLINDED.csv",
    base_network_json: Path = ROOT / "data" / "rbfe_network_90.json",
    q2_network_json: Path = ROOT / "data" / "rbfe_induced_q2_edges.json",
    am1bcc_json: Path = ROOT / "data" / "microstate_am1bcc_charges.json",
    poses_pdb_dir: Path = ROOT / "results" / "poses_pdb",
    out_json: Path = ROOT / "data" / "rbfe_bridge_closure_edges.json",
) -> dict:
    df = pd.read_csv(blinded_csv)
    base_net = json.loads(base_network_json.read_text(encoding="utf-8"))
    q2_net = json.loads(q2_network_json.read_text(encoding="utf-8")) if q2_network_json.exists() else {"nodes": [], "edges": []}
    am1bcc_cache = json.loads(am1bcc_json.read_text(encoding="utf-8"))

    ms_by_id: Dict[str, MicrostateSpec] = {}
    smiles_by_cid: Dict[str, str] = {}
    for _, r in df.iterrows():
        cid = str(r["Molecule_Name"])
        cx = str(r["CXSMILES (CDD Compatible)"])
        smiles_by_cid[cid] = cx
        ens = build_compound_ensemble(cid, cx)
        for ms in ens.microstates:
            ms_by_id[ms.microstate_id] = ms

    all_nodes = sorted(set(base_net["nodes"]) | set(q2_net.get("nodes", [])))
    existing_edges = list(base_net["edges"]) + list(q2_net.get("edges", []))
    existing_pairs = {frozenset((e["node_a"], e["node_b"])) for e in existing_edges}

    G = nx.Graph()
    for nid in all_nodes:
        G.add_node(nid)
    for e in existing_edges:
        G.add_edge(e["node_a"], e["node_b"])

    initial_bridges = list(nx.bridges(G))
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {nid: fp_gen.GetFingerprint(Chem.RemoveHs(ms_by_id[nid].mol_protonated)) for nid in all_nodes}

    # Lazy 3D pose loader: try equilibrated complex PDB first, fall back to fast RDKit alignment on demand
    ref_env_cache: Dict[str, object] = {}
    pose_cache: Dict[str, Chem.Mol] = {}

    def get_pose(nid: str) -> Chem.Mol:
        if nid in pose_cache:
            return pose_cache[nid]
        ms = ms_by_id[nid]
        # Reuse existing complex PDB if it matches this exact microstate atom count
        mol_pdb = _extract_lig_from_complex_pdb(poses_pdb_dir / f"{ms.compound_id}.pdb", ms.mol_protonated)
        if mol_pdb is not None:
            pose_cache[nid] = mol_pdb
            return mol_pdb
        if "ref" not in ref_env_cache:
            ref_lig = load_reference_crystal_ligand_a027(
                str(ROOT / "data" / "datasets" / "alchemistry-2027-challenge_reference_complex.pdb"),
                smiles_by_cid["A_027"],
            )
            env = load_pocket_environment(
                str(ROOT / "data" / "receptor_repaired_loop_pH85.pdb"), ref_lig, cutoff_a=8.5
            )
            ref_env_cache["ref"] = ref_lig
            ref_env_cache["env"] = env
        cands = generate_poses_for_microstate(
            ms, ref_env_cache["ref"], ref_env_cache["env"], n_confs_per_orient=2, max_poses_keep=1
        )
        pose_cache[nid] = cands[0].mol_3d
        return pose_cache[nid]

    G_aug = G.copy()
    new_edges: List[dict] = []
    unclosed_bridges: List[Tuple[str, str]] = []

    # Process bridges deterministically (smallest cut component first so outer leaves close into hubs cleanly)
    pending = True
    while pending:
        pending = False
        cur_bridges = list(nx.bridges(G_aug))
        if not cur_bridges:
            break

        # Sort bridges by size of smaller side component so leaves and small clusters close cleanly
        bridge_items = []
        for u, v in cur_bridges:
            G_tmp = G_aug.copy()
            G_tmp.remove_edge(u, v)
            comps = list(nx.connected_components(G_tmp))
            small_c = min(comps, key=len)
            big_c = max(comps, key=len)
            bridge_items.append((len(small_c), min(u, v), max(u, v), small_c, big_c))
        bridge_items.sort(key=lambda t: (t[0], t[1], t[2]))

        for _, u, v, small_c, big_c in bridge_items:
            # Re-verify still a bridge after prior additions
            G_tmp = G_aug.copy()
            G_tmp.remove_edge(u, v)
            if nx.has_path(G_tmp, u, v):
                continue

            # Pre-rank candidate dq=0 pairs across the cut by 2D Tanimoto before running MCS
            cands_2d: List[Tuple[float, str, str, bool]] = []
            for a in sorted(small_c):
                ms_a = ms_by_id[a]
                for b in sorted(big_c):
                    if frozenset((a, b)) in existing_pairs or G_aug.has_edge(a, b):
                        continue
                    ms_b = ms_by_id[b]
                    if ms_a.net_charge != ms_b.net_charge:
                        continue
                    if (ms_a.s1_protonated, ms_a.s2_protonated, ms_a.core_protonated) != (
                        ms_b.s1_protonated,
                        ms_b.s2_protonated,
                        ms_b.core_protonated,
                    ):
                        continue
                    is_en = (
                        ms_a.enantiomer_label in ("R", "S")
                        and ms_b.enantiomer_label in ("R", "S")
                        and ms_a.enantiomer_label != ms_b.enantiomer_label
                    )
                    if is_en and ms_a.compound_id != ms_b.compound_id:
                        continue
                    td = max(0.0, 1.0 - float(DataStructs.TanimotoSimilarity(fps[a], fps[b])))
                    cands_2d.append((td, a, b, is_en))
            cands_2d.sort(key=lambda t: (t[0], t[1], t[2]))

            best_choice = None
            for td, a, b, is_en in cands_2d[:25]:
                try:
                    mp = partition_mcs_hybrid(get_pose(a), get_pose(b), is_enantiomer_edge=is_en, is_charge_edge=False)
                except Exception:
                    continue
                n_core = len(mp.core_a)
                n_uniq = len(mp.unique_a) + len(mp.unique_b)
                if n_core < 16:
                    continue
                score = float(n_uniq) + 15.0 * td
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, a, b, n_core, n_uniq, td, is_en)

            if best_choice is not None:
                _, a, b, n_core, n_uniq, td, is_en = best_choice
                ms_a, ms_b = ms_by_id[a], ms_by_id[b]
                idx_e = len(new_edges) + 1
                prior_sig = round(0.24 + 0.60 * td + 0.025 * n_uniq, 4)
                rec = {
                    "edge_id": f"BRG_{idx_e:03d}_{ms_a.compound_id}_to_{ms_b.compound_id}",
                    "node_a": a,
                    "node_b": b,
                    "compound_a": ms_a.compound_id,
                    "compound_b": ms_b.compound_id,
                    "charge_a": int(ms_a.net_charge),
                    "charge_b": int(ms_b.net_charge),
                    "is_enantiomer_edge": bool(is_en),
                    "is_charge_edge": False,
                    "n_core_atoms": int(n_core),
                    "n_unique_atoms": int(n_uniq),
                    "tanimoto_dist": round(float(td), 4),
                    "prior_sigma_kcal": prior_sig,
                    "closes_bridge": f"{u} <-> {v}",
                }
                new_edges.append(rec)
                G_aug.add_edge(a, b)
                existing_pairs.add(frozenset((a, b)))
                pending = True
                break
            else:
                unclosed_bridges.append((u, v))

    remaining_bridges = list(nx.bridges(G_aug))
    all_covered = all(
        (ed["node_a"] in am1bcc_cache and ed["node_b"] in am1bcc_cache) for ed in new_edges
    )
    payload = {
        "stats": {
            "n_nodes": len(all_nodes),
            "initial_edges": len(existing_edges),
            "initial_bridges": len(initial_bridges),
            "bridge_closure_edges_added": len(new_edges),
            "total_edges_after_patch": len(existing_edges) + len(new_edges),
            "remaining_bridges": len(remaining_bridges),
            "n_fundamental_cycles_after_patch": len(nx.cycle_basis(G_aug)),
            "n_charge_edges_added": sum(1 for e in new_edges if e["is_charge_edge"]),
            "all_am1bcc_covered": bool(all_covered),
        },
        "remaining_bridges": [[u, v] for u, v in remaining_bridges],
        "nodes": all_nodes,
        "edges": new_edges,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    rep = build_bridge_closure_network()
    print(json.dumps(rep["stats"], indent=2))
    for ed in rep["edges"]:
        print(
            f"  {ed['edge_id']}: {ed['node_a']} -> {ed['node_b']} "
            f"(dq=0, core={ed['n_core_atoms']}, uniq={ed['n_unique_atoms']}, td={ed['tanimoto_dist']}, closes={ed['closes_bridge']})"
        )
    if rep["remaining_bridges"]:
        print("REMAINING BRIDGES:", rep["remaining_bridges"])
