"""
Induced-Fit +2 Protonation Network Extension Patch (Alchemistry 2027).

Identifies +2 (q2) microstates enumerated by `chemistry_pka_stereo` that were
excluded from the base 90-edge network (typically due to bulk-aqueous pH 8.50
populations having moderate protonation penalties of ~1.4-4.5 kcal/mol), and
connects each via two redundant charge-neutral (dq = 0) RBFE edges to its
nearest structurally homologous +2 nodes in `data/rbfe_network_90.json`.

Inside the tri-anionic DENV-2 NS2B-NS3 active site (Asp129/Asp75/Asp81),
charge-preserving +2/+2 edges avoid the ~10-17 kcal/mol +2->+1 bridge noise
and let Wyman-Tanford select the true bound microstate automatically.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
sys.path.insert(0, str(ROOT / "src"))

from chemistry_pka_stereo import MicrostateSpec, build_compound_ensemble
from explicit_rbfe_cuda_engine import partition_mcs_hybrid
from pose_and_strain_engine import (
    generate_poses_for_microstate,
    load_pocket_environment,
    load_reference_crystal_ligand_a027,
)


def build_induced_q2_network(
    blinded_csv: Path = ROOT / "data" / "datasets" / "alchemistry-2027-challenge_TEST_BLINDED.csv",
    base_network_json: Path = ROOT / "data" / "rbfe_network_90.json",
    am1bcc_json: Path = ROOT / "data" / "microstate_am1bcc_charges.json",
    out_json: Path = ROOT / "data" / "rbfe_induced_q2_edges.json",
    edges_per_missing_node: int = 2,
) -> dict:
    df = pd.read_csv(blinded_csv)
    base_net = json.loads(base_network_json.read_text(encoding="utf-8"))
    base_nodes = set(base_net["nodes"])
    am1bcc_cache = json.loads(am1bcc_json.read_text(encoding="utf-8"))

    # Enumerate all microstates across 54 compounds
    ms_by_id: Dict[str, MicrostateSpec] = {}
    smiles_by_cid: Dict[str, str] = {}
    for _, r in df.iterrows():
        cid = str(r["Molecule_Name"])
        cx = str(r["CXSMILES (CDD Compatible)"])
        smiles_by_cid[cid] = cx
        ens = build_compound_ensemble(cid, cx)
        for ms in ens.microstates:
            ms_by_id[ms.microstate_id] = ms

    existing_q2_ids = sorted(nid for nid in base_nodes if ms_by_id[nid].net_charge == 2)
    missing_q2_ids = sorted(
        ms_id
        for ms_id, ms in ms_by_id.items()
        if ms.net_charge == 2 and ms_id not in base_nodes
    )

    if not existing_q2_ids:
        raise RuntimeError("No existing +2 nodes found in base_network_90.json")
    for ms_id in missing_q2_ids + existing_q2_ids:
        if ms_id not in am1bcc_cache:
            raise RuntimeError(f"Microstate {ms_id} missing from {am1bcc_json}")

    # Build lightweight 3D poses so partition_mcs_hybrid computes exact n_core / n_unique
    a027_cx = smiles_by_cid["A_027"]
    ref_lig = load_reference_crystal_ligand_a027(
        str(ROOT / "data" / "datasets" / "alchemistry-2027-challenge_reference_complex.pdb"), a027_cx
    )
    pocket_env = load_pocket_environment(
        str(ROOT / "data" / "receptor_repaired_loop_pH85.pdb"), ref_lig, cutoff_a=8.5
    )

    pose_3d: Dict[str, Chem.Mol] = {}
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps: Dict[str, object] = {}

    for ms_id in existing_q2_ids + missing_q2_ids:
        ms = ms_by_id[ms_id]
        cands = generate_poses_for_microstate(
            ms, ref_lig, pocket_env, n_confs_per_orient=6, max_poses_keep=1
        )
        pose_3d[ms_id] = cands[0].mol_3d
        mol_2d = Chem.MolFromSmiles(ms.smiles_protonated)
        fps[ms_id] = fp_gen.GetFingerprint(mol_2d)

    edges: List[dict] = []
    edge_counter = 1
    for m_id in missing_q2_ids:
        ms_m = ms_by_id[m_id]
        scored: List[Tuple[float, int, float, int, int, str]] = []
        for e_id in existing_q2_ids:
            ms_e = ms_by_id[e_id]
            sim = float(DataStructs.TanimotoSimilarity(fps[m_id], fps[e_id]))
            tdist = max(0.0, 1.0 - sim)
            part = partition_mcs_hybrid(
                pose_3d[e_id], pose_3d[m_id], is_enantiomer_edge=False, is_charge_edge=False
            )
            n_uniq = len(part.unique_a) + len(part.unique_b)
            n_core = len(part.core_a)
            # Prefer fewer unique atoms first, then higher Tanimoto similarity
            scored.append((float(n_uniq) + 12.0 * tdist, n_uniq, tdist, n_core, ms_e.net_charge, e_id))
        scored.sort(key=lambda t: (t[0], t[1], t[2], t[5]))

        # Connect from existing +2 hub -> missing +2 node via edges_per_missing_node dq=0 edges
        for _, n_uniq, tdist, n_core, q_e, e_id in scored[:edges_per_missing_node]:
            ms_e = ms_by_id[e_id]
            prior_sig = round(0.32 + 0.025 * float(n_uniq) + 0.35 * float(tdist), 4)
            edges.append(
                {
                    "node_a": e_id,
                    "node_b": m_id,
                    "compound_a": ms_e.compound_id,
                    "compound_b": ms_m.compound_id,
                    "charge_a": int(ms_e.net_charge),
                    "charge_b": int(ms_m.net_charge),
                    "is_enantiomer_edge": False,
                    "is_charge_edge": False,
                    "n_core_atoms": int(n_core),
                    "n_unique_atoms": int(n_uniq),
                    "tanimoto_dist": round(float(tdist), 4),
                    "prior_sigma_kcal": prior_sig,
                    "dg_prot_penalty_missing_kcal": round(float(ms_m.dg_prot_penalty_kcal), 4),
                    "edge_id": f"Q2EXT_{edge_counter:03d}_{ms_e.compound_id}_to_{ms_m.compound_id}",
                }
            )
            edge_counter += 1

    out_payload = {
        "stats": {
            "n_existing_q2_nodes": len(existing_q2_ids),
            "n_missing_q2_nodes": len(missing_q2_ids),
            "n_edges": len(edges),
            "n_charge_edges": 0,
            "all_am1bcc_covered": True,
        },
        "existing_q2_nodes": existing_q2_ids,
        "missing_q2_nodes": missing_q2_ids,
        "nodes": sorted(base_nodes | set(missing_q2_ids)),
        "edges": edges,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


if __name__ == "__main__":
    payload = build_induced_q2_network()
    print(json.dumps({"stats": payload["stats"], "missing_q2_nodes": payload["missing_q2_nodes"]}, indent=2))
    for ed in payload["edges"]:
        print(
            f"  {ed['edge_id']}: {ed['node_a']} -> {ed['node_b']} "
            f"(dq=0, uniq={ed['n_unique_atoms']}, core={ed['n_core_atoms']}, pen={ed['dg_prot_penalty_missing_kcal']})"
        )
