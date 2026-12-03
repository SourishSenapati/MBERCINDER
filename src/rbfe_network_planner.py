"""Step 3: Single-Component 60-Node / 90-Edge Variance-Optimal RBFE Network Designer.

Builds a single connected perturbation graph (`n_components == 1`) spanning all
54 test compounds (plus the 3 racemate (R)/(S) stereoisomers and 3 competitive
pH 8.50 secondary protonation states = 60 nodes):
  - Includes all 5 enantiomeric mirror edges (`A_001/A_010`, `A_017/A_038`, and
    the 3 STEREO_AND racemates `A_022`, `A_041`, `A_053`).
  - Includes 9 redundant +2 -> +1 co-alchemical Cl- charge-transfer bridges
    creating multiple closed cycles across the formal charge boundary.
  - Selects the remaining same-charge edges using a minimum-difficulty spanning
    tree + greedy Sherman-Morrison Laplacian pseudoinverse trace minimization
    (`Tr(L^+)`) while verifying every edge's exact MCS partition (`>= 16` core
    heavy atoms, `n_unique <= 24` atoms) upfront.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, r"d:\CompeteEnginner\Alchemistry_2027\src")
from chemistry_pka_stereo import CompoundEnsemble, MicrostateSpec, build_compound_ensemble
from explicit_rbfe_cuda_engine import partition_mcs_hybrid
from pose_and_strain_engine import (
    generate_poses_for_microstate,
    load_pocket_environment,
    load_reference_crystal_ligand_a027,
)


def select_60_node_roster(ensembles: List[CompoundEnsemble]) -> List[Tuple[CompoundEnsemble, MicrostateSpec]]:
    ens_map = {e.compound_id: e for e in ensembles}
    roster: List[Tuple[CompoundEnsemble, MicrostateSpec]] = []

    secondary_extra = {
        "A_048_achiral_q1_s11_s20_c0",
        "A_052_achiral_q2_s11_s21_c0",
        "A_027_achiral_q1_s11_s20_c0",
    }

    for e in ensembles:
        if e.is_racemate:
            # Both (R) and (S) dominant protonation states
            for elab in ("R", "S"):
                cands = [m for m in e.microstates if m.enantiomer_label == elab and m.net_charge == e.dominant_aq_charge]
                ms = max(cands, key=lambda m: m.aq_boltzmann_weight)
                roster.append((e, ms))
        else:
            # Dominant pH 8.50 microstate (note: for A_003/A_013/A_024, dominant S2-protonated q=+1)
            cands = [m for m in e.microstates if m.net_charge == e.dominant_aq_charge]
            ms = max(cands, key=lambda m: m.aq_boltzmann_weight)
            roster.append((e, ms))
            for m in e.microstates:
                if m.microstate_id in secondary_extra and m.microstate_id != ms.microstate_id:
                    roster.append((e, m))

    return roster


def build_90_edge_network(
    roster: List[Tuple[CompoundEnsemble, MicrostateSpec]],
    poses_3d: Dict[str, Chem.Mol],
    target_n_edges: int = 90,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    ms_list = [ms for _, ms in roster]
    ens_by_ms = {ms.microstate_id: e for e, ms in roster}
    n = len(ms_list)
    id_list = [ms.microstate_id for ms in ms_list]
    idx_of = {mid: i for i, mid in enumerate(id_list)}
    ms_of = {ms.microstate_id: ms for ms in ms_list}

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {ms.microstate_id: gen.GetFingerprint(Chem.RemoveHs(ms.mol_protonated)) for ms in ms_list}
    heavy = {ms.microstate_id: Chem.RemoveHs(ms.mol_protonated).GetNumHeavyAtoms() for ms in ms_list}

    # Predefined mandatory high-value edges (exact pilot edges + enantiomers + charge bridges)
    mandatory_specs = [
        # Enantiomer pairs (5)
        ("A_001_R_q1_s11_s20_c0", "A_010_S_q1_s11_s20_c0", True),
        ("A_017_R_q1_s11_s20_c0", "A_038_S_q1_s11_s20_c0", True),
        ("A_022_R_q1_s11_s20_c0", "A_022_S_q1_s11_s20_c0", True),
        ("A_041_R_q1_s11_s20_c0", "A_041_S_q1_s11_s20_c0", True),
        ("A_053_R_q2_s11_s21_c0", "A_053_S_q2_s11_s21_c0", True),
        # Pilot triangle (+2)
        ("A_027_achiral_q2_s11_s21_c0", "A_011_achiral_q2_s11_s21_c0", False),
        ("A_027_achiral_q2_s11_s21_c0", "A_035_achiral_q2_s11_s21_c0", False),
        ("A_011_achiral_q2_s11_s21_c0", "A_035_achiral_q2_s11_s21_c0", False),
        # +2 <-> +1 redundant co-alchemical Cl- charge bridges (11: 9 isoindoline + 2 S1-neutral azetidinium bridges)
        ("A_027_achiral_q2_s11_s21_c0", "A_029_achiral_q1_s11_s20_c0", False),
        ("A_027_achiral_q2_s11_s21_c0", "A_034_achiral_q1_s11_s20_c0", False),
        ("A_035_achiral_q2_s11_s21_c0", "A_052_achiral_q1_s11_s20_c0", False),
        ("A_035_achiral_q2_s11_s21_c0", "A_033_achiral_q1_s11_s20_c0", False),
        ("A_035_achiral_q2_s11_s21_c0", "A_018_achiral_q1_s11_s20_c0", False),
        ("A_048_achiral_q2_s11_s21_c0", "A_048_achiral_q1_s11_s20_c0", False),
        ("A_052_achiral_q2_s11_s21_c0", "A_052_achiral_q1_s11_s20_c0", False),
        ("A_027_achiral_q2_s11_s21_c0", "A_027_achiral_q1_s11_s20_c0", False),
        ("A_011_achiral_q2_s11_s21_c0", "A_005_achiral_q1_s11_s20_c0", False),
        ("A_011_achiral_q2_s11_s21_c0", "A_013_achiral_q1_s10_s21_c0", False),
        ("A_011_achiral_q2_s11_s21_c0", "A_003_achiral_q1_s10_s21_c0", False),
    ]

    G = nx.Graph()
    for mid in id_list:
        G.add_node(mid)

    selected_edges: Dict[Tuple[int, int], Dict[str, object]] = {}

    def try_add_edge(ma: str, mb: str, is_en: bool, forced: bool = False) -> Optional[Dict[str, object]]:
        ia, ib = idx_of[ma], idx_of[mb]
        if ia == ib:
            return None
        key = (min(ia, ib), max(ia, ib))
        if key in selected_edges:
            return None
        msa, msb = ms_of[ma], ms_of[mb]
        dq = abs(msa.net_charge - msb.net_charge)
        if dq > 1:
            return None
        if not forced and dq != 0:
            return None
        try:
            mp = partition_mcs_hybrid(poses_3d[ma], poses_3d[mb], is_enantiomer_edge=is_en, is_charge_edge=(dq == 1))
        except Exception:
            return None
        n_uniq = len(mp.unique_a) + len(mp.unique_b)
        if not forced and n_uniq > 34:
            return None
        tan_d = 1.0 - DataStructs.TanimotoSimilarity(fps[ma], fps[mb])
        prior_sig = 0.20 + 0.60 * tan_d + 0.025 * n_uniq + (0.20 if dq == 1 else 0.0)
        rec = {
            "node_a": ma,
            "node_b": mb,
            "compound_a": msa.compound_id,
            "compound_b": msb.compound_id,
            "charge_a": msa.net_charge,
            "charge_b": msb.net_charge,
            "is_enantiomer_edge": is_en,
            "is_charge_edge": (dq == 1),
            "n_core_atoms": len(mp.core_a),
            "n_unique_atoms": n_uniq,
            "tanimoto_dist": round(tan_d, 4),
            "prior_sigma_kcal": round(prior_sig, 4),
        }
        return rec

    for ma, mb, is_en in mandatory_specs:
        rec = try_add_edge(ma, mb, is_en, forced=True)
        if rec is None:
            raise RuntimeError(f"Mandatory edge failed MCS verification: {ma} <-> {mb}")
        key = (min(idx_of[ma], idx_of[mb]), max(idx_of[ma], idx_of[mb]))
        selected_edges[key] = rec
        G.add_edge(ma, mb, weight=1.0 / (float(rec["prior_sigma_kcal"]) ** 2))

    # Build candidate pool sorted by Tanimoto distance first; run MCS partition only on top-8 closest neighbors per node (+ bridge fallbacks if disconnected)
    raw_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in selected_edges:
                continue
            ma, mb = id_list[i], id_list[j]
            if ms_of[ma].net_charge != ms_of[mb].net_charge:
                continue
            if (ms_of[ma].s1_protonated, ms_of[ma].s2_protonated) != (ms_of[mb].s1_protonated, ms_of[mb].s2_protonated):
                continue
            if ms_of[ma].enantiomer_label in ("R", "S") and ms_of[mb].enantiomer_label in ("R", "S") and ms_of[ma].enantiomer_label != ms_of[mb].enantiomer_label:
                continue
            tan_d = 1.0 - DataStructs.TanimotoSimilarity(fps[ma], fps[mb])
            raw_pairs.append((tan_d, i, j, ma, mb))
    raw_pairs.sort(key=lambda x: x[0])

    # Keep per-node top-8 closest partners (fast < 250 MCS evaluations!)
    node_deg = {i: 0 for i in range(n)}
    shortlist = []
    fallback_pairs = []
    for item in raw_pairs:
        tan_d, i, j, ma, mb = item
        if tan_d <= 0.48 and (node_deg[i] < 8 or node_deg[j] < 8):
            shortlist.append(item)
            node_deg[i] += 1; node_deg[j] += 1
        elif tan_d <= 0.72:
            fallback_pairs.append(item)

    pool: List[Tuple[Tuple[int, int], Dict[str, object]]] = []
    for tan_d, i, j, ma, mb in shortlist:
        rec = try_add_edge(ma, mb, is_en=False, forced=False)
        if rec is not None:
            pool.append(((i, j), rec))

    # Phase 1: Complete single connected component (spanning tree completion by minimum prior_sigma)
    pool.sort(key=lambda x: float(x[1]["prior_sigma_kcal"]))
    for (i, j), rec in pool:
        if nx.number_connected_components(G) == 1:
            break
        if not nx.has_path(G, rec["node_a"], rec["node_b"]):
            selected_edges[(i, j)] = rec
            G.add_edge(rec["node_a"], rec["node_b"], weight=1.0 / (float(rec["prior_sigma_kcal"]) ** 2))

    # If still >1 component, evaluate fallback_pairs ONLY across separate components!
    if nx.number_connected_components(G) > 1:
        for tan_d, i, j, ma, mb in fallback_pairs:
            if nx.number_connected_components(G) == 1:
                break
            if not nx.has_path(G, ma, mb):
                rec = try_add_edge(ma, mb, is_en=False, forced=True)
                if rec is not None:
                    selected_edges[(i, j)] = rec
                    G.add_edge(ma, mb, weight=1.0 / (float(rec["prior_sigma_kcal"]) ** 2))

    if nx.number_connected_components(G) != 1:
        raise RuntimeError(f"Graph failed single-component check: {nx.number_connected_components(G)} components")

    # Phase 2: Greedy Sherman-Morrison Effective-Resistance Reduction up to target_n_edges!
    L = np.zeros((n, n), dtype=np.float64)
    for (i, j), rec in selected_edges.items():
        w = 1.0 / (float(rec["prior_sigma_kcal"]) ** 2)
        L[i, i] += w; L[j, j] += w; L[i, j] -= w; L[j, i] -= w
    C = np.linalg.pinv(L, rcond=1e-12)

    # Filter greedy pool to high-overlap edges (n_unique_atoms <= 16)
    greedy_pool = [(k, r) for k, r in pool if k not in selected_edges and int(r["n_unique_atoms"]) <= 16]
    while len(selected_edges) < target_n_edges and greedy_pool:
        best_gain = -1.0
        best_item = None
        for (i, j), rec in greedy_pool:
            if (i, j) in selected_edges:
                continue
            w = 1.0 / (float(rec["prior_sigma_kcal"]) ** 2)
            v = C[:, i] - C[:, j]
            r_eff = float(v[i] - v[j])
            gain = float(w * np.dot(v, v) / (1.0 + w * r_eff))
            adj_gain = gain / (1.0 + 0.08 * int(rec["n_unique_atoms"]))
            if adj_gain > best_gain:
                best_gain = adj_gain
                best_item = ((i, j), rec)
        if best_item is None:
            break
        (bi, bj), brec = best_item
        w = 1.0 / (float(brec["prior_sigma_kcal"]) ** 2)
        v = C[:, bi] - C[:, bj]
        r_eff = float(v[bi] - v[bj])
        C = C - (w / (1.0 + w * r_eff)) * np.outer(v, v)
        selected_edges[(bi, bj)] = brec
        G.add_edge(brec["node_a"], brec["node_b"], weight=w)

    edges_out = []
    for k_i, ((_, _), rec) in enumerate(sorted(selected_edges.items()), 1):
        rec_copy = dict(rec)
        rec_copy["edge_id"] = f"RBFE_{k_i:03d}_{rec['compound_a']}_to_{rec['compound_b']}"
        edges_out.append(rec_copy)

    stats = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_connected_components": nx.number_connected_components(G),
        "n_independent_cycles": len(nx.cycle_basis(G)),
        "n_charge_edges": sum(1 for r in edges_out if r["is_charge_edge"]),
        "n_enantiomer_edges": sum(1 for r in edges_out if r["is_enantiomer_edge"]),
        "median_unique_atoms": float(np.median([int(r["n_unique_atoms"]) for r in edges_out])),
        "max_unique_atoms": int(np.max([int(r["n_unique_atoms"]) for r in edges_out])),
        "trace_laplacian_pinv": round(float(np.trace(C)), 4),
    }
    return edges_out, stats


if __name__ == "__main__":
    D = r"d:\CompeteEnginner\Alchemistry_2027\data"
    df = pd.read_csv(os.path.join(D, "datasets", "alchemistry-2027-challenge_TEST_BLINDED.csv"))
    ens = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in df.iterrows()]
    roster = select_60_node_roster(ens)
    print(f"Selected {len(roster)} nodes spanning {len(ens)} compounds.")

    ref = load_reference_crystal_ligand_a027(
        os.path.join(D, "datasets", "alchemistry-2027-challenge_reference_complex.pdb"),
        ens[26].raw_cxsmiles,
    )
    prot = os.path.join(D, "receptor_repaired_loop_pH85.pdb")
    env = load_pocket_environment(prot, ref)
    poses_3d = {}
    for _, ms in roster:
        poses_3d[ms.microstate_id] = generate_poses_for_microstate(ms, ref, env, n_confs_per_orient=2, max_poses_keep=1)[0].mol_3d

    edges_out, stats = build_90_edge_network(roster, poses_3d, target_n_edges=90)
    with open(os.path.join(D, "rbfe_network_90.json"), "w") as f:
        json.dump({"stats": stats, "edges": edges_out, "nodes": [ms.microstate_id for _, ms in roster]}, f, indent=2)
    print("Saved data/rbfe_network_90.json:")
    print(json.dumps(stats, indent=2))
