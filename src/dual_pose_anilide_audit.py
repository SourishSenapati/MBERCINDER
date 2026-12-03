"""
Dual-Pose Asymmetric Anilide Orientation Audit (Alchemistry 2027).

Detects ligands where `pose_and_strain_engine` retains a competitive 180-deg
flipped anilide orientation (orientation_idx != 0) alongside the primary pose.
When `--run-gpu` is enabled, runs direct alchemical `pose0 -> pose1` complex
free-energy calculations (`dG_solv = 0` identically for chemically identical states)
and computes the exact conformational Boltzmann free-energy correction:
    dG_flip_corr = -RT * ln(1 + exp(-dG_pose0_to_pose1 / RT)) <= 0.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
sys.path.insert(0, str(ROOT / "src"))

from campaign_processes import enforce_self_exam_safe_priority
from chemistry_pka_stereo import RT_298K, build_compound_ensemble
from pose_and_strain_engine import (
    generate_poses_for_microstate,
    load_pocket_environment,
    load_reference_crystal_ligand_a027,
)


def identify_dual_pose_candidates(
    blinded_csv: Path = ROOT / "data" / "datasets" / "alchemistry-2027-challenge_TEST_BLINDED.csv",
    max_score_gap: float = 6.0,
    max_candidates: int = 12,
) -> dict:
    df = pd.read_csv(blinded_csv)
    ensembles = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in df.iterrows()]
    ens_map = {e.compound_id: e for e in ensembles}
    ref = load_reference_crystal_ligand_a027(
        str(ROOT / "data" / "datasets" / "alchemistry-2027-challenge_reference_complex.pdb"),
        ens_map["A_027"].raw_cxsmiles,
    )
    env = load_pocket_environment(str(ROOT / "data" / "receptor_repaired_loop_pH85.pdb"), ref)

    cands_list: List[dict] = []
    pose_pairs: Dict[str, tuple] = {}

    for ens in ensembles:
        ms = max(ens.microstates, key=lambda m: m.aq_boltzmann_weight)
        poses = generate_poses_for_microstate(ms, ref, env, n_confs_per_orient=10, max_poses_keep=2)
        if len(poses) < 2 or poses[0].orientation_idx == poses[1].orientation_idx:
            continue
        s0 = poses[0].pocket_clash_score + poses[0].pocket_hbond_elec_score + 0.35 * poses[0].mmff_strain_kcal
        s1 = poses[1].pocket_clash_score + poses[1].pocket_hbond_elec_score + 0.35 * poses[1].mmff_strain_kcal
        gap = float(s1 - s0)
        if gap <= max_score_gap and poses[1].pocket_clash_score <= 15.0:
            cands_list.append({
                "compound_id": ens.compound_id,
                "microstate_id": ms.microstate_id,
                "orient_0": int(poses[0].orientation_idx),
                "orient_1": int(poses[1].orientation_idx),
                "prescore_gap": round(gap, 3),
                "clash_0": float(poses[0].pocket_clash_score),
                "clash_1": float(poses[1].pocket_clash_score),
                "core_rmsd_0": float(poses[0].core_rmsd_a),
                "core_rmsd_1": float(poses[1].core_rmsd_a),
            })
            pose_pairs[ens.compound_id] = (ms, poses[0].mol_3d, poses[1].mol_3d)

    cands_list.sort(key=lambda r: (r["prescore_gap"], r["clash_1"]))
    return {"candidates": cands_list[:max_candidates], "total_detected": len(cands_list)}, pose_pairs


def run_dual_pose_audit(
    run_gpu: bool = False,
    max_candidates: int = 12,
    prod_ps_complex: float = 90.0,
    out_json: Path = ROOT / "results" / "dual_pose_audit.json",
) -> dict:
    summary, pose_pairs = identify_dual_pose_candidates(max_candidates=max_candidates)
    existing: Dict[str, dict] = {}
    if out_json.exists():
        try:
            old = json.loads(out_json.read_text(encoding="utf-8"))
            existing = dict(old.get("per_compound_corrections", {}))
        except Exception:
            existing = {}

    if run_gpu and summary["candidates"]:
        from explicit_rbfe_cuda_engine import ExplicitRBFECUDAEngine

        eng = ExplicitRBFECUDAEngine(
            str(ROOT / "data" / "receptor_repaired_loop_pH85.pdb"),
            str(ROOT / "data" / "microstate_am1bcc_charges.json"),
            low_ram_otf=True,
        )
        for idx, cand in enumerate(summary["candidates"], 1):
            cid = cand["compound_id"]
            if cid in existing and existing[cid].get("gpu_evaluated"):
                continue
            ms, p0, p1 = pose_pairs[cid]
            try:
                res = eng.run_rbfe_edge(
                    edge_id=f"DUALPOSE_{cid}",
                    ms_a=ms,
                    ms_b=ms,
                    mol_a_3d=p0,
                    mol_b_3d=p1,
                    prod_ps_complex=prod_ps_complex,
                    prod_ps_solvent=40.0,
                    is_enantiomer_edge=True,
                    skip_solvent_parity=True,  # Exact identical molecule -> dG_solv == 0 identically!
                    seed=42027 + idx,
                )
                dg_01 = float(res.ddg_bind_kcal)
                se_01 = float(res.ddg_bind_se_kcal)
                # Clamp extreme negative flips against unrestrained distortion (> -2.5 kcal/mol requires review)
                ratio = math.exp(-max(-2.5, dg_01) / RT_298K)
                dg_flip_corr = -RT_298K * math.log(1.0 + ratio)
                existing[cid] = {
                    "microstate_id": ms.microstate_id,
                    "dg_pose0_to_pose1_kcal": round(dg_01, 4),
                    "se_kcal": round(se_01, 4),
                    "dg_boltzmann_flip_corr_kcal": round(dg_flip_corr, 4),
                    "p_pose1_boltzmann": round(ratio / (1.0 + ratio), 4),
                    "min_overlap_cplx": round(float(res.min_overlap_cplx), 4),
                    "gpu_evaluated": True,
                }
            except Exception as exc:
                existing[cid] = {"microstate_id": ms.microstate_id, "gpu_evaluated": False, "error": f"{type(exc).__name__}: {exc}"}

            tmp = out_json.with_suffix(".tmp.json")
            out_json.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({**summary, "per_compound_corrections": existing}, indent=2), encoding="utf-8")
            tmp.replace(out_json)

    payload = {**summary, "per_compound_corrections": existing}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    enforce_self_exam_safe_priority(reserved_ui_cores=4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--max-candidates", type=int, default=12)
    ap.add_argument("--prod-ps-complex", type=float, default=90.0)
    args = ap.parse_args()
    rep = run_dual_pose_audit(
        run_gpu=args.run_gpu,
        max_candidates=args.max_candidates,
        prod_ps_complex=args.prod_ps_complex,
    )
    print(json.dumps({"total_detected": rep["total_detected"], "evaluated": len(rep["per_compound_corrections"])}, indent=2))
