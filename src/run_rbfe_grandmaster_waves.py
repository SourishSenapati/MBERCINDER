"""
Autonomous 7-Day (168h) Multi-Wave Explicit-Solvent RBFE Campaign Orchestrator.

Waves:
  1. Wait passively (zero GPU load) for Wave 1 CUDA (`90/90` Pass 1 + `final_verification_summary.json`).
  2. Wave 1B (`results/rbfe_induced_q2/`): 14 charge-neutral (dq=0) induced-fit +2 (q2) edges
     extending the network to all 67 active-site protonation microstates.
  3. Wave 2 (`results/rbfe_wave2_reverse/`): Long reverse (B -> A) replicates (260/160 ps) on H1.
  4. Wave 2B (`results/rbfe_hrex_rest2/`): Replica-exchange REST2 solute tempering on top traps.
  5. Wave 3 (`results/rbfe_wave3_ff19sb_opc/`): Cooperative Dual-GPU 2nd Hamiltonian
     (Amber ff19SB + OPC + OpenFF 2.3.0) across all 104 base+q2 edges alongside Radeon 880M.
  6. Wave 4 (`.venv_accel`): 4-Model Quantum AIMNet2 (wB97M-D3) CUDA intramolecular +
     capped active-site pocket-cluster electronic polarization reweighting + crystal water audit.
  7. Days 5-7 Endgame Loop: GPU dual-pose asymmetric anilide Boltzmann audit + adaptive deep
     HREX+REST2 tempering on any remaining cycle/inter-FF/SE outliers within total_hours budget.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import pandas as pd

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
sys.path.insert(0, str(ROOT / "src"))

from bridge_closure_patch import build_bridge_closure_network
from campaign_processes import enforce_self_exam_safe_priority
from chemistry_pka_stereo import build_compound_ensemble
from dual_pose_anilide_audit import run_dual_pose_audit
from explicit_rbfe_cuda_engine import ExplicitRBFECUDAEngine
from finalize_rbfe_submissions import finalize_pipeline, load_merged_edges, solve_mle_and_cycles
from hrex_rest2_gpu_engine import HREXREST2Engine
from induced_protonation_patch import build_induced_q2_network
from lrc_dispersion_audit import run_lrc_dispersion_audit
from pose_and_strain_engine import (
    generate_poses_for_microstate,
    load_pocket_environment,
    load_reference_crystal_ligand_a027,
)
from zika_water_hydration_audit import run_hydration_audit


def _acquire_lock(lock_dir: Path, stale_sec: float = 7200.0) -> bool:
    try:
        lock_dir.mkdir(parents=False, exist_ok=False)
        (lock_dir / "owner.txt").write_text(f"pid={os.getpid()} ts={time.time():.0f}\n", encoding="utf-8")
        return True
    except FileExistsError:
        try:
            if (time.time() - lock_dir.stat().st_mtime) > stale_sec:
                for sub in lock_dir.iterdir():
                    sub.unlink(missing_ok=True)
                lock_dir.rmdir()
                lock_dir.mkdir(parents=False, exist_ok=False)
                (lock_dir / "owner.txt").write_text(f"pid={os.getpid()} ts={time.time():.0f}\n", encoding="utf-8")
                return True
        except Exception:
            pass
        return False


def _release_lock(lock_dir: Path) -> None:
    try:
        for sub in lock_dir.iterdir():
            sub.unlink(missing_ok=True)
        lock_dir.rmdir()
    except Exception:
        pass


def wave1_is_complete(res_dir: Path, edges_dir: Path, expected_edges: int = 90) -> bool:
    """True iff all 90 Pass-1 JSONs exist AND final_verification_summary.json was generated after them."""
    edge_files = list(edges_dir.glob("*.json"))
    if len(edge_files) < expected_edges:
        return False
    summary_path = res_dir / "final_verification_summary.json"
    sub_rel = res_dir / "submission_rbfe_relative_cuda.csv"
    if not summary_path.exists() or not sub_rel.exists():
        return False
    latest_edge_mtime = max(p.stat().st_mtime for p in edge_files)
    if summary_path.stat().st_mtime < latest_edge_mtime - 2.0:
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return bool(data.get("invariants", {}).get("P14_rbfe_network_ok")) and int(
            data.get("mle_diagnostics", {}).get("n_edges", 0)
        ) >= expected_edges
    except Exception:
        return False


def wait_for_wave1(res_dir: Path, edges_dir: Path, poll_sec: int = 60, expected_edges: int = 90) -> None:
    """Zero-GPU polling loop waiting cleanly for Wave 1 CUDA daemon to finish."""
    print(f"[WATCHER] Monitoring Wave 1 completion in {edges_dir} (zero GPU usage, poll={poll_sec}s)...", flush=True)
    while not wave1_is_complete(res_dir, edges_dir, expected_edges=expected_edges):
        n_done = len(list(edges_dir.glob("*.json")))
        n_rep2 = len(list((res_dir / "rbfe_edges_rep2").glob("*.json"))) if (res_dir / "rbfe_edges_rep2").exists() else 0
        print(
            f"[WATCHER {time.strftime('%Y-%m-%d %H:%M:%S')}] Wave 1 active: pass1={n_done}/{expected_edges}, pass2_rep2={n_rep2}. Sleeping {poll_sec}s.",
            flush=True,
        )
        time.sleep(poll_sec)
    print(f"[WATCHER {time.strftime('%Y-%m-%d %H:%M:%S')}] Wave 1 summary detected! Settling 15s before claiming CUDA...", flush=True)
    time.sleep(15)


def snapshot_dir(src_dir: Path, dst_dir: Path) -> None:
    """Back up top-level submission CSV/Parquet/ZIP/JSON/PDF/PNG artifacts into a wave archive folder."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    exts = {".csv", ".parquet", ".zip", ".json", ".pdf", ".png"}
    for p in src_dir.iterdir():
        if p.is_file() and p.suffix.lower() in exts:
            shutil.copy2(p, dst_dir / p.name)


def select_wave2_reverse_targets(
    edges_spec: List[dict],
    nodes: List[str],
    edges_dir: Path,
    rep2_dir: Path,
) -> List[Tuple[float, dict, float, float, float]]:
    merged_w1 = load_merged_edges(edges_dir, rep2_dir if rep2_dir.exists() else None, net_edges=edges_spec)
    mle_dg, _, _ = solve_mle_and_cycles(nodes, merged_w1)
    by_pair = {(e["node_a"], e["node_b"]): e for e in merged_w1}

    selected: List[Tuple[float, dict, float, float, float]] = []
    for ed in edges_spec:
        rec = by_pair[(ed["node_a"], ed["node_b"])]
        res_cyc = abs((mle_dg[ed["node_b"]] - mle_dg[ed["node_a"]]) - float(rec["ddg_bind_kcal"]))
        se_w1 = float(rec["ddg_bind_se_kcal"])
        min_ov = min(float(rec["min_overlap_cplx"]), float(rec["min_overlap_solv"]))
        is_q = bool(ed.get("is_charge_edge", False))
        is_e = bool(ed.get("is_enantiomer_edge", False))

        needs_rev = (res_cyc > 0.70) or (se_w1 > 0.28) or (min_ov < 0.08) or is_q or is_e
        if needs_rev:
            prio = (
                2.0 * res_cyc
                + 1.5 * se_w1
                + (0.60 if min_ov < 0.08 else 0.0)
                + (0.40 if is_q else 0.0)
                + (0.30 if is_e else 0.0)
            )
            selected.append((prio, ed, res_cyc, se_w1, min_ov))

    selected.sort(key=lambda x: -x[0])
    return selected


def _run_aimnet2_and_hydration(res_dir: Path) -> Optional[Path]:
    py_acc = ROOT / ".venv_accel" / "Scripts" / "python.exe"
    aimnet_json = res_dir / "nnp_aimnet2_corrections.json"
    if py_acc.exists() and (res_dir / "nnp_snapshots").exists():
        print("\n[AIMNET2 NNP/MM] Running 4-model Quantum wB97M-D3 CUDA ligand + pocket-cluster polarization...", flush=True)
        subprocess.run(
            [str(py_acc), str(ROOT / "src" / "nnp_mm_aimnet2_engine.py"), "--relax-steps", "20"],
            check=False,
        )
    if py_acc.exists():
        print("[DML/NPU SAR] Refreshing DirectML / NPU public SAR benchmark & predictions...", flush=True)
        subprocess.run([str(py_acc), str(ROOT / "src" / "dml_neural_delta_ml.py")], check=False)
    lrc_json = res_dir / "lrc_dispersion_corrections.json"
    if not lrc_json.exists():
        try:
            lrc_rep = run_lrc_dispersion_audit(out_json=lrc_json)
            print(
                f"[LRC DISPERSION] Computed analytical r>0.85nm tail for {lrc_rep.get('n_microstates', 0)} microstates "
                f"(centered_span={lrc_rep.get('centered_span_kcal', 0.0):.4f} kcal/mol)",
                flush=True,
            )
        except Exception as exc:
            print(f"[WARN LRC DISPERSION] {type(exc).__name__}: {exc}", flush=True)
    try:
        h_rep = run_hydration_audit()
        print(
            f"[HYDRATION AUDIT] Conserved crystal sites (2+ structures): {h_rep.get('n_conserved_sites_2plus_crystals', 0)}, "
            f"MD clusters audited: {h_rep.get('md_pocket_clusters_audited', 0)}",
            flush=True,
        )
    except Exception as exc:
        print(f"[WARN HYDRATION AUDIT] {type(exc).__name__}: {exc}", flush=True)
    return aimnet_json if aimnet_json.exists() else None


def _finalize_all(
    res_dir: Path,
    net_json: Path,
    edges_dir: Path,
    rep2_dir: Path,
    poses_dir: Path,
    q2_json: Path,
    q2_dir: Path,
    wave2_dir: Path,
    wave3_dir: Path,
    hrex_dir: Path,
    aimnet_json: Optional[Path],
    dual_pose_json: Optional[Path],
    bridge_json: Optional[Path] = None,
    bridge_dir: Optional[Path] = None,
    lrc_json: Optional[Path] = None,
) -> dict:
    return finalize_pipeline(
        res_dir,
        net_json,
        edges_dir,
        rep2_dir if rep2_dir.exists() else None,
        poses_dir if poses_dir.exists() else None,
        wave2_dir=wave2_dir if any(wave2_dir.glob("*.json")) else None,
        wave3_dir=wave3_dir if any(wave3_dir.glob("*.json")) else None,
        hrex_dir=hrex_dir if any(hrex_dir.glob("*.json")) else None,
        aimnet2_json=aimnet_json if (aimnet_json and aimnet_json.exists()) else None,
        extra_network_json=q2_json if q2_json.exists() else None,
        extra_edges_dir=q2_dir if any(q2_dir.glob("*.json")) else None,
        dual_pose_json=dual_pose_json if (dual_pose_json and dual_pose_json.exists()) else None,
        bridge_network_json=bridge_json if (bridge_json and bridge_json.exists()) else None,
        bridge_edges_dir=bridge_dir if (bridge_dir and any(bridge_dir.glob("*.json"))) else None,
        lrc_json=lrc_json if (lrc_json and lrc_json.exists()) else None,
    )


def run_grandmaster_waves(
    skip_wait: bool = False,
    poll_sec: int = 60,
    wave2_max_hours: float = 48.0,
    total_hours: float = 504.0,
) -> None:
    prio_info = enforce_self_exam_safe_priority(reserved_ui_cores=4)
    print(f"[EXAM-SAFE SELF-PRIORITY] {prio_info}", flush=True)
    t_campaign_start = time.perf_counter()
    max_campaign_sec = total_hours * 3600.0

    data_dir = ROOT / "data"
    res_dir = ROOT / "results"
    edges_dir = res_dir / "rbfe_edges"
    rep2_dir = res_dir / "rbfe_edges_rep2"
    poses_dir = res_dir / "poses_pdb"
    q2_dir = res_dir / "rbfe_induced_q2"
    bridge_dir = res_dir / "rbfe_bridge_closures"
    wave2_dir = res_dir / "rbfe_wave2_reverse"
    hrex_dir = res_dir / "rbfe_hrex_rest2"
    wave3_dir = res_dir / "rbfe_wave3_ff19sb_opc"
    net_json = data_dir / "rbfe_network_90.json"
    q2_json = data_dir / "rbfe_induced_q2_edges.json"
    bridge_json = data_dir / "rbfe_bridge_closure_edges.json"
    lrc_json = res_dir / "lrc_dispersion_corrections.json"
    dual_pose_json = res_dir / "dual_pose_audit.json"

    net = json.loads(net_json.read_text(encoding="utf-8"))
    edges_spec: List[dict] = net["edges"]
    nodes: List[str] = net["nodes"]

    if not skip_wait:
        wait_for_wave1(res_dir, edges_dir, poll_sec=poll_sec, expected_edges=len(edges_spec))

    for d in (q2_dir, bridge_dir, wave2_dir, hrex_dir, wave3_dir):
        d.mkdir(parents=True, exist_ok=True)
    if not (res_dir / "wave1_submission").exists():
        snapshot_dir(res_dir, res_dir / "wave1_submission")
        print(f"[WAVE 1 SNAPSHOT] Archived Wave 1 deliverables to {res_dir / 'wave1_submission'}", flush=True)

    # Ensure induced +2 (q2) extension network JSON exists
    if not q2_json.exists():
        q2_net = build_induced_q2_network()
    else:
        q2_net = json.loads(q2_json.read_text(encoding="utf-8"))
    q2_edges: List[dict] = q2_net.get("edges", [])
    if not bridge_json.exists():
        bridge_net = build_bridge_closure_network()
    else:
        bridge_net = json.loads(bridge_json.read_text(encoding="utf-8"))
    bridge_edges: List[dict] = bridge_net.get("edges", [])
    all_nodes = sorted(set(nodes) | set(q2_net.get("nodes", [])) | set(bridge_net.get("nodes", [])))
    all_114_edges: List[dict] = edges_spec + q2_edges + bridge_edges

    # Load crystallographic poses for all 67 nodes
    blinded = pd.read_csv(data_dir / "datasets" / "alchemistry-2027-challenge_TEST_BLINDED.csv")
    ensembles = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in blinded.iterrows()]
    ens_map = {e.compound_id: e for e in ensembles}
    ms_lookup: Dict[str, object] = {m.microstate_id: m for e in ensembles for m in e.microstates}

    ref = load_reference_crystal_ligand_a027(
        str(data_dir / "datasets" / "alchemistry-2027-challenge_reference_complex.pdb"),
        ens_map["A_027"].raw_cxsmiles,
    )
    prot_pdb = str(data_dir / "receptor_repaired_loop_pH85.pdb")
    env = load_pocket_environment(prot_pdb, ref)
    pose_cache = {}
    for mid in all_nodes:
        ms = ms_lookup[mid]
        poses = generate_poses_for_microstate(ms, ref, env, n_confs_per_orient=10, max_poses_keep=1)
        pose_cache[mid] = (ms, poses[0].mol_3d)
    print(f"[SETUP] Prepared 3D crystallographic-core poses for {len(pose_cache)} microstates (60 base + {len(all_nodes) - 60} induced q2).", flush=True)

    # =========================================================================
    # WAVE 1B: Charge-Neutral (dq = 0) Induced-Fit +2 (q2) Microstate Extension
    # =========================================================================
    eng_h1 = ExplicitRBFECUDAEngine(
        prot_pdb,
        str(data_dir / "microstate_am1bcc_charges.json"),
        protein_ff="amber14-all.xml",
        water_ff="amber14/tip3pfb.xml",
        water_model="tip3p",
        ligand_ff="openff-2.2.1.offxml",
        low_ram_otf=True,
    )
    print(f"\n[WAVE 1B START] Running {len(q2_edges)} induced-fit +2 (dq=0) edges on H1...", flush=True)
    for idx_q, ed in enumerate(q2_edges, 1):
        if (time.perf_counter() - t_campaign_start) >= max_campaign_sec:
            break
        eid = ed["edge_id"]
        out_q = q2_dir / f"{eid}.json"
        if out_q.exists():
            continue
        lk = q2_dir / f"{eid}.lock"
        if not _acquire_lock(lk):
            continue
        try:
            if out_q.exists():
                continue
            msa, pa = pose_cache[ed["node_a"]]
            msb, pb = pose_cache[ed["node_b"]]
            res_q = eng_h1.run_rbfe_edge(
                edge_id=eid,
                ms_a=msa,
                ms_b=msb,
                mol_a_3d=pa,
                mol_b_3d=pb,
                prod_ps_complex=160.0,
                prod_ps_solvent=110.0,
                is_enantiomer_edge=False,
                skip_solvent_parity=False,
                seed=72027 + idx_q,
                snapshot_dir=str(res_dir / "nnp_snapshots"),
            )
            tmp_q = q2_dir / f"{eid}.{os.getpid()}.tmp.json"
            tmp_q.write_text(json.dumps(dataclasses.asdict(res_q), indent=2), encoding="utf-8")
            os.replace(tmp_q, out_q)
            print(
                f"[WAVE 1B {idx_q:02d}/{len(q2_edges)}] {eid}: ddG={res_q.ddg_bind_kcal:+.2f}+/-{res_q.ddg_bind_se_kcal:.2f} | {res_q.seconds_total:.0f}s",
                flush=True,
            )
        except Exception as exc:
            print(f"[ERROR WAVE 1B] {eid}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            _release_lock(lk)

    w1b_sum = _finalize_all(res_dir, net_json, edges_dir, rep2_dir, poses_dir, q2_json, q2_dir, wave2_dir, wave3_dir, hrex_dir, None, None)
    snapshot_dir(res_dir, res_dir / "wave1b_induced_q2")
    print(json.dumps(w1b_sum["mle_diagnostics"], indent=2), flush=True)

    # =========================================================================
    # WAVE 2: Long-Trajectory Reverse-Direction (B -> A) Replicates on H1 (up to 48h)
    # =========================================================================
    w2_prio = select_wave2_reverse_targets(edges_spec, nodes, edges_dir, rep2_dir)
    # Focus Wave 2 reverse sampling strictly on cycle error & hysteresis bottlenecks
    w2_targets = w2_prio
    print(
        f"\n[WAVE 2 START] {len(w2_targets)} priority edges queued "
        f"for reverse (B -> A) replicates (260 ps/win cplx, 60 ps/win solv, cap={wave2_max_hours:.1f}h).",
        flush=True,
    )
    t_w2_start = time.perf_counter()
    for rank, (prio, ed, res_cyc, se_w1, min_ov) in enumerate(w2_targets, 1):
        if (time.perf_counter() - t_campaign_start) >= max_campaign_sec:
            break
        eid = ed["edge_id"]
        out_rev = wave2_dir / f"{eid}_rev.json"
        if out_rev.exists():
            continue
        if (time.perf_counter() - t_w2_start) >= wave2_max_hours * 3600.0:
            print(f"[WAVE 2 CAP] Reached {wave2_max_hours:.1f}h Wave 2 budget after {rank - 1} targets.", flush=True)
            break
        lk = wave2_dir / f"{eid}_rev.lock"
        if not _acquire_lock(lk):
            continue
        try:
            if out_rev.exists():
                continue
            na_fwd, nb_fwd = ed["node_a"], ed["node_b"]
            msb, pb = pose_cache[nb_fwd]
            msa, pa = pose_cache[na_fwd]
            res_rev = eng_h1.run_rbfe_edge(
                edge_id=f"{eid}_rev",
                ms_a=msb,
                ms_b=msa,
                mol_a_3d=pb,
                mol_b_3d=pa,
                prod_ps_complex=260.0,
                prod_ps_solvent=60.0,
                is_enantiomer_edge=bool(ed["is_enantiomer_edge"]),
                skip_solvent_parity=bool(ed["is_enantiomer_edge"]),
                seed=12027 + rank,
                snapshot_dir=str(res_dir / "nnp_snapshots"),
            )
            tmp_rev = wave2_dir / f"{eid}_rev.{os.getpid()}.tmp.json"
            tmp_rev.write_text(json.dumps(dataclasses.asdict(res_rev), indent=2), encoding="utf-8")
            os.replace(tmp_rev, out_rev)
            print(
                f"[WAVE 2 {rank:02d}/{len(w2_targets)}] {eid} (B->A): ddG_rev={res_rev.ddg_bind_kcal:+.2f}+/-{res_rev.ddg_bind_se_kcal:.2f} | cyc={res_cyc:.2f} | {res_rev.seconds_total:.0f}s",
                flush=True,
            )
        except Exception as exc:
            print(f"[ERROR WAVE 2] {eid}_rev: {type(exc).__name__}: {exc}", flush=True)
        finally:
            _release_lock(lk)

    # =========================================================================
    # WAVE 2B: HREX + REST2 Solute Tempering on Top Cycle-Closure Traps
    # =========================================================================
    hrex_eng = HREXREST2Engine(eng_h1, tmax_k=520.0)
    hrex_targets = w2_targets[:20]
    print(f"\n[HREX+REST2 START] Running replica-exchange tempering on top {len(hrex_targets)} cycle/trap edges...", flush=True)
    for rank, (prio, ed, res_cyc, se_w1, min_ov) in enumerate(hrex_targets, 1):
        if (time.perf_counter() - t_campaign_start) >= max_campaign_sec:
            break
        eid = ed["edge_id"]
        out_hx = hrex_dir / f"{eid}_hrex.json"
        if out_hx.exists():
            continue
        lk = hrex_dir / f"{eid}_hrex.lock"
        if not _acquire_lock(lk):
            continue
        try:
            if out_hx.exists():
                continue
            msa, pa = pose_cache[ed["node_a"]]
            msb, pb = pose_cache[ed["node_b"]]
            res_hx = hrex_eng.run_hrex_edge(
                edge_id=f"{eid}_hrex",
                ms_a=msa,
                ms_b=msb,
                mol_a_3d=pa,
                mol_b_3d=pb,
                n_cycles_complex=30,
                n_cycles_solvent=20,
                steps_per_cycle=500,
                is_enantiomer_edge=bool(ed["is_enantiomer_edge"]),
                skip_solvent_parity=bool(ed["is_enantiomer_edge"]),
                seed=32027 + rank,
                snapshot_dir=str(res_dir / "nnp_snapshots"),
            )
            tmp_hx = hrex_dir / f"{eid}_hrex.{os.getpid()}.tmp.json"
            tmp_hx.write_text(json.dumps(dataclasses.asdict(res_hx), indent=2), encoding="utf-8")
            os.replace(tmp_hx, out_hx)
            print(
                f"[HREX+REST2 {rank:02d}/{len(hrex_targets)}] {eid}: ddG={res_hx.ddg_bind_kcal:+.2f}+/-{res_hx.ddg_bind_se_kcal:.2f} | acc={res_hx.hrex_mean_accept:.2f} | {res_hx.seconds_total:.0f}s",
                flush=True,
            )
        except Exception as exc:
            print(f"[ERROR HREX+REST2] {eid}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            _release_lock(lk)

    del hrex_eng, eng_h1
    gc.collect()

    print("\n[WAVE 2 FINALIZE] Building hysteresis-penalized + HREX + q2 bidirectional consensus...", flush=True)
    w2_summary = _finalize_all(res_dir, net_json, edges_dir, rep2_dir, poses_dir, q2_json, q2_dir, wave2_dir, wave3_dir, hrex_dir, None, None)
    snapshot_dir(res_dir, res_dir / "wave2_bidirectional")
    print(json.dumps(w2_summary["mle_diagnostics"], indent=2), flush=True)

    # =========================================================================
    # WAVE 3B (PRIORITY #1 AFTER HANDOFF):
    #   1. 10 charge-neutral (dq=0) 2-edge-connected bridge-closure edges on H1
    #      (eliminates all 15 topological cut-bridges -> 0 bridges, 48 cycles!)
    #   2. Finish the 10 missing Wave 2 reverse (B -> A) replicates on induced +2 (q2)
    #      edges -> Wave 2 reaches 104 / 104 (100%).
    # Runs on RTX 4050 CUDA while Radeon 880M simultaneously runs Wave 3 H2 (zero contention).
    # =========================================================================
    missing_q2_rev = [ed for ed in q2_edges if not (wave2_dir / f"{ed['edge_id']}_rev.json").exists()]
    need_h1_3b = any(not (bridge_dir / f"{ed['edge_id']}.json").exists() for ed in bridge_edges) or bool(missing_q2_rev)
    if need_h1_3b:
        eng_h1_brg = ExplicitRBFECUDAEngine(
            prot_pdb,
            str(data_dir / "microstate_am1bcc_charges.json"),
            protein_ff="amber14-all.xml",
            water_ff="amber14/tip3pfb.xml",
            water_model="tip3p",
            ligand_ff="openff-2.2.1.offxml",
            backend="cuda",
            low_ram_otf=True,
        )
        print(
            f"\n[WAVE 3B PRIORITY START] Running {len(bridge_edges)} 2-edge-connected bridge-closure edges (dq=0) "
            f"+ {len(missing_q2_rev)} missing Wave 2 q2 reverse edges on H1 (zero lock contention with Radeon Wave 3)...",
            flush=True,
        )
        for idx_b, ed in enumerate(bridge_edges, 1):
            if (time.perf_counter() - t_campaign_start) >= max_campaign_sec:
                break
            eid = ed["edge_id"]
            out_b = bridge_dir / f"{eid}.json"
            if out_b.exists():
                continue
            lkb = bridge_dir / f"{eid}.lock"
            if not _acquire_lock(lkb):
                continue
            try:
                if out_b.exists():
                    continue
                msa, pa = pose_cache[ed["node_a"]]
                msb, pb = pose_cache[ed["node_b"]]
                res_b = eng_h1_brg.run_rbfe_edge(
                    edge_id=eid,
                    ms_a=msa,
                    ms_b=msb,
                    mol_a_3d=pa,
                    mol_b_3d=pb,
                    prod_ps_complex=160.0,
                    prod_ps_solvent=60.0,
                    is_enantiomer_edge=bool(ed.get("is_enantiomer_edge", False)),
                    skip_solvent_parity=bool(ed.get("is_enantiomer_edge", False)),
                    seed=76027 + idx_b,
                    snapshot_dir=str(res_dir / "nnp_snapshots"),
                )
                tmp_b = bridge_dir / f"{eid}.{os.getpid()}.tmp.json"
                tmp_b.write_text(json.dumps(dataclasses.asdict(res_b), indent=2), encoding="utf-8")
                os.replace(tmp_b, out_b)
                print(
                    f"[WAVE 3B {idx_b:02d}/{len(bridge_edges)}] {eid} (H1 bridge-closure): "
                    f"ddG={res_b.ddg_bind_kcal:+.2f}+/-{res_b.ddg_bind_se_kcal:.2f} | "
                    f"O(c={res_b.min_overlap_cplx:.3f},s={res_b.min_overlap_solv:.3f}) | {res_b.seconds_total:.0f}s",
                    flush=True,
                )
            except Exception as exc:
                print(f"[ERROR WAVE 3B] {eid}: {type(exc).__name__}: {exc}", flush=True)
            finally:
                _release_lock(lkb)

        for idx_qr, ed in enumerate(missing_q2_rev, 1):
            if (time.perf_counter() - t_campaign_start) >= max_campaign_sec:
                break
            eid = ed["edge_id"]
            out_qr = wave2_dir / f"{eid}_rev.json"
            if out_qr.exists():
                continue
            lk_qr = wave2_dir / f"{eid}_rev.lock"
            if not _acquire_lock(lk_qr):
                continue
            try:
                if out_qr.exists():
                    continue
                msb, pb = pose_cache[ed["node_b"]]
                msa, pa = pose_cache[ed["node_a"]]
                res_qr = eng_h1_brg.run_rbfe_edge(
                    edge_id=f"{eid}_rev",
                    ms_a=msb,
                    ms_b=msa,
                    mol_a_3d=pb,
                    mol_b_3d=pa,
                    prod_ps_complex=160.0,
                    prod_ps_solvent=60.0,
                    is_enantiomer_edge=bool(ed.get("is_enantiomer_edge", False)),
                    skip_solvent_parity=bool(ed.get("is_enantiomer_edge", False)),
                    seed=78027 + idx_qr,
                    snapshot_dir=str(res_dir / "nnp_snapshots"),
                )
                tmp_qr = wave2_dir / f"{eid}_rev.{os.getpid()}.tmp.json"
                tmp_qr.write_text(json.dumps(dataclasses.asdict(res_qr), indent=2), encoding="utf-8")
                os.replace(tmp_qr, out_qr)
                print(
                    f"[WAVE 2 Q2-REV {idx_qr:02d}/{len(missing_q2_rev)}] {eid}_rev (B->A): "
                    f"ddG_rev={res_qr.ddg_bind_kcal:+.2f}+/-{res_qr.ddg_bind_se_kcal:.2f} | {res_qr.seconds_total:.0f}s",
                    flush=True,
                )
            except Exception as exc:
                print(f"[ERROR WAVE 2 Q2-REV] {eid}_rev: {type(exc).__name__}: {exc}", flush=True)
            finally:
                _release_lock(lk_qr)

        del eng_h1_brg
        gc.collect()
        print("\n[WAVE 3B CHECKPOINT FINALIZE] Rebuilding 0-bridge 48-cycle 114-edge consensus...", flush=True)
        w3b_sum = _finalize_all(
            res_dir, net_json, edges_dir, rep2_dir, poses_dir, q2_json, q2_dir, wave2_dir, wave3_dir, hrex_dir, None, None,
            bridge_json=bridge_json, bridge_dir=bridge_dir, lrc_json=lrc_json,
        )
        snapshot_dir(res_dir, res_dir / "wave3b_bridge_closed")
        print(json.dumps(w3b_sum["mle_diagnostics"], indent=2), flush=True)

    # =========================================================================
    # WAVE 3: Cooperative Dual-GPU 2nd Hamiltonian (Amber ff19SB + OPC + OpenFF 2.3.0)
    # Run the 10 bridge-closure edges (BRG_*) FIRST, then finish remaining base + q2 edges.
    # =========================================================================
    all_edges_w3 = bridge_edges + edges_spec + q2_edges
    print(
        f"\n[WAVE 3 START] Running 2nd explicit-solvent Hamiltonian (ff19SB + OPC + OpenFF 2.3.0) "
        f"cooperatively across {len(all_edges_w3)} edges (110 ps/win cplx, 50 ps/win solv).",
        flush=True,
    )
    eng_h2 = ExplicitRBFECUDAEngine(
        prot_pdb,
        str(data_dir / "microstate_am1bcc_charges.json"),
        protein_ff="amber19/protein.ff19SB.xml",
        water_ff="amber19/opc.xml",
        water_model="tip4pew",
        ligand_ff="openff-2.3.0.offxml",
        backend="cuda",
        low_ram_otf=True,
    )
    for idx_e, ed in enumerate(all_edges_w3, 1):
        if (time.perf_counter() - t_campaign_start) >= max_campaign_sec:
            break
        eid = ed["edge_id"]
        out_ff2 = wave3_dir / f"{eid}_ff2.json"
        if out_ff2.exists():
            continue
        lk3 = wave3_dir / f"{eid}_ff2.lock"
        if not _acquire_lock(lk3):
            print(f"[WAVE 3 LOCKED BY PEER {idx_e:02d}/{len(all_edges_w3)}] {eid}_ff2 running on peer GPU.", flush=True)
            continue
        try:
            if out_ff2.exists():
                continue
            msa, pa = pose_cache[ed["node_a"]]
            msb, pb = pose_cache[ed["node_b"]]
            res_h2 = eng_h2.run_rbfe_edge(
                edge_id=f"{eid}_ff2",
                ms_a=msa,
                ms_b=msb,
                mol_a_3d=pa,
                mol_b_3d=pb,
                prod_ps_complex=110.0,
                prod_ps_solvent=50.0,
                is_enantiomer_edge=bool(ed["is_enantiomer_edge"]),
                skip_solvent_parity=bool(ed["is_enantiomer_edge"]),
                seed=22027 + idx_e,
                snapshot_dir=str(res_dir / "nnp_snapshots"),
            )
            tmp_ff2 = wave3_dir / f"{eid}_ff2.{os.getpid()}.tmp.json"
            tmp_ff2.write_text(json.dumps(dataclasses.asdict(res_h2), indent=2), encoding="utf-8")
            os.replace(tmp_ff2, out_ff2)
            print(
                f"[WAVE 3 CUDA {idx_e:02d}/{len(all_edges_w3)}] {eid} (ff19SB+OPC+2.3): "
                f"ddG={res_h2.ddg_bind_kcal:+.2f}+/-{res_h2.ddg_bind_se_kcal:.2f} | "
                f"O(c={res_h2.min_overlap_cplx:.3f},s={res_h2.min_overlap_solv:.3f}) | {res_h2.seconds_total:.0f}s",
                flush=True,
            )
        except Exception as exc:
            print(f"[ERROR WAVE 3 CUDA] {eid}_ff2: {type(exc).__name__}: {exc}", flush=True)
        finally:
            _release_lock(lk3)

    del eng_h2
    gc.collect()

    # =========================================================================
    # WAVE 4: 4-Model Quantum AIMNet2 (wB97M-D3) + LRC Dispersion + Hydration Audit
    # =========================================================================
    aimnet_json = _run_aimnet2_and_hydration(res_dir)
    print("\n[WAVE 3+3B+4 FINALIZE] Building Dual-Hamiltonian + Bridge-Closed + HREX + Q2 + AIMNet2 + LRC Consensus...", flush=True)
    w3_summary = _finalize_all(
        res_dir, net_json, edges_dir, rep2_dir, poses_dir, q2_json, q2_dir, wave2_dir, wave3_dir, hrex_dir, aimnet_json, None,
        bridge_json=bridge_json, bridge_dir=bridge_dir, lrc_json=lrc_json,
    )
    snapshot_dir(res_dir, res_dir / "wave3_grandmaster_consensus")
    print(json.dumps(w3_summary["mle_diagnostics"], indent=2), flush=True)

    # =========================================================================
    # DAYS 5-21 ENDGAME: Dual-Pose GPU Audit + All-114 FP64 HREX + Multi-Seed H1/H2 Convergence
    # =========================================================================
    if (time.perf_counter() - t_campaign_start) < max_campaign_sec - 1800.0:
        print("\n[DAYS 5-21 PHASE A] Running Dual-Pose Asymmetric Anilide Boltzmann GPU Audit across all 35 candidates...", flush=True)
        try:
            run_dual_pose_audit(run_gpu=True, max_candidates=35, prod_ps_complex=120.0, out_json=dual_pose_json)
        except Exception as exc:
            print(f"[ERROR DUAL POSE] {type(exc).__name__}: {exc}", flush=True)

    eng_h1_polish = ExplicitRBFECUDAEngine(
        prot_pdb,
        str(data_dir / "microstate_am1bcc_charges.json"),
        protein_ff="amber14-all.xml",
        water_ff="amber14/tip3pfb.xml",
        water_model="tip3p",
        ligand_ff="openff-2.2.1.offxml",
        low_ram_otf=True,
    )
    hrex_polish_h1 = HREXREST2Engine(eng_h1_polish, tmax_k=520.0)

    # Phase B: Finish FP64 56-cycle HREX+REST2 on H1 across all 114 edges + repair any <40-cycle or <0.05-overlap early runs
    while (time.perf_counter() - t_campaign_start) < max_campaign_sec - 1800.0:
        merged_cur = load_merged_edges(
            edges_dir,
            rep2_dir if rep2_dir.exists() else None,
            all_114_edges,
            wave2_dir=wave2_dir,
            wave3_dir=wave3_dir,
            hrex_dir=hrex_dir,
            extra_edges_dir=q2_dir,
            bridge_edges_dir=bridge_dir,
        )
        cur_nodes = sorted({n for e in merged_cur for n in (e["node_a"], e["node_b"])})
        mle_cur, _, _ = solve_mle_and_cycles(cur_nodes, merged_cur)
        G_cur = nx.Graph()
        for e in merged_cur:
            G_cur.add_edge(e["node_a"], e["node_b"])
        bridge_set = {frozenset((u, v)) for u, v in nx.bridges(G_cur)}
        by_pair_cur = {(e["node_a"], e["node_b"]): e for e in merged_cur}

        candidates_p: List[Tuple[float, dict, Path, str]] = []
        for ed in all_114_edges:
            eid = ed["edge_id"]
            p_v1 = hrex_dir / f"{eid}_hrex.json"
            p_v2 = hrex_dir / f"{eid}_hrex_v2.json"
            target_out: Optional[Path] = None
            target_tag = f"{eid}_hrex"
            if not p_v1.exists():
                target_out = p_v1
            elif not p_v2.exists():
                try:
                    d_v1 = json.loads(p_v1.read_text(encoding="utf-8"))
                    ov_v1 = min(float(d_v1.get("min_overlap_cplx", 1.0)), float(d_v1.get("min_overlap_solv", 1.0)))
                    cyc_v1 = int(d_v1.get("n_hrex_cycles", 0))
                    if ov_v1 < 0.05 or cyc_v1 < 40:
                        target_out = p_v2
                        target_tag = f"{eid}_hrex_v2"
                except Exception:
                    pass
            if target_out is None:
                continue
            rec = by_pair_cur.get((ed["node_a"], ed["node_b"]))
            if rec is None:
                continue
            res_cyc = abs((mle_cur[ed["node_b"]] - mle_cur[ed["node_a"]]) - float(rec["ddg_bind_kcal"]))
            h_dir = float(rec.get("hysteresis_dir_kcal", 0.0))
            h_ff = float(rec.get("hysteresis_ff_kcal", 0.0))
            se_e = float(rec["ddg_bind_se_kcal"])
            min_ov = min(float(rec.get("min_overlap_cplx", 1.0)), float(rec.get("min_overlap_solv", 1.0)))
            is_brg = frozenset((ed["node_a"], ed["node_b"])) in bridge_set
            prio = (
                2.5 * res_cyc
                + 2.0 * h_dir
                + 1.5 * h_ff
                + 2.0 * se_e
                + (3.0 if is_brg else 0.0)
                + (2.5 if min_ov < 0.05 else 0.0)
            )
            candidates_p.append((prio, ed, target_out, target_tag))

        candidates_p.sort(key=lambda t: -t[0])
        if not candidates_p:
            print("[DAYS 5-21 PHASE B] All 114 edges have completed converged FP64 HREX+REST2!", flush=True)
            break

        batch_ran = 0
        for prio, ed, out_hx, hx_tag in candidates_p[:6]:
            if (time.perf_counter() - t_campaign_start) >= max_campaign_sec - 1800.0:
                break
            eid = ed["edge_id"]
            if out_hx.exists():
                continue
            lk = hrex_dir / f"{hx_tag}.lock"
            if not _acquire_lock(lk):
                continue
            try:
                if out_hx.exists():
                    continue
                msa, pa = pose_cache[ed["node_a"]]
                msb, pb = pose_cache[ed["node_b"]]
                res_hx = hrex_polish_h1.run_hrex_edge(
                    edge_id=hx_tag,
                    ms_a=msa,
                    ms_b=msb,
                    mol_a_3d=pa,
                    mol_b_3d=pb,
                    n_cycles_complex=56,
                    n_cycles_solvent=32,
                    steps_per_cycle=500,
                    is_enantiomer_edge=bool(ed.get("is_enantiomer_edge", False)),
                    skip_solvent_parity=bool(ed.get("is_enantiomer_edge", False)),
                    seed=62027 + sum(ord(ch) for ch in hx_tag) % 10000,
                    snapshot_dir=str(res_dir / "nnp_snapshots"),
                )
                tmp_hx = hrex_dir / f"{hx_tag}.{os.getpid()}.tmp.json"
                tmp_hx.write_text(json.dumps(dataclasses.asdict(res_hx), indent=2), encoding="utf-8")
                os.replace(tmp_hx, out_hx)
                batch_ran += 1
                print(
                    f"[PHASE B HREX] {hx_tag}: prio={prio:.2f} | ddG={res_hx.ddg_bind_kcal:+.2f}+/-{res_hx.ddg_bind_se_kcal:.2f} | "
                    f"O(c={res_hx.min_overlap_cplx:.3f},s={res_hx.min_overlap_solv:.3f}) | {res_hx.seconds_total:.0f}s",
                    flush=True,
                )
            except Exception as exc:
                print(f"[ERROR PHASE B] {hx_tag}: {type(exc).__name__}: {exc}", flush=True)
            finally:
                _release_lock(lk)

        aimnet_json = _run_aimnet2_and_hydration(res_dir)
        _finalize_all(
            res_dir, net_json, edges_dir, rep2_dir, poses_dir, q2_json, q2_dir, wave2_dir, wave3_dir, hrex_dir, aimnet_json, dual_pose_json,
            bridge_json=bridge_json, bridge_dir=bridge_dir, lrc_json=lrc_json,
        )
        cp_tag = res_dir / "checkpoints" / f"cp_{time.strftime('%Y%m%d_%H%M')}"
        snapshot_dir(res_dir, cp_tag)
        if batch_ran == 0:
            break

    del hrex_polish_h1, eng_h1_polish
    gc.collect()

    # Phase C (Weeks 2-3): Multi-seed deep FP64 HREX+REST2 on BOTH H1 (TIP3P-FB) and H2 (ff19SB+OPC)
    eng_h1_c = ExplicitRBFECUDAEngine(
        prot_pdb,
        str(data_dir / "microstate_am1bcc_charges.json"),
        protein_ff="amber14-all.xml",
        water_ff="amber14/tip3pfb.xml",
        water_model="tip3p",
        ligand_ff="openff-2.2.1.offxml",
        low_ram_otf=True,
    )
    eng_h2_c = ExplicitRBFECUDAEngine(
        prot_pdb,
        str(data_dir / "microstate_am1bcc_charges.json"),
        protein_ff="amber19/protein.ff19SB.xml",
        water_ff="amber19/opc.xml",
        water_model="tip4pew",
        ligand_ff="openff-2.3.0.offxml",
        backend="cuda",
        low_ram_otf=True,
    )
    hx_h1_c = HREXREST2Engine(eng_h1_c, tmax_k=520.0)
    hx_h2_c = HREXREST2Engine(eng_h2_c, tmax_k=520.0)

    round_idx = 2
    while (time.perf_counter() - t_campaign_start) < max_campaign_sec - 1800.0:
        merged_cur = load_merged_edges(
            edges_dir,
            rep2_dir if rep2_dir.exists() else None,
            all_114_edges,
            wave2_dir=wave2_dir,
            wave3_dir=wave3_dir,
            hrex_dir=hrex_dir,
            extra_edges_dir=q2_dir,
            bridge_edges_dir=bridge_dir,
        )
        cur_nodes = sorted({n for e in merged_cur for n in (e["node_a"], e["node_b"])})
        mle_cur, _, cur_diag = solve_mle_and_cycles(cur_nodes, merged_cur)
        max_edge_se = max((float(e["ddg_bind_se_kcal"]) for e in merged_cur), default=0.0)
        if float(cur_diag.get("cycle_closure_rmse_kcal", 99.0)) < 0.35 and max_edge_se < 0.14:
            print(
                f"[CONVERGENCE TARGET HIT] cycle_rmse={cur_diag['cycle_closure_rmse_kcal']:.3f} < 0.35, "
                f"max_se={max_edge_se:.3f} < 0.14! Stopping early.",
                flush=True,
            )
            break

        G_cur = nx.Graph()
        for e in merged_cur:
            G_cur.add_edge(e["node_a"], e["node_b"])
        bridge_set = {frozenset((u, v)) for u, v in nx.bridges(G_cur)}
        by_pair_cur = {(e["node_a"], e["node_b"]): e for e in merged_cur}
        ranked: List[Tuple[float, dict]] = []
        for ed in all_114_edges:
            rec = by_pair_cur.get((ed["node_a"], ed["node_b"]))
            if rec is None:
                continue
            res_cyc = abs((mle_cur[ed["node_b"]] - mle_cur[ed["node_a"]]) - float(rec["ddg_bind_kcal"]))
            h_dir = float(rec.get("hysteresis_dir_kcal", 0.0))
            h_ff = float(rec.get("hysteresis_ff_kcal", 0.0))
            se_e = float(rec["ddg_bind_se_kcal"])
            min_ov = min(float(rec.get("min_overlap_cplx", 1.0)), float(rec.get("min_overlap_solv", 1.0)))
            is_brg = frozenset((ed["node_a"], ed["node_b"])) in bridge_set
            prio = (
                2.5 * res_cyc
                + 2.0 * h_dir
                + 1.5 * h_ff
                + 2.0 * se_e
                + (3.0 if is_brg else 0.0)
                + (2.5 if min_ov < 0.05 else 0.0)
            )
            ranked.append((prio, ed))
        ranked.sort(key=lambda t: -t[0])

        ran_c = 0
        for prio, ed in ranked[:4]:
            if (time.perf_counter() - t_campaign_start) >= max_campaign_sec - 1800.0:
                break
            eid = ed["edge_id"]
            seed_base = 80000 + round_idx * 1000 + sum(ord(ch) for ch in eid) % 900
            msa, pa = pose_cache[ed["node_a"]]
            msb, pb = pose_cache[ed["node_b"]]

            # H1 deep HREX replicate
            out_h1s = hrex_dir / f"{eid}_hrex_s{round_idx}.json"
            if not out_h1s.exists():
                lk1 = hrex_dir / f"{eid}_hrex_s{round_idx}.lock"
                if _acquire_lock(lk1):
                    try:
                        if not out_h1s.exists():
                            r1 = hx_h1_c.run_hrex_edge(
                                edge_id=f"{eid}_hrex_s{round_idx}",
                                ms_a=msa,
                                ms_b=msb,
                                mol_a_3d=pa,
                                mol_b_3d=pb,
                                n_cycles_complex=56,
                                n_cycles_solvent=32,
                                steps_per_cycle=500,
                                is_enantiomer_edge=bool(ed.get("is_enantiomer_edge", False)),
                                skip_solvent_parity=bool(ed.get("is_enantiomer_edge", False)),
                                seed=seed_base,
                                snapshot_dir=str(res_dir / "nnp_snapshots"),
                            )
                            t1 = hrex_dir / f"{eid}_hrex_s{round_idx}.{os.getpid()}.tmp.json"
                            t1.write_text(json.dumps(dataclasses.asdict(r1), indent=2), encoding="utf-8")
                            os.replace(t1, out_h1s)
                            ran_c += 1
                            print(f"[PHASE C s{round_idx} H1] {eid}: ddG={r1.ddg_bind_kcal:+.2f}+/-{r1.ddg_bind_se_kcal:.2f}", flush=True)
                    except Exception as exc:
                        print(f"[ERROR PHASE C H1] {eid}: {type(exc).__name__}: {exc}", flush=True)
                    finally:
                        _release_lock(lk1)

            if (time.perf_counter() - t_campaign_start) >= max_campaign_sec - 1800.0:
                break

            # H2 (ff19SB+OPC) deep HREX replicate
            out_h2s = wave3_dir / f"{eid}_ff2_hrex_s{round_idx}.json"
            if not out_h2s.exists():
                lk2 = wave3_dir / f"{eid}_ff2_hrex_s{round_idx}.lock"
                if _acquire_lock(lk2):
                    try:
                        if not out_h2s.exists():
                            r2 = hx_h2_c.run_hrex_edge(
                                edge_id=f"{eid}_ff2_hrex_s{round_idx}",
                                ms_a=msa,
                                ms_b=msb,
                                mol_a_3d=pa,
                                mol_b_3d=pb,
                                n_cycles_complex=56,
                                n_cycles_solvent=32,
                                steps_per_cycle=500,
                                is_enantiomer_edge=bool(ed.get("is_enantiomer_edge", False)),
                                skip_solvent_parity=bool(ed.get("is_enantiomer_edge", False)),
                                seed=seed_base + 50,
                                snapshot_dir=str(res_dir / "nnp_snapshots"),
                            )
                            t2 = wave3_dir / f"{eid}_ff2_hrex_s{round_idx}.{os.getpid()}.tmp.json"
                            t2.write_text(json.dumps(dataclasses.asdict(r2), indent=2), encoding="utf-8")
                            os.replace(t2, out_h2s)
                            ran_c += 1
                            print(f"[PHASE C s{round_idx} H2-OPC] {eid}: ddG={r2.ddg_bind_kcal:+.2f}+/-{r2.ddg_bind_se_kcal:.2f}", flush=True)
                    except Exception as exc:
                        print(f"[ERROR PHASE C H2] {eid}: {type(exc).__name__}: {exc}", flush=True)
                    finally:
                        _release_lock(lk2)

        aimnet_json = _run_aimnet2_and_hydration(res_dir)
        _finalize_all(
            res_dir, net_json, edges_dir, rep2_dir, poses_dir, q2_json, q2_dir, wave2_dir, wave3_dir, hrex_dir, aimnet_json, dual_pose_json,
            bridge_json=bridge_json, bridge_dir=bridge_dir, lrc_json=lrc_json,
        )
        cp_tag = res_dir / "checkpoints" / f"cp_{time.strftime('%Y%m%d_%H%M')}"
        snapshot_dir(res_dir, cp_tag)
        round_idx += 1
        if ran_c == 0:
            break

    del hx_h1_c, hx_h2_c, eng_h1_c, eng_h2_c
    gc.collect()

    aimnet_json = _run_aimnet2_and_hydration(res_dir)
    final_sum = _finalize_all(
        res_dir, net_json, edges_dir, rep2_dir, poses_dir, q2_json, q2_dir, wave2_dir, wave3_dir, hrex_dir, aimnet_json, dual_pose_json,
        bridge_json=bridge_json, bridge_dir=bridge_dir, lrc_json=lrc_json,
    )
    snapshot_dir(res_dir, res_dir / "grandmaster_3week_final")
    print("[GRANDMASTER 3-WEEK CAMPAIGN COMPLETE]", json.dumps(final_sum["mle_diagnostics"], indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-wait", action="store_true")
    ap.add_argument("--poll-sec", type=int, default=60)
    ap.add_argument("--wave2-max-hours", type=float, default=48.0)
    ap.add_argument("--total-hours", type=float, default=504.0)
    args = ap.parse_args()
    run_grandmaster_waves(
        skip_wait=args.skip_wait,
        poll_sec=args.poll_sec,
        wave2_max_hours=args.wave2_max_hours,
        total_hours=args.total_hours,
    )
