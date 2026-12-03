"""
Sustained Heterogeneous Multi-Accelerator Orchestrator (445 -> 470 Runs).

Eliminates inter-batch spool-down/startup stalls by decoupling execution across
four concurrent non-blocking streams up to exact campaign target:
  1. CUDA Worker   (RTX 4050, ~1018 ns/day): Continuous 520 K HREX+REST2 on
     untempered prio>=6.0 edges + top chiral/variance A-optimal outliers.
  2. Radeon Worker (AMD 880M OpenCL, ~583 ns/day, ALCHEM_NO_CUPY=1): Missing
     Wave-3 OPC (ff19SB+OPC) bridge/high-h_ff reverses -> spills seamlessly into
     shared lock-safe TIP3P-FB HREX+REST2 queue.
  3. CPU Worker    (Ryzen AI 9 365, 8 threads BELOW_NORMAL, ALCHEM_NO_CUPY=1):
     Concurrent H1 (TIP3P-FB) replicate runs on dq=0 edges (`rbfe_edges_rep2`).
  4. Coordinator + Async DirectML/Finalizer: Staggers startup to avoid virtual
     commit spikes, runs Guardian anti-freeze supervision, updates DirectML SAR
     + MLE CSVs asynchronously every +4 runs without pausing GPUs, and performs
     a clean post-470 AIMNet2 + Lean 4 PDF finalization + full shutdown.
"""

from __future__ import annotations

import argparse
import ctypes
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

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
sys.path.insert(0, str(ROOT / "src"))

from campaign_processes import enforce_self_exam_safe_priority

RES_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
CTRL_DIR = RES_DIR / "control"
LOGS_DIR = RES_DIR / "logs"
STOP_FLAG = CTRL_DIR / "stop_470.flag"

COUNT_DIRS = (
    RES_DIR / "rbfe_edges",
    RES_DIR / "rbfe_edges_rep2",
    RES_DIR / "rbfe_induced_q2",
    RES_DIR / "rbfe_wave2_reverse",
    RES_DIR / "rbfe_bridge_closures",
    RES_DIR / "rbfe_wave3_ff19sb_opc",
    RES_DIR / "rbfe_hrex_rest2",
)


def count_completed_runs() -> Tuple[int, Dict[str, int]]:
    breakdown: Dict[str, int] = {}
    total = 0
    for d in COUNT_DIRS:
        c = len(list(d.glob("*.json"))) if d.exists() else 0
        breakdown[d.name] = c
        total += c
    return total, breakdown


def _trim_working_set() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.psapi.EmptyWorkingSet(ctypes.windll.kernel32.GetCurrentProcess())
        except Exception:
            pass


def _acquire_lock(lock_dir: Path, stale_sec: float = 10800.0) -> bool:
    try:
        lock_dir.mkdir(parents=False, exist_ok=False)
        (lock_dir / "owner.txt").write_text(f"pid={os.getpid()} ts={time.time():.0f}\n", encoding="utf-8")
        return True
    except FileExistsError:
        try:
            if (time.time() - lock_dir.stat().st_mtime) > stale_sec:
                shutil.rmtree(lock_dir, ignore_errors=True)
                lock_dir.mkdir(parents=False, exist_ok=False)
                (lock_dir / "owner.txt").write_text(f"pid={os.getpid()} ts={time.time():.0f}\n", encoding="utf-8")
                return True
        except Exception:
            pass
        return False


def _release_lock(lock_dir: Path) -> None:
    try:
        shutil.rmtree(lock_dir, ignore_errors=True)
    except Exception:
        pass


def _load_all_114_edges() -> List[dict]:
    def _read_edges(p: Path) -> List[dict]:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d["edges"] if isinstance(d, dict) and "edges" in d else d

    edges = _read_edges(DATA_DIR / "rbfe_network_90.json")
    for extra in ("rbfe_induced_q2_edges.json", "rbfe_bridge_closure_edges.json"):
        p = DATA_DIR / extra
        if p.exists():
            edges.extend(_read_edges(p))
    return edges


class _LazyPoseStore:
    """Generates 3D ligand microstate poses lazily on demand to minimize startup time and RAM."""

    def __init__(self) -> None:
        import pandas as pd
        from chemistry_pka_stereo import build_compound_ensemble
        from pose_and_strain_engine import (
            load_pocket_environment,
            load_reference_crystal_ligand_a027,
        )

        blinded = pd.read_csv(DATA_DIR / "datasets" / "alchemistry-2027-challenge_TEST_BLINDED.csv")
        ensembles = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in blinded.iterrows()]
        ens_map = {e.compound_id: e for e in ensembles}
        self.ms_lookup = {m.microstate_id: m for e in ensembles for m in e.microstates}
        self.ref = load_reference_crystal_ligand_a027(
            str(DATA_DIR / "datasets" / "alchemistry-2027-challenge_reference_complex.pdb"),
            ens_map["A_027"].raw_cxsmiles,
        )
        self.prot_pdb = str(DATA_DIR / "receptor_repaired_loop_pH85.pdb")
        self.env = load_pocket_environment(self.prot_pdb, self.ref)
        self._cache: Dict[str, Tuple[object, object]] = {}

    def get(self, microstate_id: str) -> Tuple[object, object]:
        if microstate_id not in self._cache:
            from pose_and_strain_engine import generate_poses_for_microstate

            ms = self.ms_lookup[microstate_id]
            pose_res = generate_poses_for_microstate(ms, self.ref, self.env, n_confs_per_orient=10, max_poses_keep=1)[0]
            self._cache[microstate_id] = (ms, pose_res.mol_3d)
        return self._cache[microstate_id]


def _build_ranked_queues(all_114: List[dict]) -> Tuple[List[Tuple[float, dict, str]], List[Tuple[float, dict, str]], List[Tuple[float, dict, str]]]:
    """Return prioritized (hrex_queue, opc_rev_queue, cpu_rep2_queue) directly from live graph diagnostics."""
    from finalize_rbfe_submissions import load_merged_edges, solve_mle_and_cycles

    merged = load_merged_edges(
        RES_DIR / "rbfe_edges",
        RES_DIR / "rbfe_edges_rep2",
        all_114,
        wave2_dir=RES_DIR / "rbfe_wave2_reverse",
        wave3_dir=RES_DIR / "rbfe_wave3_ff19sb_opc",
        hrex_dir=RES_DIR / "rbfe_hrex_rest2",
        extra_edges_dir=RES_DIR / "rbfe_induced_q2",
        bridge_edges_dir=RES_DIR / "rbfe_bridge_closures",
    )
    nodes = sorted({n for e in merged for n in (e["node_a"], e["node_b"])})
    mle, _, _ = solve_mle_and_cycles(nodes, merged)
    by_eid = {e["edge_id"]: e for e in merged}

    hrex_dir = RES_DIR / "rbfe_hrex_rest2"
    opc_dir = RES_DIR / "rbfe_wave3_ff19sb_opc"
    rep2_dir = RES_DIR / "rbfe_edges_rep2"
    hrex_stems = {p.stem for p in hrex_dir.glob("*.json")} if hrex_dir.exists() else set()
    opc_stems = {p.stem for p in opc_dir.glob("*.json")} if opc_dir.exists() else set()
    rep2_stems = {p.stem for p in rep2_dir.glob("*.json")} if rep2_dir.exists() else set()

    a_opt_boost = {
        "RBFE_056": 12.0,
        "RBFE_015": 8.0,
        "BRG_010": 7.5,
        "RBFE_044": 6.0,
        "RBFE_045": 5.5,
        "RBFE_065": 10.0,
        "RBFE_076": 10.0,
        "RBFE_090": 10.0,
    }

    hrex_q: List[Tuple[float, dict, str]] = []
    opc_rev_q: List[Tuple[float, dict, str]] = []
    cpu_q: List[Tuple[float, dict, str]] = []

    for ed in all_114:
        eid = ed["edge_id"]
        rec = by_eid.get(eid)
        res_cyc = abs((mle[ed["node_b"]] - mle[ed["node_a"]]) - float(rec["ddg_bind_kcal"])) if rec else 0.0
        h_dir = float(rec.get("hysteresis_dir_kcal", 0.0)) if rec else 0.0
        h_ff = float(rec.get("hysteresis_ff_kcal", 0.0)) if rec else 0.0
        se = float(rec["ddg_bind_se_kcal"]) if rec else 1.0
        is_brg = eid.startswith("BRG_")
        prefix_tag = next((k for k in a_opt_boost if eid.startswith(k)), "")
        a_boost = a_opt_boost.get(prefix_tag, 0.0)

        # 1. HREX queue: prioritize untempered prio>=6.0 first + high-variance A-optimal outliers
        n_hx = sum(1 for s in hrex_stems if s == f"{eid}_hrex" or s.startswith(f"{eid}_hrex_v") or s.startswith(f"{eid}_hrex_s"))
        next_hx = None
        for cand_sfx in ("_hrex", "_hrex_v2", "_hrex_s2", "_hrex_s3"):
            if f"{eid}{cand_sfx}" not in hrex_stems:
                next_hx = f"{eid}{cand_sfx}"
                break
        if next_hx:
            hx_prio = (18.0 if n_hx == 0 else 0.0) + 2.5 * res_cyc + 2.0 * h_dir + 1.5 * h_ff + 2.5 * se + (4.0 if is_brg and n_hx == 0 else 0.0) + a_boost
            hrex_q.append((hx_prio, ed, next_hx))

        # 2. Wave 3 OPC reverse queue: prioritize missing bridge reverses + highest h_ff / res_cyc
        rev_tag = f"{eid}_ff2_rev"
        if rev_tag not in opc_stems:
            opc_prio = (25.0 if is_brg else 0.0) + 2.5 * h_ff + 2.0 * res_cyc + 1.5 * se + a_boost
            opc_rev_q.append((opc_prio, ed, rev_tag))

        # 3. CPU queue: dq=0 non-trapped A-optimal / bridge replicates into rbfe_edges_rep2
        # (Skip classically trapped h_dir >= 3.0 & chiral edges; those stay on CUDA/Radeon HREX)
        rep2_tag = f"{eid}_rep2"
        if (
            not bool(ed.get("is_charge_edge", False))
            and not bool(ed.get("is_enantiomer_edge", False))
            and h_dir < 3.0
            and rep2_tag not in rep2_stems
        ):
            cpu_prio = a_boost + 2.0 * se + 1.5 * res_cyc + (5.0 if is_brg else 0.0)
            cpu_q.append((cpu_prio, ed, rep2_tag))

    hrex_q.sort(key=lambda t: -t[0])
    opc_rev_q.sort(key=lambda t: -t[0])
    cpu_q.sort(key=lambda t: -t[0])
    return hrex_q, opc_rev_q, cpu_q


def _save_atomic(out_path: Path, data_dict: dict) -> None:
    tmp = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp.json")
    tmp.write_text(json.dumps(data_dict, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)


MANIFEST_PATH = CTRL_DIR / "manifest_470.json"


def _load_or_build_queues(all_114: List[dict]) -> Tuple[List[Tuple[float, dict, str]], List[Tuple[float, dict, str]], List[Tuple[float, dict, str]]]:
    """Load coordinator-built manifest to avoid importing plotting/ML stacks in GPU/CPU workers."""
    if MANIFEST_PATH.exists():
        try:
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if time.time() - float(data.get("ts", 0.0)) < 43200.0:
                return data["hrex_q"], data["opc_rev_q"], data["cpu_q"]
        except Exception:
            pass
    return _build_ranked_queues(all_114)


def _write_manifest(all_114: List[dict]) -> None:
    hrex_q, opc_rev_q, cpu_q = _build_ranked_queues(all_114)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_name("manifest_470.tmp.json")
    tmp.write_text(json.dumps({"ts": time.time(), "hrex_q": hrex_q, "opc_rev_q": opc_rev_q, "cpu_q": cpu_q}), encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)


def _should_stop(target_runs: int) -> bool:
    if STOP_FLAG.exists():
        return True
    tot, _ = count_completed_runs()
    return tot >= target_runs


def _run_cuda_worker(target_runs: int) -> None:
    from explicit_rbfe_cuda_engine import ExplicitRBFECUDAEngine
    from hrex_rest2_gpu_engine import HREXREST2Engine

    enforce_self_exam_safe_priority(reserved_ui_cores=4)
    all_114 = _load_all_114_edges()
    poses = _LazyPoseStore()
    out_dir = RES_DIR / "rbfe_hrex_rest2"
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = str(RES_DIR / "nnp_snapshots")

    eng = ExplicitRBFECUDAEngine(
        poses.prot_pdb,
        str(DATA_DIR / "microstate_am1bcc_charges.json"),
        protein_ff="amber14-all.xml",
        water_ff="amber14/tip3pfb.xml",
        water_model="tip3p",
        ligand_ff="openff-2.2.1.offxml",
        backend="cuda",
        low_ram_otf=True,
    )
    hx = HREXREST2Engine(eng, tmax_k=520.0)
    hrex_q, _, _ = _load_or_build_queues(all_114)
    print(f"[CUDA WORKER] Ready | HREX candidate queue={len(hrex_q)} | target={target_runs}", flush=True)

    for prio, ed, hx_tag in hrex_q:
        if _should_stop(target_runs):
            break
        eng._wait_if_paused()
        if _should_stop(target_runs):
            break
        out_p = out_dir / f"{hx_tag}.json"
        if out_p.exists():
            continue
        lk = out_dir / f"{hx_tag}.lock"
        if not _acquire_lock(lk):
            continue
        try:
            if out_p.exists() or _should_stop(target_runs):
                continue
            msa, pa = poses.get(ed["node_a"])
            msb, pb = poses.get(ed["node_b"])
            res = hx.run_hrex_edge(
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
                seed=72027 + sum(ord(ch) for ch in hx_tag) % 10000,
                snapshot_dir=snap_dir,
            )
            _save_atomic(out_p, dataclasses.asdict(res))
            tot_now, _ = count_completed_runs()
            print(
                f"[CUDA HREX] {hx_tag}: prio={prio:.2f} ddG={res.ddg_bind_kcal:+.2f}+/-{res.ddg_bind_se_kcal:.2f} "
                f"O=({res.min_overlap_cplx:.3f},{res.min_overlap_solv:.3f}) {res.seconds_total:.0f}s | total={tot_now}/{target_runs}",
                flush=True,
            )
        except Exception as exc:
            print(f"[ERROR CUDA] {hx_tag}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            _release_lock(lk)
            gc.collect()
            _trim_working_set()

    del hx, eng
    gc.collect()
    print("[CUDA WORKER] Finished cleanly.", flush=True)


def _run_radeon_worker(target_runs: int) -> None:
    os.environ["ALCHEM_NO_CUPY"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from explicit_rbfe_cuda_engine import ExplicitRBFECUDAEngine
    from hrex_rest2_gpu_engine import HREXREST2Engine

    enforce_self_exam_safe_priority(reserved_ui_cores=4)
    all_114 = _load_all_114_edges()
    poses = _LazyPoseStore()
    opc_dir = RES_DIR / "rbfe_wave3_ff19sb_opc"
    hrex_dir = RES_DIR / "rbfe_hrex_rest2"
    opc_dir.mkdir(parents=True, exist_ok=True)
    hrex_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = str(RES_DIR / "nnp_snapshots")

    hrex_q, opc_rev_q, _ = _load_or_build_queues(all_114)
    # Phase A: High-value missing H2 OPC reverse edges (up to top 12)
    opc_targets = opc_rev_q[:12]
    print(f"[RADEON WORKER] Ready | OPC rev targets={len(opc_targets)} -> spill HREX | target={target_runs}", flush=True)

    eng_opc = ExplicitRBFECUDAEngine(
        poses.prot_pdb,
        str(DATA_DIR / "microstate_am1bcc_charges.json"),
        protein_ff="amber19/protein.ff19SB.xml",
        water_ff="amber19/opc.xml",
        water_model="tip4pew",
        ligand_ff="openff-2.3.0.offxml",
        backend="opencl_amd",
        low_ram_otf=True,
    )
    for idx, (prio, ed, rev_tag) in enumerate(opc_targets, 1):
        if _should_stop(target_runs):
            break
        eng_opc._wait_if_paused()
        if _should_stop(target_runs):
            break
        out_p = opc_dir / f"{rev_tag}.json"
        if out_p.exists():
            continue
        lk = opc_dir / f"{rev_tag}.lock"
        if not _acquire_lock(lk):
            continue
        try:
            if out_p.exists() or _should_stop(target_runs):
                continue
            msa, pa = poses.get(ed["node_a"])
            msb, pb = poses.get(ed["node_b"])
            res = eng_opc.run_rbfe_edge(
                edge_id=rev_tag,
                ms_a=msb,
                ms_b=msa,
                mol_a_3d=pb,
                mol_b_3d=pa,
                prod_ps_complex=110.0,
                prod_ps_solvent=50.0,
                is_enantiomer_edge=bool(ed.get("is_enantiomer_edge", False)),
                skip_solvent_parity=bool(ed.get("is_enantiomer_edge", False)),
                seed=52027 + idx,
                snapshot_dir=snap_dir,
            )
            _save_atomic(out_p, dataclasses.asdict(res))
            tot_now, _ = count_completed_runs()
            print(
                f"[RADEON OPC-REV] {rev_tag}: prio={prio:.2f} ddG={res.ddg_bind_kcal:+.2f}+/-{res.ddg_bind_se_kcal:.2f} "
                f"O=({res.min_overlap_cplx:.3f},{res.min_overlap_solv:.3f}) {res.seconds_total:.0f}s | total={tot_now}/{target_runs}",
                flush=True,
            )
        except Exception as exc:
            print(f"[ERROR RADEON OPC] {rev_tag}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            _release_lock(lk)
            gc.collect()
            _trim_working_set()

    del eng_opc
    gc.collect()

    # Phase B: Spill seamlessly into shared TIP3P-FB HREX+REST2 queue if target not hit yet
    if not _should_stop(target_runs):
        eng_h1 = ExplicitRBFECUDAEngine(
            poses.prot_pdb,
            str(DATA_DIR / "microstate_am1bcc_charges.json"),
            protein_ff="amber14-all.xml",
            water_ff="amber14/tip3pfb.xml",
            water_model="tip3p",
            ligand_ff="openff-2.2.1.offxml",
            backend="opencl_amd",
            low_ram_otf=True,
        )
        hx_rad = HREXREST2Engine(eng_h1, tmax_k=520.0)
        hrex_q, _, _ = _load_or_build_queues(all_114)
        for prio, ed, hx_tag in hrex_q:
            if _should_stop(target_runs):
                break
            eng_h1._wait_if_paused()
            if _should_stop(target_runs):
                break
            out_p = hrex_dir / f"{hx_tag}.json"
            if out_p.exists():
                continue
            lk = hrex_dir / f"{hx_tag}.lock"
            if not _acquire_lock(lk):
                continue
            try:
                if out_p.exists() or _should_stop(target_runs):
                    continue
                msa, pa = poses.get(ed["node_a"])
                msb, pb = poses.get(ed["node_b"])
                res = hx_rad.run_hrex_edge(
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
                    seed=82027 + sum(ord(ch) for ch in hx_tag) % 10000,
                    snapshot_dir=snap_dir,
                )
                _save_atomic(out_p, dataclasses.asdict(res))
                tot_now, _ = count_completed_runs()
                print(
                    f"[RADEON HREX] {hx_tag}: prio={prio:.2f} ddG={res.ddg_bind_kcal:+.2f}+/-{res.ddg_bind_se_kcal:.2f} "
                    f"{res.seconds_total:.0f}s | total={tot_now}/{target_runs}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[ERROR RADEON HREX] {hx_tag}: {type(exc).__name__}: {exc}", flush=True)
            finally:
                _release_lock(lk)
                gc.collect()
                _trim_working_set()
        del hx_rad, eng_h1
        gc.collect()

    print("[RADEON WORKER] Finished cleanly.", flush=True)


def _run_cpu_worker(target_runs: int, cpu_threads: int = 8) -> None:
    os.environ["ALCHEM_NO_CUPY"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["ALCHEM_CPU_THREADS"] = str(cpu_threads)
    from explicit_rbfe_cuda_engine import ExplicitRBFECUDAEngine

    enforce_self_exam_safe_priority(reserved_ui_cores=4)
    all_114 = _load_all_114_edges()
    poses = _LazyPoseStore()
    out_dir = RES_DIR / "rbfe_edges_rep2"
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = str(RES_DIR / "nnp_snapshots")

    eng = ExplicitRBFECUDAEngine(
        poses.prot_pdb,
        str(DATA_DIR / "microstate_am1bcc_charges.json"),
        protein_ff="amber14-all.xml",
        water_ff="amber14/tip3pfb.xml",
        water_model="tip3p",
        ligand_ff="openff-2.2.1.offxml",
        backend="cpu",
        low_ram_otf=True,
    )
    _, _, cpu_q = _load_or_build_queues(all_114)
    print(f"[CPU WORKER threads={cpu_threads}] Ready | dq=0 H1 rep2 queue={len(cpu_q)} | target={target_runs}", flush=True)

    for idx, (prio, ed, rep_tag) in enumerate(cpu_q, 1):
        if _should_stop(target_runs):
            break
        eng._wait_if_paused()
        if _should_stop(target_runs):
            break
        out_p = out_dir / f"{rep_tag}.json"
        if out_p.exists():
            continue
        lk = out_dir / f"{rep_tag}.lock"
        if not _acquire_lock(lk):
            continue
        try:
            if out_p.exists() or _should_stop(target_runs):
                continue
            msa, pa = poses.get(ed["node_a"])
            msb, pb = poses.get(ed["node_b"])
            res = eng.run_rbfe_edge(
                edge_id=rep_tag,
                ms_a=msa,
                ms_b=msb,
                mol_a_3d=pa,
                mol_b_3d=pb,
                prod_ps_complex=100.0,
                prod_ps_solvent=50.0,
                is_enantiomer_edge=bool(ed.get("is_enantiomer_edge", False)),
                skip_solvent_parity=bool(ed.get("is_enantiomer_edge", False)),
                seed=92027 + idx,
                snapshot_dir=snap_dir,
            )
            _save_atomic(out_p, dataclasses.asdict(res))
            tot_now, _ = count_completed_runs()
            print(
                f"[CPU REP2] {rep_tag}: prio={prio:.2f} ddG={res.ddg_bind_kcal:+.2f}+/-{res.ddg_bind_se_kcal:.2f} "
                f"{res.seconds_total:.0f}s | total={tot_now}/{target_runs}",
                flush=True,
            )
        except Exception as exc:
            print(f"[ERROR CPU] {rep_tag}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            _release_lock(lk)
            gc.collect()
            _trim_working_set()

    del eng
    gc.collect()
    print("[CPU WORKER] Finished cleanly.", flush=True)


def _run_async_finalize(run_aimnet: bool = False, compile_pdf: bool = False) -> None:
    """Refresh DirectML SAR + MLE submissions + optional post-target AIMNet2/Lean4 PDF."""
    py_main = str(ROOT / ".venv" / "Scripts" / "python.exe")
    py_acc = str(ROOT / ".venv_accel" / "Scripts" / "python.exe")

    if run_aimnet and Path(py_acc).exists():
        print("[FINALIZE] Running post-target 4-model Quantum AIMNet2 wB97M-D3...", flush=True)
        subprocess.run([py_acc, str(ROOT / "src" / "nnp_mm_aimnet2_engine.py"), "--relax-steps", "20"], check=False)

    if Path(py_acc).exists():
        print("[FINALIZE] Updating DirectML / NPU public SAR predictions...", flush=True)
        subprocess.run([py_acc, str(ROOT / "src" / "dml_neural_delta_ml.py")], check=False)

    print("[FINALIZE] Updating unified MLE + P1-P14 verification...", flush=True)
    subprocess.run([py_main, str(ROOT / "src" / "alchemctl.py"), "finalize"], check=False)

    if compile_pdf:
        con_dir = RES_DIR / "wave3_grandmaster_consensus"
        con_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "final_verification_summary.json",
            "fig1_rbfe_network_and_cycles.png",
            "fig2_potency_predictions_and_sar.png",
            "fig3_mbar_overlap_and_hybrid_cv.png",
        ):
            src_f = RES_DIR / fname
            if src_f.exists():
                shutil.copy2(src_f, con_dir / fname)
        subprocess.run([py_main, str(ROOT / "src" / "generate_intermediate_lean4_pdf_report.py")], check=False)
        cp_tag = RES_DIR / "checkpoints" / f"cp_470_{time.strftime('%Y%m%d_%H%M')}"
        cp_tag.mkdir(parents=True, exist_ok=True)
        for p in RES_DIR.glob("*"):
            if p.is_file():
                shutil.copy2(p, cp_tag / p.name)
        print(f"[FINALIZE] Compiled Lean 4 PDF & saved checkpoint -> {cp_tag}", flush=True)


def _clean_stale_locks() -> int:
    removed = 0
    for d in COUNT_DIRS:
        if d.exists():
            for lk in d.glob("*.lock"):
                shutil.rmtree(lk, ignore_errors=True)
                removed += 1
            for tmp in d.glob("*.tmp*"):
                tmp.unlink(missing_ok=True)
    return removed


def _spawn_detached(cmd: List[str], tag: str) -> subprocess.Popen:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_f = open(LOGS_DIR / f"{tag}_{ts}.out.log", "a", encoding="utf-8")
    err_f = open(LOGS_DIR / f"{tag}_{ts}.err.log", "a", encoding="utf-8")
    flags = 0x08000000 if os.name == "nt" else 0
    return subprocess.Popen(cmd, cwd=str(ROOT), stdout=out_f, stderr=err_f, creationflags=flags)


def _run_coordinator(target_runs: int, cpu_threads: int, max_hours: float) -> None:
    enforce_self_exam_safe_priority(reserved_ui_cores=4)
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    STOP_FLAG.unlink(missing_ok=True)
    for pf in ("pause_cuda.flag", "pause_radeon.flag", "pause_cpu.flag"):
        (CTRL_DIR / pf).unlink(missing_ok=True)
    n_locks = _clean_stale_locks()
    _write_manifest(_load_all_114_edges())

    start_count, start_bk = count_completed_runs()
    t0 = time.perf_counter()
    print(f"[COORDINATOR] Starting sustained 4-accelerator run: current={start_count}, target={target_runs}, cleaned_locks={n_locks}", flush=True)

    py_main = str(ROOT / ".venv" / "Scripts" / "python.exe")
    # 1. Start anti-freeze System Guardian (without legacy --watch-workers so queues never conflict)
    p_guard = _spawn_detached(
        [py_main, str(ROOT / "src" / "system_guardian.py"), "--poll-sec", "10", "--total-hours", str(max_hours)],
        "sustained470_guardian",
    )
    time.sleep(2.0)

    # 2. Stagger CUDA -> +8s Radeon -> +8s CPU to avoid simultaneous import commit spikes
    p_cuda = _spawn_detached(
        [py_main, __file__, "--role", "cuda", "--target-runs", str(target_runs)],
        "sustained470_cuda",
    )
    time.sleep(8.0)
    p_rad = _spawn_detached(
        [py_main, __file__, "--role", "radeon", "--target-runs", str(target_runs)],
        "sustained470_radeon",
    )
    time.sleep(8.0)
    p_cpu = _spawn_detached(
        [py_main, __file__, "--role", "cpu", "--target-runs", str(target_runs), "--cpu-threads", str(cpu_threads)],
        "sustained470_cpu",
    )

    last_finalized_count = start_count
    async_fin_proc: Optional[subprocess.Popen] = None

    try:
        while True:
            cur_count, cur_bk = count_completed_runs()
            elapsed_h = (time.perf_counter() - t0) / 3600.0
            delta = cur_count - start_count
            rate_hr = (delta / elapsed_h) if elapsed_h > 0.08 and delta > 0 else 0.0
            eta_h = ((target_runs - cur_count) / rate_hr) if rate_hr > 0.1 else None

            status_obj = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "start_runs": start_count,
                "current_runs": cur_count,
                "target_runs": target_runs,
                "remaining_runs": max(0, target_runs - cur_count),
                "elapsed_hours": round(elapsed_h, 3),
                "rate_runs_per_hour": round(rate_hr, 2),
                "eta_hours": round(eta_h, 2) if eta_h is not None else None,
                "breakdown": cur_bk,
                "workers_alive": {
                    "guardian": p_guard.poll() is None,
                    "cuda": p_cuda.poll() is None,
                    "radeon": p_rad.poll() is None,
                    "cpu": p_cpu.poll() is None,
                },
            }
            tmp_st = LOGS_DIR / "sustained_470_status.tmp.json"
            tmp_st.write_text(json.dumps(status_obj, indent=2), encoding="utf-8")
            os.replace(tmp_st, LOGS_DIR / "sustained_470_status.json")

            if cur_count >= target_runs or elapsed_h >= max_hours:
                print(f"[COORDINATOR] Stop threshold reached (runs={cur_count}/{target_runs}, elapsed={elapsed_h:.2f}h). Raising stop_470.flag.", flush=True)
                STOP_FLAG.write_text(f"runs={cur_count} ts={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
                break

            # Asynchronous non-blocking DirectML + MLE update every +4 new completed runs
            if async_fin_proc is not None and async_fin_proc.poll() is not None:
                async_fin_proc = None
            if async_fin_proc is None and (cur_count - last_finalized_count) >= 4:
                last_finalized_count = cur_count
                async_fin_proc = _spawn_detached(
                    [py_main, __file__, "--role", "finalize_async", "--target-runs", str(target_runs)],
                    "sustained470_async_fin",
                )

            if all(p.poll() is not None for p in (p_cuda, p_rad, p_cpu)):
                print("[COORDINATOR] All compute workers exited.", flush=True)
                break

            time.sleep(15.0)

        # Wait cleanly for active workers to save their current in-flight JSON and release GPUs
        print("[COORDINATOR] Waiting for active simulation workers to finish in-flight edges...", flush=True)
        for p in (p_cuda, p_rad, p_cpu):
            try:
                p.wait(timeout=3600)
            except Exception:
                pass
        if async_fin_proc is not None:
            try:
                async_fin_proc.wait(timeout=300)
            except Exception:
                pass
    finally:
        # Stop Guardian cleanly so laptop returns to 100% idle
        try:
            p_guard.terminate()
            p_guard.wait(timeout=10)
        except Exception:
            pass
        for pf in ("pause_cuda.flag", "pause_radeon.flag", "pause_cpu.flag"):
            (CTRL_DIR / pf).unlink(missing_ok=True)

    # Final post-GPU-exit AIMNet2 + DirectML + MLE + Lean4 PDF + checkpoint
    _run_async_finalize(run_aimnet=True, compile_pdf=True)
    final_cnt, _ = count_completed_runs()
    print(f"[COORDINATOR] 470-run burst complete! Final simulations on disk: {final_cnt}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sustained Multi-Accelerator RBFE Runner to Target 470 Runs")
    ap.add_argument("--role", choices=["coordinator", "cuda", "radeon", "cpu", "finalize_async"], default="coordinator")
    ap.add_argument("--target-runs", type=int, default=470)
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--max-hours", type=float, default=48.0)
    args = ap.parse_args()

    if args.role == "coordinator":
        _run_coordinator(args.target_runs, args.cpu_threads, args.max_hours)
    elif args.role == "cuda":
        _run_cuda_worker(args.target_runs)
    elif args.role == "radeon":
        _run_radeon_worker(args.target_runs)
    elif args.role == "cpu":
        _run_cpu_worker(args.target_runs, cpu_threads=args.cpu_threads)
    elif args.role == "finalize_async":
        _run_async_finalize(run_aimnet=False, compile_pdf=False)


if __name__ == "__main__":
    main()
