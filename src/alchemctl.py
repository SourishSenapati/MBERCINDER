"""
alchemctl: Multi-Accelerator CLI & Cooperative Edge Worker for Alchemistry 2027.

Orchestrates heterogeneous execution across:
  - GPU 1: NVIDIA GeForce RTX 4050 (OpenMM CUDA mixed precision, CuPy GPU MBAR, PyTorch CUDA AIMNet2)
  - GPU 2: AMD Radeon 880M iGPU (OpenMM OpenCL mixed precision, ONNX Runtime DirectML)
  - NPU:   AMD Ryzen AI 9 365 XDNA 2 / XRT driver status reporting

Subcommands:
  status      Show live hardware utilization, wave progress, and closed-cycle RMSE
  bench       Run fast read-only benchmarks across Radeon OpenCL, CuPy MBAR, AIMNet2, DirectML
  worker      Cooperative lock-safe edge runner (--backend cuda|opencl_amd, --mode wave2_rev|wave3_opc|hrex_rest2)
  run-aimnet2 Run Quantum AIMNet2 (wB97M-D3) GPU end-state corrections via .venv_accel
  run-dml-sar Run DirectML Neural Delta-ML benchmark & inference via .venv_accel
  finalize    Run unified multi-wave + HREX + AIMNet2 MLE finalization & P1-P14 verification

Licenses: OpenMM (MIT/LGPL), CuPy (MIT), PyTorch (BSD-3), AIMNet2 (MIT), ONNX Runtime (MIT).
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pandas as pd

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
sys.path.insert(0, str(ROOT / "src"))

from campaign_processes import enforce_self_exam_safe_priority
from chemistry_pka_stereo import build_compound_ensemble
from explicit_rbfe_cuda_engine import ExplicitRBFECUDAEngine, _detect_amd_opencl_platform_index
from finalize_rbfe_submissions import load_merged_edges, solve_mle_and_cycles
from hrex_rest2_gpu_engine import HREXREST2Engine
from pose_and_strain_engine import (
    generate_poses_for_microstate,
    load_pocket_environment,
    load_reference_crystal_ligand_a027,
)


def _acquire_lock(lock_dir: Path, stale_sec: float = 7200.0) -> bool:
    """Atomic directory lock safe across concurrent Python processes on Windows."""
    try:
        lock_dir.mkdir(parents=False, exist_ok=False)
        (lock_dir / "owner.txt").write_text(f"pid={os.getpid()} ts={time.time():.0f}\n", encoding="utf-8")
        return True
    except FileExistsError:
        try:
            age = time.time() - lock_dir.stat().st_mtime
            if age > stale_sec:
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


def cmd_status(_args: argparse.Namespace) -> None:
    res_dir = ROOT / "results"
    print("=== ALCHEMISTRY 2027 MULTI-ACCELERATOR STATUS ===")
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        print(f"NVIDIA CUDA GPU : {out}")
    except Exception as e:
        print(f"NVIDIA CUDA GPU : unavailable ({e})")

    try:
        pid = _detect_amd_opencl_platform_index()
        ocl = mm.Platform.getPlatformByName("OpenCL")
        s = mm.System()
        s.addParticle(12.0)
        integ = mm.VerletIntegrator(0.001)
        c = mm.Context(s, integ, ocl, {"OpenCLPlatformIndex": str(pid), "OpenCLDeviceIndex": "0"})
        print(f"AMD OpenCL iGPU : Platform {pid} | {ocl.getPropertyValue(c, 'OpenCLPlatformName')} | {ocl.getPropertyValue(c, 'DeviceName')}")
        del c, integ
    except Exception as e:
        print(f"AMD OpenCL iGPU : probe failed ({e})")

    xrt_ok = Path(r"C:\Windows\System32\xrt_coreutil.dll").exists()
    ipu_ok = Path(r"C:\Windows\System32\RadeonML_ipu.dll").exists()
    print(f"AMD XDNA2 / DML : xrt_coreutil={xrt_ok} | RadeonML_ipu={ipu_ok} | venv_accel={(ROOT / '.venv_accel' / 'Scripts' / 'python.exe').exists()}")

    dirs = {
        "Wave 1 Pass 1 (TIP3P-FB)": res_dir / "rbfe_edges",
        "Wave 1 Pass 2 Rep2": res_dir / "rbfe_edges_rep2",
        "Wave 1B Induced-Fit (+2)": res_dir / "rbfe_induced_q2",
        "Wave 2 Reverse (B->A)": res_dir / "rbfe_wave2_reverse",
        "Wave 3 2nd-FF (ff19SB+OPC)": res_dir / "rbfe_wave3_ff19sb_opc",
        "Wave 3B Bridge Closures": res_dir / "rbfe_bridge_closures",
        "HREX+REST2 Solute Tempering": res_dir / "rbfe_hrex_rest2",
        "NNP Endpoint Snapshots": res_dir / "nnp_snapshots",
    }
    for label, d in dirs.items():
        cnt = len(list(d.glob("*.json" if "Snapshots" not in label else "*.npz"))) if d.exists() else 0
        print(f"  {label:<28}: {cnt}")

    aim_json = res_dir / "nnp_aimnet2_corrections.json"
    if aim_json.exists():
        ad = json.loads(aim_json.read_text(encoding="utf-8"))
        print(f"  AIMNet2 (wB97M-D3)          : eval={ad.get('n_microstates_evaluated', 0)}, accepted={ad.get('n_microstates_accepted', 0)}")
    lrc_json = res_dir / "lrc_dispersion_corrections.json"
    if lrc_json.exists():
        ld = json.loads(lrc_json.read_text(encoding="utf-8"))
        print(f"  LRC Dispersion Tail         : n={ld.get('n_microstates', 0)}, span={ld.get('centered_span_kcal', 0.0):.4f} kcal/mol")
    lean_json = res_dir / "lean_verification.json"
    if lean_json.exists():
        ln = json.loads(lean_json.read_text(encoding="utf-8"))
        print(f"  Lean 4 Invariants           : theorems={ln.get('theorem_count', 0)}, sorry={ln.get('contains_sorry_token')}, kernel_checked={ln.get('kernel_checked')}")

    w1_files = sorted((res_dir / "rbfe_edges").glob("*.json")) if (res_dir / "rbfe_edges").exists() else []
    if w1_files:
        recs = [json.loads(p.read_text(encoding="utf-8")) for p in w1_files]
        G = nx.Graph()
        for r in recs:
            G.add_edge(r["node_a"], r["node_b"], ddg=r["ddg_bind_kcal"], na=r["node_a"])
        cycs = nx.cycle_basis(G)
        if cycs:
            cvals = []
            for cyc in cycs:
                s_val = 0.0
                for i in range(len(cyc)):
                    u, v = cyc[i], cyc[(i + 1) % len(cyc)]
                    d = G[u][v]
                    s_val += d["ddg"] if d["na"] == u else -d["ddg"]
                cvals.append(s_val)
            rmse_c = float(np.sqrt(np.mean(np.square(cvals))))
            print(f"Live Wave 1 Closed Cycles : {len(cycs)} cycles | RMSE={rmse_c:.3f} kcal/mol | max_abs={max(abs(x) for x in cvals):.3f} kcal/mol")


def cmd_bench(_args: argparse.Namespace) -> None:
    print("=== HETEROGENEOUS ACCELERATOR MICROBENCHMARK ===")
    # 1. AMD Radeon 880M OpenCL solvent throughput
    try:
        pid = _detect_amd_opencl_platform_index()
        ocl = mm.Platform.getPlatformByName("OpenCL")
        ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
        mod = app.Modeller(app.Topology(), [] * unit.nanometer)
        mod.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(4.2, 4.2, 4.2) * unit.nanometer)
        sys_w = ff.createSystem(
            mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.85 * unit.nanometer, constraints=app.HBonds, hydrogenMass=3.0 * unit.amu
        )
        integ = mm.LangevinMiddleIntegrator(298.15 * unit.kelvin, 1.0 / unit.picosecond, 0.004 * unit.picoseconds)
        ctx = mm.Context(sys_w, integ, ocl, {"OpenCLPlatformIndex": str(pid), "OpenCLDeviceIndex": "0", "Precision": "mixed"})
        dn = ocl.getPropertyValue(ctx, "DeviceName")
        ctx.setPositions(mod.positions)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 150)
        ctx.setVelocitiesToTemperature(298.15 * unit.kelvin, 2027)
        integ.step(100)
        t0 = time.perf_counter()
        integ.step(1500)
        ctx.getState(getEnergy=True)
        dt = time.perf_counter() - t0
        ns_day = (1500 * 0.004 / 1000.0) / (dt / 86400.0)
        print(f"[AMD OpenCL | {dn} P{pid}] {sys_w.getNumParticles()} atoms -> {ns_day:.1f} ns/day ({dt:.3f}s / 6 ps)")
        del ctx, integ
    except Exception as e:
        print(f"[AMD OpenCL] benchmark failed: {e}")

    # 2. CuPy GPU MBAR benchmark
    from gpu_mbar_mle import HAS_CUPY, solve_mbar_gpu

    rng = np.random.default_rng(7)
    K, Np = 20, 60
    N_k = np.full(K, Np, dtype=np.int64)
    xs = np.concatenate([rng.normal(0.35 * k, 1.0, Np) for k in range(K)])
    u_kn = np.vstack([0.5 * (xs - 0.35 * k) ** 2 for k in range(K)])
    t0 = time.perf_counter()
    solve_mbar_gpu(u_kn, N_k, use_gpu=True)
    dt_mbar = (time.perf_counter() - t0) * 1000.0
    print(f"[CuPy MBAR] HAS_CUPY={HAS_CUPY} | (20 states x 1200 frames) solved in {dt_mbar:.2f} ms")

    # 3. .venv_accel PyTorch CUDA AIMNet2 + DirectML quick probe
    py_acc = ROOT / ".venv_accel" / "Scripts" / "python.exe"
    if py_acc.exists():
        code = (
            "import time, torch, numpy as np, onnxruntime as ort; "
            "from aimnet.calculators import AIMNet2Calculator; "
            "print('[PyTorch CUDA]', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'); "
            "calc = AIMNet2Calculator('aimnet2'); "
            "calc.model = calc.model.to('cuda') if hasattr(calc,'model') and torch.cuda.is_available() else calc.model; "
            "x = torch.zeros((16, 40, 3), dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu'); "
            "x[0,:,0] = torch.linspace(0, 5, 40, device=x.device); "
            "nums = torch.full((16, 40), 6, dtype=torch.long, device=x.device); "
            "chg = torch.ones((16,), dtype=torch.float32, device=x.device); "
            "_ = calc({'coord': x, 'numbers': nums, 'charge': chg}, forces=False); "
            "t0 = time.perf_counter(); out = calc({'coord': x, 'numbers': nums, 'charge': chg}, forces=True); "
            "torch.cuda.synchronize() if torch.cuda.is_available() else None; "
            "dt = (time.perf_counter() - t0)*1000.0/16.0; "
            "print(f'[AIMNet2 CUDA] 16x40-atom batch: {dt:.2f} ms/frame | ORT providers={ort.get_available_providers()}')"
        )
        res = subprocess.run([str(py_acc), "-c", code], capture_output=True, text=True)
        print(res.stdout.strip() or res.stderr.strip())
    else:
        print("[.venv_accel] Not installed yet.")


def _prioritize_edges(
    edges_spec: List[dict],
    nodes: List[str],
    edges_dir: Path,
    rep2_dir: Path,
    only_priority_rev: bool = False,
) -> List[Tuple[float, dict]]:
    """Order network edges by cycle residual, SE, charge/enantiomer status when Wave 1 exists."""
    if edges_dir.exists() and len(list(edges_dir.glob("*.json"))) >= len(edges_spec) // 2:
        merged = load_merged_edges(edges_dir, rep2_dir if rep2_dir.exists() else None, net_edges=edges_spec)
        by_pair = {(e["node_a"], e["node_b"]): e for e in merged}
        # Solve MLE on available edges
        present_nodes = sorted({e["node_a"] for e in merged} | {e["node_b"] for e in merged})
        anchor = merged[0]["node_a"]
        try:
            G_tmp = nx.Graph()
            for e in merged:
                G_tmp.add_edge(e["node_a"], e["node_b"])
            main_comp = max(nx.connected_components(G_tmp), key=len)
            sub_edges = [e for e in merged if e["node_a"] in main_comp and e["node_b"] in main_comp]
            if len(sub_edges) >= 3:
                mle_dg, _, _ = solve_mle_and_cycles(sorted(main_comp), sub_edges, anchor_node=next(iter(main_comp)))
            else:
                mle_dg = {}
        except Exception:
            mle_dg = {}

        scored = []
        for ed in edges_spec:
            rec = by_pair.get((ed["node_a"], ed["node_b"]))
            if rec is None:
                is_brg_patch = str(ed.get("edge_id", "")).startswith("BRG_")
                scored.append((12.0 if is_brg_patch else (1.0 if not only_priority_rev else 0.0), ed))
                continue
            if ed["node_a"] in mle_dg and ed["node_b"] in mle_dg:
                res_cyc = abs((mle_dg[ed["node_b"]] - mle_dg[ed["node_a"]]) - float(rec["ddg_bind_kcal"]))
            else:
                res_cyc = 0.0
            se = float(rec["ddg_bind_se_kcal"])
            min_ov = min(float(rec["min_overlap_cplx"]), float(rec["min_overlap_solv"]))
            is_q = bool(ed.get("is_charge_edge", False))
            is_e = bool(ed.get("is_enantiomer_edge", False))
            is_brg_patch = str(ed.get("edge_id", "")).startswith("BRG_")
            prio = (
                2.5 * res_cyc
                + 2.0 * float(rec.get("hysteresis_dir_kcal", 0.0))
                + 1.5 * se
                + (5.0 if is_brg_patch else 0.0)
                + (0.60 if min_ov < 0.08 else 0.0)
                + (0.40 if is_q else 0.0)
                + (0.30 if is_e else 0.0)
            )
            if only_priority_rev and not ((res_cyc > 0.75) or (se > 0.30) or (min_ov < 0.08) or is_q or is_e or is_brg_patch):
                continue
            scored.append((prio, ed))
        scored.sort(key=lambda x: -x[0])
        return scored
    return [(5.0 if str(ed.get("edge_id", "")).startswith("BRG_") else 1.0, ed) for ed in edges_spec]


def cmd_worker(args: argparse.Namespace) -> None:
    prio_info = enforce_self_exam_safe_priority(reserved_ui_cores=4)
    print(f"[EXAM-SAFE SELF-PRIORITY] {prio_info}", flush=True)
    t_start = time.perf_counter()
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"
    net = json.loads((data_dir / "rbfe_network_90.json").read_text(encoding="utf-8"))
    edges_spec: List[dict] = list(net["edges"])
    nodes: List[str] = list(net["nodes"])
    mode = args.mode
    q2_path = data_dir / "rbfe_induced_q2_edges.json"
    if mode in ("wave3_opc", "wave3_tip3p") and q2_path.exists():
        q2_net = json.loads(q2_path.read_text(encoding="utf-8"))
        edges_spec.extend(q2_net.get("edges", []))
        nodes = sorted(set(nodes) | set(q2_net.get("nodes", [])))
    brg_path = data_dir / "rbfe_bridge_closure_edges.json"
    if mode in ("wave3_opc", "wave3_tip3p") and brg_path.exists():
        brg_net = json.loads(brg_path.read_text(encoding="utf-8"))
        edges_spec.extend(brg_net.get("edges", []))
        nodes = sorted(set(nodes) | set(brg_net.get("nodes", [])))

    default_out = {
        "wave2_rev": res_dir / "rbfe_wave2_reverse",
        "wave3_opc": res_dir / "rbfe_wave3_ff19sb_opc",
        "wave3_tip3p": res_dir / "rbfe_wave3_ff19sb_opc",
        "hrex_rest2": res_dir / "rbfe_hrex_rest2",
    }[mode]
    out_dir = Path(args.out_dir) if args.out_dir else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = Path(args.snapshot_dir) if args.snapshot_dir else (res_dir / "nnp_snapshots")
    snap_dir.mkdir(parents=True, exist_ok=True)

    # Poses
    blinded = pd.read_csv(data_dir / "datasets" / "alchemistry-2027-challenge_TEST_BLINDED.csv")
    ensembles = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in blinded.iterrows()]
    ens_map = {e.compound_id: e for e in ensembles}
    ms_lookup = {m.microstate_id: m for e in ensembles for m in e.microstates}
    ref = load_reference_crystal_ligand_a027(
        str(data_dir / "datasets" / "alchemistry-2027-challenge_reference_complex.pdb"),
        ens_map["A_027"].raw_cxsmiles,
    )
    prot_pdb = str(data_dir / "receptor_repaired_loop_pH85.pdb")
    env = load_pocket_environment(prot_pdb, ref)
    pose_cache = {mid: (ms_lookup[mid], generate_poses_for_microstate(ms_lookup[mid], ref, env, n_confs_per_orient=10, max_poses_keep=1)[0].mol_3d) for mid in nodes}

    if mode == "wave3_opc":
        ff_kw = dict(protein_ff="amber19/protein.ff19SB.xml", water_ff="amber19/opc.xml", water_model="tip4pew", ligand_ff="openff-2.3.0.offxml")
        suffix = "_ff2"
    elif mode == "wave3_tip3p":
        ff_kw = dict(protein_ff="amber19/protein.ff19SB.xml", water_ff="amber14/tip3pfb.xml", water_model="tip3p", ligand_ff="openff-2.3.0.offxml")
        suffix = "_ff2"
    elif mode == "wave2_rev":
        ff_kw = dict(protein_ff="amber14-all.xml", water_ff="amber14/tip3pfb.xml", water_model="tip3p", ligand_ff="openff-2.2.1.offxml")
        suffix = "_rev"
    else:
        ff_kw = dict(protein_ff="amber14-all.xml", water_ff="amber14/tip3pfb.xml", water_model="tip3p", ligand_ff="openff-2.2.1.offxml")
        suffix = "_hrex"

    eng = ExplicitRBFECUDAEngine(
        prot_pdb,
        str(data_dir / "microstate_am1bcc_charges.json"),
        backend=args.backend,
        low_ram_otf=True,
        **ff_kw,
    )
    hrex_eng = HREXREST2Engine(eng, tmax_k=520.0) if mode == "hrex_rest2" else None

    queue = _prioritize_edges(
        edges_spec,
        nodes,
        res_dir / "rbfe_edges",
        res_dir / "rbfe_edges_rep2",
        only_priority_rev=(mode in ("wave2_rev", "hrex_rest2")),
    )
    print(f"[WORKER backend={args.backend} mode={mode}] Queue size={len(queue)} -> {out_dir}", flush=True)

    done_here = 0
    passes = ["fwd", "rev"] if mode in ("wave3_opc", "wave3_tip3p") else ["fwd"]
    for pass_dir in passes:
        cur_queue = queue if pass_dir == "fwd" else _prioritize_edges(
            edges_spec, nodes, res_dir / "rbfe_edges", res_dir / "rbfe_edges_rep2", only_priority_rev=False
        )
        for idx, (prio, ed) in enumerate(cur_queue, 1):
            if args.max_edges > 0 and done_here >= args.max_edges:
                break
            if args.max_hours > 0 and (time.perf_counter() - t_start) >= args.max_hours * 3600.0:
                print(f"[WORKER] Reached max_hours={args.max_hours:.1f}h; stopping cleanly.", flush=True)
                return

            eng._wait_if_paused()
            eid = ed["edge_id"]
            file_sfx = suffix if pass_dir == "fwd" else f"{suffix}_rev"
            out_json = out_dir / f"{eid}{file_sfx}.json"
            if out_json.exists():
                continue
            lock_dir = out_dir / f"{eid}{file_sfx}.lock"
            if not _acquire_lock(lock_dir):
                continue

            try:
                if out_json.exists():
                    continue
                msa, pa = pose_cache[ed["node_a"]]
                msb, pb = pose_cache[ed["node_b"]]
                if mode == "wave2_rev" or pass_dir == "rev":
                    res = eng.run_rbfe_edge(
                        edge_id=f"{eid}{file_sfx}",
                        ms_a=msb,
                        ms_b=msa,
                        mol_a_3d=pb,
                        mol_b_3d=pa,
                        prod_ps_complex=args.prod_ps_cplx,
                        prod_ps_solvent=args.prod_ps_solv,
                        is_enantiomer_edge=bool(ed["is_enantiomer_edge"]),
                        skip_solvent_parity=bool(ed["is_enantiomer_edge"]),
                        seed=(12027 if mode == "wave2_rev" else 42027) + idx,
                        snapshot_dir=str(snap_dir),
                    )
                elif mode == "hrex_rest2" and hrex_eng is not None:
                    res = hrex_eng.run_hrex_edge(
                        edge_id=f"{eid}_hrex",
                        ms_a=msa,
                        ms_b=msb,
                        mol_a_3d=pa,
                        mol_b_3d=pb,
                        n_cycles_complex=args.hrex_cycles_cplx,
                        n_cycles_solvent=args.hrex_cycles_solv,
                        steps_per_cycle=500,
                        is_enantiomer_edge=bool(ed["is_enantiomer_edge"]),
                        skip_solvent_parity=bool(ed["is_enantiomer_edge"]),
                        seed=32027 + idx,
                        snapshot_dir=str(snap_dir),
                    )
                else:
                    res = eng.run_rbfe_edge(
                        edge_id=f"{eid}{file_sfx}",
                        ms_a=msa,
                        ms_b=msb,
                        mol_a_3d=pa,
                        mol_b_3d=pb,
                        prod_ps_complex=args.prod_ps_cplx,
                        prod_ps_solvent=args.prod_ps_solv,
                        is_enantiomer_edge=bool(ed["is_enantiomer_edge"]),
                        skip_solvent_parity=bool(ed["is_enantiomer_edge"]),
                        seed=22027 + idx,
                        snapshot_dir=str(snap_dir),
                    )

                tmp_json = out_dir / f"{eid}{file_sfx}.{os.getpid()}.tmp.json"
                tmp_json.write_text(json.dumps(dataclasses.asdict(res), indent=2), encoding="utf-8")
                os.replace(tmp_json, out_json)
                done_here += 1
                print(
                    f"[{args.backend.upper()} {mode}:{pass_dir}] {eid}{file_sfx}: ddG={res.ddg_bind_kcal:+.2f}+/-{res.ddg_bind_se_kcal:.2f} | "
                    f"O(c={res.min_overlap_cplx:.3f},s={res.min_overlap_solv:.3f}) | P9={res.max_abs_box_charge_e:.1e} | "
                    f"{res.seconds_total:.0f}s (done={done_here}, elapsed={(time.perf_counter()-t_start)/3600:.2f}h)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[ERROR {args.backend.upper()} {mode}:{pass_dir}] {eid}{file_sfx} failed: {type(exc).__name__}: {exc}; continuing queue.", flush=True)
            finally:
                _release_lock(lock_dir)
                import gc
                gc.collect()


def cmd_run_aimnet2(args: argparse.Namespace) -> None:
    py_acc = ROOT / ".venv_accel" / "Scripts" / "python.exe"
    cmd = [str(py_acc), str(ROOT / "src" / "nnp_mm_aimnet2_engine.py"), "--relax-steps", str(args.relax_steps)]
    raise SystemExit(subprocess.call(cmd))


def cmd_run_dml_sar(_args: argparse.Namespace) -> None:
    py_acc = ROOT / ".venv_accel" / "Scripts" / "python.exe"
    cmd = [str(py_acc), str(ROOT / "src" / "dml_neural_delta_ml.py")]
    raise SystemExit(subprocess.call(cmd))


def cmd_finalize(args: argparse.Namespace) -> None:
    res_dir = ROOT / "results"
    cmd = [
        str(ROOT / ".venv" / "Scripts" / "python.exe"),
        str(ROOT / "src" / "finalize_rbfe_submissions.py"),
        "--results-dir",
        args.results_dir or str(res_dir),
    ]
    for flag, d in (
        ("--wave2-dir", res_dir / "rbfe_wave2_reverse"),
        ("--wave3-dir", res_dir / "rbfe_wave3_ff19sb_opc"),
        ("--hrex-dir", res_dir / "rbfe_hrex_rest2"),
        ("--aimnet2-json", res_dir / "nnp_aimnet2_corrections.json"),
        ("--extra-network-json", ROOT / "data" / "rbfe_induced_q2_edges.json"),
        ("--extra-edges-dir", res_dir / "rbfe_induced_q2"),
        ("--bridge-network-json", ROOT / "data" / "rbfe_bridge_closure_edges.json"),
        ("--bridge-edges-dir", res_dir / "rbfe_bridge_closures"),
        ("--lrc-json", res_dir / "lrc_dispersion_corrections.json"),
        ("--dual-pose-json", res_dir / "dual_pose_audit.json"),
    ):
        if d.exists() and (d.is_file() or any(d.glob("*.json"))):
            cmd.extend([flag, str(d)])
    raise SystemExit(subprocess.call(cmd))


def main() -> None:
    ap = argparse.ArgumentParser(prog="alchemctl")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    sub.add_parser("bench")

    wp = sub.add_parser("worker")
    wp.add_argument("--backend", choices=["cuda", "opencl_amd"], required=True)
    wp.add_argument("--mode", choices=["wave2_rev", "wave3_opc", "wave3_tip3p", "hrex_rest2"], required=True)
    wp.add_argument("--out-dir", default="")
    wp.add_argument("--snapshot-dir", default="")
    wp.add_argument("--prod-ps-cplx", type=float, default=110.0)
    wp.add_argument("--prod-ps-solv", type=float, default=50.0)
    wp.add_argument("--hrex-cycles-cplx", type=int, default=56)
    wp.add_argument("--hrex-cycles-solv", type=int, default=32)
    wp.add_argument("--max-hours", type=float, default=0.0)
    wp.add_argument("--max-edges", type=int, default=0)

    ap_aim = sub.add_parser("run-aimnet2")
    ap_aim.add_argument("--relax-steps", type=int, default=20)

    sub.add_parser("run-dml-sar")

    ap_fin = sub.add_parser("finalize")
    ap_fin.add_argument("--results-dir", default="")

    args = ap.parse_args()
    {
        "status": cmd_status,
        "bench": cmd_bench,
        "worker": cmd_worker,
        "run-aimnet2": cmd_run_aimnet2,
        "run-dml-sar": cmd_run_dml_sar,
        "finalize": cmd_finalize,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
