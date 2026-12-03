"""
Quantum AIMNet2 (wB97M-D3, 4-Model Ensemble) GPU NNP/MM End-State Correction Engine.

Runs inside isolated `.venv_accel` on PyTorch CUDA (RTX 4050) without touching
the active OpenMM `.venv` process. Evaluates the 4-member AIMNet2 (wB97M-D3)
committee (`ensemble_member in 0, 1, 2, 3`) on explicit-solvent endpoint
ensembles (`results/nnp_snapshots/`) for BOTH:
  1. Intramolecular NNP/MM reorganization (`ddG_intra`, OpenFF Sage -> AIMNet2
     with heavy-atom-tethered covalent X-H/C=O bond relaxation).
  2. Intermolecular active-site pocket-cluster electronic polarization & charge
     transfer (`ddG_pol`), computing exact quantum interaction energy across
     the capped 4.2 A protein sidechain + 5-water cluster vs OpenMM pairwise
     Coulomb+LJ (`[E_QM(cluster) - E_QM(lig) - E_QM(pocket)] - E_MM_int`) at
     identical monomer/complex coordinates so covalent terms cancel identically.

Both terms enforce independent Kish Effective Sample Size (ESS >= 15) and
bootstrap SE (<= 0.65 kcal/mol) gating, plus epistemic ensemble std logging.

Licenses: AIMNet2 (MIT), PyTorch (BSD-3), NumPy (BSD).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from aimnet.calculators import AIMNet2Calculator

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
EV_TO_KCAL = 23.060548012069496
KJ_TO_KCAL = 1.0 / 4.184
RT_KCAL = 0.5924847  # 298.15 K
BETA_KCAL = 1.0 / RT_KCAL
ENSEMBLE_MEMBERS = (0, 1, 2, 3)


def _load_aimnet2_ensemble(device: str) -> List[AIMNet2Calculator]:
    if device == "cuda" and torch.cuda.is_available():
        # Enforce full IEEE FP32 precision on Ada Lovelace sm_89 (never truncate mantissas via TF32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    calcs: List[AIMNet2Calculator] = []
    for member in ENSEMBLE_MEMBERS:
        c = AIMNet2Calculator(f"aimnet2-wb97m-d3_{member}", device=device)
        if device == "cuda":
            if hasattr(c, "model"):
                c.model = c.model.to("cuda")
            if hasattr(c, "device"):
                c.device = torch.device("cuda")
        calcs.append(c)
    return calcs


def _eval_ensemble_sp(
    calcs: List[AIMNet2Calculator],
    coords_np: np.ndarray,
    atomic_nums: np.ndarray,
    charge_int: int,
    device: str = "cuda",
    batch_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Evaluate single-point 4-model AIMNet2 ensemble energies (kcal/mol).
    Returns `(mean_energies_kcal [N], member_energies_kcal [M, N], ms_per_frame)`.
    """
    n_frames, n_atoms, _ = coords_np.shape
    z_arr = np.asarray(atomic_nums, dtype=np.int64)
    member_e = np.empty((len(calcs), n_frames), dtype=np.float64)
    t0 = time.perf_counter()

    with torch.no_grad():
        for i0 in range(0, n_frames, batch_size):
            sub = coords_np[i0 : i0 + batch_size]
            bs = len(sub)
            x0 = torch.tensor(sub, dtype=torch.float32, device=device)
            nums_t = torch.tensor(
                np.broadcast_to(z_arr[None, :], (bs, n_atoms)).copy(),
                dtype=torch.long,
                device=device,
            )
            chg_t = torch.full((bs,), float(charge_int), dtype=torch.float32, device=device)
            inp = {"coord": x0, "numbers": nums_t, "charge": chg_t}
            for m_idx, calc in enumerate(calcs):
                out_f = calc(inp, forces=False)
                member_e[m_idx, i0 : i0 + bs] = (
                    (out_f["energy"] * EV_TO_KCAL).detach().cpu().numpy().astype(np.float64)
                )

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_frames)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.mean(member_e, axis=0), member_e, dt_ms


def eval_aimnet2_batched_relaxed(
    calcs: List[AIMNet2Calculator],
    coords_np: np.ndarray,
    atomic_nums: np.ndarray,
    charge_int: int,
    device: str = "cuda",
    relax_steps: int = 20,
    k_heavy_kcal_a2: float = 25.0,
    batch_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Evaluate 4-model AIMNet2 wB97M-D3 energies (kcal/mol) for a batch of ligand
    frames. Heavy-atom-tethered relaxation uses ensemble member 0 to remove stiff
    MM->DFT covalent bond offsets, then all 4 members score the relaxed frame.
    Returns `(mean_energies_kcal [N], member_energies_kcal [M, N], ms_per_frame)`.
    """
    n_frames, n_atoms, _ = coords_np.shape
    z_arr = np.asarray(atomic_nums, dtype=np.int64)
    heavy_mask = torch.tensor(z_arr > 1, dtype=torch.bool, device=device)[None, :, None]
    member_e = np.empty((len(calcs), n_frames), dtype=np.float64)
    t0 = time.perf_counter()
    calc0 = calcs[0]

    for i0 in range(0, n_frames, batch_size):
        sub = coords_np[i0 : i0 + batch_size]
        bs = len(sub)
        x0 = torch.tensor(sub, dtype=torch.float32, device=device)
        nums_t = torch.tensor(
            np.broadcast_to(z_arr[None, :], (bs, n_atoms)).copy(),
            dtype=torch.long,
            device=device,
        )
        chg_t = torch.full((bs,), float(charge_int), dtype=torch.float32, device=device)

        if relax_steps > 0:
            x = x0.clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=0.015)
            for _ in range(relax_steps):
                opt.zero_grad(set_to_none=True)
                out = calc0({"coord": x, "numbers": nums_t, "charge": chg_t}, forces=False)
                e_kcal = out["energy"] * EV_TO_KCAL
                disp = (x - x0) * heavy_mask
                e_rest = 0.5 * k_heavy_kcal_a2 * torch.sum(disp * disp, dim=(1, 2))
                loss = torch.sum(e_kcal + e_rest)
                loss.backward()
                opt.step()
            x_eval = x.detach()
        else:
            x_eval = x0

        with torch.no_grad():
            inp = {"coord": x_eval, "numbers": nums_t, "charge": chg_t}
            for m_idx, calc in enumerate(calcs):
                out_f = calc(inp, forces=False)
                member_e[m_idx, i0 : i0 + bs] = (
                    (out_f["energy"] * EV_TO_KCAL).detach().cpu().numpy().astype(np.float64)
                )

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_frames)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.mean(member_e, axis=0), member_e, dt_ms


def exp_fe_and_ess(du_kcal: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute Zwanzig dG = -(1/beta) log <exp(-beta (dU - <dU>))> + <dU>,
    Kish Effective Sample Size (ESS), and bootstrap SE (kcal/mol).
    """
    n = len(du_kcal)
    if n < 5 or not np.all(np.isfinite(du_kcal)):
        return 0.0, 99.0, 0.0
    du_mean = float(np.mean(du_kcal))
    x = -BETA_KCAL * (du_kcal - du_mean)
    m = float(np.max(x))
    w_unnorm = np.exp(x - m)
    w = w_unnorm / np.sum(w_unnorm)
    dg = du_mean - (m + math.log(float(np.mean(w_unnorm)))) / BETA_KCAL
    ess = float(1.0 / np.sum(w ** 2))

    rng = np.random.default_rng(2027)
    boots = np.empty(300, dtype=np.float64)
    for b in range(300):
        idx = rng.integers(0, n, size=n)
        db = du_kcal[idx]
        db_m = float(np.mean(db))
        xb = -BETA_KCAL * (db - db_m)
        mb = float(np.max(xb))
        boots[b] = db_m - (mb + math.log(float(np.mean(np.exp(xb - mb))))) / BETA_KCAL
    se = float(np.std(boots))
    return dg, se, ess


def _gate_weight(ess_min: float, se_val: float, min_ess: float, max_se: float = 0.65) -> float:
    if ess_min >= min_ess and se_val <= max_se:
        return ess_min / (ess_min + min_ess)
    return 0.0


def run_aimnet2_pipeline(
    snap_dir: Path,
    out_json: Path,
    device: str = "cuda",
    relax_steps: int = 20,
    min_ess: float = 15.0,
    max_se: float = 0.65,
    max_cluster_atoms: int = 220,
) -> dict:
    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    calcs = _load_aimnet2_ensemble(dev)

    cplx_files = {p.name[:-9]: p for p in sorted(snap_dir.glob("*_cplx.npz"))}
    solv_files = {p.name[:-9]: p for p in sorted(snap_dir.glob("*_solv.npz"))}

    per_ms: Dict[str, dict] = {}
    ms_times: List[float] = []
    epistemic_stds: List[float] = []

    for ms_id, p_c in sorted(cplx_files.items()):
        p_s = solv_files.get(ms_id)
        if p_s is None and ("_R_" in ms_id or "_S_" in ms_id):
            alt_id = ms_id.replace("_R_", "_S_") if "_R_" in ms_id else ms_id.replace("_S_", "_R_")
            p_s = solv_files.get(alt_id)
        if p_s is None:
            continue

        dc = np.load(p_c)
        ds = np.load(p_s)

        lig_c_xyz = dc["lig_coords_angstrom"]
        lig_s_xyz = ds["lig_coords_angstrom"]
        lig_nums = dc["lig_atomic_nums"]
        lig_chg = int(dc["lig_charge_int"])

        # 1. Intramolecular MM -> AIMNet2 (4-model ensemble)
        e_aim_c, mem_c, ms_c = eval_aimnet2_batched_relaxed(
            calcs, lig_c_xyz, lig_nums, lig_chg, device=dev, relax_steps=relax_steps
        )
        e_aim_s, mem_s, ms_s = eval_aimnet2_batched_relaxed(
            calcs, lig_s_xyz, ds["lig_atomic_nums"], int(ds["lig_charge_int"]), device=dev, relax_steps=relax_steps
        )
        ms_times.extend([ms_c, ms_s])

        du_c = e_aim_c - (dc["mm_internal_kj"] * KJ_TO_KCAL)
        du_s = e_aim_s - (ds["mm_internal_kj"] * KJ_TO_KCAL)
        dg_c, se_c, ess_c = exp_fe_and_ess(du_c)
        dg_s, se_s, ess_s = exp_fe_and_ess(du_s)
        ddg_intra = dg_c - dg_s
        se_intra = math.sqrt(se_c ** 2 + se_s ** 2)
        ess_intra_min = min(ess_c, ess_s)
        w_intra = _gate_weight(ess_intra_min, se_intra, min_ess, max_se)

        # Epistemic std across the 4 ensemble models for intramolecular ddG (relative per-frame std)
        rel_mem_c = mem_c - np.mean(mem_c, axis=1, keepdims=True)
        rel_mem_s = mem_s - np.mean(mem_s, axis=1, keepdims=True)
        ep_intra_std = float(
            math.sqrt(
                float(np.mean(np.var(rel_mem_c, axis=0))) + float(np.mean(np.var(rel_mem_s, axis=0)))
            )
        )

        # 2. Intermolecular active-site pocket-cluster electronic polarization (4-model SP ensemble)
        ddg_pol = 0.0
        se_pol = 99.0
        ess_pol = 0.0
        w_pol = 0.0
        n_cluster_atoms = int(len(lig_nums))
        ep_pol_std = 0.0
        has_cluster = (
            "pocket_coords_angstrom" in dc
            and "pocket_atomic_nums" in dc
            and "pocket_charge_int" in dc
            and "mm_cluster_int_kj" in dc
            and len(dc["pocket_atomic_nums"]) > 0
        )
        if has_cluster:
            pk_xyz = dc["pocket_coords_angstrom"]
            pk_nums = dc["pocket_atomic_nums"]
            pk_chg = int(dc["pocket_charge_int"])
            mm_int_kcal = dc["mm_cluster_int_kj"].astype(np.float64) * KJ_TO_KCAL
            n_frames_pol = min(len(lig_c_xyz), len(pk_xyz), len(mm_int_kcal))
            tot_atoms = int(len(lig_nums) + len(pk_nums))
            if n_frames_pol >= 5 and tot_atoms <= max_cluster_atoms:
                n_cluster_atoms = tot_atoms
                cl_xyz = np.concatenate([lig_c_xyz[:n_frames_pol], pk_xyz[:n_frames_pol]], axis=1)
                cl_nums = np.concatenate([lig_nums, pk_nums], axis=0)
                cl_chg = lig_chg + pk_chg

                # Single-point energies on exact identical monomer/complex coordinates so covalent offsets cancel cleanly
                e_cl_sp, mem_cl, ms_cl = _eval_ensemble_sp(
                    calcs, cl_xyz, cl_nums, cl_chg, device=dev, batch_size=8
                )
                e_lig_sp, mem_lig_sp, _ = _eval_ensemble_sp(
                    calcs, lig_c_xyz[:n_frames_pol], lig_nums, lig_chg, device=dev, batch_size=16
                )
                e_pk_sp, mem_pk_sp, _ = _eval_ensemble_sp(
                    calcs, pk_xyz[:n_frames_pol], pk_nums, pk_chg, device=dev, batch_size=8
                )
                ms_times.append(ms_cl)

                e_qm_int = e_cl_sp - e_lig_sp - e_pk_sp
                du_pol = e_qm_int - mm_int_kcal[:n_frames_pol]
                ddg_pol, se_pol, ess_pol = exp_fe_and_ess(du_pol)
                w_pol = _gate_weight(ess_pol, se_pol, min_ess, max_se)

                mem_int = mem_cl - mem_lig_sp - mem_pk_sp
                ep_pol_std = float(np.mean(np.std(mem_int, axis=0)))

        ep_tot_std = float(math.sqrt(ep_intra_std ** 2 + ep_pol_std ** 2))
        epistemic_stds.append(ep_tot_std)

        applied_intra = w_intra * ddg_intra
        applied_pol = w_pol * ddg_pol
        applied_total = applied_intra + applied_pol
        eff_weight = max(w_intra, w_pol)

        per_ms[ms_id] = {
            "ddg_mm_to_aimnet2_intra_raw_kcal": round(ddg_intra, 4),
            "ddg_mm_to_aimnet2_intra_applied_kcal": round(applied_intra, 4),
            "se_intra_kcal": round(se_intra, 4),
            "ess_cplx": round(ess_c, 2),
            "ess_solv": round(ess_s, 2),
            "weight_intra": round(w_intra, 4),
            "has_pocket_cluster": bool(has_cluster),
            "n_cluster_atoms": n_cluster_atoms,
            "ddg_pol_raw_kcal": round(ddg_pol, 4),
            "ddg_pol_applied_kcal": round(applied_pol, 4),
            "se_pol_kcal": round(se_pol, 4),
            "ess_pol": round(ess_pol, 2),
            "weight_pol": round(w_pol, 4),
            "ddg_mm_to_aimnet2_raw_kcal": round(ddg_intra + ddg_pol, 4),
            "ddg_mm_to_aimnet2_applied_kcal": round(applied_total, 4),
            "se_kcal": round(
                math.sqrt((se_intra ** 2 if w_intra > 0 else 0.0) + (se_pol ** 2 if w_pol > 0 else 0.0)),
                4,
            ),
            "epistemic_std_kcal": round(ep_tot_std, 4),
            "n_frames_cplx": int(len(du_c)),
            "n_frames_solv": int(len(du_s)),
            "applied_weight": round(eff_weight, 4),
            "charge": lig_chg,
        }

    # Global centering over accepted microstates (only relative differences enter RBFE!)
    applied_vals = [v["ddg_mm_to_aimnet2_applied_kcal"] for v in per_ms.values() if v["applied_weight"] > 0]
    global_shift = float(np.median(applied_vals)) if applied_vals else 0.0
    for v in per_ms.values():
        if v["applied_weight"] > 0:
            v["ddg_mm_to_aimnet2_centered_kcal"] = round(v["ddg_mm_to_aimnet2_applied_kcal"] - global_shift, 4)
        else:
            v["ddg_mm_to_aimnet2_centered_kcal"] = 0.0

    report = {
        "model": "AIMNet2 (wB97M-D3, 4-member ensemble)",
        "ensemble_members": list(ENSEMBLE_MEMBERS),
        "device": dev,
        "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "relax_steps": relax_steps,
        "min_ess_gate": min_ess,
        "max_se_gate": max_se,
        "n_microstates_evaluated": len(per_ms),
        "n_microstates_accepted": sum(1 for v in per_ms.values() if v["applied_weight"] > 0),
        "n_clusters_accepted": sum(1 for v in per_ms.values() if v["weight_pol"] > 0),
        "mean_epistemic_std_kcal": round(float(np.mean(epistemic_stds)), 4) if epistemic_stds else 0.0,
        "mean_ms_per_eval": round(float(np.mean(ms_times)), 2) if ms_times else 0.0,
        "median_offset_removed_kcal": round(global_shift, 4),
        "microstates": per_ms,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from campaign_processes import enforce_self_exam_safe_priority
    enforce_self_exam_safe_priority(reserved_ui_cores=4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap-dir", default=str(ROOT / "results" / "nnp_snapshots"))
    ap.add_argument("--out-json", default=str(ROOT / "results" / "nnp_aimnet2_corrections.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--relax-steps", type=int, default=20)
    ap.add_argument("--min-ess", type=float, default=15.0)
    ap.add_argument("--max-se", type=float, default=0.65)
    args = ap.parse_args()
    rep = run_aimnet2_pipeline(
        Path(args.snap_dir),
        Path(args.out_json),
        device=args.device,
        relax_steps=args.relax_steps,
        min_ess=args.min_ess,
        max_se=args.max_se,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "microstates"}, indent=2))
