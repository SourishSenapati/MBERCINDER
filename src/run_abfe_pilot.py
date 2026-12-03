"""Step 4: 4-Ligand / 6-Microstate Explicit-Solvent CUDA ABFE Verification Pilot.

Verifies:
  1. Formal invariants P9 (charge neutrality), P10 (endpoint identity), P11 (MBAR
     overlap >= 0.05), P12 (Boresch standard-state release > 0) on both Complex and
     Solvent boxes.
  2. Physical binding sanity across 6 critical microstates:
       - A_027 q=+2 (crystal anchor dominant state)
       - A_027 q=+1 (S1-only control)
       - A_001 (R) q=+1 vs q=0 (proves whether neutral q=0 competes in explicit water)
       - A_010 (S) q=+1 (stereochemical resolution vs A_001 (R))
       - A_024 q=+1 (S2-only control missing S1 amine)
  3. Measures exact wall-clock seconds/microstate on RTX 4050 to size the full
     54-compound production run into 16-22 hours.
"""
import dataclasses
import json
import os
import sys
import time
import traceback

sys.path.insert(0, r"d:\CompeteEnginner\Alchemistry_2027\src")
import pandas as pd
from chemistry_pka_stereo import build_compound_ensemble
from pose_and_strain_engine import (
    load_reference_crystal_ligand_a027,
    load_pocket_environment,
    generate_poses_for_microstate,
)
from explicit_abfe_cuda_engine import ExplicitABFECUDAEngine

ROOT = r"d:\CompeteEnginner\Alchemistry_2027"
D = os.path.join(ROOT, "data")
PILOT_DIR = os.path.join(ROOT, "results", "abfe_pilot")
os.makedirs(PILOT_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(D, "datasets", "alchemistry-2027-challenge_TEST_BLINDED.csv"))
ens_list = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in df.iterrows()]
ens_map = {e.compound_id: e for e in ens_list}

ref = load_reference_crystal_ligand_a027(
    os.path.join(D, "datasets", "alchemistry-2027-challenge_reference_complex.pdb"),
    ens_map["A_027"].raw_cxsmiles,
)
prot = os.path.join(D, "receptor_repaired_loop_pH85.pdb")
env = load_pocket_environment(prot, ref)
eng = ExplicitABFECUDAEngine(
    prot, ref, os.path.join(D, "microstate_am1bcc_charges.json")
)

targets = [
    ("A_027", "A_027_achiral_q2_s11_s21_c0", True),
    ("A_027", "A_027_achiral_q1_s11_s20_c0", False),
    ("A_001", "A_001_R_q1_s11_s20_c0", True),
    ("A_001", "A_001_R_q0_s10_s20_c0", True),
    ("A_010", "A_010_S_q1_s11_s20_c0", False),
    ("A_024", "A_024_achiral_q1_s10_s21_c0", False),
]

results = []
for cid, msid, chk_inv in targets:
    out_p = os.path.join(PILOT_DIR, f"{msid}.json")
    if os.path.exists(out_p):
        rec = json.load(open(out_p))
        results.append(rec)
        print(f"[CACHED] {msid}: dG_bind={rec['dg_bind_kcal']:.2f} +/- {rec['dg_bind_se_kcal']:.2f} | solv={rec['dg_decouple_solv_kcal']:.2f} | cplx={rec['dg_decouple_cplx_kcal']:.2f} | rmsd={rec['core_rmsd_post_eq_a']:.2f} A | {rec['seconds_total']:.0f}s", flush=True)
        continue

    ms = next(m for m in ens_map[cid].microstates if m.microstate_id == msid)
    poses = generate_poses_for_microstate(ms, ref, env, n_confs_per_orient=10, max_poses_keep=2)
    print(f"\n>>> Running pilot {msid} (verify_invariants={chk_inv})...", flush=True)
    res = eng.run_microstate_abfe(
        ms, poses, prod_ps_complex=80.0, prod_ps_solvent=64.0, verify_invariants=chk_inv
    )
    rec = dataclasses.asdict(res)
    rec["dg_prot_penalty_kcal"] = round(ms.dg_prot_penalty_kcal, 4)
    rec["dg_eff_kcal"] = round(res.dg_bind_kcal + ms.dg_prot_penalty_kcal, 4)
    with open(out_p, "w") as f:
        json.dump(rec, f, indent=2)
    results.append(rec)
    print(
        f"[DONE] {msid}: dG_bind={res.dg_bind_kcal:.2f} +/- {res.dg_bind_se_kcal:.2f} kcal/mol "
        f"(eff={rec['dg_eff_kcal']:.2f}) | solv={res.dg_decouple_solv_kcal:.2f} cplx={res.dg_decouple_cplx_kcal:.2f} "
        f"restr_in=+{res.dg_restr_in_std_kcal:.2f} restr_on={res.dg_restr_on_cplx_kcal:.2f} | "
        f"ov(s={res.min_overlap_solv:.3f}, c={res.min_overlap_cplx:.3f}) | rmsd={res.core_rmsd_post_eq_a:.2f} A | {res.seconds_total:.0f}s",
        flush=True,
    )

print("\n=== PILOT SUMMARY ===")
print(json.dumps([{k: r[k] for k in ("microstate_id", "net_charge", "dg_bind_kcal", "dg_bind_se_kcal", "dg_eff_kcal", "core_rmsd_post_eq_a", "min_overlap_solv", "min_overlap_cplx", "seconds_total")} for r in results], indent=2))
