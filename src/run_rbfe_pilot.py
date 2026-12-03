"""Step 2: 5-Edge Explicit-Solvent Hybrid-Topology RBFE Pilot Verification.

Tests:
  1. Closed Thermodynamic Triangle (edges 1-3 -> verifies cycle closure < 1.2 kcal/mol):
       E1: A_027 (+2, 6-Cl, NH)   -> A_011 (+2, 6-H, NH)
       E2: A_027 (+2, 6-Cl, NH)   -> A_035 (+2, 6-Cl, NMe)
       E3: A_011 (+2, 6-H, NH)    -> A_035 (+2, 6-Cl, NMe)
  2. Enantiomer O(3) Parity Test:
       E4: A_001 (R, q=+1)        -> A_010 (S, q=+1)  [expect |dG_solv| < 0.8 kcal/mol]
  3. Co-Alchemical Cl- Charge-Bridge Test (+2 -> +1):
       E5: A_027 (+2, isoindoline-NH) -> A_029 (+1, isoindoline-NCH2CHF2)
"""
import dataclasses
import json
import os
import sys

sys.path.insert(0, r"d:\CompeteEnginner\Alchemistry_2027\src")
import pandas as pd
from chemistry_pka_stereo import build_compound_ensemble
from pose_and_strain_engine import (
    load_reference_crystal_ligand_a027,
    load_pocket_environment,
    generate_poses_for_microstate,
)
from explicit_rbfe_cuda_engine import ExplicitRBFECUDAEngine, partition_mcs_hybrid

ROOT = r"d:\CompeteEnginner\Alchemistry_2027"
D = os.path.join(ROOT, "data")
PILOT_DIR = os.path.join(ROOT, "results", "rbfe_pilot")
os.makedirs(PILOT_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(D, "datasets", "alchemistry-2027-challenge_TEST_BLINDED.csv"))
ens_map = {r["Molecule_Name"]: build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in df.iterrows()}

ref = load_reference_crystal_ligand_a027(
    os.path.join(D, "datasets", "alchemistry-2027-challenge_reference_complex.pdb"),
    ens_map["A_027"].raw_cxsmiles,
)
prot = os.path.join(D, "receptor_repaired_loop_pH85.pdb")
env = load_pocket_environment(prot, ref)
eng = ExplicitRBFECUDAEngine(prot, os.path.join(D, "microstate_am1bcc_charges.json"))

# Helper to pick dominant 3D pose per microstate (consistent crystal-aligned core!)
pose_cache = {}
def get_ms_and_pose(cid: str, msid: str):
    if msid not in pose_cache:
        ms = next(m for m in ens_map[cid].microstates if m.microstate_id == msid)
        poses = generate_poses_for_microstate(ms, ref, env, n_confs_per_orient=10, max_poses_keep=1)
        pose_cache[msid] = (ms, poses[0].mol_3d)
    return pose_cache[msid]

pilot_edges = [
    ("E1_27_to_11", ("A_027", "A_027_achiral_q2_s11_s21_c0"), ("A_011", "A_011_achiral_q2_s11_s21_c0"), False),
    ("E2_27_to_35", ("A_027", "A_027_achiral_q2_s11_s21_c0"), ("A_035", "A_035_achiral_q2_s11_s21_c0"), False),
    ("E3_11_to_35", ("A_011", "A_011_achiral_q2_s11_s21_c0"), ("A_035", "A_035_achiral_q2_s11_s21_c0"), False),
    ("E4_01_to_10_RS", ("A_001", "A_001_R_q1_s11_s20_c0"), ("A_010", "A_010_S_q1_s11_s20_c0"), True),
    ("E5_27_to_29_Q", ("A_027", "A_027_achiral_q2_s11_s21_c0"), ("A_029", "A_029_achiral_q1_s11_s20_c0"), False),
]

# Pre-verify MCS core + unique partitions cleanly before launching GPUs!
print("=== MCS Hybrid Partition Sanity Check ===")
for eid, (ca, ma), (cb, mb), is_en in pilot_edges:
    msa, pa = get_ms_and_pose(ca, ma)
    msb, pb = get_ms_and_pose(cb, mb)
    mp = partition_mcs_hybrid(pa, pb, is_enantiomer_edge=is_en, is_charge_edge=(msa.net_charge != msb.net_charge))
    print(f"  {eid:15s}: core={len(mp.core_a):2d} atoms | uA={len(mp.unique_a):2d} | uB={len(mp.unique_b):2d}")

results = {}
for eid, (ca, ma), (cb, mb), is_en in pilot_edges:
    out_p = os.path.join(PILOT_DIR, f"{eid}.json")
    if os.path.exists(out_p):
        rec = json.load(open(out_p))
        results[eid] = rec
        print(f"[CACHED] {eid}: ddG={rec['ddg_bind_kcal']:+.2f} +/- {rec['ddg_bind_se_kcal']:.2f} | O(c={rec['min_overlap_cplx']:.3f}, s={rec['min_overlap_solv']:.3f}) | {rec['seconds_total']:.0f}s", flush=True)
        continue
    msa, pa = get_ms_and_pose(ca, ma)
    msb, pb = get_ms_and_pose(cb, mb)
    print(f"\n>>> Running RBFE Pilot Edge {eid}: {ma} -> {mb}...", flush=True)
    res = eng.run_rbfe_edge(eid, msa, msb, pa, pb, prod_ps_complex=80.0, prod_ps_solvent=64.0, is_enantiomer_edge=is_en)
    rec = dataclasses.asdict(res)
    with open(out_p, "w") as f:
        json.dump(rec, f, indent=2)
    results[eid] = rec
    print(
        f"[DONE] {eid}: ddG={res.ddg_bind_kcal:+.2f} +/- {res.ddg_bind_se_kcal:.2f} kcal/mol "
        f"(cplx={res.dg_cplx_kcal:+.2f}+/-{res.dg_cplx_se_kcal:.2f}, solv={res.dg_solv_kcal:+.2f}+/-{res.dg_solv_se_kcal:.2f}) | "
        f"O(c={res.min_overlap_cplx:.3f}, s={res.min_overlap_solv:.3f}) | P9_max|Q|={res.max_abs_box_charge_e:.2e} | {res.seconds_total:.0f}s",
        flush=True,
    )

# Triangle Cycle Closure (E1 + E3 - E2)
cyc = results["E1_27_to_11"]["ddg_bind_kcal"] + results["E3_11_to_35"]["ddg_bind_kcal"] - results["E2_27_to_35"]["ddg_bind_kcal"]
print(f"\n=== RBFE PILOT DIAGNOSTICS ===")
print(f"Triangle Cycle Closure (E1 + E3 - E2) = {cyc:+.3f} kcal/mol")
print(f"Enantiomer Parity |dG_solv(A_001->A_010)| = {abs(results['E4_01_to_10_RS']['dg_solv_kcal']):.3f} kcal/mol (ddG_bind={results['E4_01_to_10_RS']['ddg_bind_kcal']:+.2f})")
print(f"Charge Bridge A_027(+2)->A_029(+1): ddG={results['E5_27_to_29_Q']['ddg_bind_kcal']:+.2f} +/- {results['E5_27_to_29_Q']['ddg_bind_se_kcal']:.2f} | O(c={results['E5_27_to_29_Q']['min_overlap_cplx']:.3f}, s={results['E5_27_to_29_Q']['min_overlap_solv']:.3f})")
