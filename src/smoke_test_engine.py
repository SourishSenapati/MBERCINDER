import os, sys, time, traceback
sys.path.insert(0, r"d:\CompeteEnginner\Alchemistry_2027\src")
import pandas as pd
from chemistry_pka_stereo import build_compound_ensemble
from pose_and_strain_engine import load_reference_crystal_ligand_a027, load_pocket_environment, generate_poses_for_microstate
from openmm_cuda_alchemical_engine import CUDAOpenMMBindingEngine

D = r"d:\CompeteEnginner\Alchemistry_2027\data"
df = pd.read_csv(os.path.join(D, "datasets", "alchemistry-2027-challenge_TEST_BLINDED.csv"))
ens = {r["Molecule_Name"]: build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in df.iterrows()}
ref = load_reference_crystal_ligand_a027(os.path.join(D, "datasets", "alchemistry-2027-challenge_reference_complex.pdb"), ens["A_027"].raw_cxsmiles)
prot = os.path.join(D, "receptor_repaired_loop_pH85.pdb")
env = load_pocket_environment(prot, ref)
t0 = time.perf_counter()
eng = CUDAOpenMMBindingEngine(prot, ref)
print("engine init s:", round(time.perf_counter() - t0, 1), "platform:", eng.platform.getName())
for cid in ["A_027", "A_050"]:
    ms = max(ens[cid].microstates, key=lambda m: m.aq_boltzmann_weight)
    poses = generate_poses_for_microstate(ms, ref, env, n_confs_per_orient=6, max_poses_keep=2)
    t1 = time.perf_counter()
    try:
        r = eng.evaluate_microstate_poses(ms, poses, ref, md_steps_complex=300, n_snapshots=3)
        print(cid, "dG_int", round(r.dg_intrinsic_kcal, 2), "vdw", round(r.de_vdw_kcal, 1), "elec", round(r.de_elec_gbn2_kcal, 1),
              "sasa", round(r.dg_sasa_kcal, 2), "hb", round(r.dg_hbond_dir_kcal, 2), "rmsd", r.core_rmsd_post_md_a, "s:", round(time.perf_counter() - t1, 1))
    except Exception:
        traceback.print_exc()
