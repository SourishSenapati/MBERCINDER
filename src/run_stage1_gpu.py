"""Stage 1: run every microstate of all 54 compounds on the GPU, resumable.

Per microstate: generate crystal-core-constrained poses, then run REPLICATES
independent CUDA OpenMM flexible-pocket evaluations. Results are cached as JSON
so the run can be stopped and resumed. Relaxed ligand coordinates are stored as
PDB text (residue LIG) for the optional poses archive.
"""
import json, os, sys, time, traceback
sys.path.insert(0, r"d:\CompeteEnginner\Alchemistry_2027\src")
import numpy as np
import pandas as pd
from rdkit import Chem
from chemistry_pka_stereo import build_compound_ensemble
from pose_and_strain_engine import load_reference_crystal_ligand_a027, load_pocket_environment, generate_poses_for_microstate
from openmm_cuda_alchemical_engine import CUDAOpenMMBindingEngine

ROOT = r"d:\CompeteEnginner\Alchemistry_2027"
D = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results", "micro")
os.makedirs(OUT, exist_ok=True)

REPLICATES = int(os.environ.get("REPLICATES", 3))
MD_STEPS = int(os.environ.get("MD_STEPS", 3000))
SNAPS = int(os.environ.get("SNAPS", 12))
CONFS = int(os.environ.get("CONFS", 12))

df = pd.read_csv(os.path.join(D, "datasets", "alchemistry-2027-challenge_TEST_BLINDED.csv"))
ens = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in df.iterrows()]
ref = load_reference_crystal_ligand_a027(os.path.join(D, "datasets", "alchemistry-2027-challenge_reference_complex.pdb"), ens[26].raw_cxsmiles)
assert ens[26].compound_id == "A_027"
prot = os.path.join(D, "receptor_repaired_loop_pH85.pdb")
env = load_pocket_environment(prot, ref)
eng = CUDAOpenMMBindingEngine(prot, ref)


def lig_pdb(mol):
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        ri = Chem.AtomPDBResidueInfo()
        ri.SetResidueName("LIG"); ri.SetChainId("L"); ri.SetResidueNumber(201)
        ri.SetName(f"{a.GetSymbol():>2}{a.GetIdx()+1:<2}"[:4]); ri.SetIsHeteroAtom(True)
        a.SetMonomerInfo(ri)
    return Chem.MolToPDBBlock(m)


todo = [(e, m) for e in ens for m in e.microstates]
print(f"{len(todo)} microstates, replicates={REPLICATES}, md_steps={MD_STEPS}, snaps={SNAPS}", flush=True)
t_all = time.perf_counter()
for k, (e, ms) in enumerate(todo, 1):
    fn = os.path.join(OUT, f"{ms.microstate_id}.json")
    if os.path.exists(fn):
        continue
    t0 = time.perf_counter()
    try:
        poses = generate_poses_for_microstate(ms, ref, env, n_confs_per_orient=CONFS, max_poses_keep=2)
        reps = []
        for r in range(REPLICATES):
            res = eng.evaluate_microstate_poses(ms, poses, ref, md_steps_complex=MD_STEPS, n_snapshots=SNAPS)
            reps.append(res)
        best = min(reps, key=lambda x: x.dg_intrinsic_kcal)
        rec = {
            "compound_id": ms.compound_id, "microstate_id": ms.microstate_id,
            "enantiomer": ms.enantiomer_label, "net_charge": ms.net_charge,
            "dg_reps": [x.dg_intrinsic_kcal for x in reps],
            "se_within": [x.dg_intrinsic_se_kcal for x in reps],
            "vdw": float(np.mean([x.de_vdw_kcal for x in reps])),
            "elec": float(np.mean([x.de_elec_gbn2_kcal for x in reps])),
            "sasa": float(np.mean([x.dg_sasa_kcal for x in reps])),
            "hbond": float(np.mean([x.dg_hbond_dir_kcal for x in reps])),
            "strain": float(np.mean([x.de_strain_aq_kcal for x in reps])),
            "tds": float(np.mean([x.tds_conf_kcal for x in reps])),
            "core_rmsd_post_md": best.core_rmsd_post_md_a,
            "orientation": best.best_orientation_idx,
            "lig_pdb": lig_pdb(best.relaxed_lig_mol),
            "seconds": time.perf_counter() - t0,
        }
        json.dump(rec, open(fn, "w"))
        print(f"[{k}/{len(todo)}] {ms.microstate_id} dG={np.mean(rec['dg_reps']):.2f} +/-{np.std(rec['dg_reps']):.2f} {rec['seconds']:.0f}s  elapsed {(time.perf_counter()-t_all)/60:.1f} min", flush=True)
    except Exception:
        print(f"[{k}/{len(todo)}] FAILED {ms.microstate_id}", flush=True)
        traceback.print_exc()
print("STAGE1 DONE", (time.perf_counter() - t_all) / 3600, "h", flush=True)
