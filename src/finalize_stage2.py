"""Stage 2: combine cached GPU results into submission files and validate.

Outputs (results/):
  submission_physics_hybrid.csv   physics endpoint score + gated public-SAR ML (submit this)
  submission_physics_only.csv     physics endpoint score alone (backup for a later 48 h slot)
  predicted_poses_54.zip          one PDB per compound, residue LIG
  public_sar_cv.json              scaffold-grouped CV on public ChEMBL flavivirus data
  run_summary.json                everything needed for the method boxes

Calibration (an ASSUMPTION, no labels were used or available): the raw physics scores
are z-scored over the 54 compounds and mapped to mean PRIOR_MEAN, sd PRIOR_SD kcal/mol.
This preserves ranks exactly; absolute accuracy is not claimed.
"""
import glob, json, math, os, sys, zipfile
sys.path.insert(0, r"d:\CompeteEnginner\Alchemistry_2027\src")
import numpy as np
import pandas as pd
from chemistry_pka_stereo import build_compound_ensemble, combine_microstate_free_energies
import formal_invariants as fi
from hybrid_delta_ml_engine import train_and_benchmark_public_flavivirus_models

ROOT = r"d:\CompeteEnginner\Alchemistry_2027"
D = os.path.join(ROOT, "data")
R = os.path.join(ROOT, "results")
PRIOR_MEAN, PRIOR_SD = -8.0, 0.9   # assumption: series spans >= 2.4 log units (~3.3 kcal/mol), tight tail of public range
ABS_UNC_FLOOR = 1.0

blinded = pd.read_csv(os.path.join(D, "datasets", "alchemistry-2027-challenge_TEST_BLINDED.csv"))
ens = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in blinded.iterrows()]
micro = {}
for f in glob.glob(os.path.join(R, "micro", "*.json")):
    j = json.load(open(f)); micro[j["microstate_id"]] = j
missing = [m.microstate_id for e in ens for m in e.microstates if m.microstate_id not in micro]
if missing:
    sys.exit(f"{len(missing)} microstates not computed yet, e.g. {missing[:3]}")

raw, raw_se, rows = {}, {}, []
for e in ens:
    dgi = [float(np.mean(micro[m.microstate_id]["dg_reps"])) for m in e.microstates]
    dg, contrib = combine_microstate_free_energies(e.microstates, dgi)
    raw[e.compound_id] = dg
    top = max(contrib, key=contrib.get)
    spread = [np.std(micro[m.microstate_id]["dg_reps"], ddof=1) for m in e.microstates]
    raw_se[e.compound_id] = float(np.sqrt(np.mean(np.square(spread))))
    mm = micro[top]
    rows.append(dict(compound_id=e.compound_id, dg_raw=dg, top_state=top, top_weight=contrib[top],
                     dg_sasa_kcal=mm["sasa"], dg_hbond_dir_kcal=mm["hbond"], vdw=mm["vdw"], elec=mm["elec"],
                     core_rmsd=mm["core_rmsd_post_md"], rep_sd=raw_se[e.compound_id]))
feat = pd.DataFrame(rows)
feat.to_csv(os.path.join(R, "physics_features.csv"), index=False)

v = np.array([raw[e.compound_id] for e in ens])
z = (v - v.mean()) / v.std()
phys = {e.compound_id: (PRIOR_MEAN + PRIOR_SD * z[i], math.sqrt(ABS_UNC_FLOOR**2 + (PRIOR_SD * raw_se[e.compound_id] / v.std())**2))
        for i, e in enumerate(ens)}

hyb, cv = train_and_benchmark_public_flavivirus_models(os.path.join(D, "chembl_flavivirus_ns2b_ns3_clean.csv"), ens, phys, feat)
json.dump(cv, open(os.path.join(R, "public_sar_cv.json"), "w"), indent=2)


def write(d, name):
    sub = blinded[["Molecule_Name", "CXSMILES (CDD Compatible)"]].copy()
    sub["denv2_ns2b_ns3_potency_predicted"] = [round(d[n][0], 4) for n in sub.Molecule_Name]
    sub["denv2_ns2b_ns3_potency_predicted_uncertainty"] = [round(d[n][1], 4) for n in sub.Molecule_Name]
    errs = fi.check_P7(sub, blinded)
    sub.to_csv(os.path.join(R, name), index=False)
    return errs


e1 = write(phys, "submission_physics_only.csv")
e2 = write(hyb, "submission_physics_hybrid.csv")

# poses archive: protein + best-contributing microstate ligand
prot_lines = [l for l in open(os.path.join(D, "receptor_repaired_loop_pH85.pdb")) if l.startswith(("ATOM", "TER"))]
with zipfile.ZipFile(os.path.join(R, "predicted_poses_54.zip"), "w", zipfile.ZIP_DEFLATED) as zf:
    for r in rows:
        lig = [l for l in micro[r["top_state"]]["lig_pdb"].splitlines() if l.startswith(("HETATM", "ATOM", "CONECT"))]
        zf.writestr(f"{r['compound_id']}.pdb", "".join(prot_lines) + "\n".join(lig) + "\nEND\n")

from scipy.stats import kendalltau, spearmanr
tau_ph, _ = kendalltau([phys[n][0] for n in blinded.Molecule_Name], [hyb[n][0] for n in blinded.Molecule_Name])
summary = dict(
    invariants=fi.run_all(ens), validation_errors_physics=e1, validation_errors_hybrid=e2,
    n_microstates=len(micro), gpu_seconds=sum(m["seconds"] for m in micro.values()),
    tau_between_physics_and_hybrid=float(tau_ph),
    prior_assumption=dict(mean=PRIOR_MEAN, sd=PRIOR_SD),
    median_core_rmsd_post_md=float(np.median(feat.core_rmsd)),
    pred_range_hybrid=[min(v[0] for v in hyb.values()), max(v[0] for v in hyb.values())],
)
json.dump(summary, open(os.path.join(R, "run_summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2)); print(json.dumps(cv["scaffold_grouped_5fold_cv"], indent=1))
