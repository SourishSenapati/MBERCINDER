"""
DirectML-Accelerated Neural Delta-ML Predictor on Public Flavivirus NS2B-NS3 SAR.

Runs in `.venv_accel` using `onnxruntime-directml` (`DmlExecutionProvider`, targeting
the AMD Radeon 880M / DirectML accelerator) with PyTorch training + ONNX export.
Strictly uses ONLY curated public ChEMBL Flavivirus assays (Proprietary Data: No)
with InChIKey zero-overlap verification against the 54 blind challenge molecules.

Licenses: PyTorch (BSD-3), ONNX Runtime (MIT), RDKit (BSD-3-Clause), Scikit-Learn (BSD-3).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import kendalltau, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
sys.path.insert(0, str(ROOT / "src"))

from chemistry_pka_stereo import build_compound_ensemble
from campaign_processes import enforce_self_exam_safe_priority


def featurize_flavivirus_ligand(smiles: str, mean_q_ph85: float = None) -> Tuple[np.ndarray, object]:
    """Compute compact 64-dim physicochemical + folded Morgan descriptor vector cleanly without GBDT deps."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fp_1024 = gen.GetFingerprint(mol)
    arr_1024 = np.zeros(1024, dtype=np.float64)
    DataStructs.ConvertToNumpyArray(fp_1024, arr_1024)
    fp_48 = np.array([np.mean(arr_1024[k::48]) for k in range(48)], dtype=np.float64)
    if mean_q_ph85 is None:
        basic_pat = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(N[#6]=[O,N,S]);!$(N[#16,#15]=O);!$(N[a]);!$(N=*);!$([N+])]")
        guan_pat = Chem.MolFromSmarts("[NX3][CX3](=[NX3,NX2+])[NX3]")
        mean_q_ph85 = float(len(mol.GetSubstructMatches(basic_pat)) + len(mol.GetSubstructMatches(guan_pat)))
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    physchem = np.array(
        [
            Descriptors.MolWt(mol) / 400.0,
            Crippen.MolLogP(mol),
            Descriptors.TPSA(mol) / 100.0,
            float(rdMolDescriptors.CalcNumHBD(mol)),
            float(rdMolDescriptors.CalcNumHBA(mol)),
            float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
            rdMolDescriptors.CalcFractionCSP3(mol),
            Descriptors.BalabanJ(mol) if mol.GetNumBonds() > 0 else 0.0,
            Descriptors.BertzCT(mol) / 800.0,
            float(atoms.count("F")),
            float(atoms.count("Cl")),
            float(atoms.count("N")),
            float(mol.GetNumHeavyAtoms()) / 30.0,
            float(mean_q_ph85),
        ],
        dtype=np.float64,
    )
    return np.concatenate([physchem, fp_48]), fp_1024


class ResidualSARNet(nn.Module):
    def __init__(self, in_dim: int = 64, hidden: int = 128):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.LayerNorm(hidden))
        self.block1 = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + 0.5 * self.block1(h)
        return self.head(h).squeeze(-1)


def load_public_chembl(chembl_csv: Path, test_smiles: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[object], List[str]]:
    raw_df = pd.read_csv(chembl_csv)
    df = raw_df[(raw_df["assay_type"] == "B") & (raw_df["pchembl_value"] > 4.05)].dropna(
        subset=["canonical_smiles", "pchembl_value"]
    ).copy()

    iks, smis, denv2 = [], [], []
    for _, row in df.iterrows():
        m = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if m is None or m.GetNumHeavyAtoms() < 12 or m.GetNumHeavyAtoms() > 65:
            iks.append(None)
            smis.append(None)
            denv2.append(False)
            continue
        iks.append(Chem.MolToInchiKey(m))
        smis.append(Chem.MolToSmiles(m, isomericSmiles=True))
        denv2.append(row["target_chembl_id"] in ("CHEMBL5980", "CHEMBL3308998"))
    df["inchikey"] = iks
    df["clean_smiles"] = smis
    df["is_denv2"] = denv2
    df = df.dropna(subset=["inchikey"]).copy()
    df["dg_kcal"] = -1.364 * df["pchembl_value"]

    curated = df.groupby("inchikey", as_index=False).agg(
        clean_smiles=("clean_smiles", "first"),
        dg_kcal=("dg_kcal", "median"),
        is_denv2=("is_denv2", "any"),
    )
    test_iks = {Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in test_smiles}
    assert not set(curated["inchikey"]).intersection(test_iks), "Test InChIKey found in public train set!"

    X_list, fps, scafs = [], [], []
    for smi in curated["clean_smiles"]:
        feat, fp = featurize_flavivirus_ligand(smi)
        X_list.append(feat)
        fps.append(fp)
        scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smi)) or smi)

    X = np.vstack(X_list).astype(np.float32)
    y = curated["dg_kcal"].to_numpy(dtype=np.float32)
    w = np.where(curated["is_denv2"].to_numpy(), 2.0, 1.0).astype(np.float32)
    return X, y, w, np.asarray(scafs), fps, curated["inchikey"].astype(str).tolist()


def _train_single_mlp(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, seed: int, epochs: int = 200) -> ResidualSARNet:
    torch.manual_seed(seed)
    model = ResidualSARNet(in_dim=X_tr.shape[1], hidden=128)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr)
    wt = torch.from_numpy(w_tr)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(xt)
        loss = torch.mean(wt * (pred - yt) ** 2)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def export_test_features(chembl_csv: Path, blinded_csv: Path, output_path: Path) -> dict:
    """Rebuild the exact standardized blind-set matrix used by the saved ONNX ensemble."""
    blinded = pd.read_csv(blinded_csv)
    ensembles = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in blinded.iterrows()]
    X, _, _, _, _, _ = load_public_chembl(chembl_csv, [e.raw_cxsmiles for e in ensembles])
    scaler = StandardScaler().fit(X)

    test_features = []
    for e in ensembles:
        q_mean = sum(m.aq_boltzmann_weight * m.net_charge for m in e.microstates)
        feat, _ = featurize_flavivirus_ligand(e.raw_cxsmiles, mean_q_ph85=q_mean)
        test_features.append(feat)
    X_test_std = scaler.transform(np.vstack(test_features)).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, X_test_std)
    return {"n_compounds": int(X_test_std.shape[0]), "n_features": int(X_test_std.shape[1]), "features_path": str(output_path)}


def train_and_run_directml(chembl_csv: Path, blinded_csv: Path, out_dir: Path) -> dict:
    enforce_self_exam_safe_priority(reserved_ui_cores=4)
    out_dir.mkdir(parents=True, exist_ok=True)
    blinded = pd.read_csv(blinded_csv)
    ensembles = [build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"]) for _, r in blinded.iterrows()]

    X, y, w, scafs, fps_train, inchikeys = load_public_chembl(chembl_csv, [e.raw_cxsmiles for e in ensembles])

    # 5-fold GroupKFold CV (3 seeds per fold for low-variance OOF estimates)
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros_like(y, dtype=np.float64)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=scafs)):
        sc = StandardScaler().fit(X[tr])
        xtr_s = sc.transform(X[tr]).astype(np.float32)
        xva_s = sc.transform(X[va]).astype(np.float32)
        fold_preds = []
        for s_off in range(3):
            net = _train_single_mlp(xtr_s, y[tr], w[tr], seed=100 + fold * 17 + s_off, epochs=180)
            with torch.no_grad():
                fold_preds.append(net(torch.from_numpy(xva_s)).numpy().astype(np.float64))
        oof[va] = np.mean(fold_preds, axis=0)
    cv_tau = float(kendalltau(y, oof)[0])
    cv_rho = float(spearmanr(y, oof)[0])
    cv_mae = float(np.mean(np.abs(y - oof)))
    (out_dir / "dml_public_sar_oof.json").write_text(
        json.dumps({ik: round(float(val), 5) for ik, val in zip(inchikeys, oof)}, indent=2),
        encoding="utf-8",
    )

    # Train 15-seed production ensemble on full ChEMBL + export multi-head ONNX model
    scaler = StandardScaler().fit(X)
    X_std = scaler.transform(X).astype(np.float32)
    nets = [_train_single_mlp(X_std, y, w, seed=2027 + s, epochs=200) for s in range(15)]

    class EnsembleONNX(nn.Module):
        def __init__(self, models: List[ResidualSARNet]):
            super().__init__()
            self.models = nn.ModuleList(models)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.stack([m(x) for m in self.models], dim=1)  # (N, 15)

    ens_net = EnsembleONNX(nets).eval()
    onnx_path = out_dir / "delta_ml_public.onnx"
    dummy = torch.zeros((4, X_std.shape[1]), dtype=torch.float32)
    torch.onnx.export(
        ens_net,
        dummy,
        str(onnx_path),
        input_names=["features"],
        output_names=["preds_15seed"],
        dynamic_axes={"features": {0: "batch"}, "preds_15seed": {0: "batch"}},
        opset_version=17,
    )

    # Inference on Ryzen AI NPU (VitisAI EP) if installed, else AMD Radeon 880M DirectML device_id=1
    avail = ort.get_available_providers()
    sess = None
    dml_dev_used = None
    if "VitisAIExecutionProvider" in avail:
        try:
            sess = ort.InferenceSession(str(onnx_path), providers=["VitisAIExecutionProvider", "CPUExecutionProvider"])
        except Exception:
            sess = None
    if sess is None and "DmlExecutionProvider" in avail:
        for dev_id in (1, 0):
            try:
                cand_sess = ort.InferenceSession(
                    str(onnx_path),
                    providers=[("DmlExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"],
                )
                if "DmlExecutionProvider" in cand_sess.get_providers():
                    sess = cand_sess
                    dml_dev_used = dev_id
                    break
            except Exception:
                pass
    if sess is None:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    active_ep = sess.get_providers()[0]

    X_test_list, max_tanis = [], []
    for e in ensembles:
        q_mean = sum(m.aq_boltzmann_weight * m.net_charge for m in e.microstates)
        feat, fp = featurize_flavivirus_ligand(e.raw_cxsmiles, mean_q_ph85=q_mean)
        X_test_list.append(feat)
        sims = DataStructs.BulkTanimotoSimilarity(fp, fps_train)
        max_tanis.append(float(max(sims)) if sims else 0.0)
    X_test_std = scaler.transform(np.vstack(X_test_list)).astype(np.float32)

    t0 = time.perf_counter()
    for _ in range(10):
        preds_15 = sess.run(["preds_15seed"], {"features": X_test_std})[0]
    ms_per_batch = (time.perf_counter() - t0) * 100.0

    pred_mean = np.mean(preds_15, axis=1)
    pred_std = np.std(preds_15, axis=1)
    rows = []
    for i, e in enumerate(ensembles):
        rows.append({
            "Molecule_Name": e.compound_id,
            "dml_mlp_dg_kcal": round(float(pred_mean[i]), 4),
            "dml_mlp_std_kcal": round(float(pred_std[i]), 4),
            "max_chembl_tanimoto": round(max_tanis[i], 4),
        })
    (out_dir / "dml_public_sar_preds.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    summary = {
        "n_public_compounds": int(len(y)),
        "execution_provider": active_ep,
        "dml_device_id": dml_dev_used,
        "available_providers": avail,
        "onnx_model": str(onnx_path),
        "batch_54_infer_ms": round(ms_per_batch, 3),
        "scaffold_5fold_cv_tau": round(cv_tau, 4),
        "scaffold_5fold_cv_rho": round(cv_rho, 4),
        "scaffold_5fold_cv_mae_kcal": round(cv_mae, 4),
    }
    (out_dir / "dml_public_sar_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chembl-csv", default=str(ROOT / "data" / "chembl_flavivirus_ns2b_ns3_clean.csv"))
    ap.add_argument("--blinded-csv", default=str(ROOT / "data" / "datasets" / "alchemistry-2027-challenge_TEST_BLINDED.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--export-test-features", default="", help="Export standardized blind-set features without retraining.")
    args = ap.parse_args()
    if args.export_test_features:
        out = export_test_features(Path(args.chembl_csv), Path(args.blinded_csv), Path(args.export_test_features))
    else:
        out = train_and_run_directml(Path(args.chembl_csv), Path(args.blinded_csv), Path(args.out_dir))
    print(json.dumps(out, indent=2))
