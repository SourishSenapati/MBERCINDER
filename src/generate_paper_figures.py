"""Generate publication-grade telemetry, gate-audit, and concordance figures for PAPER.md."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
RES_DIR = ROOT / "results"


def make_fig4_orchestration_diagnostics() -> Path:
    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    wave_specs = [
        ("rbfe_edges", "H1 Forward\n(90)"),
        ("rbfe_wave2_reverse", "H1 Reverse\n(104)"),
        ("rbfe_induced_q2", "Induced q+2\n(14)"),
        ("rbfe_bridge_closures", "Bridge Closures\n(10)"),
        ("rbfe_edges_rep2", "CPU H1 Rep2\n(3)"),
        ("rbfe_wave3_ff19sb_opc", "H2 ff19SB+OPC\n(155)"),
        ("rbfe_hrex_rest2", "520K HREX+REST2\n(94)"),
    ]

    wave_labels, wave_runs, wave_hours = [], [], []
    all_ses, hrex_acc = [], []
    for dirname, label in wave_specs:
        files = list((RES_DIR / dirname).glob("*.json"))
        sec_sum = 0.0
        for f in files:
            rec = json.loads(f.read_text(encoding="utf-8"))
            sec_sum += float(rec.get("seconds_total", 0.0) or 0.0)
            all_ses.append(float(rec.get("ddg_bind_se_kcal", 0.0) or 0.0))
            if dirname == "rbfe_hrex_rest2" and rec.get("hrex_mean_accept") is not None:
                hrex_acc.append(float(rec["hrex_mean_accept"]))
        wave_labels.append(label)
        wave_runs.append(len(files))
        wave_hours.append(sec_sum / 3600.0)

    aim_data = json.loads((RES_DIR / "nnp_aimnet2_corrections.json").read_text(encoding="utf-8"))["microstates"]
    ess_cplx = np.array([float(v["ess_cplx"]) for v in aim_data.values()])
    ess_pol = np.array([float(v["ess_pol"]) for v in aim_data.values()])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=240)

    # Panel A: Wave breakdown (wall hours + runs)
    y = np.arange(len(wave_labels))
    bar_colors = ["#1b6ca8", "#2b8cbe", "#74a9cf", "#a6bddb", "#41ab5d", "#d95f02", "#756bb1"]
    bars = ax1.barh(y, wave_hours, color=bar_colors, alpha=0.9, edgecolor="#222222", linewidth=0.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(wave_labels, fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Cumulative Simulation Wall Time (hours)")
    ax1.set_title("Multi-Wave Compute Breakdown (470 Runs, 265.34 h Raw / 262.59 GPU-h Merged)")
    ax1.set_xlim(0, max(wave_hours) * 1.24)
    for bar, hrs, rcount in zip(bars, wave_hours, wave_runs):
        ax1.text(
            hrs + 2.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{hrs:.1f} h ({rcount})",
            va="center",
            fontsize=7.8,
            color="#222222",
        )

    # Inset: HREX exchange acceptance across 94 HREX+REST2 runs (placed in clean upper-right gap)
    ins = ax1.inset_axes([0.52, 0.50, 0.45, 0.38])
    ins.hist(hrex_acc, bins=12, color="#756bb1", edgecolor="white", alpha=0.9)
    ins.axvline(float(np.median(hrex_acc)), color="#111111", linestyle="--", linewidth=1.0)
    ins.set_title(f"520K HREX Accept (med={np.median(hrex_acc):.3f})", fontsize=7.5, pad=2)
    ins.tick_params(labelsize=6.8)
    ins.set_yticks([])

    # Panel B: ECDF of 470 edge SEs vs AIMNet2 Kish ESS Gate inset
    se_sorted = np.sort(np.array(all_ses))
    ecdf = np.arange(1, len(se_sorted) + 1) / len(se_sorted)
    ax2.plot(se_sorted, ecdf, color="#1b6ca8", linewidth=2.0, label=f"470 Raw Edge SEs (med={np.median(se_sorted):.3f})")
    ax2.axvline(np.median(se_sorted), color="#1b6ca8", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.fill_between(se_sorted, 0, ecdf, color="#1b6ca8", alpha=0.10)
    ax2.set_xlabel("Per-Run MBAR Uncertainty dG SE (kcal/mol)")
    ax2.set_ylabel("Empirical CDF (Fraction of 470 Runs)")
    ax2.set_title("MBAR Edge Uncertainty ECDF & AIMNet2 Kish ESS Rejection Audit")
    ax2.set_xlim(0, 2.55)
    ax2.set_ylim(0, 1.03)
    ax2.legend(loc="lower right", frameon=False, fontsize=8)

    ins2 = ax2.inset_axes([0.46, 0.22, 0.50, 0.44])
    ins2.hist(ess_cplx, bins=10, color="#d95f02", alpha=0.8, label="Complex ESS")
    ins2.hist(ess_pol, bins=10, color="#2b8cbe", alpha=0.65, label="Pol ESS")
    ins2.axvline(15.0, color="#b2182b", linestyle="--", linewidth=1.3, label="Gate >= 15")
    ins2.set_title("AIMNet2 End-State Gate: 0/67 Accepted", fontsize=7.5, pad=2)
    ins2.set_xlabel("Kish ESS", fontsize=7)
    ins2.tick_params(labelsize=6.8)
    ins2.legend(fontsize=6.5, frameon=False, loc="upper center")

    out_path = RES_DIR / "fig4_orchestration_and_diagnostics.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def make_fig5_chiral_pose_and_concordance() -> Path:
    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    rel = pd.read_csv(RES_DIR / "submission_rbfe_relative_cuda.csv")
    hyb = pd.read_csv(RES_DIR / "submission_rbfe_hybrid_qsar.csv")
    dp = json.loads((RES_DIR / "dual_pose_audit.json").read_text(encoding="utf-8"))["per_compound_corrections"]

    merged = rel.merge(hyb, on=["Molecule_Name", "CXSMILES (CDD Compatible)"], suffixes=("_rel", "_hyb"))
    x = merged["denv2_ns2b_ns3_potency_predicted_rel"].to_numpy()
    xe = merged["denv2_ns2b_ns3_potency_predicted_uncertainty_rel"].to_numpy()
    y = merged["denv2_ns2b_ns3_potency_predicted_hyb"].to_numpy()
    ye = merged["denv2_ns2b_ns3_potency_predicted_uncertainty_hyb"].to_numpy()

    dp_items = sorted(dp.items(), key=lambda kv: kv[1]["dg_boltzmann_flip_corr_kcal"])
    dp_vals = [kv[1]["dg_boltzmann_flip_corr_kcal"] for kv in dp_items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=240)

    # Panel A: Dual-Pose Boltzmann shift spectrum across all 35 audited ligands + chiral inset
    idx = np.arange(len(dp_items))
    cols = ["#b2182b" if kv[0] == "A_048" else "#2b5c8f" for kv in dp_items]
    ax1.bar(idx, dp_vals, color=cols, alpha=0.88, width=0.8)
    ax1.axhline(0.0, color="#111111", linewidth=0.8)
    ax1.annotate(
        "A_048: -1.4517 kcal/mol\n(91.37% pose 1)",
        xy=(0, dp_vals[0]),
        xytext=(2.0, -1.25),
        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.1),
        fontsize=7.8,
        fontweight="bold",
        color="#b2182b",
    )
    ax1.set_xticks(idx[::5])
    ax1.set_xticklabels([dp_items[i][0] for i in idx[::5]], rotation=30, fontsize=7.5)
    ax1.set_ylabel("Dual-Pose Boltzmann Correction dG_flip (kcal/mol)")
    ax1.set_title("Dual 0/180-deg Anilide Audit (35 Ligands) & Enantiomer Pocket Selectivity")

    # Inset: R vs S pocket discrimination (cleanly offset to right)
    rel_map = rel.set_index("Molecule_Name")["denv2_ns2b_ns3_potency_predicted"]
    ins = ax1.inset_axes([0.54, 0.14, 0.43, 0.41])
    labels_ch = ["A_001 (R)", "A_010 (S)", "A_017 (R)", "A_038 (S)"]
    vals_ch = [float(rel_map[k.split()[0]]) for k in labels_ch]
    ch_cols = ["#1b6ca8", "#d95f02", "#1b6ca8", "#d95f02"]
    ins.bar(np.arange(4), vals_ch, color=ch_cols, alpha=0.88)
    ins.set_xticks(np.arange(4))
    ins.set_xticklabels(labels_ch, fontsize=6.5, rotation=15)
    ins.set_ylabel("dG_bind", fontsize=7)
    ins.set_title("Chiral Pairs (Solvent |dG|=0.000)", fontsize=7.2, pad=2)
    ins.tick_params(labelsize=6.5)

    # Panel B: Pure Explicit RBFE vs. Similarity-Gated Hybrid Consensus
    lo = min(x.min(), y.min()) - 0.8
    hi = max(x.max(), y.max()) + 0.8
    ax2.plot([lo, hi], [lo, hi], color="#333333", linestyle="--", linewidth=1.0, label="y = x (Identity)")
    ax2.errorbar(x, y, xerr=xe, yerr=ye, fmt="none", ecolor="#999999", elinewidth=0.65, alpha=0.55, zorder=1)
    ax2.scatter(x, y, c="#1b6ca8", s=28, edgecolors="white", linewidths=0.5, zorder=3, label="N = 54 Blind Compounds")
    label_offsets = {
        "A_027": (5, -10),
        "A_035": (-32, 8),
        "A_053": (6, -6),
        "A_048": (6, -8),
        "A_010": (-34, 7),
        "A_012": (-8, -14),
    }
    for cid, xyoff in label_offsets.items():
        row = merged[merged["Molecule_Name"] == cid].iloc[0]
        ax2.annotate(
            cid,
            xy=(row["denv2_ns2b_ns3_potency_predicted_rel"], row["denv2_ns2b_ns3_potency_predicted_hyb"]),
            xytext=xyoff,
            textcoords="offset points",
            fontsize=7.3,
            color="#0e2f44",
        )
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_xlabel("Track 1: Pure Explicit RBFE Prediction (kcal/mol)")
    ax2.set_ylabel("Track 2: Hybrid Consensus Prediction (kcal/mol)")
    ax2.set_title("Pure Physics vs. Similarity-Gated Hybrid (tau = 0.9930, rho = 0.9996)")
    ax2.legend(loc="upper left", frameon=False, fontsize=8)

    out_path = RES_DIR / "fig5_chiral_pose_and_concordance.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p4 = make_fig4_orchestration_diagnostics()
    p5 = make_fig5_chiral_pose_and_concordance()
    print("Generated:", p4)
    print("Generated:", p5)
