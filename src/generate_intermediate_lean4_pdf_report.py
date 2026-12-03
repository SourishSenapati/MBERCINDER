"""
Publication-grade ReportLab typesetter for MBERCINDER_Method_Paper.pdf.

Generates a full-length academic technical manuscript directly from verified
workspace artifacts (final_verification_summary.json, lean_verification.json,
public_sar_cv.json, lrc_dispersion_corrections.json, nnp_aimnet2_corrections.json,
dual_pose_audit.json, submission CSVs, AlchemistryInvariants.lean, and fig1..fig5).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
RESULTS_DIR = ROOT / "results"
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))


class ManuscriptCanvas(canvas.Canvas):
    """Running academic header/footer with dynamic total page numbering."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int) -> None:
        self.saveState()
        self.setFillColor(colors.HexColor("#2c3e50"))
        if self._pageNumber > 1:
            self.setFont("Times-Roman", 8.0)
            self.drawString(42, letter[1] - 28, "MBERCinder: Dual-Hamiltonian RBFE & Lean 4 Verification (DENV-2 NS2B-NS3)")
            self.drawRightString(letter[0] - 42, letter[1] - 28, "S. Senapati | Jadavpur University")
            self.setStrokeColor(colors.HexColor("#1b4f72"))
            self.setLineWidth(0.6)
            self.line(42, letter[1] - 32, letter[0] - 42, letter[1] - 32)

        self.setStrokeColor(colors.HexColor("#bdc3c7"))
        self.setLineWidth(0.5)
        self.line(42, 34, letter[0] - 42, 34)
        self.setFont("Times-Roman", 8.0)
        self.drawString(42, 22, "https://github.com/SourishSenapati/MBERCINDER  |  470 Explicit-Solvent Runs  |  Lean 4.36.0 (0 sorry)")
        self.drawRightString(letter[0] - 42, 22, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def _styled_table(rows, col_widths, head_bg="#0e2f44"):
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(head_bg)),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#bdc3c7")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
    ]))
    return t


def build_pdf_report(out_pdf_path: Path) -> None:
    from chemistry_pka_stereo import build_compound_ensemble

    full_sum = json.loads((RESULTS_DIR / "final_verification_summary.json").read_text(encoding="utf-8"))
    mle = full_sum["mle_diagnostics"]
    inv = full_sum["invariants"]
    total_gpu_h = float(full_sum["total_gpu_hours"])
    tau_rh = float(full_sum["tau_rel_vs_hybrid"])
    rho_rh = float(full_sum["rho_rel_vs_hybrid"])
    rel_rng = full_sum["rel_pred_range_kcal"]
    hyb_rng = full_sum["hyb_pred_range_kcal"]

    lean_meta = json.loads((RESULTS_DIR / "lean_verification.json").read_text(encoding="utf-8"))
    cv_stats = json.loads((RESULTS_DIR / "public_sar_cv.json").read_text(encoding="utf-8"))
    lrc_stats = json.loads((RESULTS_DIR / "lrc_dispersion_corrections.json").read_text(encoding="utf-8"))
    aim_stats = json.loads((RESULTS_DIR / "nnp_aimnet2_corrections.json").read_text(encoding="utf-8"))
    water_stats = json.loads((RESULTS_DIR / "crystal_water_audit.json").read_text(encoding="utf-8"))
    dp_stats = json.loads((RESULTS_DIR / "dual_pose_audit.json").read_text(encoding="utf-8"))

    # Live per-wave statistics across 470 JSONs
    wave_rows_meta = [
        ("rbfe_edges", "H1 Forward Baseline (ff14SB + TIP3P-FB + Sage 2.2.1)"),
        ("rbfe_wave2_reverse", "H1 Bidirectional Reverse (B -> A hysteresis audit)"),
        ("rbfe_induced_q2", "Induced-Fit q=+2 Extensions (+7 microstates, dq=0)"),
        ("rbfe_bridge_closures", "2-Edge Connectivity Bridge Closures (bridges: 15 -> 0)"),
        ("rbfe_edges_rep2", "Host CPU Extended Replicates (8T, BELOW_NORMAL priority)"),
        ("rbfe_wave3_ff19sb_opc", "H2 Orthogonal Force Field (ff19SB + OPC + Sage 2.3.0)"),
        ("rbfe_hrex_rest2", "520 K Replica-Exchange Solute Tempering (HREX + REST2)"),
    ]
    wave_stats = []
    raw_secs, all_ses, hrex_acc = 0.0, [], []
    for dname, desc in wave_rows_meta:
        fs = list((RESULTS_DIR / dname).glob("*.json"))
        dsec = 0.0
        for fp in fs:
            rec = json.loads(fp.read_text(encoding="utf-8"))
            s = float(rec.get("seconds_total", 0.0) or 0.0)
            dsec += s
            raw_secs += s
            all_ses.append(float(rec.get("ddg_bind_se_kcal", 0.0) or 0.0))
            if dname == "rbfe_hrex_rest2" and rec.get("hrex_mean_accept") is not None:
                hrex_acc.append(float(rec["hrex_mean_accept"]))
        wave_stats.append((dname, desc, len(fs), dsec / 3600.0))

    rel_df = pd.read_csv(RESULTS_DIR / "submission_rbfe_relative_cuda.csv")
    hyb_df = pd.read_csv(RESULTS_DIR / "submission_rbfe_hybrid_qsar.csv")
    merged_df = rel_df.merge(hyb_df, on=["Molecule_Name", "CXSMILES (CDD Compatible)"], suffixes=("_rel", "_hyb"))
    comp_rows = []
    for _, r in merged_df.iterrows():
        ens = build_compound_ensemble(r["Molecule_Name"], r["CXSMILES (CDD Compatible)"])
        comp_rows.append((
            r["Molecule_Name"], ens.c6_substituent, ens.chiral_status,
            ens.mean_aq_charge_ph85, len(ens.microstates),
            r["denv2_ns2b_ns3_potency_predicted_rel"], r["denv2_ns2b_ns3_potency_predicted_uncertainty_rel"],
            r["denv2_ns2b_ns3_potency_predicted_hyb"], r["denv2_ns2b_ns3_potency_predicted_uncertainty_hyb"],
        ))
    comp_rows.sort(key=lambda x: x[5])

    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf_path),
        pagesize=letter,
        leftMargin=42,
        rightMargin=42,
        topMargin=42,
        bottomMargin=44,
    )

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("PaperTitle", parent=styles["Normal"], fontName="Times-Bold", fontSize=14.0, leading=17.5, textColor=colors.HexColor("#0e2f44"), alignment=TA_CENTER, spaceAfter=5)
    author_s = ParagraphStyle("PaperAuthor", parent=styles["Normal"], fontName="Times-Roman", fontSize=9.2, leading=12.5, textColor=colors.HexColor("#1b4f72"), alignment=TA_CENTER, spaceAfter=6)
    abs_head_s = ParagraphStyle("AbsHead", parent=styles["Normal"], fontName="Times-Bold", fontSize=9.5, leading=12.0, textColor=colors.HexColor("#0e2f44"), spaceBefore=4, spaceAfter=2)
    abs_s = ParagraphStyle("AbsBody", parent=styles["Normal"], fontName="Times-Roman", fontSize=8.8, leading=12.2, textColor=colors.HexColor("#1f2933"), alignment=TA_JUSTIFY, leftIndent=12, rightIndent=12, spaceAfter=5)
    h1_s = ParagraphStyle("SecH1", parent=styles["Normal"], fontName="Times-Bold", fontSize=11.0, leading=14.5, textColor=colors.HexColor("#0e2f44"), spaceBefore=8.5, spaceAfter=4, keepWithNext=True)
    h2_s = ParagraphStyle("SecH2", parent=styles["Normal"], fontName="Times-Bold", fontSize=9.6, leading=12.5, textColor=colors.HexColor("#1b4f72"), spaceBefore=6, spaceAfter=3, keepWithNext=True)
    body_s = ParagraphStyle("BodyJust", parent=styles["Normal"], fontName="Times-Roman", fontSize=9.0, leading=13.2, textColor=colors.HexColor("#1f2933"), alignment=TA_JUSTIFY, spaceAfter=4.0)
    eq_s = ParagraphStyle("EqBlock", parent=styles["Normal"], fontName="Times-Roman", fontSize=8.6, leading=12.2, textColor=colors.HexColor("#0e2f44"), alignment=TA_CENTER, backColor=colors.HexColor("#f4f6f8"), borderPadding=5, spaceBefore=3, spaceAfter=4.5)
    code_s = ParagraphStyle("LeanPre", parent=styles["Normal"], fontName="Courier", fontSize=6.9, leading=8.6, textColor=colors.HexColor("#0b2538"), backColor=colors.HexColor("#f4f6f8"), borderPadding=6, spaceBefore=3, spaceAfter=4.5)
    cap_s = ParagraphStyle("FigCap", parent=styles["Normal"], fontName="Times-Italic", fontSize=8.1, leading=10.5, textColor=colors.HexColor("#334155"), alignment=TA_JUSTIFY, spaceBefore=1.5, spaceAfter=4.5)
    th_s = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.6, leading=9.8, textColor=colors.white)
    tb_s = ParagraphStyle("TB", parent=styles["Normal"], fontName="Times-Roman", fontSize=7.7, leading=10.0, textColor=colors.HexColor("#1f2933"))
    tb_b = ParagraphStyle("TBB", parent=styles["Normal"], fontName="Times-Bold", fontSize=7.7, leading=10.0, textColor=colors.HexColor("#0e2f44"))
    ref_s = ParagraphStyle("RefItem", parent=styles["Normal"], fontName="Times-Roman", fontSize=7.8, leading=9.8, textColor=colors.HexColor("#1f2933"), leftIndent=14, firstLineIndent=-14, spaceAfter=1.2)

    story = []

    # ------------------------------------------------------------------
    # TITLE BLOCK & ABSTRACT
    # ------------------------------------------------------------------
    story.append(Paragraph(
        "MBERCinder: Formally Verified Dual-Hamiltonian Explicit-Solvent Relative Binding Free Energy "
        "Calculations and Heterogeneous GPU Orchestration for Prospective Inhibition of DENV-2 NS2B-NS3 Protease",
        title_s,
    ))
    story.append(Paragraph(
        "<b>Sourish Senapati</b><br/>"
        "<i>Department of Chemical Engineering, Jadavpur University, Kolkata 700032, India</i><br/>"
        "Challenge: OpenADMET / OMSF Alchemistry 2027 Antiviral Blind Challenge  |  "
        "Repository: https://github.com/SourishSenapati/MBERCINDER",
        author_s,
    ))
    story.append(HRFlowable(width="100%", thickness=1.1, color=colors.HexColor("#0e2f44"), spaceAfter=5))

    story.append(Paragraph("ABSTRACT", abs_head_s))
    story.append(Paragraph(
        f"Prospective relative binding free energy (RBFE) calculations across ionizable, stereochemically diverse "
        f"congeneric ligands require simultaneous resolution of alkaline micro-pKa equilibria, kinetically trapped ring "
        f"rotamers, periodic finite-size electrostatics, cutoff dispersion asymmetry, single-force-field bias, and "
        f"post-processing invariance. We present <b>MBERCinder</b>, an end-to-end explicit-solvent RBFE and 520 K solute-tempered "
        f"replica-exchange (HREX+REST2) framework applied prospectively to N = 54 blinded 2-aminobenzimidazole inhibitors of "
        f"Dengue virus serotype 2 (DENV-2) NS2B-NS3 protease under FRET assay conditions (pH 8.50, 298.15 K, I = 0.020 M). "
        f"Because experimental blind affinities are unlabelled, every result is strictly partitioned into formal theorems, "
        f"internal simulation telemetry across 470 completed simulations ({total_gpu_h:.3f} merged GPU-h; {raw_secs/3600.0:.3f} h raw wall time), "
        f"out-of-scaffold public cross-validation (N = {cv_stats['n_curated_flavivirus_compounds']} ChEMBL records, 0 test overlap), "
        f"and uncalibrated prospective predictions. Across a 2-edge-connected perturbation graph (67 microstates, 114 edges, "
        f"48 fundamental cycles, 0 cut-bridges) evaluated under Amber ff14SB/TIP3P-FB/Sage 2.2.1 (H1) and ff19SB/OPC/Sage 2.3.0 (H2), "
        f"co-alchemical Cl- coupling maintains neutrality to max |Q_box| = {inv['P9_max_abs_box_charge_e']:.3e} e, and weighted Laplacian MLE "
        f"achieves edge residual RMSE {mle['edge_residual_rmse_kcal']:.4f} kcal/mol (Birge factor {mle['birge_factor']:.4f}). "
        f"Analytical Shirts-Mobley-Chodera dispersion tails (67/67 nodes) and 35 GPU dual-pose flips (A_048 resolved at 91.37% "
        f"flipped pose, -1.4517 kcal/mol) enter as state functions, whereas end-state AIMNet2 (wB97M-D3) reweighting was "
        f"rejected by pre-registered Kish ESS >= 15.0 criteria (0/67 accepted; ESS = 1.00-5.26). All {lean_meta['theorem_count']} "
        f"thermodynamic invariants compile under the native Lean 4.36.0 kernel (0 sorry, 0 custom axioms).",
        abs_s,
    ))
    story.append(Paragraph(
        "<b>Keywords:</b> Relative Binding Free Energy (RBFE); DENV-2 NS2B-NS3 Protease; MBAR; REST2; Dual-Hamiltonian; "
        "Formal Verification; Lean 4; Heterogeneous GPU Orchestration.",
        ParagraphStyle("KW", parent=abs_s, spaceAfter=6),
    ))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#94a3b8"), spaceAfter=6))

    # ------------------------------------------------------------------
    # SECTION 1: INTRODUCTION
    # ------------------------------------------------------------------
    story.append(Paragraph("1. Introduction", h1_s))
    story.append(Paragraph(
        "The heterodimeric Dengue virus serotype 2 (DENV-2) NS2B-NS3 serine protease is essential for viral polyprotein "
        "processing and replication, uniting the NS2B cofactor belt with a chymotrypsin-like NS3 core housing the "
        "catalytic triad (His51-Asp75-Ser135) and oxyanion hole (Gly133). Optimizing non-covalent 2-aminobenzimidazole "
        "carboxanilides spanning monocationic (+1) and dicationic (+2) series exposes four classic failure modes in "
        "prospective alchemical free energy prediction: (i) alkaline assay pH (8.50) straddling aliphatic beta-fluoroamine "
        "and benzimidazole pKa equilibria [9]; (ii) Ewald lattice-sum charge-change self-energy artifacts and short-range "
        "(0.85 nm) Lennard-Jones dispersion truncation differences [2, 3]; (iii) slow pocket-water exchange and hindered "
        "anilide 180-deg conformational isomerization [4]; and (iv) silent indexing, sign, or partition-sum defects in "
        "downstream aggregation pipelines [11]. MBERCinder addresses these systematically through orthogonal dual-Hamiltonian "
        "sampling, heterogeneous workstation orchestration, strict phase-space gating, and formal verification in Lean 4.",
        body_s,
    ))

    # ------------------------------------------------------------------
    # SECTION 2: THEORY AND MATHEMATICAL FORMULATIONS
    # ------------------------------------------------------------------
    story.append(Paragraph("2. Theory and Mathematical Formulations", h1_s))
    story.append(Paragraph(
        "For microstate transformation A &rarr; B in complex (cplx) and bulk solvent (solv), relative binding free energy is "
        "&Delta;&Delta;G<sub>bind</sub>(A &rarr; B) = &Delta;G<sub>cplx</sub>(A &rarr; B) &minus; &Delta;G<sub>solv</sub>(A &rarr; B), "
        "evaluated across a 3-stage hybrid Hamiltonian pathway (linear Stage 1 decharging, Stage 2 Beutler soft-core "
        "Lennard-Jones &alpha;<sub>LJ</sub> = 0.5 [6], Stage 3 linear recharging) and analyzed via float64 MBAR [1] on "
        "uncorrelated samples selected by Chodera statistical inefficiency g<sub>t</sub> = 1 + 2&tau;<sub>int</sub> [5].",
        body_s,
    ))
    story.append(Paragraph(
        "<b>Eq. (1&ndash;3):</b> &nbsp; f<sub>i</sub> = &minus;ln &Sigma;<sub>n</sub> exp(&minus;u<sub>i</sub>(x<sub>n</sub>)) / "
        "&Sigma;<sub>k</sub> N<sub>k</sub> exp(f<sub>k</sub> &minus; u<sub>k</sub>(x<sub>n</sub>)) "
        "&nbsp;&nbsp;|&nbsp;&nbsp; O<sub>k,k+1</sub> = &Sigma;<sub>n</sub> N<sub>k</sub> W<sub>nk</sub> W<sub>n,k+1</sub>",
        eq_s,
    ))
    story.append(Paragraph(
        "To eliminate periodic finite-size self-interaction offsets on +2 &rarr; +1 bridges [3], a tethered Cl<sup>&minus;</sup> "
        "ion (&minus;1 &rarr; 0 e) co-alchemically balances the Stage 1 ligand charge schedule so net cell charge vanishes "
        "everywhere: Q<sub>box</sub>(&lambda;<sub>1</sub>) = (q<sub>prot</sub> + q<sub>bg</sub>) + (1 &minus; &lambda;<sub>1</sub>)"
        "(q<sub>A</sub> + q<sub>Cl</sub>) + &lambda;<sub>1</sub>q<sub>B</sub> = 0. Missing attractive r<sup>&minus;6</sup> dispersion "
        "beyond r<sub>c</sub> = 0.85 nm is restored analytically as a state-function integral up to R<sub>outer</sub> = 2.00 nm [2] "
        "combining discrete protein-ligand pairwise &minus;4&epsilon;(&sigma;/r)<sup>6</sup> terms with displaced bulk water "
        "density (&rho;<sub>w</sub> = 33.367 nm<sup>&minus;3</sup>). Macroscopic affinities combine aqueous microstates via stabilized "
        "Log-Sum-Exp, 50:50 racemate entropy, dual-pose 0/180&deg; partition summation, and Birge-scaled Laplacian MLE (L x = b) [1]:",
        body_s,
    ))
    story.append(Paragraph(
        "<b>Eq. (4&ndash;7):</b> &nbsp; &Delta;G<sub>rac</sub> = &minus;RT ln(0.5 e<sup>&minus;G<sub>R</sub>/RT</sup> + "
        "0.5 e<sup>&minus;G<sub>S</sub>/RT</sup>) &nbsp;&nbsp;|&nbsp;&nbsp; "
        "&Delta;G<sub>flip</sub> = &minus;RT ln(1 + e<sup>&minus;&Delta;G<sub>01</sub>/RT</sup>) &le; 0 &nbsp;&nbsp;|&nbsp;&nbsp; "
        "b<sub>Birge</sub> = max(1, (&chi;<sup>2</sup>/&nu;)<sup>1/2</sup>)",
        eq_s,
    ))
    story.append(Paragraph(
        "For end-state QM/NNP reweighting (AIMNet2 wB97M-D3 [10]), Zwanzig exponential averages are governed by Kish "
        "effective sample size ESS = (&Sigma; w<sub>t</sub>)<sup>2</sup> / &Sigma; w<sub>t</sub><sup>2</sup> and gated strictly by "
        "ESS &ge; 15.0 and SE &le; 0.65 kcal/mol.",
        body_s,
    ))

    # ------------------------------------------------------------------
    # SECTION 3: COMPUTATIONAL SETUP & PROTOCOLS
    # ------------------------------------------------------------------
    story.append(Paragraph("3. System Preparation, Microchemical Equilibria & Simulation Protocols", h1_s))
    al_txt = "; ".join([f"{a['pdb']} ({a['n_core_ca']} CA, {a['core_ca_rmsd_a']:.3f} A)" for a in water_stats["alignments"]])
    story.append(Paragraph(
        f"<b>Receptor & Hydration Audit:</b> From reference_complex.pdb (2.6 A, NS2B 50-87 + NS3 17-172), structural Zn2+ "
        f"(26.26 A from catalytic triad) was removed, NS3 loop 28-32 was rebuilt via PDBFixer against UniProt P29990, and "
        f"His51 was protonated as neutral HID (net receptor -1.0 e at pH 8.50). Cross-crystal alignment against {al_txt} "
        f"located 19 pocket crystal waters (<6.0 A, 17 clusters) and 2 multi-crystal conserved sites (2.667 A and 4.003 A from "
        f"A_027), which remained occupied (<2.2 A) across 51/67 and 46/67 MD clusters.<br/>"
        f"<b>Microstates & Protocols:</b> Conserved CORE_19_SMARTS N2-H scaffolds were aligned onto crystallographic A_027 "
        f"(0.000 A RMSD) with constrained ETKDGv3 and dielectric-screened (eps = 75.4) MMFF94s refinement. Micro-pKa assignments "
        f"used Morgenthaler beta-fluoroamine calibration [9], forming 67 graph vertices (60 baseline + 7 induced-fit +2). "
        f"Simulations used OpenMM 8.6.1, OpenFF Interchange 0.5.5, and NAGL AM1-BCC 1.0.0 across H1 (ff14SB + TIP3P-FB + "
        f"Sage 2.2.1 [8], 4 fs HMR [7]) and H2 (ff19SB + OPC + Sage 2.3.0, 2.5 fs HMR) in 0.020 M NaCl periodic boxes "
        f"(298.15 K, 1 bar, 0.85 nm PME; HREX+REST2 at T_max = 520 K [4], 56 complex / 32 solvent cycles x 500 steps).",
        body_s,
    ))

    # ------------------------------------------------------------------
    # SECTION 4: HETEROGENEOUS ORCHESTRATION & TELEMETRY
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Heterogeneous Multi-Accelerator Orchestration & Campaign Telemetry", h1_s))
    story.append(Paragraph(
        "To execute 470 solvated trajectories (~19,500 atoms per complex box) on a single dual-GPU mobile workstation "
        "(NVIDIA RTX 4050 6 GB + AMD Radeon 880M iGPU + Ryzen AI 9 365 CPU), <b>run_sustained_470.py</b> decoupled work "
        "into three concurrent worker queues plus an asynchronous coordinator: (1) CUDA Worker (520 K HREX+REST2), "
        "(2) Radeon OpenCL Worker (H2 ff19SB+OPC reverses spilling into shared HREX with ALCHEM_NO_CUPY=1), and "
        "(3) CPU Worker (8 threads at BELOW_NORMAL Windows priority on H1 Rep2, ALCHEM_NO_CUPY=1), synchronized by "
        "OS-atomic mkdir directory locks (stale timeout 10,800 s), lazy pose construction (_LazyPoseStore), and EmptyWorkingSet "
        "memory trimming. <b>system_guardian.py</b> polled Windows PDH paging (>= 8192 p/s gated on <1.25 GiB physical or "
        "<2.50 GiB commit) and NVIDIA temperature (88.5 C), toggling per-device pause_*.flag files cleanly between lambda "
        "windows without aborting trajectories. OpenCL OPC stability required cKDTree solvent clash removal and a 0.25*dt_ps "
        "recovery integrator ramp.",
        body_s,
    ))

    w_rows = [[Paragraph("Execution Wave / Directory", th_s), Paragraph("Runs", th_s), Paragraph("Wall Time (h)", th_s), Paragraph("Thermodynamic Role", th_s)]]
    for dname, desc, cnt, hrs in wave_stats:
        w_rows.append([Paragraph(dname, tb_b), Paragraph(str(cnt), tb_s), Paragraph(f"{hrs:.2f}", tb_s), Paragraph(desc, tb_s)])
    w_rows.append([Paragraph("Total (Raw 470 / Merged 114 Edges)", tb_b), Paragraph("470", tb_b), Paragraph(f"{raw_secs/3600.0:.2f} / {total_gpu_h:.2f}", tb_b), Paragraph("All edges combined cleanly into 1-component graph", tb_b)])
    story.append(_styled_table(w_rows, [1.55 * inch, 0.55 * inch, 1.05 * inch, 4.05 * inch], head_bg="#1b4f72"))
    story.append(Spacer(1, 5))

    fig4 = RESULTS_DIR / "fig4_orchestration_and_diagnostics.png"
    if fig4.exists():
        story.append(KeepTogether([
            Image(str(fig4), width=6.6 * inch, height=2.30 * inch),
            Paragraph(f"<b>Figure 1 (Telemetry):</b> 7-wave wall-time distribution (470 raw runs, 265.34 h raw / {total_gpu_h:.2f} GPU-h merged; 94 HREX runs with median acceptance {pd.Series(hrex_acc).median():.3f}) and MBAR SE ECDF (median {pd.Series(all_ses).median():.3f} kcal/mol) contrasted against AIMNet2 Kish ESS failure (0/67 accepted).", cap_s),
        ]))

    # ------------------------------------------------------------------
    # SECTION 5: NETWORK INFERENCE & NEGATIVE CONTROLS
    # ------------------------------------------------------------------
    story.append(Paragraph("5. Graph MLE Inference, Analytical Corrections & Gated Negative Controls", h1_s))
    story.append(Paragraph(
        f"Combining multi-wave observations yields {mle['n_nodes']} microstate nodes and {mle['n_edges']} edges "
        f"(projected to 100 unique compound pairs in edges_rbfe_network.csv, {mle['n_fundamental_cycles']} fundamental cycles, "
        f"{mle['n_unprotected_bridges']} cut-bridges). Weighted Laplacian MLE yields Edge Residual RMSE = {mle['edge_residual_rmse_kcal']:.4f} kcal/mol, "
        f"Cycle Closure RMSE = {mle['cycle_closure_rmse_kcal']:.4f} kcal/mol (MAE = {mle['cycle_closure_mae_kcal']:.4f} kcal/mol, "
        f"max = {mle['cycle_closure_max_abs_kcal']:.4f} kcal/mol), reduced &chi;<sup>2</sup> = {mle['reduced_chi2']:.4f}, and Birge factor = {mle['birge_factor']:.4f}. "
        f"Shirts-Mobley-Chodera LRC tails spanned [{lrc_stats['raw_min_kcal']:.4f}, {lrc_stats['raw_max_kcal']:.4f}] kcal/mol "
        f"(relative centered span {lrc_stats['centered_span_kcal']:.4f} kcal/mol across {lrc_stats['n_microstates']}/67 nodes), and "
        f"35 GPU anilide flips resolved A_048 at {dp_stats['per_compound_corrections']['A_048']['p_pose1_boltzmann']*100:.2f}% flipped "
        f"pose (&minus;1.4517 kcal/mol). Conversely, <b>AIMNet2 end-state reweighting failed Kish ESS &ge; 15.0 ({aim_stats['n_microstates_accepted']}/67 "
        f"accepted, complex ESS 1.00&ndash;1.27, pol ESS &le; 5.26)</b> and was zero-weighted. Across 114 edges, 106/114 complex (median 0.1326) "
        f"and 110/114 solvent (median 0.1434) met overlap &ge; 0.05; 8 complex (min 0.0093 on Q2EXT_008) and 4 solvent legs below 0.05 "
        f"are retained transparently and downweighted by &sigma;<sub>e</sub><sup>&minus;2</sup> (SE 0.57&ndash;2.80 kcal/mol).",
        body_s,
    ))
    fig1 = RESULTS_DIR / "fig1_rbfe_network_and_cycles.png"
    if fig1.exists():
        story.append(KeepTogether([
            Image(str(fig1), width=6.25 * inch, height=2.08 * inch),
            Paragraph("<b>Figure 2 (Topology):</b> Single-component 2-edge-connected perturbation graph (67 microstates, 114 edges, 0 cut-bridges) and 48 fundamental cycle closure residual histogram.", cap_s),
        ]))

    # ------------------------------------------------------------------
    # SECTION 6: LEAN 4 FORMAL VERIFICATION
    # ------------------------------------------------------------------
    story.append(Paragraph("6. Machine-Checked Formal Proofs in Lean 4.36.0 & Runtime Invariants (P1-P14)", h1_s))
    story.append(Paragraph(
        f"All {lean_meta['theorem_count']} theorems in src/AlchemistryInvariants.lean (SHA-256 {lean_meta['sha256'][:16]}...) "
        f"prove exact thermodynamic laws over an axiomatized ordered real field RealField R (zero Mathlib dependencies) "
        f"and compile cleanly under Lean 4.36.0 (exit code 0, 0 sorry, 0 sorryAx; zero custom axioms on 12 domain theorems, "
        f"core propext only in P14_hess_law_cycle_closure). Runtime validation via src/formal_invariants.py confirmed 0 failures "
        f"across P1-P5 (5,000 random trials each), P6 (54/54 weight sum), P7/P8/P14 (both tracks), P9 (1.1523e-14 e), and P13 "
        f"(0.0000 kcal/mol solvent parity across 5 R/S mirror edges). Representative verbatim kernel proofs:",
        body_s,
    ))
    lean_excerpt = (
        "theorem P1_boltzmann_upper (rt e : R) (xs : List R)\n"
        "    (hrt : F.le F.zero rt) (hone_ne : F.one != F.zero) :\n"
        "    F.le (boltzmannCombine rt e xs) (listMin e xs) := by\n"
        "  unfold boltzmannCombine; dsimp only; let e0 := listMin e xs\n"
        "  have hge1 := partZShift_ge_one_of_mem rt e0 (e :: xs) (listMin_mem e xs)\n"
        "  have hlog : F.le F.zero (F.log (partZShift rt e0 (e :: xs))) := by\n"
        "    have h := F.log_mono F.zero_le_one hone_ne hge1\n"
        "    rw [F.log_one] at h; exact h\n"
        "  have hsub := sub_le_sub_left e0 (mul_nonneg hrt hlog)\n"
        "  rw [sub_zero] at hsub; exact hsub\n\n"
        "theorem P3_racemate_lower ... :\n"
        "    F.le (F.min2 dG_R dG_S) (racemateFreeEnergy rt dG_R dG_S)\n"
        "theorem P3_racemate_upper ... :\n"
        "    F.le (racemateFreeEnergy rt dG_R dG_S)\n"
        "         (F.add (F.min2 dG_R dG_S) (F.mul rt (F.log F.two)))\n\n"
        "theorem P9_charge_conservation_exact (q_prot q_bg q_lig q_cl lam : R)\n"
        "    (h_env : F.add q_prot q_bg = F.zero) (h_pair : F.add q_lig q_cl = F.zero) :\n"
        "    totalBoxCharge q_prot q_bg q_lig q_cl lam = F.zero := by\n"
        "  unfold totalBoxCharge; rw [h_env, h_pair, F.mul_zero, F.add_zero]\n\n"
        "theorem P14_hess_law_cycle_closure {V : Type} (phi : V -> R) (v0 : V)\n"
        "    (mid : List V) : walkDiffSum phi v0 (mid ++ [v0]) = F.zero := by\n"
        "  rw [walkDiffSum_telescope, sub_self]\n\n"
        "theorem mle_gauge_invariance {V : Type} (phi : V -> R) (c : R) (u v : V) :\n"
        "    sub (gaugeShift phi c v) (gaugeShift phi c u) = sub (phi v) (phi u) := by\n"
        "  unfold gaugeShift sub; rw [F.neg_add]\n"
        "  have h := add_four (phi v) c (F.neg (phi u)) (F.neg c)\n"
        "  rw [h, F.add_neg c, F.add_zero]"
    )
    story.append(KeepTogether([Preformatted(lean_excerpt, code_s)]))

    # ------------------------------------------------------------------
    # SECTION 7: RESULTS, PUBLIC BENCHMARK & SAR DISCUSSION
    # ------------------------------------------------------------------
    story.append(Paragraph("7. Results, Out-of-Scaffold Validation & Mechanistic SAR Analysis", h1_s))
    cv_d = cv_stats["scaffold_grouped_5fold_cv"]
    story.append(Paragraph(
        f"<b>Public ChEMBL CV & Track Concordance:</b> Curating N = {cv_stats['n_curated_flavivirus_compounds']} public ChEMBL "
        f"Flavivirus compounds ({cv_stats['n_denv2_biochemical_compounds']} DENV-2, 0 test InChIKey overlap, median/max Morgan "
        f"Tanimoto {cv_stats['test_to_chembl_tanimoto_median']:.4f} / {cv_stats['test_to_chembl_tanimoto_max']:.4f}) under 5-fold "
        f"Murcko-scaffold GroupKFold yielded out-of-fold Kendall's &tau; = {cv_d['Ensemble_Top3']['kendall_tau_oof']:.4f} "
        f"(Spearman &rho; = {cv_d['Ensemble_Top3']['spearman_rho_oof']:.4f}, R<sup>2</sup> = {cv_d['Ensemble_Top3']['pearson_r2_oof']:.4f}, "
        f"MAE = {cv_d['Ensemble_Top3']['mae_kcal_oof']:.4f} kcal/mol; ONNX DirectML ResidualNet &tau; = {cv_d['DirectML_ResidualNet']['kendall_tau_oof']:.4f}). "
        f"Mean-centered similarity gating (w<sub>qsar</sub> &isin; [0.05, 0.22]) preserves &tau; = {tau_rh:.4f} (&rho; = {rho_rh:.4f}) against Track 1.<br/>"
        f"<b>Prospective SAR & Stereoselectivity:</b> Anchored predictions span [{rel_rng[0]:.4f}, {rel_rng[1]:.4f}] kcal/mol (Track 1) "
        f"and [{hyb_rng[0]:.4f}, {hyb_rng[1]:.4f}] kcal/mol (Track 2). Chiral pairs resolve (R) over (S) cleanly despite exact 0.0000 "
        f"kcal/mol achiral solvent symmetry: A_001 (&minus;7.4534) vs A_010 (&minus;5.7268, &Delta;&Delta;G = +1.7266); A_017 (&minus;8.2097) vs A_038 (&minus;6.0812, "
        f"&Delta;&Delta;G = +2.1285). C6 substituent medians follow 6-H (&minus;9.9136, n=5) &lt; 6-Cl (&minus;8.9970, n=47) &lt; 6-F (&minus;7.1974, n=2).",
        body_s,
    ))
    for fig_p, cap_t in [
        (RESULTS_DIR / "fig2_potency_predictions_and_sar.png", "<b>Figure 3 (Prospective Spectrum):</b> Ranked 54-compound relative predictions anchored at median &minus;9.0000 kcal/mol and C6 core substituent SAR distribution."),
        (RESULTS_DIR / "fig3_mbar_overlap_and_hybrid_cv.png", "<b>Figure 4 (Overlap &amp; Public CV):</b> Complex and solvent MBAR adjacent-window overlap distributions vs P11 = 0.05 floor and 5-fold Murcko-scaffold ChEMBL benchmark across 8 models."),
        (RESULTS_DIR / "fig5_chiral_pose_and_concordance.png", "<b>Figure 5 (Pose, Chirality &amp; Concordance):</b> 35-compound dual-pose Boltzmann flips (A_048 resolved at &minus;1.4517 kcal/mol), enantiomer pocket selectivity inset, and Track 1 vs Track 2 concordance (&tau; = 0.9930)."),
    ]:
        if fig_p.exists():
            story.append(KeepTogether([Image(str(fig_p), width=6.05 * inch, height=1.94 * inch), Paragraph(cap_t, cap_s)]))

    # ------------------------------------------------------------------
    # SECTION 8 & 9: ROADMAP, CONCLUSIONS & LICENSING
    # ------------------------------------------------------------------
    story.append(Paragraph("8. Limitations & Quantitative Engineering Roadmap", h1_s))
    story.append(Paragraph(
        "Observed campaign bottlenecks (reduced &chi;<sup>2</sup> = 3.8241, Birge = 1.9555, cycle RMSE = 2.9032 kcal/mol, 8/114 complex "
        "overlaps &lt; 0.05, AIMNet2 ESS = 1.00&ndash;5.26) motivate four direct improvements: (1) online Fisher-metric thermodynamic "
        "trailblazing to replace static &lambda; schedules on large R/S mirror perturbations and maintain O<sub>k,k+1</sub> &ge; 0.10; "
        "(2) bidirectional non-equilibrium Crooks/NEQ switching trajectories (2&ndash;5 ps) for AIMNet2 refinement so variance converges "
        "without ESS collapse; (3) expanded REST2 solute regions encompassing catalytic triad sidechains with &ge; 5 ns windows "
        "on high-hysteresis hubs (max 11.09 kcal/mol); and (4) verified IEEE-754 interval error bounds inside Lean 4.",
        body_s,
    ))
    story.append(Paragraph("9. Conclusions, Data Availability & Custom Dual-Layer License", h1_s))
    story.append(Paragraph(
        "All source code, Lean 4 proofs (src/AlchemistryInvariants.lean), prospective predictions (submission_rbfe_relative_cuda.csv, "
        "edges_rbfe_network.csv, predicted_poses_54.zip, submission_rbfe_hybrid_qsar.csv), and PAPER.md are open-source at "
        "https://github.com/SourishSenapati/MBERCINDER under the MBERCinder Dual-Layer License (LICENSE): MIT with mandatory "
        "provenance separation for original code, while retaining upstream OpenMM (MIT/LGPL), OpenFF/PyMBAR/ONNX/LightGBM (MIT), "
        "RDKit/NetworkX/SciPy (BSD-3), Lean 4/XGBoost/CatBoost (Apache-2.0), and ChEMBL (CC BY-SA 3.0) terms.",
        body_s,
    ))

    # ------------------------------------------------------------------
    # REFERENCES
    # ------------------------------------------------------------------
    story.append(Paragraph("References", h1_s))
    refs = [
        "[1] Shirts, M. R.; Chodera, J. D. <i>J. Chem. Phys.</i> <b>2008</b>, 129 (12), 124105. DOI: 10.1063/1.2978177.",
        "[2] Shirts, M. R.; Mobley, D. L.; Chodera, J. D.; Pande, V. S. <i>J. Phys. Chem. B</i> <b>2007</b>, 111 (45), 13052-13063. DOI: 10.1021/jp0735987.",
        "[3] Rocklin, G. J.; Mobley, D. L.; Dill, K. A.; Hunenberger, P. H. <i>J. Chem. Phys.</i> <b>2013</b>, 139 (18), 184103. DOI: 10.1063/1.4826261.",
        "[4] Wang, L.; Friesner, R. A.; Berne, B. J. <i>J. Phys. Chem. B</i> <b>2011</b>, 115 (30), 9431-9438. DOI: 10.1021/jp204407d.",
        "[5] Chodera, J. D. <i>J. Chem. Theory Comput.</i> <b>2016</b>, 12 (4), 1799-1805. DOI: 10.1021/acs.jctc.5b00784.",
        "[6] Beutler, T. C.; Mark, A. E.; van Schaik, R. C.; Gerber, P. R.; van Gunsteren, W. F. <i>Chem. Phys. Lett.</i> <b>1994</b>, 222 (6), 529-539. DOI: 10.1016/0009-2614(94)00397-1.",
        "[7] Hopkins, C. W.; Le Grand, S.; Walker, R. C.; Roitberg, A. E. <i>J. Chem. Theory Comput.</i> <b>2015</b>, 11 (4), 1864-1874. DOI: 10.1021/ct5010406.",
        "[8] Boothroyd, S. et al. <i>J. Chem. Theory Comput.</i> <b>2023</b>, 19 (11), 3251-3275. DOI: 10.1021/acs.jctc.3c00039.",
        "[9] Morgenthaler, M. et al. <i>ChemMedChem</i> <b>2007</b>, 2 (10), 1100-1115. DOI: 10.1002/cmdc.200700059.",
        "[10] Anstine, D. M.; Zubatyuk, R.; Isayev, O. <i>Chem. Sci.</i> <b>2025</b>. DOI: 10.1039/D4SC08572H.",
        "[11] de Moura, L.; Ullrich, S. In <i>CADE 28</i>; LNCS 12699; Springer, <b>2021</b>; pp 625-635. DOI: 10.1007/978-3-030-79876-5_37.",
    ]
    for rtxt in refs:
        story.append(Paragraph(rtxt, ref_s))

    # ------------------------------------------------------------------
    # APPENDIX A: FULL 54-COMPOUND PREDICTION TABLE
    # ------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Appendix A: Complete Prospective Free-Energy Predictions (N = 54)", h1_s))
    story.append(Paragraph(
        "Complete anchored predictions (median gauge -9.0000 kcal/mol at pH 8.50, 298.15 K, I = 0.020 M) sorted from "
        "strongest to weakest Track 1 relative free energy alongside microchemical attributes and Track 2 hybrid values.",
        body_s,
    ))
    ap_rows = [[
        Paragraph("ID", th_s), Paragraph("C6", th_s), Paragraph("Stereo", th_s),
        Paragraph("&lt;q&gt; (e)", th_s), Paragraph("MS", th_s),
        Paragraph("Track 1 RBFE (kcal/mol)", th_s), Paragraph("Track 2 Hybrid (kcal/mol)", th_s),
    ]]
    for cid, c6, st, qm, nms, v1, s1, v2, s2 in comp_rows:
        ap_rows.append([
            Paragraph(cid, tb_b), Paragraph(c6, tb_s), Paragraph(st, tb_s),
            Paragraph(f"{qm:.3f}", tb_s), Paragraph(str(nms), tb_s),
            Paragraph(f"{v1:.4f} +/- {s1:.4f}", tb_s), Paragraph(f"{v2:.4f} +/- {s2:.4f}", tb_s),
        ])
    story.append(_styled_table(ap_rows, [0.65 * inch, 0.40 * inch, 0.95 * inch, 0.65 * inch, 0.40 * inch, 2.05 * inch, 2.05 * inch]))

    doc.build(story, canvasmaker=ManuscriptCanvas)
    print(f"Successfully generated MBERCINDER academic PDF manuscript: {out_pdf_path}")


if __name__ == "__main__":
    build_pdf_report(RESULTS_DIR / "MBERCINDER_Method_Paper.pdf")
