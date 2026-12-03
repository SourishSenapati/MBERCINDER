"""Configuration constants for the blind challenge HuggingFace Space.

Everything a challenge author needs to customise on the Space side lives here:
the endpoint lists / dataset sizes (which must mirror ``backend/config.py``), the
external links, and the page-content markdown blocks. Work through every ``TODO``
below when standing up a new challenge.
"""

import os

# -------------------------------- Global Params ---------------------------------------

# This is updated manually to allow control over what is visible on the HF Space.
# Possible phases:
# 0: Pre-challenge
# 1: Phase 1 (only live leaderboard)
# 2: Phase 2 (live leaderboard + static interim leaderboard)
# 3: Challenge closed, final leaderboard not yet released
# 4: Challenge closed, final leaderboard released
CURRENT_PHASE = 1
HOURS_BETWEEN_SUBMISSIONS = 48

# The Space on its own origin. The Hub serves the app inside an iframe on
# huggingface.co, where the Gradio sign-in cookie (SameSite=None; Secure) is a
# third-party cookie — which Chrome blocks by default in Incognito and for
# users in its Tracking Protection rollout. The OAuth state then cannot survive
# the round trip, the callback raises MismatchingStateError, and gradio/oauth.py
# retries until the browser gives up with ERR_TOO_MANY_REDIRECTS (its escape
# hatch uses RedirectResponse, which re-navigates the iframe rather than the top
# window, so it never actually leaves the embed). Opening this URL makes the
# cookie first-party and the flow completes. SPACE_HOST is set by the Hub at
# runtime; the literal is only a fallback for running the app locally.
SPACE_DIRECT_URL = "https://" + os.environ.get(
    "SPACE_HOST", "openadmet-alchemistry-2027-challenge.hf.space"
).rstrip("/")
# Hugging Face accounts exempt from the submission cooldown, for posting
# organiser baselines and correcting a bad reference entry without waiting out
# HOURS_BETWEEN_SUBMISSIONS. Read from the SUBMISSION_COOLDOWN_BYPASS Space
# secret (comma-separated usernames) rather than hard-coded, because this
# file is served publicly from the Space. Empty by default, so a deployment
# that does not set the secret rate-limits everyone. The names are matched
# against the OAuth profile's username, never against anything the form
# supplies, so being on this list cannot be claimed by a participant.
# Commas, spaces and newlines all separate names: the Hub renders a secret's value
# as a multi-line textarea, so a list pasted one-per-line has to work as well as a
# comma-separated one.
COOLDOWN_BYPASS_USERS: tuple[str, ...] = tuple(
    os.environ.get("SUBMISSION_COOLDOWN_BYPASS", "").replace(",", " ").split()
)

# Leaderboard and S3 configuration.
# Regression, classification, and structure are three fully independent backend
# tracks (each with its own submissions/scores/leaderboard S3 prefix, Lambda,
# per-track macro-average, etc.). Must mirror backend.config.TrackPaths.track.
REGRESSION_TRACK = "regression"
CLASSIFICATION_TRACK = "classification"
STRUCTURE_TRACK = "structure"

# {track} is one of REGRESSION_TRACK / CLASSIFICATION_TRACK / STRUCTURE_TRACK.
# {endpoint_slug} is MACRO_ENDPOINT_LABEL ("MA") for a track's master (macro-ranked)
# leaderboard (only present once a track has more than one endpoint), a
# REGRESSION_ENDPOINTS/CLASSIFICATION_ENDPOINTS entry (e.g.
# "ENDPOINT_1") for that endpoint's own leaderboard, or
# STRUCTURE_ENDPOINTS[0] ("Structure") for the structure track's one leaderboard —
# see leaderboards.format_leaderboard_uri.
# {version} is "latest" or an ISO timestamp.
# Every leaderboard file (all tracks, all stages) follows this one convention — must
# mirror backend.aws_leaderboards._leaderboard_file_path.
LEADERBOARD_URI_FORMAT = (
    "leaderboard/{leaderboard_type}/{track}/{endpoint_slug}_leaderboard_{version}.csv"
)
S3_BUCKET: str = os.environ.get("S3_BUCKET", "")
AWS_DEFAULT_REGION: str = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
# TODO: finalize link to announcement
CHALLENGE_ANNOUCEMENT_LINK = (
    "https://omsf.io/alchemistry/news/2026/10/alchemistry-blind-challenge-2027/"
)
DATASET_DOWNLOAD_LINK = (
    "https://huggingface.co/datasets/openadmet/alchemistry-2027-antiviral-blind-challenge"
    if CURRENT_PHASE >= 1
    else False
)
# TODO: repoint at the tutorial repo (baseline notebooks + validation script)
# once it exists; this is the placeholder page rendered on GitHub.
TUTORIAL_LINK = "https://omsf.io/alchemistry/blind_challenges/2027/tutorial/"

# Activity bootstrap-results.parquet files hold one row per (Sample, Endpoint) pair,
# including this synthetic pseudo-endpoint holding the multi-endpoint macro-averaged
# scores for that bootstrap sample. Must mirror backend.config.MACRO_ENDPOINT_LABEL.
MACRO_ENDPOINT_LABEL = "MA"

# -------------------------------- Activity Track Params -------------------------------

# Dataset sizes and required columns
ACTIVITY_DATASET_SIZE = 54
IDENTIFIER_COLUMNS = ["Molecule_Name", "CXSMILES (CDD Compatible)"]
# Schema-table description for each identifier column, keyed by the exact column name
# in IDENTIFIER_COLUMNS. Keep a key here for every identifier column: the table falls
# back to a generic description rather than failing if one is missing.
IDENTIFIER_COLUMN_DESCRIPTIONS = {
    "Molecule_Name": "Unique compound identifier",
    "CXSMILES (CDD Compatible)": "CXSMILES string for the compound",
}

# Drives one leaderboard tab per activity endpoint. Must mirror
# backend.config.ACTIVITY_ENDPOINTS (same names, same order).
# TODO: rename *_NAME to this challenge's track labels, and the endpoint lists to
# match backend/config.py exactly.
REGRESSION_NAME = "Regression Prediction"
REGRESSION_ENDPOINTS = [
    "denv2_ns2b_ns3_potency_predicted",
]
# Every prediction is submitted with an uncertainty estimate beside it (see ABOUT_MD's
# "The Challenge Track"), in the same units as the prediction itself.
#
# The suffix deliberately avoids the ground truth's "_conf_low"/"_conf_high"
# credible-interval names: a submitted column sharing one of those names collides on
# the predictions/ground-truth merge in backend/evaluate_predictions.py, gets
# suffixed away, and silently drops ST-RAE's tolerance band for that participant.
REGRESSION_UNCERTAINTY_SUFFIX = "_uncertainty"
# The regression file's non-identifier columns in the order participants see them:
# each endpoint immediately followed by its own uncertainty column. Single source of
# truth for the required-column check, the schema table and the CSV example.
REGRESSION_PREDICTION_COLUMNS = [
    col
    for endpoint in REGRESSION_ENDPOINTS
    for col in (endpoint, f"{endpoint}{REGRESSION_UNCERTAINTY_SUFFIX}")
]
CLASSIFICATION_NAME = "Classification Prediction"
CLASSIFICATION_ENDPOINTS = []

# Show or hide each activity track on the Submit tab: its schema block and its
# entry in the "Track" selector (see render_submission_tab). These are a
# submission switch only — they do NOT touch the leaderboards. A track's
# leaderboard tab appears whenever its endpoint list (REGRESSION_ENDPOINTS /
# CLASSIFICATION_ENDPOINTS) is non-empty; that's the knob for leaderboard
# visibility. For a track the challenge doesn't run at all, set its endpoint list
# to []. When you flip one of these, edit the page markdown further down so the
# copy participants read matches what's actually open.
REGRESSION_ACTIVE = True
CLASSIFICATION_ACTIVE = False

# Regression and classification are independent submission tracks (see
# render_submission_tab / Submission.track) — REQUIRED_REGRESSION_COLUMNS and
# REQUIRED_CLASSIFICATION_COLUMNS drive each upload's own validation.
# ACTIVITY_DATASET_SIZE is the shared row-count both tracks validate against (same
# compounds, different columns) — not a submission-upload concept.
REQUIRED_REGRESSION_COLUMNS = IDENTIFIER_COLUMNS + REGRESSION_PREDICTION_COLUMNS
REQUIRED_CLASSIFICATION_COLUMNS = IDENTIFIER_COLUMNS + CLASSIFICATION_ENDPOINTS

# Metric names as they appear (unprefixed, once narrowed to a single endpoint) in a
# leaderboard's columns, and how each should be labelled in the UI, in display order
# (primary/sort metric Kendall's tau first). Must mirror backend.config.ACTIVITY_METRICS.
# Decimal places for every metric shown on a leaderboard, on screen and in the CSV
# the Download button writes. The leaderboard files in S3 keep full precision, so
# this is purely how a board is rendered.
LEADERBOARD_DECIMALS = 2

# Metrics measured on an absolute kcal/mol scale, blanked by the backend for
# relative submissions (see backend.config.ABSOLUTE_SCALE_METRICS, which this must
# mirror). Rendered as "N/A" rather than an empty cell so a reader can tell "does
# not apply to this method" from "not computed yet".
ABSOLUTE_SCALE_METRICS = ["ST-RAE", "MAE"]
NOT_APPLICABLE_LABEL = "N/A"
# Footnote marker tying an N/A cell to the explanation under the table. One
# constant so the cell and the note can never disagree about which symbol.
NOT_APPLICABLE_FOOTNOTE_MARKER = "*"

# Explanations of the N/A, shown below the leaderboard and beside the relative
# submission form so the same rule is stated where it is set and where it is seen.
RELATIVE_NA_LEADERBOARD_NOTE = (
    "**N/A** in the ST-RAE and MAE columns marks a submission made with a "
    "relative (edge-based) method. These methods have no grounding in "
    "absolute values so error metrics would be inflated. For end-of-challenge "
    "analysis, relative submissions will be centered to the test set mean and "
    "error statistics will be reported."
)
RELATIVE_NA_SUBMIT_NOTE = (
    "Relative predictions are not anchored to an absolute scale, so the error "
    "metrics (**ST-RAE** and **MAE**) will show as **N/A** for your submission "
    "on the leaderboard. Other metrics (Kendall's τ, Spearman's ρ and "
    "Pearson R²) are unaffected. The leaderboard is ranked on Kendall's τ."
)

# Must mirror backend.config.ML_LEADERBOARD_SLUG_SUFFIX.
ML_LEADERBOARD_SLUG_SUFFIX = "_ml"
# Slug stays "_ml" so existing leaderboard objects in S3 keep resolving; the
# cohort behind it is now ML *and* Other/hybrid (backend
# NON_PHYSICS_METHOD_CLASSES), which is what the tab label says.
# Shown above the live leaderboard tabs. The live boards are deliberately scored
# on only half the compounds (see the FAQ entry below), so this says plainly what
# they are for before anyone reads a ranking off them.
LIVE_LEADERBOARD_SUBSET_SIZE = ACTIVITY_DATASET_SIZE // 2
LIVE_LEADERBOARD_NOTE = (
    "These boards are scored on a subset of the test set. They exist so you can "
    "see that your method is on the right track. The interim and final "
    f"leaderboards are scored on all {ACTIVITY_DATASET_SIZE}."
)

ML_LEADERBOARD_NOTE = (
    "Machine-learning and other/hybrid submissions are ranked here rather "
    "than on the main board. A model trained on measured potencies, or a "
    "scoring function with an empirical correction, is doing a different "
    "task than an alchemical free energy calculation."
)

ACTIVITY_METRIC_DISPLAY_NAMES = {
    "Kendall_Tau": "Kendall's τ",
    "Spearman_R": "Spearman's ρ",
    # Squared Pearson r, as cinnabar reports it — not sklearn's coefficient of
    # determination. Labelled explicitly so it isn't misread.
    "R2": "Pearson R²",
    "ST-RAE": "ST-RAE",
    "MAE": "MAE",
}

# Same idea, for the classification track's leaderboard columns. MCC is the
# primary/sort metric, listed first. Must mirror backend.config.CLASSIFICATION_METRICS.
CLASSIFICATION_METRIC_DISPLAY_NAMES = {
    "MCC": "MCC",
    "Accuracy": "Accuracy",
    "Precision": "Precision",
    "Recall": "Recall",
    "F1": "F1 Score",
}

# -------------------------------- Perturbation Network --------------------------------
# Relative methods produce a network of perturbation edges; absolute methods do
# not. Asking which kind of method a submission used lets the edge upload be
# shown only to the people it applies to, rather than presenting everyone with
# a file box most of them must learn to ignore.
METHOD_CLASS_RELATIVE = "Relative / edge-based (FEP, TI, NEQ)"
METHOD_CLASS_ABSOLUTE = "Absolute (ABFE, etc.)"
METHOD_CLASS_ML = "Machine learning (QSAR, GNN, etc.)"
METHOD_CLASS_OTHER = "Other / hybrid"
METHOD_CLASSES = [
    METHOD_CLASS_RELATIVE,
    METHOD_CLASS_ABSOLUTE,
    METHOD_CLASS_ML,
    METHOD_CLASS_OTHER,
]
# The classes that run an alchemical simulation, and so can answer the force
# field / sampling / topology questions. Pure ML simulates nothing, and a
# hybrid or "other" approach may simulate nothing recognisable either - both
# get a single free-text methods box instead of a form that assumes an
# alchemical pipeline.
PHYSICS_METHOD_CLASSES = [
    METHOD_CLASS_RELATIVE,
    METHOD_CLASS_ABSOLUTE,
]

# Short forms for the leaderboard column - the full option text is written for
# someone choosing on the submit form, and is far too wide for a table cell.
METHOD_CLASS_SHORT = {
    METHOD_CLASS_RELATIVE: "Relative",
    METHOD_CLASS_ABSOLUTE: "Absolute",
    METHOD_CLASS_ML: "ML",
    METHOD_CLASS_OTHER: "Other",
}
METHOD_CLASS_UNKNOWN = "—"

# One row per edge, named on the same principles as the predictions file: the
# identifier column reused for both endpoints of the perturbation, and each
# value column derived from the endpoint with its own uncertainty beside it.
# Derived rather than written out, so renaming the endpoint renames these too.
EDGE_DDG_SUFFIX = "_ddg"
EDGE_IDENTIFIER_COLUMNS = [
    f"{IDENTIFIER_COLUMNS[0]}_A",
    f"{IDENTIFIER_COLUMNS[0]}_B",
]
EDGE_DDG_COLUMNS = [
    col
    for endpoint in REGRESSION_ENDPOINTS
    for col in (
        f"{endpoint}{EDGE_DDG_SUFFIX}",
        f"{endpoint}{EDGE_DDG_SUFFIX}{REGRESSION_UNCERTAINTY_SUFFIX}",
    )
]
EDGE_CSV_COLUMNS = EDGE_IDENTIFIER_COLUMNS + EDGE_DDG_COLUMNS
EDGE_CSV_EXAMPLE_MD = (
    "```csv\n"
    + ",".join(EDGE_CSV_COLUMNS)
    + "\nA_007,A_031,-0.42,0.18"
    + "\nA_031,A_042,0.91,0.22\n```"
)

# -------------------------------- Method Disclosure -----------------------------------
# Shown as its own form on the Submit tab, separate from the private contact
# details. These describe *how* a prediction was made, and unlike the contact
# fields they are intended to be publishable alongside the result.
#
# `required` is read at render time and at validation time, so switching a field
# between required and optional is a one-line change here - nothing in
# submission.py needs touching.
METHOD_DETAIL_FIELDS: list[dict] = [
    {
        "key": "pose_prediction",
        "classes": PHYSICS_METHOD_CLASSES,
        "label": "Compound pose prediction method",
        "required": True,
        "lines": 2,
        "placeholder": "e.g. docked with Vina/GNINA; aligned to the reference "
        "crystal ligand; cofolded with OpenFold-3",
        "info": "How the starting bound conformer of each compound was obtained.",
    },
    {
        "key": "protonation",
        "classes": PHYSICS_METHOD_CLASSES,
        "label": "Protonation state prediction method",
        "required": True,
        "lines": 2,
        "placeholder": "e.g. Epik pH 7.4 for ligands; PROPKA for the protein; "
        "His51 set to HIE",
        "info": "Ligand and protein, including any residue you set by hand.",
    },
    {
        "key": "protein_prep",
        "classes": PHYSICS_METHOD_CLASSES,
        "label": "Protein preparation method",
        "required": True,
        "lines": 2,
        "placeholder": "e.g. construct used, missing loop treatment, "
        "capping, minimisation protocol",
        "info": "Which construct, and what was done to it before simulation.",
    },
    {
        "key": "forcefields",
        "classes": PHYSICS_METHOD_CLASSES,
        "label": "Force fields used",
        "required": True,
        "lines": 3,
        "placeholder": "e.g. ligand: OpenFF Sage 2.2.0; protein: Amber ff14SB; "
        "water: OPC",
        "info": "Ligand, protein and water, each with its version.",
    },
    {
        "key": "alchemical_engine",
        "classes": PHYSICS_METHOD_CLASSES,
        "label": "Alchemical engine",
        "required": True,
        "lines": 1,
        "placeholder": "e.g. OpenFE 1.x, FEP+, TIES, AMBER TI, GROMACS",
        "info": "The software that ran the free energy calculation, with version.",
    },
    {
        "key": "topology",
        "classes": PHYSICS_METHOD_CLASSES,
        "label": "Topology method",
        "required": True,
        "lines": 2,
        "placeholder": "e.g. single topology; hybrid topology; dual topology",
        "info": "How the two end states were represented in the alchemical "
        "transformation.",
    },
    {
        "key": "sampling",
        "classes": PHYSICS_METHOD_CLASSES,
        "label": "Sampling details",
        "required": True,
        "lines": 3,
        "placeholder": "e.g. 12 lambda windows, 5 ns per window, 3 replicates, "
        "HREX, 2 fs timestep, OPC water",
        "info": "Lambda schedule, simulation length, replicates, water model, "
        "anything that sets the cost of the calculation.",
    },
    {
        "key": "charge_handling",
        "classes": PHYSICS_METHOD_CLASSES,
        "label": "Charge-change handling",
        "required": False,
        "lines": 3,
        "placeholder": "e.g. co-alchemical ion; counterion insertion with a "
        "salt buffer; not applicable - no charge-changing edges in our network",
        "info": "In case you found there are formal charge changes between compounds, "
        "how were they treated - and anything else about sampling those "
        "edges worth knowing.",
    },
    {
        "key": "network_design",
        "label": "Network design and per-compound estimation",
        "required": False,
        # Only meaningful for edge-based methods, so it is rendered inside the
        # perturbation-network section and appears with it.
        "classes": [METHOD_CLASS_RELATIVE],
        "lines": 4,
        "placeholder": "e.g. LOMAP minimal spanning network; star network from "
        "A_007; hand-curated edges. Per-compound values by MLE "
        "(cinnabar/DiffNet).",
        "info": "1: how the perturbation edges were chosen. 2: how the "
        "per-compound potencies you submitted were derived from those edge "
        "DDGs - e.g. MLE (cinnabar/DiffNet), weighted least squares, etc. ",
    },
    # --- machine-learning submissions -------------------------------------
    # One free-text box rather than a structured set. An ML submission has no
    # force field, sampling protocol or pose to describe, and the things that
    # do matter - what it learned from, how it was validated - are easier to
    # write as prose than to fit into fixed fields.
    {
        "key": "ml_methods",
        "label": "Methods",
        "required": True,
        "classes": [METHOD_CLASS_ML],
        "lines": 12,
        "placeholder": (
            "A short methods section. For example:\n\n"
            "Chemprop v2.0 D-MPNN with a 2-layer FFN head, trained to predict "
            "pIC50 and converted to \u0394G as -1.364 x pIC50.\n\n"
            "Training data: 3,140 ZIKV NS2B-NS3 pIC50 values from ChEMBL 35 "
            "(exact relations, pChEMBL only), plus 9,800 flavivirus protease "
            "actives as an auxiliary task. "
            "Representation: learned graph embeddings concatenated with 200 "
            "RDKit descriptors, standardised.\n\n"
            "Validation: Bemis-Murcko scaffold split, 5-fold; hyperparameters "
            "chosen by nested CV on the training folds only. Held-out scaffold "
            "RMSE 0.71 log units.\n\n"
            "Uncertainty: standard deviation across a 10-model ensemble "
            "(different seeds and folds)."
        ),
        "info": (
            "Please cover: the model and library version; what it was trained "
            "on, how many compounds and from where; whether any training data "
            "contains close analogues of the test set "
            "; how molecules were represented; how you validated and chose "
            "hyperparameters (random splits flatter a model on a congeneric "
            "series, so say which split you used); and how the uncertainty "
            "column was produced. Anything else you think gave you an edge is "
            "welcome."
        ),
    },
    {
        "key": "other_methods",
        "label": "Methods",
        "required": True,
        "classes": [METHOD_CLASS_OTHER],
        "lines": 12,
        "placeholder": (
            "A short methods section. For example:\n\n"
            "MW-corrected docking scores: GNINA 1.3 (CNNscore, "
            "crossdock_default2018_ensemble) against the reference crystal "
            "structure, with a linear molecular-weight correction fitted on a "
            "held-out congeneric series and the corrected score mapped onto "
            "\u0394G in kcal/mol.\n\n"
            "Or: docking poses rescored with a short MM-GBSA single-trajectory "
            "calculation after restrained minimisation, then blended 50/50 "
            "with a ligand-only QSAR model.\n\n"
            "Or: an alchemical calculation on part of the set and an empirical "
            "score on the rest - say which compounds got which, and why.\n\n"
            "Uncertainty: how the uncertainty column was produced."
        ),
        "info": (
            "Describe the whole pipeline end to end, in enough detail that "
            "someone could repeat it: what produced the poses, what produced "
            "the score, and how anything empirical was fitted and on what "
            "data. If your method combines components, say how they were "
            "weighted or combined. Please also cover how the uncertainty "
            "column was produced. Anything else you think gave you an edge is "
            "welcome."
        ),
    },
    {
        "key": "compute",
        "label": "GPU hours and hardware",
        "required": False,
        "lines": 2,
        "placeholder": "e.g. ~900 GPU-hours total on 4x A100 80GB",
        "info": "Total GPU hours spent on this submission, and what it ran on. "
        "If you do not have access to exact numbers, a rough estimate is also helpful",
    },
    {
        "key": "nonstandard",
        # Physics-based classes only: an ML submission describes anything
        # unusual in its own free-text Methods box instead.
        "classes": PHYSICS_METHOD_CLASSES,
        "label": "Non-standard settings worth sharing",
        "required": False,
        "lines": 4,
        "placeholder": "Anything you did differently that you think gave you an "
        "edge - a custom charge model, a restraint scheme, a reweighting step, "
        "a hand-fixed binding mode.",
        "info": "Optional; this is what the challenge analysis will draw on"
        "to explain why some submissions did better than others.",
    },
]


def method_field_applies(spec: dict, method_class: str) -> bool:
    """Whether a method-detail field is asked of a given method class.

    A field with no ``classes`` key applies to everyone. This is the single
    place that decides it, so the form and the validator cannot disagree - a
    field the participant was never shown must never be able to reject them.
    """
    classes = spec.get("classes")
    return classes is None or method_class in classes


# -------------------------------- Structure Track Params -------------------------------

# Turn the structure track on or off. Like the activity flags above this shows or
# hides the track's Submit-tab option; unlike them it also shows/hides the
# structure leaderboard tab (which additionally needs STRUCTURE_ENDPOINTS to be
# non-empty — see leaderboards.py). Edit the page markdown to match when you flip
# it.
STRUCTURE_TRACK_LIVE = False
# TODO: must equal backend.config.STRUCTURE_DATASET_SIZE (0 / unused if this
# challenge has no structure track).
STRUCTURE_DATASET_SIZE = 54

# Structure track's single leaderboard slug. Must mirror
# backend.config.STRUCTURE_ENDPOINTS.
STRUCTURE_NAME = "Structure Prediction"
STRUCTURE_ENDPOINTS = ["structure"]

# ------------------------------- Useful functions -------------------------------------


def _submission_schema_row(column: str, dtype: str, description: str) -> str:
    return f"| `{column}` | {dtype} | {description} |"


def _endpoint_schema_row(endpoint: str, kind: str) -> str:
    """Build a submission schema table row for one regression/classification endpoint."""
    if kind == "regression":
        return _submission_schema_row(
            endpoint, "float", f"Predicted value for `{endpoint}`"
        )
    return _submission_schema_row(
        endpoint,
        "bool",
        f"Predicted class label for `{endpoint}` (`True`/`False` or `1`/`0`)",
    )


def _uncertainty_schema_row(endpoint: str) -> str:
    """Build a submission schema table row for one endpoint's uncertainty column."""
    return _submission_schema_row(
        f"{endpoint}{REGRESSION_UNCERTAINTY_SUFFIX}",
        "float",
        f"Uncertainty estimate for `{endpoint}`, in the same units as the prediction",
    )


# Single source of truth for each track's submission file column schema — shown on
# both the Submit tab (submission.py) and in the FAQ, generated from
# REGRESSION_ENDPOINTS / CLASSIFICATION_ENDPOINTS so the two can't drift out of sync
# with each other or with the actual validation logic (which checks
# REQUIRED_REGRESSION_COLUMNS/REQUIRED_CLASSIFICATION_COLUMNS).
def _schema_table_md(rows: list[str]) -> str:
    return "\n".join(
        [
            "| Column Name | Type | Description |",
            "| :--- | :--- | :--- |",
            *[
                _submission_schema_row(
                    col,
                    "string",
                    IDENTIFIER_COLUMN_DESCRIPTIONS.get(col, "Compound identifier"),
                )
                for col in IDENTIFIER_COLUMNS
            ],
            *rows,
        ]
    )


SUBMISSION_SCHEMA_TABLE_REGRESSION_MD = _schema_table_md(
    [
        row
        for endpoint in REGRESSION_ENDPOINTS
        for row in (
            _endpoint_schema_row(endpoint, "regression"),
            _uncertainty_schema_row(endpoint),
        )
    ]
)
SUBMISSION_SCHEMA_TABLE_CLASSIFICATION_MD = _schema_table_md(
    [_endpoint_schema_row(e, "classification") for e in CLASSIFICATION_ENDPOINTS]
)


def _example_row(identifiers: tuple[str, str], values: list) -> str:
    return ",".join([*identifiers, *[str(v) for v in values]])


def _csv_example_md(endpoint_columns: list[str], example_rows: list[list]) -> str:
    for identifiers, values in example_rows:
        if len(identifiers) != len(IDENTIFIER_COLUMNS) or len(values) != len(
            endpoint_columns
        ):
            raise ValueError(
                "CSV example rows must supply exactly one value per column: expected "
                f"{len(IDENTIFIER_COLUMNS)} identifier(s) and {len(endpoint_columns)} "
                f"value(s), got {len(identifiers)} and {len(values)}"
            )
    header = ",".join(IDENTIFIER_COLUMNS + endpoint_columns)
    rows = "\n".join(
        _example_row(identifiers, values) for identifiers, values in example_rows
    )
    return f"""```
{header}
{rows}
...
```"""


SUBMISSION_CSV_EXAMPLE_REGRESSION_MD = _csv_example_md(
    REGRESSION_PREDICTION_COLUMNS,
    [
        (("A_001", "CCO"), [-3.28, 0.31]),
        (("A_002", "c1ccccc1"), [-6.92, 0.44]),
    ],
)
SUBMISSION_CSV_EXAMPLE_CLASSIFICATION_MD = _csv_example_md(
    CLASSIFICATION_ENDPOINTS,
    [
        (("A_001", "CCO"), [True] * len(CLASSIFICATION_ENDPOINTS)),
        (("A_002", "c1ccccc1"), [False] * len(CLASSIFICATION_ENDPOINTS)),
    ],
)

# ------------------------------- Challenge Page Content -------------------------------

# Challenge page content
#
# The four markdown blocks below are all the challenge-specific prose on the
# Space. They are placeholder skeletons — replace the <ANGLE_BRACKET> text and
# work through every "TODO" comment. Where each block renders:
#   PAGE_TITLE           -> browser tab / Gradio app title (app.py)
#   HEADER_MARKDOWN       -> top of the landing / Leaderboard tab (app.py)
#   HOW_TO_PARTICIPATE_MD -> spliced into ABOUT_MD during phases 1-2
#   ABOUT_MD             -> the "About" tab
#   FAQ_MD              -> the "About / FAQ" tab
# Keep everything challenge-specific here; app.py / leaderboards.py / submission.py
# only import these names.

PAGE_TITLE = "Blind Challenge: Alchemistry 2027"

# TODO: fill in. Keep to a one-line title + 2-4 sentences on what participants
# predict and why it matters, then the "go to Leaderboard / Submit" pointer, then
# the timeline bullets. Rendered at the top of the landing / Leaderboard tab.
# One line per phase, so the header can never advertise a portal that is shut or a
# leaderboard that has nothing in it. Keep in step with CURRENT_PHASE above.
CHALLENGE_STATUS_LINE = {
    0: "🕒 **Status: not yet open.** Submissions open 2026-11-01.",
    1: "🟢 **Status: open for submissions.**",
    2: "🟢 **Status: open for submissions.** An intermediate leaderboard has been released.",
    3: "🔴 **Status: closed.** Submissions are no longer accepted; the final leaderboard is being prepared.",
    4: "🏁 **Status: complete.** The final leaderboard has been released.",
}[CURRENT_PHASE]

# Phase 0 and 3+ have no portal to send anyone to.
_HEADER_CALL_TO_ACTION = (
    "The **Submit** tab opens when the challenge begins. Until then, the **About** tab "
    "covers the target, the dataset and how submissions are scored."
    if CURRENT_PHASE == 0
    else (
        "The **Submit** tab is closed. See the **Leaderboard** tabs for standings."
        if CURRENT_PHASE in [3, 4]
        else "Go to the **Leaderboard** to see current standings. To participate, head to "
        "the **Submit** tab to upload your predictions. **You can participate anonymously**."
    )
)

HEADER_MARKDOWN = f"""## Blind Challenge: Alchemistry 2027 🧬
Predicting biochemical potencies for a Dengue-2 NS2B-NS3 protease using
alchemical free energy calculations. These calculations are widely used in drug discovery
but lack prospective blind challenges to probe the field's progress and limitations.

{CHALLENGE_STATUS_LINE}

{_HEADER_CALL_TO_ACTION}

Want to discuss the challenge, or do you have any questions? Join our Discord channel `#🦟alchemistry-2027-challenge` on the [OpenADMET server](https://discord.gg/Vmp8cfjQHB)!

**Challenge Timeline**:
* Submissions open 2026-11-01.
* Intermediate submission deadline is 2027-01-15.
* An intermediate leaderboard will be released 2027-01-25.
* Submissions will close on 2027-03-25.
"""

# TODO: fill in. Rendered inside ABOUT_MD while CURRENT_PHASE is 1 or 2.
HOW_TO_PARTICIPATE_MD = f"""## ✅ How to Participate

1. **Register:** Create an account with Hugging Face.
2. **Get the Data:** Download the test set from the [challenge dataset page]({DATASET_DOWNLOAD_LINK}).
3. **Walk through the Tutorial:** Check out the baseline notebooks and validation scripts in the [challenge tutorial repository]({TUTORIAL_LINK}).
4. **Disclosures:** Fill in the prescribed set of information about your submission, where applicable.
5. **Join the Community:** Get support, ask questions, and collaborate in the `#🦟alchemistry-2027-challenge` channel on our [Discord](https://discord.gg/Vmp8cfjQHB).
6. **Submit:** Upload your predictions via the **Submit** tab.

---"""

# TODO: fill in every <...> section below. Suggested sections (delete any that do
# not apply to this challenge): Background (why the endpoint matters) · The
# Dataset (how train/test were built, sizes) · Developing the Assay (optional) ·
# The Challenge Tracks (one paragraph per track + its scoring) · Timeline ·
# Acknowledgements. Rendered on the "About" tab.
ABOUT_MD = f"""
# Blind Challenge: Alchemistry 2027

The Alchemistry 2027 committee is hosting a blind challenge in collaboration with
ASAP Discovery, OpenADMET and OpenBind.

> **Looking for an antiviral pose prediction challenge? This is **not** the OpenBind Blind Challenge.**
> The [first OpenBind Blind Challenge](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1)
> is a **pose prediction** challenge: predicting protein-ligand complexes for ~400
> compounds against the **Zika virus** NS2B-NS3 protease
> ([announcement](https://openbind.uk/news/the-first-openbind-blind-challenge-is-now-live/)).
> This challenge asks for **binding affinities** against the **dengue virus serotype 2**
> NS2B-NS3 protease. The two targets are close relatives and both challenges are hosted
> in collaboration with OpenADMET. You are welcome in both.

## Background: Why This Matters

There are many static benchmarks available for the field of alchemical free energy
calculations. Although they are useful in comparing between alchemical methods, they
do not realistically represent a prospective scenario where experimental potency
measurements are unknown. A true prospective scenario does not allow scientists
to optimize their setup strategy for ligand-protein systems (protonation states,
ligand poses, etc) against experimental values. In this challenge, we will probe
the field's current status of performance on a fully prospective setting.

The target of interest is the Dengue-2 NS2B-NS3 protease, which is a key enzyme
in the viral replication cycle of the Dengue virus. Dengue-2 is a prolific serotype
of the Dengue virus, which is a mosquito-borne virus that causes Dengue fever, a
disease that affects millions of people worldwide. The Dengue virus is a significant
public health concern, particularly in tropical and subtropical regions but with
projected expansion to northern territories due to climate change. The NS2B-NS3
protease is essential for the virus's replication and maturation, making it a prime
target for antiviral drug development.

---

## The Dataset

The set of **{ACTIVITY_DATASET_SIZE} compounds** comes from ASAP Discovery Consortium's open **pan-flavivirus
antiviral programme**, and was explored during **hit-to-lead and lead-optimisation** against
the dengue virus serotype 2 NS2B-NS3 protease. It is a congeneric series: the compounds share
a common scaffold and differ by substituent, so the potency differences between them are the
kind that relative free energy methods are designed to resolve. 

Every measurement was made in-house under a single protocol, so the values are internally
consistent rather than aggregated from the literature.

### How the data were produced

- **Protein construct** — a NS2B-cofactor / NS3-protease fusion, expressed and purified as
  described in the
  [construct protocol](https://www.protocols.io/view/dengue-virus-serotype-2-ns2b-ns3-protease-fusion-c-4r3l2qqdpl1y/v2).
- **Crystal structure** — the co-expressed DENV2 NS2B-NS3 protein was concentrated to
  ~15 mg/ml for crystallisation, which was performed using the sitting-drop vapour
  diffusion method at 20 °C. The crystals were obtained in a solution of 30% w/v
  PEG6000, 0.01 M zinc chloride, 0.1 M Tris pH 7.5, 10% w/v ethylene glycol. The
  resolution is relatively poor (2.6 Å). The ligand was placed by *soaking*: crystals were grown 
  apo in the conditions above, and compound was then added directly to the crystallisation well 
  to a final concentration of 10 mM.
- **Potency assay** — a fluorogenic FRET assay, described in the
  [assay protocol](https://www.protocols.io/view/assay-for-screening-of-compounds-that-inhibit-enzy-kqdg32m87v25/v1).
  Cleavage of the substrate by the protease releases a fluorescent fragment, so enzyme
  activity is read directly as fluorescence, and inhibition is measured as a dose-response.

### Target Enabling Package

ASAP publishes an open **Target Enabling Package** for this target,
[ASAP-DENV-NS2B-NS3](https://asapdiscovery.org/outputs/target-enabling-packages/#ASAP-DENV-NS2B-NS3),
collecting the reagents and methods behind it in one place: expression constructs for both the
active protease and a catalytically inactive mutant, purification procedures, the biochemical
activity assay, and reproducible crystallisation conditions used for fragment screening.
Useful background if you want to understand the system you are modelling.

Alongside it, ASAP's
[Target Candidate Profile](https://docs.google.com/presentation/d/1uZht18ZJnHuwMtwxY4prDBSl4SFMK-ics4ERhDgiJ2s/edit?slide=id.g285bac68500_0_340#slide=id.g285bac68500_0_340)
(TCP) sets out the criteria a molecule against this target would have to meet to be
progressed as a candidate — the potency, selectivity, and ADME properties that define
success for the programme these compounds came from.

---

## 🧪 The Challenge Track

<div class="sub-card req">
  <h4><span class="pill req">Required</span> Per-compound ΔG</h4>
  <p>One binding free energy per test-set compound, <b>in kcal/mol</b>, each with an
  uncertainty estimate <b>in kcal/mol</b>, submitted as a CSV. This is the only quantity
  the leaderboard scores.</p>
</div>

<div class="sub-card req">
  <h4><span class="pill req">Required</span> Per-edge ΔΔG
  <em style="font-weight:400;opacity:.7;font-size:.85rem">— relative methods only</em></h4>
  <p>If your method is edge-based (FEP, TI, NEQ), a second CSV listing every perturbation
  in your network with its relative free energy and uncertainty, <b>in kcal/mol</b>.
  Absolute methods (ABFE, etc.) have no network and are not asked for one — you tell us
  which applies when you submit.</p>
</div>

So that we can untangle which strategies work best on this dataset, we also ask for:

<div class="sub-grid">
  <div class="sub-card opt">
    <h4><span class="pill opt">Requested</span> Predicted poses</h4>
    <p>A <code>.zip</code> holding one PDB or mmCIF per compound, each containing the
    fully prepared and protonated complex. Poses are not scored, and a problem with this
    file will never reject your predictions.</p>
  </div>
  <div class="sub-card opt">
    <h4><span class="pill opt">Requested</span> Method metadata</h4>
    <p>A short form on the <b>Submit</b> tab: how you predicted poses and protonation
    states, how you prepared the protein, which alchemical engine and topology you used,
    and your sampling protocol — plus, for relative methods, how your network was
    designed and how per-compound values were estimated from it.</p>
  </div>
</div>

---

{HOW_TO_PARTICIPATE_MD if CURRENT_PHASE in [1, 2] else ""}

## 📅 Timeline

*All submission deadlines are 23:59 UTC.*

| Date | Action |
|:--- |:--- |
| 2026-10-22 | Challenge announced |
| 2026-11-01 | Test set released; submissions open 🚀 |
| 2027-01-15 (23:59 UTC)** | Deadline for intermediate leaderboard submissions |
| 2027-01-25 | Intermediate leaderboard released |
| 2027-03-25 (23:59 UTC)** | Submissions close 🏁 |
| **From 2027-04-01** | Final leaderboard released; results & talks @ Alchemistry 2027 |

---

## Acknowledgements
Special thanks go to the experimentalists across the ASAP Discovery Consortium without
whom the challenge would not have been possible. 

The data featured in this challenge was generated by ASAP under NIH NIAID Antiviral
Drug Discovery (AViDD) grant U19AI171399. OpenBind received funding from the UK
Department of Science, Innovation and Technology under grant number
G2-SCH-2025-06-16537. The OpenADMET team would like to thank Radial (part of the
Astera Institute (https://ror.org/00ydx1s47)) for continuing support of our blind
challenge efforts.
"""

# TODO: fill in the challenge-specific answers (goal, structure, scoring, label
# definitions). The rate-limit / teams / proprietary-data / open-source / file-
# format answers below are challenge-agnostic and pull details from config —
# leave them unless this challenge's rules differ. Rendered on the "About" tab.
FAQ_MD = f"""
### Frequently Asked Questions

**What is the goal of this challenge?**
predicting the biochemical potency of {ACTIVITY_DATASET_SIZE} compounds binding to 
Dengue-2 NS2B-NS3 protease.

**How is this challenge structured?**
As a single test set that has no significant trainable background data in the public domain.
Participants are asked to use physics-based alchemical free energy calculations to predict
the binding free energy of each compound in the test set.

**I want to participate with colleagues. Should we submit together or separately?**
Please submit under a single Hugging Face account representing your lab or team. Multiple submissions from the same team or lab (i.e., individuals who cooperate intensively to prepare entries) are not permitted.

**Are there limits on submission frequency?**
Yes, submissions are rate-limited to at most once every {HOURS_BETWEEN_SUBMISSIONS} hours per track. Only your latest valid submission counts toward the live leaderboard standings. Please run the validation script before uploading!

**Where do I ask technical questions?**
For technical questions regarding dataset schema, infrastructure, or submission mechanics, use the `#🦟alchemistry-2027-challenge` [channel on the Discord](https://discord.gg/Vmp8cfjQHB).

---

#### Evaluation & Scoring

**How are predictions evaluated?**
We use Kendall's tau as a primary metric because it is interpretable and represents the primary purpose of alchemical methods: ranking candidates for synthesis. No singular statistical metric is a catch-all description of the quality of a regression problem, so as secondary metrics we adhere to alchemical best practices by also using mean absolute error (MAE) and pearson R2. 

**Does the live leaderboard only score some of the compounds or the full test set?**
The live leaderboard scores your submission against half the test set ({LIVE_LEADERBOARD_SUBSET_SIZE} of the {ACTIVITY_DATASET_SIZE} compounds). The interim and final leaderboards score against all {ACTIVITY_DATASET_SIZE}. At all times, you submit predictions for all {ACTIVITY_DATASET_SIZE}. This is a guard against tuning to the leaderboard. By holding half back, the compounds that decide the final ranking never return a score to anyone during the challenge. No amount of probing can tune against them.

The live board is still honest feedback — your workflow works, your predictions are the right sign and magnitude, roughly where you stand. Your live and final scores will differ, and a strong live score is only a suggestion towards a strong final one.

---

#### Data, Rules & Submissions

**I noticed three test set compounds are noted as racemic in their CXSMILES. Is that correct?**
Yes! We are presenting this blind challenge as a realistic drug discovery scenario. For these three points, we have potency measurements on the racemic mixture. It's up to you to figure out how to deal with predicting this.

**Can I use external or proprietary data to train my models?**
We ask that you use alchemical free energy calculations as your primary engine for 
predicting binding free energies. However, you may use any external or proprietary
data to augment your calculations, as long as you disclose it in your submission metadata.

**Am I required to open-source my code?**
Open-sourcing code is strongly encouraged (and required if you want to win kudos from the community or qualify for novel recognition), but not strictly mandatory for standard leaderboard ranking. When submitting, tick the *"Open Source Code"* checkbox and provide a link to your public repository. This will need to be a publicly accessible link at submission time, and will be displayed on the leaderboard.

**Will there be a summary preprint paper?**
No. To maximize open-science velocity and release datasets as quickly as possible, we publish detailed post-challenge writeups, deep-dive benchmarks, and analysis as **blog posts** rather than traditional preprints. Participants are actively encouraged to publish their own methods and findings independently! At Alchemistry 2027 there will be multiple participants invited to present their methodology and results.

---

#### Technical & Submission File Formats

**What file formats are required for submission?**

Each track's predictions are submitted as an independent file: a `.parquet` (preferred) or `.csv` file containing exactly {ACTIVITY_DATASET_SIZE} rows (one per test set compound).

**Submission Schema Details**

*Regression track:*

{SUBMISSION_SCHEMA_TABLE_REGRESSION_MD}

*Rules:*
1. Each file must contain exactly {ACTIVITY_DATASET_SIZE} rows—no more, no fewer.
2. Column names are case-sensitive and must match exactly.
3. All prediction columns in a given file are required and must be fully populated for every row: numeric predictions must be finite floats (no `NaN`, `inf`, or `-inf`) and class labels must be valid booleans.
4. Each track's predictions are scored independently and ranked on separate leaderboards (see "Evaluation & Scoring" above).

**Where can I find the submission validation script?**
Validation scripts will be released on GitHub. Always run the validation script locally before uploading to avoid failed submission attempts.

**My entry hasn't appeared on the leaderboard. What should I do?**
First, check the `#🦟alchemistry-2027-challenge-submissions` channel on Discord for automated receipts and error logs. If your submission failed validation, re-run the local validation script against your file. If no receipt appears after 2 hours, post a message in `#🦟alchemistry-2027-challenge` for help.
"""
