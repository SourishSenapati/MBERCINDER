"""Submission persistence — uploads prediction files and metadata to S3.

Architecture
------------
Each submission is stored in S3 under a deterministic prefix::

    s3://{S3_BUCKET}/submissions/{track}/{username}/{submission_id}/
        metadata.json       <- Submission model serialised as JSON
        {original_filename} <- The uploaded prediction file

A scheduled AWS Lambda function (``backend/lambda_handler.py``) polls this
prefix for unscored submissions, runs evaluation, and writes scores back.

Environment variables
---------------------
S3_BUCKET
    Name of the S3 bucket (required at runtime, not at import time).
AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_DEFAULT_REGION
    Standard boto3 credentials — set via HuggingFace Space secrets.
"""

import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import boto3
import gradio as gr
import numpy as np
import pandas as pd
from config import (
    method_field_applies,
    ACTIVITY_DATASET_SIZE,
    AWS_DEFAULT_REGION,
    CLASSIFICATION_ENDPOINTS,
    COOLDOWN_BYPASS_USERS,
    DATASET_DOWNLOAD_LINK,
    EDGE_CSV_COLUMNS,
    EDGE_DDG_COLUMNS,
    EDGE_IDENTIFIER_COLUMNS,
    HOURS_BETWEEN_SUBMISSIONS,
    EDGE_CSV_EXAMPLE_MD,
    METHOD_CLASSES,
    METHOD_CLASS_ML,
    METHOD_CLASS_OTHER,
    METHOD_CLASS_RELATIVE,
    METHOD_DETAIL_FIELDS,
    PHYSICS_METHOD_CLASSES,
    RELATIVE_NA_SUBMIT_NOTE,
    SPACE_DIRECT_URL,
    REGRESSION_ENDPOINTS,
    REGRESSION_PREDICTION_COLUMNS,
    REGRESSION_UNCERTAINTY_SUFFIX,
    REQUIRED_CLASSIFICATION_COLUMNS,
    REQUIRED_REGRESSION_COLUMNS,
    S3_BUCKET,
    STRUCTURE_DATASET_SIZE,
    SUBMISSION_CSV_EXAMPLE_CLASSIFICATION_MD,
    SUBMISSION_CSV_EXAMPLE_REGRESSION_MD,
    SUBMISSION_SCHEMA_TABLE_CLASSIFICATION_MD,
    SUBMISSION_SCHEMA_TABLE_REGRESSION_MD,
    TUTORIAL_LINK,
)
from loguru import logger
from models import Submission
from utils import _safeify_username, validate_model_details

# Gradio wires *real* OAuth only when it believes it is on a Space
# (SYSTEM=spaces, set in the Dockerfile) and HF has injected the OAuth client
# credentials (hf_oauth: true in README.md). In a Space missing those
# credentials it silently falls back to its local mock, which requires a
# developer token and raises at import time — taking the whole Space down.
# Off-Space (local dev) the mock is the intended path, so allow it there.
_IN_SPACE = os.environ.get("SPACE_ID") is not None
_LOGIN_AVAILABLE = os.environ.get("OAUTH_CLIENT_ID") is not None or not _IN_SPACE

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def render_submission_tab(
    phase: int,
    regression_active: bool,
    classification_active: bool,
    structure_track_live: bool,
) -> None:
    """Render the submission tab content based on the current challenge phase.

    ``regression_active`` / ``classification_active`` / ``structure_track_live``
    each gate whether that track's schema block and Track radio option appear —
    submissions only, not leaderboards.
    """
    if phase == 0:
        gr.Markdown("""
# Submission Portal (Coming Soon)
The submission portal will open when the challenge begins. Please check back once the challenge opens.
""")
    elif phase in [3, 4]:
        gr.Markdown("""
# Submission Portal (Closed)
The submission portal is now closed. Thank you for your participation!

If you were unable to get your submission in before the deadline, please contact us through Discord and we *may* be able to help.
""")
    else:
        gr.Markdown("""# Submit Your Predictions""")
        intro_markdown = f"""New to the challenge? See the [challenge tutorial]({TUTORIAL_LINK}) for a step-by-step walkthrough of data loading, model building, and preparing your submission. The tutorial repository also includes a validation script to check your files before uploading. The test set is available on the [HuggingFace dataset page]({DATASET_DOWNLOAD_LINK})."""

        regression_markdown = f"""
#### Regression Track
Submit a **`.parquet` or `.csv`** file with exactly **{ACTIVITY_DATASET_SIZE} rows** and {len(REQUIRED_REGRESSION_COLUMNS)} columns — a numeric prediction and its uncertainty estimate for every compound, no `NaN` or `inf`:

⚠️ All the submitted values' units should be in kcal/mol! ⚠️
{SUBMISSION_SCHEMA_TABLE_REGRESSION_MD}

**Example (CSV):**
{SUBMISSION_CSV_EXAMPLE_REGRESSION_MD}
"""
        classification_markdown = f"""
#### Classification Track
Submit a **`.parquet` or `.csv`** file with exactly **{ACTIVITY_DATASET_SIZE} rows** and {len(REQUIRED_CLASSIFICATION_COLUMNS)} columns — a boolean prediction for each of the {len(CLASSIFICATION_ENDPOINTS)} classification endpoints, for every compound:

{SUBMISSION_SCHEMA_TABLE_CLASSIFICATION_MD}

**Example (CSV):**
{SUBMISSION_CSV_EXAMPLE_CLASSIFICATION_MD}
"""
        structure_markdown = f"""
#### Structure Track
Submit a **`.zip`** archive containing exactly **{STRUCTURE_DATASET_SIZE} `.pdb` files**, one per compound, named after the compound identifier (e.g. `x00011-1.pdb`). Each file must be a full protein–ligand complex with the ligand residue named **`LIG`**.
"""
        submission_markdown = intro_markdown
        if regression_active:
            submission_markdown += regression_markdown
        if classification_active:
            submission_markdown += classification_markdown
        if structure_track_live:
            submission_markdown += structure_markdown
        gr.Markdown(submission_markdown)

        with gr.Row():
            # --- Column 1: Leaderboard identity ---
            with gr.Column(scale=1):
                gr.Markdown("### Leaderboard Identity")
                gr.Markdown(
                    "Sign in with Hugging Face to submit. Your submission is "
                    "recorded under the account you log in with — this is what "
                    "the leaderboard and the submission cooldown are keyed on."
                )
                if _LOGIN_AVAILABLE:
                    gr.LoginButton()
                    # Chrome drops the sign-in cookie while the app is embedded
                    # in the Hub page (see config.SPACE_DIRECT_URL), so the
                    # button can loop or never flip to "Logout". Opening the
                    # Space on its own origin is the reliable route.
                    gr.Markdown(
                        "Button still says *Sign in* after signing in, or the "
                        "page reloads until the browser reports too many "
                        "redirects? Chrome blocks the sign-in cookie while this "
                        "page is embedded in the Hub. "
                        f"**[Open the challenge in its own tab]({SPACE_DIRECT_URL}/)** "
                        "and sign in there — same form, no embed."
                    )
                else:
                    # Rendering a LoginButton here would make Gradio attach its
                    # local OAuth mock and kill the container at startup.
                    gr.Markdown(
                        "⚠️ Sign-in is temporarily unavailable, so submissions "
                        "cannot be accepted right now. Please report this in "
                        "Discord — it is a misconfiguration on our side, not "
                        "anything you did."
                    )
                user_alias = gr.Textbox(
                    label="Alias (Optional display name for the leaderboard. "
                    "Anonymous by default.)",
                    placeholder="Chemprop Wizard",
                )
                anon_checkbox = gr.Checkbox(
                    label="Submit anonymously (show alias instead of username on "
                    "leaderboard and Discord submission validation bot)",
                    value=True,
                )
                proprietary_data_checkbox = gr.Checkbox(
                    label="I used proprietary data (not publicly available) to augment/finetune my alchemical method",
                    value=False,
                    info="Displayed publicly on the leaderboard.",
                )
                open_code_checkbox = gr.Checkbox(
                    label="My method is open-source and publicly available",
                    value=False,
                    info="Include a link to your code as your model report.",
                )

            # --- Column 2: Contact & publication details ---
            with gr.Column(scale=1):
                gr.Markdown("### Contact Information *(optional, private)*")
                participant_name = gr.Textbox(
                    label="Full Name",
                    placeholder="Jane Smith",
                    info="Not displayed publicly; used for publication tracking.",
                )
                discord_username = gr.Textbox(
                    label="Discord Username",
                    placeholder="janesmith#1234",
                )
                email = gr.Textbox(
                    label="Email",
                    placeholder="jane@example.com",
                )
                affiliation = gr.Textbox(
                    label="Affiliation",
                    placeholder="University / Company",
                )
                model_tag = gr.Textbox(
                    label="Method Report Link",
                    placeholder="https://...",
                    info="Required before the deadline to appear on the final "
                    "leaderboard. Required if you have checked the open-source code "
                    "box. Must be a reachable link that starts with 'https://'.",
                )
            # --- Column 3: Track & file ---
            with gr.Column(scale=1):
                gr.Markdown("### Submission")
                tracks = []
                if regression_active:
                    tracks.append("Regression Prediction")
                if classification_active:
                    tracks.append("Classification Prediction")
                if structure_track_live:
                    tracks.append("Structure Prediction")
                # With only one track active the radio offers a single option,
                # so it asks the participant to confirm a choice that has
                # already been made for them. Carry the value in state instead
                # and show the selector only when there is a real choice - which
                # keeps this correct if a second track is ever switched on.
                if len(tracks) > 1:
                    track_select = gr.Radio(tracks, label="Track *")
                else:
                    track_select = gr.State(tracks[0] if tracks else "")
                file_input = gr.File(label="Upload File *")
                gr.Markdown(
                    "<sub>A CSV file containing per compound predictions, as "
                    "instructed above.</sub>"
                )
                if regression_active:
                    poses_input = gr.File(
                        label="Predicted poses (optional)",
                        file_types=[".zip"],
                    )
                    gr.Markdown(
                        "<sub>A `.zip` of one PDB or mmCIF per compound "
                        "containing the fully prepared and protonated complex. "
                        "Poses are not scored; if they are formatted "
                        "incorrectly your submission still persists.</sub>"
                    )
                else:
                    poses_input = gr.State(None)

        # --- Method disclosure -------------------------------------------
        # Its own full-width form, deliberately separate from the private
        # contact block: these answers describe the prediction rather than the
        # person, and are meant to be publishable next to the result.
        gr.Markdown("### Method details")
        gr.Markdown(
            "<sub>How the prediction was made. These are published alongside "
            "your result, and are what the challenge write-up will draw on to "
            "explain why some submissions did better than others.</sub>"
        )

        def _method_box(spec: dict) -> gr.Textbox:
            return gr.Textbox(
                label=spec["label"] + (" *" if spec["required"] else ""),
                placeholder=spec.get("placeholder", ""),
                info=spec.get("info", ""),
                lines=spec.get("lines", 2),
            )

        # Two per row keeps the text areas wide enough to actually write in;
        # the free-text box at the end gets the full width because it is the
        # one people will have most to say in.
        method_class_radio = gr.Radio(
            METHOD_CLASSES,
            label="Method class *",
            info="Relative methods produce a network of perturbation edges; "
            "absolute ones do not. This decides whether you are asked for a "
            "network below.",
        )
        relative_na_note = gr.Markdown(
            f"<sub>ℹ️ {RELATIVE_NA_SUBMIT_NOTE}</sub>", visible=False
        )

        # Each field declares which method classes it applies to, and is
        # rendered into the group for those classes. Everything class-specific
        # starts hidden: until a class is picked there is no sensible set of
        # questions to show, and showing the physics ones by default would ask
        # an ML submitter about force fields. Components are collected by key
        # and re-ordered to METHOD_DETAIL_FIELDS order at the end, because the
        # handler zips them against that list.
        method_components: dict[str, gr.Textbox] = {}

        def _render_pairs(specs: list[dict]) -> None:
            for i in range(0, len(specs), 2):
                with gr.Row():
                    for spec in specs[i : i + 2]:
                        with gr.Column(scale=1):
                            method_components[spec["key"]] = _method_box(spec)

        def _for(classes) -> list[dict]:
            return [f for f in METHOD_DETAIL_FIELDS if f.get("classes") == classes]

        with gr.Column(visible=False) as physics_group:
            _render_pairs(_for(PHYSICS_METHOD_CLASSES))

        with gr.Column(visible=False) as ml_group:
            gr.Markdown("#### Model and training data")
            _render_pairs(_for([METHOD_CLASS_ML]))

        # Other/hybrid gets the same single free-text box as ML: the alchemical
        # questions assume a pipeline such a method may not have.
        with gr.Column(visible=False) as other_group:
            gr.Markdown("#### How the predictions were made")
            _render_pairs(_for([METHOD_CLASS_OTHER]))

        # Shown only for relative methods, so nobody else meets a file box they
        # would have to learn to ignore.
        with gr.Column(visible=False) as edges_group:
            gr.Markdown("#### Perturbation network")
            _render_pairs(_for([METHOD_CLASS_RELATIVE]))
            gr.Markdown(
                "<sub>One row per edge, with the relative free energy of that "
                "edge and its uncertainty. Required for relative "
                "methods.</sub>\n\n"
                "⚠️ All the submitted values' units should be in kcal/mol! ⚠️\n\n"
                + EDGE_CSV_EXAMPLE_MD
            )
            edges_input = gr.File(label="Perturbation network CSV *")

        # Asked of everyone, so always visible.
        universal = [f for f in METHOD_DETAIL_FIELDS if f.get("classes") is None]
        _render_pairs(universal[:-1])
        with gr.Row():
            method_components[universal[-1]["key"]] = _method_box(universal[-1])

        method_inputs = [method_components[f["key"]] for f in METHOD_DETAIL_FIELDS]

        def _toggle_method_class(choice: str) -> tuple:
            """Reveal the question set that belongs to the chosen method class."""
            relative = choice == METHOD_CLASS_RELATIVE
            return (
                gr.update(visible=choice in PHYSICS_METHOD_CLASSES),
                gr.update(visible=choice == METHOD_CLASS_ML),
                gr.update(visible=choice == METHOD_CLASS_OTHER),
                gr.update(visible=relative),
                gr.update(visible=relative),
            )

        method_class_radio.change(
            fn=_toggle_method_class,
            inputs=[method_class_radio],
            outputs=[
                physics_group,
                ml_group,
                other_group,
                relative_na_note,
                edges_group,
            ],
        )

        # --- Submit row ---
        with gr.Row():
            with gr.Column(scale=1):
                pass
            with gr.Column(scale=2):
                submit_btn = gr.Button(
                    "Submit predictions", variant="primary", size="lg"
                )
                submit_msg = gr.Textbox(
                    label="Submission Status",
                    lines=2,
                    visible=False,
                    interactive=False,
                )
            with gr.Column(scale=1):
                pass

        submit_btn.click(
            fn=submit_predictions,
            inputs=[
                user_alias,
                anon_checkbox,
                participant_name,
                discord_username,
                email,
                affiliation,
                model_tag,
                proprietary_data_checkbox,
                open_code_checkbox,
                track_select,
                file_input,
                poses_input,
                method_class_radio,
                edges_input,
                *method_inputs,
            ],
            outputs=[submit_msg],
        )


def _inspect_edges_csv(file_path: Path) -> tuple[bool, str]:
    """Validate a perturbation-network CSV.

    Unlike the pose archive this one is rejected when malformed: the per-edge
    DDG values are part of what the challenge asks relative methods to report,
    so a broken file is a broken submission rather than a missing extra.

    Structural problems (wrong columns, unparseable numbers) are errors.
    Network-shape problems are warnings: the Space has no list of the test-set
    compound names, so it can check the shape of the graph but not whether the
    names in it are real.

    Returns:
        tuple[bool, str]: whether the file is acceptable, and either the error
        that rejects it or a note to append to the confirmation message.
    """
    if file_path.suffix.lower() != ".csv":
        return False, (
            f"Error: the perturbation network must be a .csv file, got "
            f"'{file_path.suffix}'."
        )
    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        return False, f"Error: could not read the perturbation network CSV — {exc}"

    missing = [c for c in EDGE_CSV_COLUMNS if c not in df.columns]
    if missing:
        return False, (
            "Error: the perturbation network CSV is missing required column(s): "
            + ", ".join(missing)
            + f". Expected exactly: {', '.join(EDGE_CSV_COLUMNS)}."
        )
    if df.empty:
        return False, "Error: the perturbation network CSV has no rows."

    a_col, b_col = EDGE_IDENTIFIER_COLUMNS
    for col in EDGE_DDG_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isnull().any():
            n = int(values.isnull().sum())
            return False, (
                f"Error: column '{col}' contains {n} non-numeric or empty "
                f"value(s). Every edge needs a numeric value in kcal/mol."
            )
        if np.isinf(values).any():
            return False, f"Error: column '{col}' contains infinite values."

    notes = []
    edges = [
        (str(r[a_col]).strip(), str(r[b_col]).strip()) for _, r in df.iterrows()
    ]
    if any(a == b for a, b in edges):
        notes.append("some edges connect a compound to itself")
    seen = {frozenset(e) for e in edges}
    if len(seen) < len(edges):
        notes.append(f"{len(edges) - len(seen)} duplicate edge(s)")

    nodes = {n for e in edges for n in e}
    if len(nodes) != ACTIVITY_DATASET_SIZE:
        notes.append(
            f"the network spans {len(nodes)} compounds, not {ACTIVITY_DATASET_SIZE}"
        )

    # connected components, by union-find - a disconnected network cannot be
    # tied back to a single reference, which is worth flagging at submission
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    n_components = len({find(n) for n in nodes})
    if n_components > 1:
        notes.append(f"it splits into {n_components} disconnected components")

    if notes:
        return True, (
            f" Note on your network ({len(edges)} edges): "
            + "; ".join(notes)
            + ". It was stored as-is."
        )
    return True, ""


def _inspect_poses_archive(file_path: Path) -> tuple[bool, str]:
    """Check an optional pose archive without ever rejecting the submission.

    Predicted poses are requested, not required, and they are not scored. A
    problem with them must therefore never cost a participant their scored
    predictions - especially given submissions are rate limited, so a rejection
    would put the whole submission behind another wait.

    Returns:
        tuple[bool, str]: whether to store the archive, and a note to append to
        the confirmation message ("" when everything looked fine).
    """
    if file_path.suffix.lower() != ".zip":
        return False, (
            f" Your pose file was not stored: expected a .zip, got "
            f"'{file_path.suffix}'. Your predictions were accepted."
        )
    try:
        with zipfile.ZipFile(file_path) as zf:
            members = [n for n in zf.namelist() if not n.endswith("/")]
    except Exception as exc:
        return False, (
            f" Your pose file was not stored: the archive could not be read "
            f"({exc}). Your predictions were accepted."
        )

    structures = [n for n in members if Path(n).suffix.lower() in (".pdb", ".cif")]
    if not structures:
        return False, (
            " Your pose file was not stored: no .pdb or .cif files were found "
            "inside it. Your predictions were accepted."
        )
    if len(structures) != ACTIVITY_DATASET_SIZE:
        return True, (
            f" Note: your pose archive holds {len(structures)} structures, "
            f"not {ACTIVITY_DATASET_SIZE}. It was stored as-is - poses are not "
            f"scored, so this does not affect your result."
        )
    return True, ""


def upload_submission(
    submission: Submission,
    file_path: Path,
    poses_path: Path | None = None,
    edges_path: Path | None = None,
) -> Submission:
    """Upload the prediction file and serialised metadata to S3.

    On success, returns the submission with ``s3_key`` populated.
    On failure, logs the error and returns the submission unchanged so the
    caller can still surface a user-facing message.

    Args:
        submission (Submission): Validated Submission instance (s3_key will be set
            here).
        file_path (Path): Local path to the uploaded prediction file.
        poses_path (Path | None): Local path to the optional pose archive. It is
            uploaded *after* the predictions, and a failure there is logged but
            leaves the scored submission intact.

    Returns:
        Submission: The submission with s3_key set to the uploaded object key.

    Todo:
        - Consider server-side encryption (SSE-S3 or SSE-KMS).

    """
    bucket = S3_BUCKET
    if not bucket:
        logger.warning(
            "S3_BUCKET not set — submission will not be persisted. "
            "Set S3_BUCKET and AWS credentials as Space secrets to enable storage."
        )
        return submission

    if submission.track == "Structure Prediction":
        canonical_filename = "structures.zip"
    else:
        canonical_filename = f"predictions{Path(file_path).suffix}"
    file_key = f"{submission.s3_prefix}/{canonical_filename}"
    metadata_key = f"{submission.s3_prefix}/metadata.json"
    submission = submission.model_copy(update={"s3_key": file_key})

    try:
        s3 = boto3.client("s3", region_name=AWS_DEFAULT_REGION)

        # Upload prediction file
        logger.info(f"Uploading prediction file to s3://{bucket}/{file_key}")
        s3.upload_file(str(file_path), bucket, file_key)

        # Upload metadata JSON
        logger.info(f"Uploading metadata to s3://{bucket}/{metadata_key}")
        s3.put_object(
            Bucket=bucket,
            Key=metadata_key,
            Body=submission.model_dump_json(indent=2).encode(),
            ContentType="application/json",
        )

        logger.info(f"Submission {submission.submission_id!r} stored successfully.")

    except Exception as exc:
        logger.error(
            f"S3 upload failed for submission {submission.submission_id!r}: {exc}"
        )
        return submission

    # The network is part of what a relative submission reports, so it goes up
    # before the poses; both are written after the predictions so that a
    # failure in either leaves a complete scored submission behind.
    if edges_path is not None:
        edges_key = f"{submission.s3_prefix}/edges.csv"
        try:
            logger.info(f"Uploading perturbation network to s3://{bucket}/{edges_key}")
            s3.upload_file(str(edges_path), bucket, edges_key)
            submission = submission.model_copy(update={"edges_s3_key": edges_key})
        except Exception as exc:
            logger.error(
                f"Network upload failed for submission {submission.submission_id!r} "
                f"(predictions are stored and unaffected): {exc}"
            )

    if poses_path is not None:
        poses_key = f"{submission.s3_prefix}/poses.zip"
        try:
            logger.info(f"Uploading pose archive to s3://{bucket}/{poses_key}")
            s3.upload_file(str(poses_path), bucket, poses_key)
            submission = submission.model_copy(update={"poses_s3_key": poses_key})
        except Exception as exc:
            logger.error(
                f"Pose upload failed for submission {submission.submission_id!r} "
                f"(predictions are stored and unaffected): {exc}"
            )

    if submission.has_edges or submission.has_poses:
        try:
            s3.put_object(
                Bucket=bucket,
                Key=metadata_key,
                Body=submission.model_dump_json(indent=2).encode(),
                ContentType="application/json",
            )
        except Exception as exc:
            logger.error(f"Metadata rewrite failed: {exc}")

    return submission


def _fetch_last_submission_date(track: str, user_id: str) -> datetime | None:
    """Fetch the submission date of the most recent submission for a track and user.

    Args:
        track (str): The track name (e.g., "regression", "classification", or
            "structure").
        user_id (str): The user ID to check for previous submissions.

    Returns:
        datetime | None: The submission date of the most recent submission, or None if
                         no previous submissions are found.

    """
    bucket = S3_BUCKET
    if not bucket:
        logger.warning(
            "S3_BUCKET not set — cannot fetch last submission date. "
            "Set S3_BUCKET and AWS credentials as Space secrets to enable this feature."
        )
        return None

    s3 = boto3.client("s3", region_name=AWS_DEFAULT_REGION)
    prefix = f"submissions/{track}/{user_id}/"
    try:
        response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
        if response["IsTruncated"]:  # Unlikely to be > 1000 submissions per user
            logger.warning(
                f"ListObjectsV2 response truncated for prefix {prefix!r}. "
                "Only the first 1000 objects will be considered."
            )
        if "Contents" not in response:
            return None  # No submissions found

        logger.info(
            f"Found {len(response['Contents'])} objects under prefix {prefix!r}."
        )
        submission_dates = []
        for obj in response["Contents"]:
            if obj["Key"].endswith("metadata.json"):
                submission_dates.append(obj["LastModified"])

        if not submission_dates:  # Shouldn't be possible
            logger.warning(f"No metadata.json files found under prefix {prefix!r}.")
            return None

        return max(submission_dates).astimezone(timezone.utc)

    except Exception as exc:
        logger.error(f"Failed to fetch last submission date for {user_id!r}: {exc}")
        return None


def _format_submission_time_message(last_submission: datetime, track: str) -> str:
    """Format a message indicating when the user can next submit next."""
    next_submission_time = last_submission + pd.Timedelta(
        hours=HOURS_BETWEEN_SUBMISSIONS
    )
    time_remaining = next_submission_time - datetime.now(timezone.utc)
    seconds_left = max(0, int(time_remaining.total_seconds()))
    hours, rem = divmod(seconds_left, 3600)
    minutes, seconds = divmod(rem, 60)
    wait_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return (
        f"Error: You submitted a {track} prediction on "
        f"{last_submission.strftime('%Y-%m-%d %H:%M:%S (UTC)')}.\n"
        f"Please wait {wait_str} before submitting again."
    )


# Normalised once at import: the same transform the S3 prefix uses, so a bypass
# entry written as "JScheen" or "jscheen" matches the same account either way.
_COOLDOWN_BYPASS = frozenset(_safeify_username(name) for name in COOLDOWN_BYPASS_USERS)
if _COOLDOWN_BYPASS:
    logger.info(
        f"Submission cooldown bypass active for {len(_COOLDOWN_BYPASS)} account(s)"
    )


def _cooldown_block(track: str, username: str) -> dict | None:
    """Return the rate-limit refusal for this user on this track, or None to allow.

    One helper for all three tracks so the cooldown — and the exemption from it —
    is decided in exactly one place.

    ``username`` must be the OAuth profile's username (see ``submit_predictions``),
    never a form field: the bypass list is keyed on it, so taking it from user
    input would let anyone claim an exemption by typing someone else's name.

    Args:
        track (str): "regression", "classification" or "structure".
        username (str): The signed-in Hugging Face username.

    Returns:
        dict | None: A ``gr.update`` refusing the submission, or None if the user
        may submit — either because the cooldown has elapsed, because they have
        never submitted on this track, or because they are on
        ``config.COOLDOWN_BYPASS_USERS``.

    """
    user_id = _safeify_username(username)
    if user_id in _COOLDOWN_BYPASS:
        logger.info(
            f"Cooldown bypassed for {username!r} on {track!r} "
            f"(SUBMISSION_COOLDOWN_BYPASS)"
        )
        return None

    last_submission = _fetch_last_submission_date(track, user_id)
    logger.info(f"Last submission date for user {username!r}: {last_submission}")
    if (
        last_submission
        and (datetime.now(timezone.utc) - last_submission).total_seconds()
        < HOURS_BETWEEN_SUBMISSIONS * 3600
    ):
        return gr.update(
            value=_format_submission_time_message(last_submission, track=track),
            visible=True,
        )
    return None


def _read_tabular_submission(
    file_path: Path, required_columns: list[str], track_label: str
) -> tuple[pd.DataFrame | None, str | None]:
    """Read and apply the shared row/column checks for a tabular submission.

    Args:
        file_path (Path): Path to the uploaded file.
        required_columns (list[str]): Columns the file must contain — this track's
            identifiers plus its own endpoint columns.
        track_label (str): Human-readable track name for error messages (e.g.
            "Regression", "Classification").

    Returns:
        tuple[pd.DataFrame | None, str | None]: The parsed DataFrame and ``None`` on
            success, or ``None`` and a user-facing error message on failure.

    """
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        try:
            df = pd.read_parquet(file_path)
        except Exception as exc:
            return None, f"Error: Could not read parquet file — {exc}"
    elif suffix == ".csv":
        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            return None, f"Error: Could not read CSV file — {exc}"
    else:
        return (
            None,
            f"Error: {track_label} submissions must be a .parquet or .csv file.",
        )
    if len(df) != ACTIVITY_DATASET_SIZE:
        return None, f"Error: Expected {ACTIVITY_DATASET_SIZE} rows, got {len(df)}."
    missing = set(required_columns) - set(df.columns)
    if missing:
        return None, f"Error: Missing required columns: {missing}"
    return df, None


def submit_predictions(
    user_alias: str,
    anon_checkbox: bool,
    participant_name: str,
    discord_username: str,
    email: str,
    affiliation: str,
    model_tag: str,
    proprietary_data_checkbox: bool,
    open_code_checkbox: bool,
    track_select: Literal[
        "Regression Prediction", "Classification Prediction", "Structure Prediction"
    ],
    file_input: str | None,
    poses_input: str | None,
    method_class: str,
    edges_input: str | None,
    profile: gr.OAuthProfile | None,
    *method_values: str,
) -> dict:
    """Handle a competition submission from the web UI.

    Validates required fields and the uploaded file, then records the submission.

    Args:
        user_alias (str): Optional alias for anonymous display on the leaderboard.
        anon_checkbox (bool): If True, display alias instead of username.
        participant_name (str): Real name (private, not displayed publicly).
        discord_username (str): Discord handle (optional).
        email (str): Contact email (optional).
        affiliation (str): Institutional affiliation (optional).
        model_tag (str): Link to method report (optional). Only checked for
            reachability when ``open_code_checkbox`` is True.
        proprietary_data_checkbox (bool): Whether proprietary data was used in
            training.
        open_code_checkbox (bool): Whether the participant's code is open-source
            and publicly available. When True, ``model_tag`` is validated as a
            reachable link.
        track_select (Literal["Regression Prediction", "Classification Prediction",
            "Structure Prediction"]): The selected competition track.
        file_input (str | None): Path to the uploaded submission file.
        poses_input (str | None): Path to the optional predicted-pose zip.
        profile (gr.OAuthProfile | None): The signed-in Hugging Face user,
            injected by Gradio from the OAuth session — deliberately NOT in the
            click handler's ``inputs=``, so a caller cannot supply it. ``None``
            means not signed in, and the submission is refused. Must remain the
            last positional parameter: Gradio stops scanning for injectable
            arguments at ``*method_values``.
        *method_values (str): The METHOD_DETAIL_FIELDS answers, in the order
            they are declared in config. Passed variadically so adding or
            removing a field needs no change to this signature.

    Returns:
        dict: gr.update with a status message and visible=True.

    """
    # --- identity: taken from the OAuth session, never from user input ------
    # `profile` is injected by Gradio from the logged-in session (it is not in
    # the click handler's `inputs=`), so a submitter cannot claim another
    # account's name, burn its cooldown, or put entries on the board under it.
    if profile is None or not getattr(profile, "username", "").strip():
        return gr.update(
            value="Error: please sign in with Hugging Face to submit.",
            visible=True,
        )
    username = profile.username.strip()
    logger.info(f"Authenticated submission from {username!r}")
    if anon_checkbox and (not user_alias or not user_alias.strip()):
        return gr.update(
            value="Error: An alias is required when submitting anonymously. "
            "Uncheck the 'Submit anonymously' box or provide an alias.",
            visible=True,
        )
    if email and email.strip() and not EMAIL_RE.match(email.strip()):
        logger.warning(f"Invalid email format: {email.strip()!r}")
        return gr.update(
            value="Error: Please enter a valid email address.", visible=True
        )
    if open_code_checkbox:
        model_status = validate_model_details(model_tag)
        if model_status in ["Invalid link", "Not submitted"]:
            logger.warning(f"Invalid model report link: {model_tag.strip()!r}")
            return gr.update(
                value="Error: Could not open the Method Report Link. Please check "
                "the URL and try again, or uncheck the 'open code' box.",
                visible=True,
            )
    else:
        model_status = model_tag.strip() if model_tag else "Not submitted"
    if not track_select:
        return gr.update(value="Error: Please select a track.", visible=True)
    if file_input is None:
        return gr.update(value="Error: Please upload a submission file.", visible=True)

    file_path = Path(file_input)

    # --- file format validation ---
    if track_select == "Regression Prediction":
        df, error = _read_tabular_submission(
            file_path, REQUIRED_REGRESSION_COLUMNS, "Regression"
        )
        if error:
            return gr.update(value=error, visible=True)
        for col in REGRESSION_PREDICTION_COLUMNS:
            if df[col].isnull().any():
                return gr.update(
                    value=f"Error: {col} column contains NaN values.", visible=True
                )
            if not np.isfinite(df[col]).all():
                return gr.update(
                    value=f"Error: {col} column contains infinite values.", visible=True
                )
            if col.endswith(REGRESSION_UNCERTAINTY_SUFFIX) and (df[col] < 0).any():
                return gr.update(
                    value=f"Error: {col} column contains negative values — "
                    "uncertainty estimates must be zero or positive.",
                    visible=True,
                )
        blocked = _cooldown_block("regression", username)
        if blocked is not None:
            return blocked

    elif track_select == "Classification Prediction":
        df, error = _read_tabular_submission(
            file_path, REQUIRED_CLASSIFICATION_COLUMNS, "Classification"
        )
        if error:
            return gr.update(value=error, visible=True)
        for col in CLASSIFICATION_ENDPOINTS:
            if not df[col].dropna().isin([0, 1, True, False]).all():
                return gr.update(
                    value=f"Error: {col} column contains non-binary values.",
                    visible=True,
                )
        blocked = _cooldown_block("classification", username)
        if blocked is not None:
            return blocked

    elif track_select == "Structure Prediction":
        if file_path.suffix.lower() != ".zip":
            return gr.update(
                value="Error: Structure submissions must be a .zip file.", visible=True
            )
        try:
            with zipfile.ZipFile(file_path) as zf:
                n_files = len(zf.namelist())
        except Exception as exc:
            return gr.update(
                value=f"Error: Could not read zip file — {exc}", visible=True
            )
        if n_files != STRUCTURE_DATASET_SIZE:
            return gr.update(
                value=f"Error: Expected {STRUCTURE_DATASET_SIZE} files in zip, got {n_files}.",
                visible=True,
            )
        blocked = _cooldown_block("structure", username)
        if blocked is not None:
            return blocked

    # --- method disclosure ---
    method_details = {
        spec["key"]: (value or "").strip()
        for spec, value in zip(METHOD_DETAIL_FIELDS, method_values)
    }
    # Only the fields this method class was actually shown can be required of
    # it - a participant cannot fill in a box they were never given.
    missing = [
        spec["label"]
        for spec in METHOD_DETAIL_FIELDS
        if spec["required"]
        and method_field_applies(spec, method_class)
        and not method_details.get(spec["key"])
    ]
    if missing:
        return gr.update(
            value=(
                "Error: please complete the required method details — "
                + "; ".join(missing)
                + "."
            ),
            visible=True,
        )

    # --- perturbation network: required for relative methods, absent for others ---
    if not method_class:
        return gr.update(value="Error: Please select a method class.", visible=True)
    edges_path, edges_note = None, ""
    if method_class == METHOD_CLASS_RELATIVE:
        if edges_input is None:
            return gr.update(
                value=(
                    "Error: relative methods must supply a perturbation network "
                    "CSV. If your method has no edges, choose a different "
                    "method class."
                ),
                visible=True,
            )
        ok, message = _inspect_edges_csv(Path(edges_input))
        if not ok:
            return gr.update(value=message, visible=True)
        edges_path, edges_note = Path(edges_input), message

    # --- optional pose archive: inspected, never a reason to reject ---
    poses_path, poses_note = None, ""
    if poses_input is not None:
        candidate = Path(poses_input)
        store_poses, poses_note = _inspect_poses_archive(candidate)
        if store_poses:
            poses_path = candidate

    # --- build submission model and persist to S3 ---
    submission = Submission(
        username=username.strip(),
        user_alias=user_alias.strip(),
        anonymous=anon_checkbox,
        participant_name=participant_name.strip(),
        discord_username=discord_username.strip(),
        email=email.strip(),
        affiliation=affiliation.strip(),
        model_report_link=model_status,
        used_proprietary_data=proprietary_data_checkbox,
        open_source_code=open_code_checkbox,
        track=track_select,
        filename=file_path.name,
        poses_filename=poses_path.name if poses_path else "",
        method_details=method_details,
        method_class=method_class,
        edges_filename=edges_path.name if edges_path else "",
    )
    logger.info(
        f"Submission received: id={submission.submission_id!r} "
        f"user={submission.username!r} track={submission.track!r}"
    )
    submission = upload_submission(submission, file_path, poses_path, edges_path)

    display_name = submission.display_name
    if S3_BUCKET and poses_path is not None and not submission.has_poses:
        # the archive passed inspection but S3 refused it
        poses_note = (
            " Your pose archive could not be stored, but your predictions were "
            "accepted - please mention this on Discord."
        )
    elif submission.has_poses and not poses_note:
        poses_note = " Your predicted poses were stored alongside them."
    return gr.update(
        value=(
            f"Submission received from {display_name!r} for the {track_select} track. "
            "Your predictions are being processed and should appear on the "
            "leaderboard within 2 hours." + edges_note + poses_note
        ),
        visible=True,
    )
