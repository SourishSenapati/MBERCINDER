"""
Zero-Loss Edge-Boundary Worker Handoff (Alchemistry 2027).

Monitors the two pre-upgrade Wave 3 edge outputs (`RBFE_087` on AMD Radeon 880M
and `RBFE_028` on NVIDIA RTX 4050) without ever killing a simulation mid-edge.
The instant each completed JSON appears on disk, stops only that legacy Nov 26
worker process pair so the native upgraded `system_guardian.py --watch-workers`
cleanly respawns it on the new codebase (bridge-first Wave 3, Wave 3B bridge
closures, Wave 2 q2 completion, Wave 4 Quantum AIMNet2, Phase A Dual-Pose GPU,
and FP64 56-cycle HREX+REST2).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
WAVE3_DIR = ROOT / "results" / "rbfe_wave3_ff19sb_opc"
LOG_FILE = ROOT / "results" / "logs" / "edge_boundary_handoff.log"


def _log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _kill_pids_and_clean_locks(pids: list[int], label: str) -> None:
    pid_set = {int(p) for p in pids if int(p) > 0}
    for pid in sorted(pid_set, reverse=True):
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, text=True, check=False)
    time.sleep(1.0)
    # Remove only locks owned by those exact stopped PIDs
    for sub in (
        WAVE3_DIR,
        ROOT / "results" / "rbfe_bridge_closures",
        ROOT / "results" / "rbfe_wave2_reverse",
        ROOT / "results" / "rbfe_hrex_rest2",
    ):
        if not sub.exists():
            continue
        for lk in sub.glob("*.lock"):
            owner_txt = lk / "owner.txt"
            try:
                txt = owner_txt.read_text(encoding="utf-8", errors="ignore") if owner_txt.exists() else ""
            except OSError:
                txt = ""
            if any(f"pid={p}" in txt for p in pid_set):
                shutil.rmtree(lk, ignore_errors=True)
                _log(f"Cleaned lock {lk.name} previously owned by {label} {sorted(pid_set)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--radeon-edge", required=True)
    ap.add_argument("--radeon-pids", required=True)
    ap.add_argument("--cuda-edge", required=True)
    ap.add_argument("--cuda-pids", required=True)
    ap.add_argument("--timeout-min", type=float, default=120.0)
    args = ap.parse_args()

    targets = [
        {
            "label": "legacy_radeon",
            "json_path": WAVE3_DIR / f"{args.radeon_edge}.json",
            "pids": [int(x) for x in args.radeon_pids.split(",") if x.strip()],
            "done": False,
        },
        {
            "label": "legacy_cuda",
            "json_path": WAVE3_DIR / f"{args.cuda_edge}.json",
            "pids": [int(x) for x in args.cuda_pids.split(",") if x.strip()],
            "done": False,
        },
    ]

    _log(f"Started edge-boundary handoff watcher: {json.dumps([{k: str(v) for k, v in t.items()} for t in targets])}")
    t0 = time.monotonic()
    max_sec = args.timeout_min * 60.0

    while (time.monotonic() - t0) < max_sec:
        all_done = True
        for t in targets:
            if t["done"]:
                continue
            all_done = False
            if t["json_path"].exists() and t["json_path"].stat().st_size > 100:
                _log(f"Detected completed {t['json_path'].name}; handing off {t['label']} PIDs {t['pids']} to upgraded Guardian.")
                time.sleep(2.0)
                _kill_pids_and_clean_locks(t["pids"], t["label"])
                t["done"] = True
        if all_done:
            _log("All legacy GPU workers handed off cleanly at edge boundaries. Exiting.")
            return
        time.sleep(3.0)

    _log("Handoff timeout reached; exiting without interrupting any active edge.")


if __name__ == "__main__":
    main()
