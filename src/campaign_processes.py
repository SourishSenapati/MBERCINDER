"""Process discovery shared by the campaign launcher and system guardian."""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

WORKER_PATTERNS = (
    "run_rbfe_full_gpu.py",
    "alchemctl.py",
    "run_rbfe_grandmaster_waves.py",
    "run_sustained_470.py",
    "nnp_mm_aimnet2_engine.py",
    "dual_pose_anilide_audit.py",
)
GUARDIAN_PATTERN = "system_guardian.py"

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def enforce_self_exam_safe_priority(reserved_ui_cores: int = 4) -> Dict[str, object]:
    """Lower this process to BELOW_NORMAL and keep it off logical cores 0..reserved-1.

    Workers call this at startup so the desktop stays responsive even when no
    external guardian can enumerate them. Failures are reported, never raised.
    """
    report: Dict[str, object] = {"ok": False, "priority_set": False, "affinity_set": False}
    if os.name != "nt":
        report["error"] = "not windows"
        return report
    try:
        import ctypes
        import ctypes.wintypes as wt

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
        k32.SetPriorityClass.restype = wt.BOOL
        k32.SetProcessAffinityMask.argtypes = [wt.HANDLE, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = wt.BOOL
        h = k32.GetCurrentProcess()
        report["priority_set"] = bool(k32.SetPriorityClass(h, BELOW_NORMAL_PRIORITY_CLASS))
        n_cpus = max(reserved_ui_cores + 1, os.cpu_count() or 8)
        mask = ((1 << n_cpus) - 1) & ~((1 << reserved_ui_cores) - 1)
        report["affinity_mask_hex"] = hex(mask)
        report["affinity_set"] = bool(k32.SetProcessAffinityMask(h, ctypes.c_size_t(mask)))
        report["ok"] = bool(report["priority_set"] and report["affinity_set"])
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def find_campaign_workers(include_guardian: bool = False) -> List[Dict[str, object]]:
    import psutil

    workers: List[Dict[str, object]] = []
    patterns = WORKER_PATTERNS + ((GUARDIAN_PATTERN,) if include_guardian else ())
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            if proc.pid == os.getpid() or "python" not in str(proc.info.get("name") or "").lower():
                continue
            command_line = " ".join(proc.cmdline())
            if any(pattern in command_line for pattern in patterns):
                workers.append(
                    {
                        "pid": int(proc.pid),
                        "parent_pid": int(proc.ppid()),
                        "created_epoch": float(proc.create_time()),
                        "command_line": command_line,
                    }
                )
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied as exc:
            raise RuntimeError(f"cannot inspect Python process {proc.pid}: {exc}") from exc
    return workers


if __name__ == "__main__":
    try:
        print(json.dumps({"ok": True, "workers": find_campaign_workers(include_guardian=True)}))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        sys.exit(2)
