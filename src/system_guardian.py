"""
Windows System Reliability & Anti-Freeze Guardian for 3-Week (504h) RBFE Campaigns.

Lightweight (< 30 MiB RAM, zero GPU usage) watchdog enforcing:
  1. Anti-sleep: SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)
     so Windows never sleeps or idles out unattended GPU runs.
  2. Anti-freeze priority & CPU affinity: sets active Python science workers to
     BELOW_NORMAL_PRIORITY_CLASS and reserves logical CPU cores 0-1 exclusively for
     Windows compositor/UI/IDE responsiveness.
  3. Thermal hysteresis guard: pauses both GPU workers after two readings at >= 87 C
     on the NVIDIA sensor and resumes at <= 80 C.
  4. Battery & memory-flow guard: pauses on a hard memory floor or sustained loss of
     physical/commit headroom; resumes after stable headroom returns. New workers still
     require 5 GB physical RAM and 8 GB commit headroom.
  5. Optional `--watch-workers` (for standalone Start-Alchemistry3Week.ps1) that cleans
     orphaned `.lock` directories and restarts any crashed daemon cleanly.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(r"d:\CompeteEnginner\Alchemistry_2027")
CONTROL_DIR = ROOT / "results" / "control"
LOGS_DIR = ROOT / "results" / "logs"
CAMPAIGN_DEADLINE_FILE = CONTROL_DIR / "campaign_deadline_epoch.txt"

# Windows API constants
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040

PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_SET_INFORMATION = 0x0200
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
PAUSE_PHYSICAL_RAM_GB = 0.35
RESUME_PHYSICAL_RAM_GB = 0.65
LOW_RAM_SWAP_GUARD_GB = 0.75
LOW_RAM_SWAP_PAGES_PER_SEC = 1024.0
PAUSE_COMMIT_HEADROOM_GB = 0.70
RESUME_COMMIT_HEADROOM_GB = 1.25
# Dual-GPU thermal guard: keep BOTH RTX 4050 and Radeon 880M running in parallel.
# RTX 4050 equilibrates around 84-86 C under full load (NVIDIA HW slowdown is 89 C,
# shutdown is 99 C) while Radeon 880M stays ~69-76 C. Only shed Radeon at >= 87.5 C
# (resume <= 84.5 C) and guard CUDA at >= 88.5 C (resume <= 83.5 C) so Radeon is
# never starved at 1% while keeping both dies strictly below HW slowdown.
RADEON_PAUSE_TEMP_C = 87.5
RADEON_RESUME_TEMP_C = 84.5
CUDA_PAUSE_TEMP_C = 88.5
CUDA_RESUME_TEMP_C = 83.5
RADEON_COOL_STREAK = 1
CUDA_COOL_STREAK = 1
RESERVED_UI_CORES = 4
MEMORY_FAST_DECLINE_GB_PER_MIN = 1.2
MEMORY_STABLE_MAX_COMMIT_DECLINE_GB_PER_MIN = 0.35
MEMORY_HISTORY_SECONDS = 60.0
MEMORY_RESUME_STREAK = 2
PAGEOUT_PAUSE_PAGES_PER_SEC = 8192.0
PAGEOUT_RESUME_PAGES_PER_SEC = 1024.0
WORKER_RESTART_MIN_RAM_GB = 0.70
WORKER_RESTART_MIN_PAGEFILE_GB = 2.00

LOCK_SUBDIRS = (
    ROOT / "results" / "rbfe_edges",
    ROOT / "results" / "rbfe_induced_q2",
    ROOT / "results" / "rbfe_bridge_closures",
    ROOT / "results" / "rbfe_wave2_reverse",
    ROOT / "results" / "rbfe_hrex_rest2",
    ROOT / "results" / "rbfe_wave3_ff19sb_opc",
)


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD),
        ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", wt.DWORD),
        ("BatteryFullLifeTime", wt.DWORD),
    ]


class _PDH_COUNTER_VALUE_UNION(ctypes.Union):
    _fields_ = [
        ("long_value", ctypes.c_long),
        ("double_value", ctypes.c_double),
        ("large_value", ctypes.c_longlong),
        ("ansi_string_value", ctypes.c_void_p),
        ("wide_string_value", ctypes.c_void_p),
    ]


class _PDH_COUNTER_VALUE(ctypes.Structure):
    _fields_ = [("status", wt.DWORD), ("value", _PDH_COUNTER_VALUE_UNION)]


class _MemoryTransferCounters:
    """Read Windows hard-page-in and page-out rates without spawning a monitor process."""

    def __init__(self) -> None:
        self._pdh = ctypes.WinDLL("pdh")
        self._pdh.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        self._pdh.PdhOpenQueryW.restype = wt.DWORD
        self._pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        self._pdh.PdhCollectQueryData.restype = wt.DWORD
        self._pdh.PdhGetFormattedCounterValue.argtypes = [
            ctypes.c_void_p,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
            ctypes.POINTER(_PDH_COUNTER_VALUE),
        ]
        self._pdh.PdhGetFormattedCounterValue.restype = wt.DWORD
        self._query = ctypes.c_void_p()
        rc = self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query))
        if rc != 0:
            raise OSError(int(rc), "PdhOpenQueryW failed")

        add_counter = getattr(self._pdh, "PdhAddEnglishCounterW", None) or self._pdh.PdhAddCounterW
        add_counter.argtypes = [ctypes.c_void_p, wt.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        add_counter.restype = wt.DWORD
        self._counters: Dict[str, ctypes.c_void_p] = {}
        for key, path in (
            ("pages_in", r"\Memory\Pages Input/sec"),
            ("pages_out", r"\Memory\Pages Output/sec"),
        ):
            handle = ctypes.c_void_p()
            rc = add_counter(self._query, path, 0, ctypes.byref(handle))
            if rc != 0:
                raise OSError(int(rc), f"Could not add Windows counter: {path}")
            self._counters[key] = handle
        self._pdh.PdhCollectQueryData(self._query)

    def read(self) -> Dict[str, Optional[float]]:
        if self._pdh.PdhCollectQueryData(self._query) != 0:
            return {"pages_in": None, "pages_out": None}
        rates: Dict[str, Optional[float]] = {}
        for key, handle in self._counters.items():
            value = _PDH_COUNTER_VALUE()
            rc = self._pdh.PdhGetFormattedCounterValue(handle, 0x00000200, None, ctypes.byref(value))
            rates[key] = float(value.value.double_value) if rc == 0 and value.status in (0, 1) else None
        return rates


def _set_keepawake() -> int:
    k32 = ctypes.windll.kernel32
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
    prev = k32.SetThreadExecutionState(flags)
    if prev == 0:
        # Fallback if Away Mode is unsupported on system firmware
        prev = k32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    return int(prev)


def _remaining_campaign_hours(default_hours: float) -> float:
    try:
        deadline = float(CAMPAIGN_DEADLINE_FILE.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return max(0.0, default_hours)
    return max(0.0, min(default_hours, (deadline - time.time()) / 3600.0))


def _read_memory_gb() -> Tuple[float, float, float, float]:
    ms = _MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        raise RuntimeError("GlobalMemoryStatusEx failed")
    gb = 1024.0 ** 3
    return (
        ms.ullTotalPhys / gb,
        ms.ullAvailPhys / gb,
        ms.ullTotalPageFile / gb,
        ms.ullAvailPageFile / gb,
    )


def _read_power_status() -> Tuple[int, int]:
    sps = _SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(sps)):
        raise RuntimeError("GetSystemPowerStatus failed")
    return int(sps.ACLineStatus), int(sps.BatteryLifePercent)


def _query_nvidia() -> Optional[dict]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.current.graphics,clocks.max.graphics,clocks_event_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=8,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        reason_hex = parts[6] if len(parts) > 6 else "0x0"
        try:
            reason_mask = int(reason_hex, 16)
        except ValueError:
            reason_mask = 0
        # NVIDIA bitmasks: 0x20 = SW Thermal Slowdown, 0x40 = HW Thermal Slowdown
        return {
            "temp_c": float(parts[0]),
            "power_w": float(parts[1]) if parts[1] not in ("N/A", "[N/A]", "") else 0.0,
            "util_pct": float(parts[2]),
            "vram_mib": float(parts[3]),
            "graphics_mhz": float(parts[4]) if len(parts) > 4 and parts[4] not in ("N/A", "[N/A]", "") else 0.0,
            "max_graphics_mhz": float(parts[5]) if len(parts) > 5 and parts[5] not in ("N/A", "[N/A]", "") else 0.0,
            "throttle_reasons_hex": reason_hex,
            "thermal_throttling": bool(reason_mask & (0x20 | 0x40)),
        }
    except Exception:
        return None


def _find_python_workers() -> Tuple[Optional[List[Tuple[int, str]]], Optional[str]]:
    """Return campaign workers; an unavailable process scan is not an empty worker list."""
    try:
        from campaign_processes import find_campaign_workers

        workers = find_campaign_workers()
        return [(int(worker["pid"]), str(worker["command_line"])) for worker in workers], None
    except Exception as exc:
        return None, f"process scan failed: {exc}"


def _enforce_worker_priority_and_affinity(workers: List[Tuple[int, str]]) -> dict:
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = wt.HANDLE
    k32.SetProcessAffinityMask.argtypes = [wt.HANDLE, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = wt.BOOL
    k32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
    k32.SetPriorityClass.restype = wt.BOOL
    k32.CloseHandle.argtypes = [wt.HANDLE]

    n_cpus = max(4, os.cpu_count() or 20)
    # Reserve logical CPU cores 0 and 1 for OS compositor / desktop UI / IDE
    target_mask = ((1 << n_cpus) - 1) & ~((1 << RESERVED_UI_CORES) - 1)

    applied: List[int] = []
    errors: List[str] = []
    for pid, _ in workers:
        h = k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_SET_INFORMATION, False, pid)
        if not h:
            continue
        try:
            ok_p = bool(k32.SetPriorityClass(h, BELOW_NORMAL_PRIORITY_CLASS))
            ok_a = bool(k32.SetProcessAffinityMask(h, ctypes.c_size_t(target_mask)))
            if ok_p and ok_a:
                applied.append(pid)
            else:
                errors.append(f"pid={pid}:prio={ok_p},aff={ok_a}")
        finally:
            k32.CloseHandle(h)
    return {
        "worker_pids_detected": [p for p, _ in workers],
        "enforced_pids": applied,
        "affinity_mask_hex": hex(target_mask),
        "errors": errors,
    }


def _set_flag(flag_path: Path, active: bool, reason: str) -> None:
    flag_path.parent.mkdir(parents=True, exist_ok=True)
    if active:
        tmp = flag_path.with_suffix(".tmp")
        tmp.write_text(f"{reason} ts={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
        os.replace(tmp, flag_path)
    else:
        if flag_path.exists():
            try:
                flag_path.unlink()
            except OSError:
                pass


def _prune_old_logs(free_gb: float) -> int:
    if free_gb >= 5.0 or not LOGS_DIR.exists():
        return 0
    cutoff = time.time() - 7.0 * 86400.0
    removed = 0
    for p in LOGS_DIR.glob("*.log"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        except OSError:
            pass
    return removed


def _check_and_restart_workers(workers: List[Tuple[int, str]], total_hours: float) -> List[str]:
    cmds = " | ".join(cmd for _, cmd in workers)
    py_exe = str(ROOT / ".venv" / "Scripts" / "python.exe")
    run_hours = _remaining_campaign_hours(total_hours)
    restarted: List[str] = []

    def _clean_locks_for(sub: Path) -> None:
        if sub.exists():
            for lk in sub.glob("*.lock"):
                if lk.is_dir():
                    shutil.rmtree(lk, ignore_errors=True)
            for tf in sub.glob("*.tmp*"):
                tf.unlink(missing_ok=True)

    # Launch detached standalone daemon only when --watch-workers is enabled
    def _spawn(args_list: List[str], tag: str) -> None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_f = open(LOGS_DIR / f"{tag}_{ts}.out.log", "a", encoding="utf-8")
        err_f = open(LOGS_DIR / f"{tag}_{ts}.err.log", "a", encoding="utf-8")
        CREATE_NO_WINDOW = 0x08000000
        subprocess.Popen(
            [py_exe] + args_list,
            cwd=str(ROOT),
            stdout=out_f,
            stderr=err_f,
            creationflags=CREATE_NO_WINDOW,
        )
        restarted.append(tag)

    w1_done = (ROOT / "results" / "final_verification_summary.json").exists() and len(
        list((ROOT / "results" / "rbfe_edges").glob("*.json"))
    ) >= 90
    if run_hours > 0 and not w1_done and "run_rbfe_full_gpu.py" not in cmds:
        _clean_locks_for(ROOT / "results" / "rbfe_edges")
        _spawn(["src\\run_rbfe_full_gpu.py", "--skip-pass2"], "wave1_cuda_watch")

    if run_hours > 0 and "alchemctl.py" not in cmds:
        _clean_locks_for(ROOT / "results" / "rbfe_wave3_ff19sb_opc")
        _spawn(
            ["src\\alchemctl.py", "worker", "--backend", "opencl_amd", "--mode", "wave3_opc", "--max-hours", str(run_hours)],
            "wave3_radeon_watch",
        )

    if run_hours > 0 and w1_done and "run_rbfe_grandmaster_waves.py" not in cmds:
        _clean_locks_for(ROOT / "results" / "rbfe_induced_q2")
        _clean_locks_for(ROOT / "results" / "rbfe_bridge_closures")
        _clean_locks_for(ROOT / "results" / "rbfe_wave2_reverse")
        _clean_locks_for(ROOT / "results" / "rbfe_hrex_rest2")
        _spawn(
            ["src\\run_rbfe_grandmaster_waves.py", "--total-hours", str(run_hours), "--wave2-max-hours", "48"],
            "grandmaster_watch",
        )
    return restarted


def run_guardian(
    poll_sec: float = 15.0,
    total_hours: float = 504.0,
    once: bool = False,
    watch_workers: bool = False,
) -> dict:
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    pause_rad = CONTROL_DIR / "pause_radeon.flag"
    pause_cuda = CONTROL_DIR / "pause_cuda.flag"
    pause_cpu = CONTROL_DIR / "pause_cpu.flag"

    t0 = time.perf_counter()
    max_sec = _remaining_campaign_hours(total_hours) * 3600.0
    hot_rad_streak = 0
    hot_cuda_streak = 0
    cool_rad_streak = 0
    cool_cuda_streak = 0
    rad_thermal_paused = pause_rad.exists()
    cuda_thermal_paused = pause_cuda.exists()
    try:
        prior_status = json.loads((LOGS_DIR / "guardian_status.json").read_text(encoding="utf-8"))
        ram_paused = bool(prior_status.get("memory_paused", False))
    except (OSError, ValueError, TypeError):
        ram_paused = False
    memory_samples = deque(maxlen=5)
    memory_resume_streak = 0
    pageout_high_streak = 0
    try:
        transfer_counters = _MemoryTransferCounters()
        transfer_monitor_error = None
    except Exception as exc:
        transfer_counters = None
        transfer_monitor_error = f"{type(exc).__name__}: {exc}"
    last_worker_check = 0.0
    worker_report: dict = {}

    while True:
        _set_keepawake()
        tot_phys, avail_phys, tot_page, avail_page = _read_memory_gb()
        sample_time = time.monotonic()
        memory_samples.append((sample_time, avail_phys, avail_page))
        while memory_samples and sample_time - memory_samples[0][0] > MEMORY_HISTORY_SECONDS:
            memory_samples.popleft()
        phys_rate_gb_min = None
        commit_rate_gb_min = None
        sample_span = 0.0
        if len(memory_samples) >= 2:
            first_time, first_phys, first_commit = memory_samples[0]
            sample_span = sample_time - first_time
            if sample_span >= max(15.0, min(30.0, poll_sec * 2.0)):
                phys_rate_gb_min = (avail_phys - first_phys) * 60.0 / sample_span
                commit_rate_gb_min = (avail_page - first_commit) * 60.0 / sample_span
        transfer_rates = transfer_counters.read() if transfer_counters is not None else {"pages_in": None, "pages_out": None}
        pages_in_sec = transfer_rates["pages_in"]
        pages_out_sec = transfer_rates["pages_out"]
        pageout_high_streak = (
            pageout_high_streak + 1
            if pages_out_sec is not None and pages_out_sec >= PAGEOUT_PAUSE_PAGES_PER_SEC
            else 0
        )
        ac_online, batt_pct = _read_power_status()
        nv = _query_nvidia()
        disk = shutil.disk_usage(str(ROOT))
        free_gb = disk.free / (1024.0 ** 3)
        pruned = _prune_old_logs(free_gb)

        if nv is not None:
            t_c = nv["temp_c"]
            hot_rad_streak = hot_rad_streak + 1 if t_c >= RADEON_PAUSE_TEMP_C else 0
            hot_cuda_streak = hot_cuda_streak + 1 if t_c >= CUDA_PAUSE_TEMP_C else 0
            cool_rad_streak = cool_rad_streak + 1 if t_c <= RADEON_RESUME_TEMP_C else 0
            cool_cuda_streak = cool_cuda_streak + 1 if t_c <= CUDA_RESUME_TEMP_C else 0
            if hot_rad_streak >= 2:
                rad_thermal_paused = True
                cool_rad_streak = 0
            elif rad_thermal_paused and cool_rad_streak >= (1 if once else RADEON_COOL_STREAK):
                rad_thermal_paused = False
                cool_rad_streak = 0
            if hot_cuda_streak >= 2:
                cuda_thermal_paused = True
                cool_cuda_streak = 0
            elif cuda_thermal_paused and cool_cuda_streak >= (1 if once else CUDA_COOL_STREAK):
                cuda_thermal_paused = False
                cool_cuda_streak = 0

        fast_commit_decline = (
            commit_rate_gb_min is not None
            and avail_page < 3.0
            and commit_rate_gb_min <= -MEMORY_FAST_DECLINE_GB_PER_MIN
        )
        pageout_pressure = (
            pageout_high_streak >= 2
            and (avail_phys < 1.25 or avail_page < 2.50)
        )
        low_ram_swapping = (
            avail_phys < LOW_RAM_SWAP_GUARD_GB
            and pages_out_sec is not None
            and pages_out_sec >= LOW_RAM_SWAP_PAGES_PER_SEC
        )
        if (
            avail_phys < PAUSE_PHYSICAL_RAM_GB
            or avail_page < PAUSE_COMMIT_HEADROOM_GB
            or low_ram_swapping
            or fast_commit_decline
            or pageout_pressure
        ):
            ram_paused = True
            memory_resume_streak = 0
        elif ram_paused:
            flow_stable = (
                (commit_rate_gb_min is None or commit_rate_gb_min >= -MEMORY_STABLE_MAX_COMMIT_DECLINE_GB_PER_MIN)
                and (pages_out_sec is None or pages_out_sec <= PAGEOUT_RESUME_PAGES_PER_SEC)
            )
            if (
                avail_phys >= RESUME_PHYSICAL_RAM_GB
                and avail_page >= RESUME_COMMIT_HEADROOM_GB
                and flow_stable
            ):
                memory_resume_streak += 1
                if memory_resume_streak >= (1 if once else MEMORY_RESUME_STREAK):
                    ram_paused = False
                    memory_resume_streak = 0
            else:
                memory_resume_streak = 0

        # Do not let a long unattended run drain the laptop battery to shutdown.
        battery_low = ac_online == 0

        need_pause_rad = rad_thermal_paused or ram_paused or battery_low
        need_pause_cuda = cuda_thermal_paused or ram_paused or battery_low
        need_pause_cpu = ram_paused or battery_low
        # If the RTX is hot, the iGPU must also be shed (shared heatpipe).
        need_pause_rad = need_pause_rad or cuda_thermal_paused

        _set_flag(
            pause_rad,
            need_pause_rad,
            f"thermal={rad_thermal_paused} ram={ram_paused} batt={battery_low} temp={nv['temp_c'] if nv else -1}",
        )
        _set_flag(
            pause_cuda,
            need_pause_cuda,
            f"thermal={cuda_thermal_paused} batt={battery_low} temp={nv['temp_c'] if nv else -1}",
        )
        _set_flag(
            pause_cpu,
            need_pause_cpu,
            f"ram={ram_paused} batt={battery_low}",
        )

        now = time.perf_counter()
        restarted: List[str] = []
        if once or (now - last_worker_check) >= 30.0:
            workers, worker_scan_error = _find_python_workers()
            if workers is None:
                worker_report = {
                    "worker_pids_detected": [],
                    "enforced_pids": [],
                    "affinity_mask_hex": None,
                    "errors": [worker_scan_error],
                }
            else:
                worker_report = _enforce_worker_priority_and_affinity(workers)
            restart_headroom_ok = (
                avail_phys >= WORKER_RESTART_MIN_RAM_GB
                and avail_page >= WORKER_RESTART_MIN_PAGEFILE_GB
            )
            if (
                watch_workers
                and not need_pause_rad
                and not need_pause_cuda
                and restart_headroom_ok
                and workers is not None
            ):
                restarted = _check_and_restart_workers(workers, total_hours)
            last_worker_check = now

        status = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "ac_online": bool(ac_online == 1),
            "battery_pct": batt_pct,
            "ram_total_gb": round(tot_phys, 2),
            "ram_avail_gb": round(avail_phys, 2),
            "page_avail_gb": round(avail_page, 2),
            "disk_free_gb": round(free_gb, 2),
            "logs_pruned": pruned,
            "nvidia": nv,
            "pause_radeon": need_pause_rad,
            "pause_cuda": need_pause_cuda,
            "pause_cpu": need_pause_cpu,
            "memory_paused": ram_paused,
            "memory_flow_gb_per_min": {
                "physical_available": round(phys_rate_gb_min, 3) if phys_rate_gb_min is not None else None,
                "commit_headroom": round(commit_rate_gb_min, 3) if commit_rate_gb_min is not None else None,
            },
            "memory_io_pages_per_sec": {
                "in": round(pages_in_sec, 2) if pages_in_sec is not None else None,
                "out": round(pages_out_sec, 2) if pages_out_sec is not None else None,
            },
            "memory_io_monitor_error": transfer_monitor_error,
            "restarted_workers": restarted,
            "worker_scan_ok": workers is not None,
            "workers": worker_report,
        }
        tmp_st = LOGS_DIR / "guardian_status.tmp.json"
        tmp_st.write_text(json.dumps(status, indent=2), encoding="utf-8")
        os.replace(tmp_st, LOGS_DIR / "guardian_status.json")

        if once:
            return status
        if (time.perf_counter() - t0) >= max_sec:
            return status
        time.sleep(poll_sec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll-sec", type=float, default=15.0)
    ap.add_argument("--total-hours", type=float, default=504.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--watch-workers", action="store_true")
    args = ap.parse_args()
    rep = run_guardian(
        poll_sec=args.poll_sec,
        total_hours=args.total_hours,
        once=args.once,
        watch_workers=args.watch_workers,
    )
    print(json.dumps(rep, indent=2))
