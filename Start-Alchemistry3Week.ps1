<#
.SYNOPSIS
    Standalone 3-Week (504h) Self-Healing Dual-GPU Launcher for Alchemistry 2027.
.DESCRIPTION
    Idempotently checks if each background worker is already running; cleans orphaned
    lock/temp files ONLY when no competing worker owns them; and starts:
      1. System Guardian (`src/system_guardian.py --watch-workers --total-hours 504`)
         enforcing Windows anti-sleep, BelowNormal priority, reserved cores 0-3 (exam-safe UI),
         staggered thermal hysteresis, battery unplug guard, RAM/disk guard, and worker recovery.
      2. RTX 4050 CUDA Wave 1 runner (`src/run_rbfe_full_gpu.py --skip-pass2`)
      3. AMD Radeon 880M OpenCL Wave 3 cooperative worker (`src/alchemctl.py worker`)
      4. RTX 4050 3-Week Orchestrator after Wave 1 completion, preserving RAM while CUDA runs.
#>

[CmdletBinding()]
param(
    [double]$TotalHours = 504.0,
    [double]$Wave2Hours = 48.0
)

$ErrorActionPreference = "Stop"
$Root = "d:\CompeteEnginner\Alchemistry_2027"
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "results\logs"
$ControlDir = Join-Path $Root "results\control"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path $ControlDir | Out-Null

$deadlineFile = Join-Path $ControlDir "campaign_deadline_epoch.txt"
if (-not (Test-Path -LiteralPath $deadlineFile)) {
    $deadlineEpoch = [long][DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + [long][Math]::Ceiling($TotalHours * 3600.0)
    [string]$deadlineEpoch | Set-Content -LiteralPath $deadlineFile -Encoding Ascii
}
$deadlineEpoch = [double](Get-Content -LiteralPath $deadlineFile -Raw)
$remainingHours = [Math]::Max(0.0, ($deadlineEpoch - [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()) / 3600.0)
if ($remainingHours -le 0.0) { throw "The saved 3-week campaign deadline has passed; refusing to restart workers." }
$runHoursText = $remainingHours.ToString([System.Globalization.CultureInfo]::InvariantCulture)

$scanRaw = & $Py "src\campaign_processes.py"
if ($LASTEXITCODE -ne 0) { throw "Could not safely inspect campaign workers; refusing to start or clean locks." }
$scan = $scanRaw | ConvertFrom-Json
if (-not $scan.ok) { throw "Could not safely inspect campaign workers: $($scan.error)" }
$workers = @($scan.workers)

function Find-WorkerPid {
    param([string]$Needle)
    foreach ($worker in $workers) {
        if ($worker.command_line.Contains($Needle)) { return [int]$worker.pid }
    }
    return $null
}

$pGuard = Find-WorkerPid "system_guardian.py --watch-workers"
$pWave1 = Find-WorkerPid "run_rbfe_full_gpu.py"
$pRadeon = Find-WorkerPid "alchemctl.py worker"
$pGrand = Find-WorkerPid "run_rbfe_grandmaster_waves.py"
$pAimnet = Find-WorkerPid "nnp_mm_aimnet2_engine.py"
$pDualPose = Find-WorkerPid "dual_pose_anilide_audit.py"

if (-not $pGuard -and -not $pWave1 -and -not $pRadeon -and -not $pGrand -and -not $pAimnet -and -not $pDualPose) {
    Write-Host "[CLEAN] No active GPU workers detected; clearing stale .lock directories and .tmp files..."
    foreach ($sub in @("results\rbfe_edges", "results\rbfe_induced_q2", "results\rbfe_bridge_closures", "results\rbfe_wave2_reverse", "results\rbfe_hrex_rest2", "results\rbfe_wave3_ff19sb_opc")) {
        $full = Join-Path $Root $sub
        if (Test-Path $full) {
            Get-ChildItem -Path $full -Filter "*.lock" -Directory -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
            Get-ChildItem -Path $full -Filter "*.tmp*" -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
        }
    }
}

$ts = Get-Date -Format "yyyyMMdd_HHmmss"

if (-not $pWave1) {
    $out1 = Join-Path $LogDir "wave1_cuda_$ts.out.log"
    $err1 = Join-Path $LogDir "wave1_cuda_$ts.err.log"
    $proc1 = Start-Process -FilePath $Py -ArgumentList "src\run_rbfe_full_gpu.py", "--skip-pass2" -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput $out1 -RedirectStandardError $err1 -PassThru
    Write-Host "[STARTED] Wave 1 CUDA PID=$($proc1.Id) -> $out1"
} else {
    Write-Host "[ACTIVE] Wave 1 CUDA already running (PID=$pWave1)"
}

if (-not $pRadeon) {
    $outR = Join-Path $LogDir "wave3_radeon_$ts.out.log"
    $errR = Join-Path $LogDir "wave3_radeon_$ts.err.log"
    $procR = Start-Process -FilePath $Py -ArgumentList "src\alchemctl.py", "worker", "--backend", "opencl_amd", "--mode", "wave3_opc", "--max-hours", "$runHoursText" -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput $outR -RedirectStandardError $errR -PassThru
    Write-Host "[STARTED] Radeon 880M Wave 3 OPC PID=$($procR.Id) -> $outR"
} else {
    Write-Host "[ACTIVE] Radeon 880M worker already running (PID=$pRadeon)"
}

$wave1Edges = (Get-ChildItem -LiteralPath (Join-Path $Root "results\rbfe_edges") -File -Filter "*.json" -ErrorAction SilentlyContinue | Measure-Object).Count
$wave1Done = (Test-Path -LiteralPath (Join-Path $Root "results\final_verification_summary.json")) -and ($wave1Edges -ge 90)
if (-not $pGrand -and $wave1Done) {
    $outG = Join-Path $LogDir "grandmaster_3week_$ts.out.log"
    $errG = Join-Path $LogDir "grandmaster_3week_$ts.err.log"
    $procG = Start-Process -FilePath $Py -ArgumentList "src\run_rbfe_grandmaster_waves.py", "--total-hours", "$runHoursText", "--wave2-max-hours", "$Wave2Hours" -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput $outG -RedirectStandardError $errG -PassThru
    Write-Host "[STARTED] 3-Week Grandmaster Orchestrator PID=$($procG.Id) -> $outG"
} else {
    if ($pGrand) {
        Write-Host "[ACTIVE] Grandmaster Orchestrator already running (PID=$pGrand)"
    } else {
        Write-Host "[DEFERRED] Grandmaster starts after Wave 1 reaches 90/90 with a summary."
    }
}

if (-not $pGuard) {
    $outS = Join-Path $LogDir "system_guardian_$ts.out.log"
    $errS = Join-Path $LogDir "system_guardian_$ts.err.log"
    $procS = Start-Process -FilePath $Py -ArgumentList "src\system_guardian.py", "--watch-workers", "--total-hours", "$runHoursText", "--poll-sec", "15" -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput $outS -RedirectStandardError $errS -PassThru
    Write-Host "[STARTED] System Guardian PID=$($procS.Id) -> $outS"
} else {
    Write-Host "[ACTIVE] System Guardian already running (PID=$pGuard)"
}

Write-Host "[READY] 3-Week campaign active ($([math]::Round($remainingHours, 2)) h remain). Inspect status: .\.venv\Scripts\python.exe src\alchemctl.py status"
