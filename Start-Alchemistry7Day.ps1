<#
.SYNOPSIS
    Restart-proof 7-day (168h) dual-GPU launcher for the Alchemistry 2027 RBFE Campaign.
.DESCRIPTION
    Idempotently checks if each background worker is already running; cleans orphaned
    lock/temp files ONLY when no competing worker owns them; and starts:
      1. RTX 4050 CUDA Wave 1 runner (`src/run_rbfe_full_gpu.py`)
      2. AMD Radeon 880M OpenCL Wave 3 cooperative worker (`src/alchemctl.py worker --backend opencl_amd --mode wave3_opc`)
      3. RTX 4050 7-Day Grandmaster Orchestrator (`src/run_rbfe_grandmaster_waves.py --total-hours 168 --wave2-hours 24`)
    Logs stream cleanly to `results/logs/` outside any IDE/agent session.
#>

[CmdletBinding()]
param(
    [double]$TotalHours = 168.0,
    [double]$Wave2Hours = 24.0
)

$ErrorActionPreference = "Stop"
$Root = "d:\CompeteEnginner\Alchemistry_2027"
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "results\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Test-WorkerRunning {
    param([string]$Needle)
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        if ($p.CommandLine -and $p.CommandLine.Contains($Needle)) {
            return $p.ProcessId
        }
    }
    return $null
}

$pWave1 = Test-WorkerRunning "run_rbfe_full_gpu.py"
$pRadeon = Test-WorkerRunning "alchemctl.py"
$pGrand = Test-WorkerRunning "run_rbfe_grandmaster_waves.py"

if (-not $pWave1 -and -not $pRadeon -and -not $pGrand) {
    Write-Host "[CLEAN] No active GPU workers detected; clearing stale .lock directories and .tmp files..."
    foreach ($sub in @("results\rbfe_edges", "results\rbfe_induced_q2", "results\rbfe_wave2_reverse", "results\rbfe_hrex_rest2", "results\rbfe_wave3_ff19sb_opc")) {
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
    $procR = Start-Process -FilePath $Py -ArgumentList "src\alchemctl.py", "worker", "--backend", "opencl_amd", "--mode", "wave3_opc", "--max-hours", "$TotalHours" -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput $outR -RedirectStandardError $errR -PassThru
    Write-Host "[STARTED] Radeon 880M Wave 3 OPC PID=$($procR.Id) -> $outR"
} else {
    Write-Host "[ACTIVE] Radeon 880M worker already running (PID=$pRadeon)"
}

if (-not $pGrand) {
    $outG = Join-Path $LogDir "grandmaster_7day_$ts.out.log"
    $errG = Join-Path $LogDir "grandmaster_7day_$ts.err.log"
    $procG = Start-Process -FilePath $Py -ArgumentList "src\run_rbfe_grandmaster_waves.py", "--total-hours", "$TotalHours", "--wave2-max-hours", "$Wave2Hours" -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput $outG -RedirectStandardError $errG -PassThru
    Write-Host "[STARTED] 7-Day Grandmaster Orchestrator PID=$($procG.Id) -> $outG"
} else {
    Write-Host "[ACTIVE] Grandmaster Orchestrator already running (PID=$pGrand)"
}

Write-Host "[READY] Dual-GPU 7-day campaign active. Inspect progress anytime via: .\.venv\Scripts\python.exe src\alchemctl.py status"
