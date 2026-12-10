<#
.SYNOPSIS
    Safe Windows PowerShell launcher for AI Autonomous Driving Using Reinforcement Learning.
.DESCRIPTION
    Checks Python/Node dependencies and configuration, prevents duplicate backend/frontend
    processes on ports 8000 and 5173, starts FastAPI and Vite dev servers, and verifies readiness.
    Does not auto-start CARLA unless -CarlaExePath is explicitly supplied.
#>
[CmdletBinding()]
param(
    [string]$BackendHost = "127.0.0.1",
    [int]$BackendPort = 8000,
    [string]$FrontendHost = "127.0.0.1",
    [int]$FrontendPort = 5173,
    [string]$CarlaExePath = $env:CARLA_EXE_PATH,
    [switch]$StopOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $RepoRoot "frontend"
$LogsDir = Join-Path $RepoRoot "logs"
$PidFile = Join-Path $LogsDir "prototype_pids.json"

function Test-PortListening {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return $null -ne $conn
}

if ($StopOnly) {
    if (Test-Path $PidFile) {
        $saved = Get-Content $PidFile -Raw | ConvertFrom-Json
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            foreach ($procId in @($saved.backend_pid, $saved.frontend_pid)) {
                if ($procId -and (Get-Process -Id $procId -ErrorAction SilentlyContinue)) {
                    & taskkill.exe /PID $procId /T /F *> $null
                }
            }
        } finally {
            $ErrorActionPreference = $prevPref
        }
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        Write-Host "[OK] Stopped tracked prototype process trees." -ForegroundColor Green
    } else {
        Write-Host "[INFO] No tracked PID file found at $PidFile." -ForegroundColor Yellow
    }
    exit 0
}

Write-Host "=== AI Autonomous Driving Prototype Launcher ===" -ForegroundColor Cyan

# 1. Validate directory layout & dependencies
if (-not (Test-Path $VenvPython)) {
    throw "Python virtual environment not found at $VenvPython. Run 'python -m venv .venv' and install backend\requirements.txt first."
}
if (-not (Test-Path (Join-Path $FrontendDir "package.json"))) {
    throw "Frontend package.json not found under $FrontendDir."
}
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    throw "Frontend node_modules missing. Run 'cd frontend; npm install' before starting."
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "npm executable not found on PATH. Install Node.js LTS first."
}

# Check core Python packages cleanly (fail fast on missing required deps; warn honestly if TF/CARLA absent)
$depCheck = & $VenvPython -c "import fastapi, uvicorn, pydantic, numpy, cv2; print('CORE_OK')" 2>&1
if ($LASTEXITCODE -ne 0 -or ($depCheck -notmatch "CORE_OK")) {
    throw "Required backend Python dependencies failed validation:`n$depCheck"
}
Write-Host "[OK] Core Python dependencies (FastAPI, Uvicorn, Pydantic, NumPy, OpenCV) verified." -ForegroundColor Green

$tfAvailable = & $VenvPython -c "import importlib.util; print('1' if importlib.util.find_spec('tensorflow') else '0')"
if ($tfAvailable -eq "1") {
    Write-Host "[INFO] TensorFlow package present (runtime availability verified asynchronously by /api/health)." -ForegroundColor Gray
} else {
    Write-Host "[WARN] TensorFlow not installed; CNN/DQN endpoints will report unavailable." -ForegroundColor Yellow
}

$carlaSdk = & $VenvPython -c "import importlib.util; print('1' if importlib.util.find_spec('carla') else '0')"
if ($carlaSdk -eq "1") {
    Write-Host "[INFO] CARLA Python SDK detected." -ForegroundColor Gray
} else {
    Write-Host "[INFO] CARLA Python SDK not installed; running in Local Simulation fallback mode." -ForegroundColor Gray
}

# Optional explicit CARLA server startup (only if user configured -CarlaExePath / CARLA_EXE_PATH)
if ($CarlaExePath) {
    if (-not (Test-Path $CarlaExePath)) {
        throw "Configured CARLA executable not found at: $CarlaExePath"
    }
    if (-not (Test-PortListening -Port 2000)) {
        Write-Host "[INFO] Starting configured CARLA server..." -ForegroundColor Cyan
        Start-Process -FilePath $CarlaExePath -ArgumentList "-quality-level=Low -carla-rpc-port=2000" -WorkingDirectory (Split-Path -Parent $CarlaExePath) | Out-Null
    } else {
        Write-Host "[INFO] Port 2000 already listening; skipping CARLA launch." -ForegroundColor Yellow
    }
}

# 2. Prevent duplicate backend / frontend servers
if (Test-PortListening -Port $BackendPort) {
    throw "Port $BackendPort is already in use. Stop existing backend process or run '.\start_prototype.ps1 -StopOnly' first."
}
if (Test-PortListening -Port $FrontendPort) {
    throw "Port $FrontendPort is already in use. Stop existing frontend process or run '.\start_prototype.ps1 -StopOnly' first."
}

New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
$BackendLog = Join-Path $LogsDir "backend_prototype.log"
$BackendErrLog = Join-Path $LogsDir "backend_prototype_err.log"
$FrontendLog = Join-Path $LogsDir "frontend_prototype.log"
$FrontendErrLog = Join-Path $LogsDir "frontend_prototype_err.log"

# 3. Start Backend & Frontend cleanly
Write-Host "[INFO] Starting FastAPI backend on http://${BackendHost}:${BackendPort}..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath $VenvPython `
    -ArgumentList @("-m", "uvicorn", "backend.app.main:app", "--host", $BackendHost, "--port", "$BackendPort") `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $BackendLog `
    -RedirectStandardError $BackendErrLog `
    -PassThru

Write-Host "[INFO] Starting React + Vite frontend on http://${FrontendHost}:${FrontendPort}..." -ForegroundColor Cyan
$frontendProc = Start-Process -FilePath "cmd.exe" `
    -ArgumentList @("/c", "npm", "run", "dev", "--", "--host", $FrontendHost, "--port", "$FrontendPort") `
    -WorkingDirectory $FrontendDir `
    -RedirectStandardOutput $FrontendLog `
    -RedirectStandardError $FrontendErrLog `
    -PassThru

@{
    backend_pid = $backendProc.Id
    frontend_pid = $frontendProc.Id
    started_at = (Get-Date).ToString("o")
} | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

# 4. Wait & verify HTTP readiness (fail loudly if startup fails)
$backendReady = $false
for ($i = 0; $i -lt 30; $i++) {
    if ($backendProc.HasExited) {
        $errTxt = Get-Content $BackendErrLog -Raw -ErrorAction SilentlyContinue
        throw "Backend exited unexpectedly (code $($backendProc.ExitCode)):`n$errTxt"
    }
    try {
        $resp = Invoke-RestMethod -Uri "http://${BackendHost}:${BackendPort}/api/health" -TimeoutSec 2
        $backendReady = $true
        Write-Host "[OK] Backend healthy (status=$($resp.status), carla_sdk=$($resp.carla_sdk_available))." -ForegroundColor Green
        break
    } catch {
        Start-Sleep -Milliseconds 500
    }
}
if (-not $backendReady) {
    Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue
    throw "Backend did not respond at /api/health within 15 seconds. See $BackendErrLog."
}

$frontendReady = $false
for ($i = 0; $i -lt 30; $i++) {
    if ($frontendProc.HasExited) {
        $errTxt = Get-Content $FrontendErrLog -Raw -ErrorAction SilentlyContinue
        throw "Frontend exited unexpectedly (code $($frontendProc.ExitCode)):`n$errTxt"
    }
    try {
        $fResp = Invoke-WebRequest -Uri "http://${FrontendHost}:${FrontendPort}/" -UseBasicParsing -TimeoutSec 2
        if ($fResp.StatusCode -eq 200) {
            $frontendReady = $true
            Write-Host "[OK] Frontend ready at http://${FrontendHost}:${FrontendPort}/." -ForegroundColor Green
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}
if (-not $frontendReady) {
    Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue
    throw "Frontend did not respond at http://${FrontendHost}:${FrontendPort}/ within 15 seconds. See $FrontendErrLog."
}

Write-Host ""
Write-Host "Prototype is RUNNING:" -ForegroundColor Green
Write-Host "  Frontend Dashboard : http://${FrontendHost}:${FrontendPort}/" -ForegroundColor White
Write-Host "  FastAPI Docs       : http://${BackendHost}:${BackendPort}/docs" -ForegroundColor White
Write-Host "  Stop Services      : .\start_prototype.ps1 -StopOnly" -ForegroundColor Gray
