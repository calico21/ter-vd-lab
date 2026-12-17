$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$LabRoot = Resolve-Path (Join-Path $ScriptDir "..")

Write-Host "[dev.ps1] Starting Vite frontend (Windows native GPU) from $LabRoot\frontend ..."
Push-Location (Join-Path $LabRoot "frontend")
try {
    if (-not (Test-Path "node_modules")) {
        Write-Host "[dev.ps1] Installing npm dependencies..."
        npm install
    }
    npm run dev
} finally {
    Pop-Location
}
