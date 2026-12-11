# VeriSense backend setup (Windows 11 / PowerShell, Python 3.11+)
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\..\backend"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
Write-Host "Backend ready. Next: scripts\run_backend.ps1  (and scripts\run_tests.ps1)"
