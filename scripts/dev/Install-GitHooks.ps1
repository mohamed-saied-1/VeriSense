[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$repo = (Get-Location).Path
if (-not (Test-Path (Join-Path $repo '.git'))) { throw 'Run this script from the root of an initialized Git repository.' }
if (-not (Test-Path (Join-Path $repo '.githooks\pre-commit'))) { throw 'The .githooks folder is missing.' }
$git = Get-Command git.exe -ErrorAction SilentlyContinue
if (-not $git) {
    $candidate = 'C:\Program Files\Git\cmd\git.exe'
    if (Test-Path $candidate) { $gitExe = $candidate } else { throw 'Git was not found on PATH.' }
} else { $gitExe = $git.Source }
& $gitExe config core.hooksPath .githooks
if ($LASTEXITCODE -ne 0) { throw 'Could not configure core.hooksPath.' }
Write-Host 'Installed VeriSense Git hooks:' -ForegroundColor Green
Write-Host '  pre-commit  - staged secrets, local data, and large-file guard'
Write-Host '  commit-msg  - Conventional Commit format'
Write-Host '  pre-push    - committed paths and blob-size guard'
