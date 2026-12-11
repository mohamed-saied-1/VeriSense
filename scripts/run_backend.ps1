Set-Location "$PSScriptRoot\..\backend"
.\.venv\Scripts\Activate.ps1
if (-not $env:VERISENSE_ADMIN_TOKEN) { Write-Warning "VERISENSE_ADMIN_TOKEN is not set: admin actions will be disabled." }
uvicorn app.main:app --reload --port 8000   # Swagger UI: http://localhost:8000/docs
