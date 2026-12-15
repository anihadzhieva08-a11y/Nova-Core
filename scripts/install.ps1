# Nova-Core: create a virtual environment and install. Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1
$ErrorActionPreference = "Stop"
py -3.12 -m venv .venv 2>$null
if (-not $?) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Write-Host "Installed. Start with: .\.venv\Scripts\nova-core.exe serve"
