# Run training inside the project's virtualenv (PowerShell)
# Usage: right-click -> Run with PowerShell, or run from PowerShell prompt
Set-Location -Path $PSScriptRoot

# Activate venv
if (Test-Path .\venv\Scripts\Activate.ps1) {
    . .\venv\Scripts\Activate.ps1
} else {
    Write-Error "venv not found. Create and activate the virtualenv first."
    exit 1
}

# Go to src and run training. To change epochs set $env:EPOCHS before running.
Set-Location -Path (Join-Path $PSScriptRoot 'src')
# Example: $env:EPOCHS=3
python .\emotions.py --mode train
