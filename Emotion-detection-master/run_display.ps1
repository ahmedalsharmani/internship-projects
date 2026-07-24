# Run the webcam display using the saved weights (PowerShell)
Set-Location -Path $PSScriptRoot

# Activate venv
if (Test-Path .\venv\Scripts\Activate.ps1) {
    . .\venv\Scripts\Activate.ps1
} else {
    Write-Error "venv not found. Create and activate the virtualenv first."
    exit 1
}

# Go to src and run display
Set-Location -Path (Join-Path $PSScriptRoot 'src')
python .\emotions.py --mode display
