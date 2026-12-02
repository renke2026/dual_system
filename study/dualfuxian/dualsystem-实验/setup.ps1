$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Creating .venv failed' }
}
& ./.venv/Scripts/python.exe -m pip install 'torch==2.7.1+cpu' 'sympy==1.14.0' 'mpmath==1.3.0' --extra-index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'Installing CPU torch failed' }
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Installing dependencies failed' }
& ./.venv/Scripts/python.exe scripts/prepare_models.py
if ($LASTEXITCODE -ne 0) { throw 'Preparing local models failed' }
Write-Host 'Dependencies ready. Prepare local Qwen once with ./setup_local_qwen.ps1, then run scripts/main.py.'
