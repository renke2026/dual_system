$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    & ./setup.ps1
    if ($LASTEXITCODE -ne 0) { throw 'Simulation environment setup failed' }
}
if (-not (Test-Path -LiteralPath '.convert-venv/Scripts/python.exe')) {
    python -m venv .convert-venv
    if ($LASTEXITCODE -ne 0) { throw 'Creating converter environment failed' }
}
& ./.convert-venv/Scripts/python.exe -m pip install 'torch==2.7.1+cpu' 'sympy==1.14.0' 'mpmath==1.3.0' --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-convert.txt
if ($LASTEXITCODE -ne 0) { throw 'Installing converter dependencies failed' }
& ./.venv/Scripts/python.exe scripts/prepare_local_qwen.py
if ($LASTEXITCODE -ne 0) { throw 'Preparing the local model failed' }
& ./.venv/Scripts/python.exe scripts/local_model.py --start
if ($LASTEXITCODE -ne 0) { throw 'Starting the local model failed' }
