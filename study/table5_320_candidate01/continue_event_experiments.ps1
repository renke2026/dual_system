$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot 'source/.venv/Scripts/python.exe'
$project = (Get-Item -LiteralPath '../dualfuxian/dualsystem-实验').FullName
$skill = 'C:/Users/Admin/.codex/skills/nature-figure/scripts'
$qaPackages = Join-Path ([IO.Path]::GetTempPath()) 'dual_system_figure5_qa_packages'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = "$skill;$qaPackages"

do {
    $figureBatch = Get-Content -LiteralPath 'event_figure_run/batch.json' -Raw -Encoding UTF8 | ConvertFrom-Json
    $figureRun = $figureBatch.jobs.event_figure_seed42
    if ($figureRun.status -eq 'completed') { break }
    if ($figureRun.status -ne 'running' -or !$figureBatch.coordinator_pid -or
        !(Get-Process -Id $figureBatch.coordinator_pid -ErrorAction SilentlyContinue)) {
        throw "The Figure 5 run ended with state $($figureRun.status)."
    }
    Start-Sleep -Seconds 15
} while ($true)

& $python 'extend_figure5.py' 1> 'figure5_metrics.log' 2> 'figure5_metrics.stderr.log'
if ($LASTEXITCODE -ne 0) { throw 'The matched Figure 5 comparison did not validate.' }

& $python "$project/scripts/plot_nanjing_charging_nature.py" --comparison 'figure5/comparison.json' --output 'figure5/Figure_5_charging_behavior'
if ($LASTEXITCODE -ne 0) { throw 'The six-panel figure did not render.' }

$pdf = 'figure5/Figure_5_charging_behavior.pdf'
& $python "$skill/audit_pdf_text.py" $pdf --min-pt 5
if ($LASTEXITCODE -ne 0) { throw 'The figure failed the PDF text audit.' }

& $python "$skill/audit_figure_collisions.py" $pdf --json-out 'figure5/Figure_5_charging_behavior.collision-audit.json'
if ($LASTEXITCODE -ne 0) { throw 'The figure failed the PDF collision audit.' }

if (Test-Path -LiteralPath 'event_table_run/batch.json') {
    throw 'The Table 5 run directory exists. Use a fresh path for an independent timing.'
}
$env:SUMO_HOME = (Get-Item -LiteralPath 'source/.venv/Lib/site-packages/sumo').FullName
$env:DUALSYS_QWEN_GGUF = (Get-Item -LiteralPath "$project/.cache/local_models/Qwen2.5-7B-Instruct.Q4_K_M.gguf").FullName
$env:DUALSYS_STEP_MINUTES = '1'
$env:DUALSYS_SUMO_STEP_LENGTH = '1'
$env:DUALSYS_SUMO_THREADS = '1'
$env:DUALSYS_RUNTIME_PROFILE = 'fast'
$env:DUALSYS_SPECULATIVE = 'none'
& $python 'source/scripts/run_batch.py' --jobs 'event_table_job.json' --output 'event_table_run' --workers 1 --api-budget 4 --precision Q4_K_M --server-slots 4 --context-per-slot 8192 --run
if ($LASTEXITCODE -ne 0) { throw 'The independent event-triggered Table 5 run did not complete.' }

& $python 'summarize_table5.py' --with-baselines
exit $LASTEXITCODE
