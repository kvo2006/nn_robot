# Быстрый гейт тестов nn_robot (RULES §7, ADR-0042): критические инварианты за ~1-2 с.
# Полный прогон (медленный, ~9 мин, 2100+ тестов) — только на закрытии волны / перед merge:
#   .\scripts\run.ps1 -m pytest -q -x
# Запуск: .\scripts\test_fast.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$files = @(
    'tests\test_costs.py',
    'tests\test_costs_margin.py',
    'tests\test_split.py',
    'tests\test_validation_split.py',
    'tests\test_labels.py',
    'tests\test_labels_daily.py',
    'tests\test_sizing.py',
    'tests\test_fills.py',
    'tests\test_no_lookahead.py',
    'tests\test_engine.py',
    'tests\test_weights.py',
    'tests\test_stress.py',
    'tests\test_metrics.py',
    'tests\test_docs_budget.py',
    'tests\test_plan_feasibility.py',
    'tests\test_hg_goal3_final.py'
)
Push-Location $root
try {
    & (Join-Path $PSScriptRoot 'run.ps1') -m pytest @files -q -x
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
