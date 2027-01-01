# Р‘С‹СЃС‚СЂС‹Р№ РіРµР№С‚ С‚РµСЃС‚РѕРІ nn_robot (RULES В§7, ADR-0042): РєСЂРёС‚РёС‡РµСЃРєРёРµ РёРЅРІР°СЂРёР°РЅС‚С‹ Р·Р° ~1-2 СЃ.
# РџРѕР»РЅС‹Р№ РїСЂРѕРіРѕРЅ (РјРµРґР»РµРЅРЅС‹Р№, ~9 РјРёРЅ, 2100+ С‚РµСЃС‚РѕРІ) вЂ” С‚РѕР»СЊРєРѕ РЅР° Р·Р°РєСЂС‹С‚РёРё РІРѕР»РЅС‹ / РїРµСЂРµРґ merge:
#   .\scripts\run.ps1 -m pytest -q -x
# Р—Р°РїСѓСЃРє: .\scripts\test_fast.ps1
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
    'tests\test_autonomy_guard.py',
    'tests\test_plan_next_step_guard.py',
    'tests\test_plan_feasibility.py',
    'tests\test_hh_plan_guard.py',
    'tests\test_hg_goal3_final.py',
    'tests\test_hh_judge.py',
    'tests\test_hh_h1_policy.py',
    'tests\test_bm_plan_guard.py',
    'tests\test_bm_probe.py',
    'tests\test_bm_floor.py',
    'tests\test_bm_m0.py',
    'tests\test_bm_b1_data.py',
    'tests\test_bm_m1.py',
    'tests\test_bm_m2.py',
    'tests\test_bm_b6.py',
    'tests\test_bm_b7.py',
    'tests\test_surge_judge.py',
    'tests\test_surge_judge_v5.py',
    'tests\test_surge_judge_v5_risknav.py',
    'tests\test_surge_judge_v6.py',
    'tests\test_surge_g1_tradable.py',
    'tests\test_surge_g3_canon_mask.py',
    'tests\test_surge_g4_m3_futures.py',
    'tests\test_surge_g4_screen.py',
    'tests\test_surge_g4_m1_adjusted.py',
    'tests\test_g5_judge.py',
    'tests\test_g5_dataset_20261230.py',
    'tests\test_g5_train_r1r2.py',
    'tests\test_g5_train_r3_mlp.py',
    'tests\test_g5_train_r4_seq.py',
    'tests\test_g5_train_r5_ens.py',
    'tests\test_g5_target_train.py',
    'tests\test_pit_costs.py',
    'tests\test_reserve_reslice.py',
    'tests\test_r1_breadth_risk.py',
    'tests\test_b1_lake_panel.py'
)
Push-Location $root
try {
    & (Join-Path $PSScriptRoot 'run.ps1') -m pytest @files -q -x
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
