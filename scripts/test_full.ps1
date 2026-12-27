# Полный прогон pytest параллельно по файлам (RULES §7.5, ADR-0056 §14.1).
# Зачем: один процесс pytest 9.1.1 без xdist гонял все 173 файла последовательно, а
# тяжёлые data-модули (R1: 324 конфига x 7 фолдов дважды; R2: пулы) делали «полный
# pytest» многочасовым. Теперь heavy-тесты по умолчанию skip (NNR_HEAVY != 1), а
# остальные файлы идут параллельно (<= 6 воркеров, машина 6C/12T).
#
# Запуск:
#   .\scripts\test_full.ps1                # всё, кроме heavy (цель: <= 5 мин)
#   .\scripts\test_full.ps1 -Heavy         # + heavy (каноны R1/R2; часы — только вручную)
#   .\scripts\test_full.ps1 -Workers 8 -Filter 'test_surge*'
param(
    [int]$Workers = 6,
    [switch]$Heavy,
    [string]$Filter = 'test_*.py'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
if ($Heavy) { $env:NNR_HEAVY = '1' } else { $env:NNR_HEAVY = '0' }

$py = Join-Path $root '.venv\Scripts\python.exe'
$files = Get-ChildItem -Path (Join-Path $root 'tests') -Filter $Filter -File |
    Where-Object { $_.Name -like 'test_*.py' } | Sort-Object Name
Write-Host "files: $($files.Count) | workers: $Workers | heavy: $($Heavy.IsPresent)"
$outDir = Join-Path $root '.tmp\pytest_shards'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$t0 = Get-Date

$batchSize = [Math]::Ceiling($files.Count / $Workers)
$batches = @()
for ($i = 0; $i -lt $files.Count; $i += $batchSize) {
    $batches += ,@($files[$i..([Math]::Min($i + $batchSize - 1, $files.Count - 1))])
}
$jobs = @()
$idx = 0
foreach ($b in $batches) {
    $idx++
    $list = $b | ForEach-Object { $_.FullName }
    $log = Join-Path $outDir "shard_$idx.log"
    $jobs += Start-Job -ScriptBlock {
        param($root, $py, $list, $log)
        Set-Location -LiteralPath $root
        $env:PYTHONPATH = 'src;scripts'
        & $py -m pytest @list -q --no-header -p no:cacheprovider *> $log
        return $LASTEXITCODE
    } -ArgumentList $root, $py, $list, $log
}
$codes = $jobs | Wait-Job | Receive-Job
$jobs | Remove-Job -Force
$fail = 0
for ($i = 1; $i -le $batches.Count; $i++) {
    $log = Join-Path $outDir "shard_$i.log"
    $tail = Get-Content -LiteralPath $log -Tail 2 -Encoding UTF8
    Write-Host ("shard {0}: {1}" -f $i, ($tail -join ' | '))
    if ($tail -match 'failed|error') { $fail = 1 }
}
$dt = [Math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
Write-Host ("elapsed_s: {0}" -f $dt)
exit $fail
