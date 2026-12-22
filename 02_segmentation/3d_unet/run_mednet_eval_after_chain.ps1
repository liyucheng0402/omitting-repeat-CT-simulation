# ============================================================
# Post-chain stage: mednet external-test inference is still missing.
# Wait until the randinit run has finished training AND evaluation
# (GPU free again), then run mednet predict -> centroid -> evaluate,
# and finally redo the three paired comparisons with complete inputs.
# ASCII only (PS 5.1 safe).
# ============================================================
$ErrorActionPreference = 'Continue'
Set-Location 'D:\LYC\Prediction_iso\3D_unet'

$PY    = 'D:\LYC\miniforge3\envs\pytorch\python.exe'
$MCFG  = 'configs\run_mednet.yaml'
$MWD   = 'configs\workdir_mednet'
$RWD   = 'configs\workdir_randinit'
$LOG   = 'mednet_eval_chain.log'

function LogLine([string]$m) {
    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Add-Content -Path $LOG -Value "$ts | $m" -Encoding utf8
}
function RunStage([string]$stage, [string]$cfg) {
    LogLine "START $stage"
    Write-Host "=== $stage ===" -ForegroundColor Cyan
    & $PY -u main.py --config $cfg --stage $stage 2>&1 | Out-Host
    LogLine "END $stage exit=$LASTEXITCODE"
    return $LASTEXITCODE
}

LogLine "===== mednet-eval chain start ====="

# ---------- 1) wait until randinit training+evaluation is done ----------
Write-Host "[wait] waiting for randinit run to finish (GPU free) ..." -ForegroundColor Yellow
$t0 = Get-Date
while ($true) {
    if (Test-Path (Join-Path $RWD 'test_metrics_summary.json')) { LogLine 'randinit done'; break }
    if (((Get-Date) - $t0).TotalHours -gt 20) { LogLine 'wait timeout 20h'; break }
    Start-Sleep -Seconds 120
}
Start-Sleep -Seconds 90

# ---------- 2) mednet predict/centroid/evaluate (only if missing) ----------
if (Test-Path (Join-Path $MWD 'centroid_results.csv')) {
    LogLine 'mednet centroid_results.csv exists, skip predict+centroid'
} else {
    $c = RunStage 'predict' $MCFG
    if ($c -ne 0) { LogLine 'ABORT at mednet predict'; exit 1 }
    $c = RunStage 'centroid' $MCFG
    if ($c -ne 0) { LogLine 'ABORT at mednet centroid'; exit 1 }
}

if (Test-Path (Join-Path $MWD 'test_metrics_summary.json')) {
    LogLine 'mednet evaluate exists, skip'
} else {
    $c = RunStage 'evaluate' $MCFG
    if ($c -ne 0) { LogLine 'ABORT at mednet evaluate'; exit 1 }
}

# ---------- 3) redo the three comparisons ----------
$jobs = @(
    @{ base = 'configs\workdir';        exp = $MWD; bn = 'Baseline MONAI UNet'; en = 'MedNet R18 pretrained'; tag = 'mednet' },
    @{ base = 'configs\workdir';        exp = $RWD; bn = 'Baseline MONAI UNet'; en = 'R18 random-init';      tag = 'randinit' },
    @{ base = $MWD;                     exp = $RWD; bn = 'R18 pretrained';      en = 'R18 random-init';      tag = 'pretrained_vs_rand' }
)
foreach ($j in $jobs) {
    LogLine ("compare {0}" -f $j.tag)
    Write-Host ("=== compare {0} ===" -f $j.tag) -ForegroundColor Cyan
    & $PY -u compare_workdirs.py --base $j.base --exp $j.exp --base-name $j.bn --exp-name $j.en --tag $j.tag 2>&1 | Out-Host
    LogLine ("compare {0} exit={1}" -f $j.tag, $LASTEXITCODE)
}

LogLine "===== mednet-eval chain done ====="
Write-Host "=== ALL DONE ===" -ForegroundColor Green
