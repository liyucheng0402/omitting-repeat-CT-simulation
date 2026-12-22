# ============================================================
# Control-group driver (PowerShell version of run_randinit_chain.bat)
#   1. wait until configs\workdir_mednet\run.log reports training end
#   2. train -> predict -> centroid -> evaluate with configs\run_randinit.yaml
#   3. three paired comparisons (baseline / mednet / randinit)
# ASCII only on purpose (avoid encoding issues in PS 5.1).
# ============================================================
$ErrorActionPreference = 'Continue'
Set-Location 'D:\LYC\Prediction_iso\3D_unet'

$PY   = 'D:\LYC\miniforge3\envs\pytorch\python.exe'
$CFG  = 'configs\run_randinit.yaml'
$WD   = 'configs\workdir_randinit'
$MLOG = 'configs\workdir_mednet\run.log'
$LOG  = 'randinit_chain.log'

function LogLine([string]$m) {
    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Add-Content -Path $LOG -Value "$ts | $m" -Encoding utf8
}

function RunStage([string]$stage) {
    LogLine "START $stage"
    Write-Host "=== $stage ===" -ForegroundColor Cyan
    & $PY -u main.py --config $CFG --stage $stage 2>&1 | Out-Host
    $code = $LASTEXITCODE
    LogLine "END $stage exit=$code"
    return $code
}

LogLine "===== chain start ====="

# ---------- 0) already evaluated? ----------
if (Test-Path (Join-Path $WD 'test_metrics_summary.json')) {
    LogLine "skip: randinit already evaluated"
    Write-Host "[skip] randinit already evaluated" -ForegroundColor Yellow
} else {

    # ---------- 1) wait for mednet ----------
    Write-Host "[wait] waiting for mednet training to finish ..." -ForegroundColor Yellow
    $t0 = Get-Date
    while ($true) {
        $done = $false
        if (Test-Path $MLOG) {
            if (Select-String -Path $MLOG -Pattern 'best val mean dice' -Quiet) { $done = $true }
        }
        if ($done) { LogLine 'mednet finished'; break }

        if (Test-Path $MLOG) {
            $age = ((Get-Date) - (Get-Item $MLOG).LastWriteTime).TotalMinutes
            if ($age -gt 25) {
                LogLine ("mednet log stale {0:N1} min -> assume stopped" -f $age)
                Write-Host "[warn] log stale, assume stopped" -ForegroundColor Red
                break
            }
        }
        if (((Get-Date) - $t0).TotalHours -gt 20) {
            LogLine 'wait timeout 20h'
            Write-Host "[warn] wait timeout 20h" -ForegroundColor Red
            break
        }
        Start-Sleep -Seconds 60
    }

    Write-Host "[wait] cooling down GPU 90 s ..." -ForegroundColor Yellow
    Start-Sleep -Seconds 90

    # ---------- 2) train / predict / centroid / evaluate ----------
    $c = RunStage 'train'
    if ($c -ne 0) { LogLine "ABORT at train"; exit 1 }
    $c = RunStage 'predict'
    if ($c -ne 0) { LogLine "ABORT at predict"; exit 1 }
    $c = RunStage 'centroid'
    if ($c -ne 0) { LogLine "ABORT at centroid"; exit 1 }
    $c = RunStage 'evaluate'
    if ($c -ne 0) { LogLine "ABORT at evaluate"; exit 1 }
}

# ---------- 3) comparisons ----------
$jobs = @(
    @{ base = 'configs\workdir';        exp = 'configs\workdir_mednet';  bn = 'Baseline MONAI UNet'; en = 'MedNet R18 pretrained'; tag = 'mednet' },
    @{ base = 'configs\workdir';        exp = $WD;                       bn = 'Baseline MONAI UNet'; en = 'R18 random-init';      tag = 'randinit' },
    @{ base = 'configs\workdir_mednet'; exp = $WD;                       bn = 'R18 pretrained';      en = 'R18 random-init';      tag = 'pretrained_vs_rand' }
)

foreach ($j in $jobs) {
    LogLine ("compare {0}" -f $j.tag)
    Write-Host ("=== compare {0} ===" -f $j.tag) -ForegroundColor Cyan
    & $PY -u compare_workdirs.py --base $j.base --exp $j.exp --base-name $j.bn --exp-name $j.en --tag $j.tag 2>&1 | Out-Host
    LogLine ("compare {0} exit={1}" -f $j.tag, $LASTEXITCODE)
}

LogLine "===== chain done ====="
Write-Host "=== ALL DONE ===" -ForegroundColor Green
