@echo off
REM ============================================================
REM Control-group chain: wait for the mednet run to finish, then run
REM the SAME architecture with RANDOM-INIT encoder (run_randinit.yaml).
REM
REM   1. wait  : poll configs\workdir_mednet\run.log until training ends
REM   2. train -> predict -> centroid -> evaluate  (configs\workdir_randinit)
REM   3. 3 paired comparisons:
REM        baseline vs mednet   (capacity + pretraining)
REM        baseline vs randinit (capacity only)
REM        mednet   vs randinit (pretraining only)
REM
REM Double-click is safe at any time: if the mednet run is still going
REM it just waits; if workdir_randinit is already done it exits.
REM Idempotent: re-running resumes training from last_model.pt.
REM ============================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

set PY=D:\LYC\miniforge3\envs\pytorch\python.exe
set CFG=configs\run_randinit.yaml
set WD=configs\workdir_randinit
set MLOG=configs\workdir_mednet\run.log
set LOG=randinit_chain.log

echo. >> "%LOG%"
echo ================================================== >> "%LOG%"
echo chain start %DATE% %TIME% >> "%LOG%"
echo ================================================== >> "%LOG%"

REM ---------- 0) already finished? ----------
if exist "%WD%\test_metrics_summary.json" (
  echo [skip] %WD%\test_metrics_summary.json exists, randinit already evaluated.
  goto compare
)

REM ---------- 1) wait for mednet training ----------
echo [wait] waiting for mednet training to finish ...
:wait_loop
powershell -NoProfile -Command "if((Test-Path '%MLOG%') -and (Select-String -Path '%MLOG%' -Pattern 'best val mean dice' -Quiet)){exit 0}else{exit 1}"
if not errorlevel 1 goto mednet_done

REM stale log (>25 min without a new line) is treated as stopped/crashed
powershell -NoProfile -Command "if((Test-Path '%MLOG%') -and (((Get-Date)-(Get-Item '%MLOG%').LastWriteTime).TotalMinutes -gt 25)){exit 0}else{exit 1}"
if not errorlevel 1 (
  echo [warn] mednet log stale ^>25 min, assuming it stopped.
  echo [warn] mednet log stale, assume stopped %TIME% >> "%LOG%"
  goto mednet_done
)

ping -n 61 127.0.0.1 >nul
goto wait_loop

:mednet_done
echo [wait] mednet finished at %TIME%, cooling down GPU ...
echo [wait] mednet done %DATE% %TIME% >> "%LOG%"
ping -n 91 127.0.0.1 >nul

REM ---------- 2) train ----------
echo === [1/4] train  (randinit) ===
"%PY%" -u main.py --config %CFG% --stage train >> "%LOG%" 2>&1
if errorlevel 1 goto err

echo === [2/4] predict (C2, TTA) ===
"%PY%" -u main.py --config %CFG% --stage predict >> "%LOG%" 2>&1
if errorlevel 1 goto err

echo === [3/4] centroid ===
"%PY%" -u main.py --config %CFG% --stage centroid >> "%LOG%" 2>&1
if errorlevel 1 goto err

echo === [4/4] evaluate ===
"%PY%" -u main.py --config %CFG% --stage evaluate >> "%LOG%" 2>&1
if errorlevel 1 goto err

:compare
REM ---------- 3) paired comparisons ----------
echo === compare: baseline vs mednet ===
"%PY%" -u compare_workdirs.py --base configs\workdir --exp configs\workdir_mednet ^
  --base-name "Baseline MONAI UNet" --exp-name "MedNet R18 pretrained" --tag mednet >> "%LOG%" 2>&1

echo === compare: baseline vs randinit ===
"%PY%" -u compare_workdirs.py --base configs\workdir --exp %WD% ^
  --base-name "Baseline MONAI UNet" --exp-name "R18 random-init" --tag randinit >> "%LOG%" 2>&1

echo === compare: mednet vs randinit ===
"%PY%" -u compare_workdirs.py --base configs\workdir_mednet --exp %WD% ^
  --base-name "R18 pretrained" --exp-name "R18 random-init" --tag pretrained_vs_rand >> "%LOG%" 2>&1

echo.
echo === ALL DONE ===
echo results: %WD%
echo logs   : %LOG%
echo compare: compare_mednet.*  compare_randinit.*  compare_pretrained_vs_rand.*
goto :eof

:err
echo.
echo *** FAILED, aborted. See %LOG% ***
echo *** FAILED %DATE% %TIME% >> "%LOG%"
exit /b 1
