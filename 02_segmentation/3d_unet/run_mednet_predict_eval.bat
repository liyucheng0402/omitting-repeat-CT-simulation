@echo off
REM ============================================================
REM MedicalNet R18-UNet：训练完成后一键做 推理 -> 质心 -> 评估
REM 用法：双击本文件，或在 3D_unet 目录下执行
REM 注意：不要在训练还在跑的时候执行（会抢占显存）
REM ============================================================
setlocal
cd /d "%~dp0"

set PY=D:\LYC\miniforge3\envs\pytorch\python.exe
set CFG=configs\run_mednet.yaml

echo === 1/3 推理（C2 85 例，TTA 4 路）===
"%PY%" -u main.py --config %CFG% --stage predict || goto :err

echo === 2/3 质心指标 ===
"%PY%" -u main.py --config %CFG% --stage centroid || goto :err

echo === 3/3 外部测试评估 ===
"%PY%" -u main.py --config %CFG% --stage evaluate || goto :err

echo.
echo === 全部完成 ===
echo 结果目录: configs\workdir_mednet
echo   centroid_summary.json / test_metrics_summary.json
goto :eof

:err
echo.
echo *** 上一步失败，已中止 ***
exit /b 1
