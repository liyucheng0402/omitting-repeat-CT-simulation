@echo off
REM ============================================================
REM MedicalNet R18-UNet：断点续训
REM 每完成 1 个 epoch 就原子写 last_model.pt，中断后双击本文件即可继续
REM （config 里 resume: auto，会自动从 workdir_mednet\checkpoints\last_model.pt 续）
REM ============================================================
setlocal
cd /d "%~dp0"

set PY=D:\LYC\miniforge3\envs\pytorch\python.exe
"%PY%" -u main.py --config configs\run_mednet.yaml --stage train
echo.
echo === 退出码 %ERRORLEVEL% ===
pause
