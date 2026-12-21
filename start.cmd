@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m gnm_live viewer --open %*
) else (
    python -m gnm_live viewer --open %*
)
if errorlevel 1 pause
