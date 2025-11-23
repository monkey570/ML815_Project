@echo off
setlocal ENABLEDELAYEDEXPANSION

REM Run full analysis pipeline for all models on Windows (cmd.exe):
REM 1) parse_trainer_log.py per model
REM 2) plot_metrics.py per model
REM 3) speedup_summary.py
REM 4) merge_metrics.py
REM 5) experiments_summary.py

REM Determine logs root as the directory of this script
set "LOGS_ROOT=%~dp0"
REM Remove trailing backslash if present
if "%LOGS_ROOT:~-1%"=="\" set "LOGS_ROOT=%LOGS_ROOT:~0,-1%"

REM Repo root is parent of logs directory
for %%I in ("%LOGS_ROOT%\..") do set "REPO_ROOT=%%~fI"

echo [INFO] Logs root: %LOGS_ROOT%
echo [INFO] Repo root: %REPO_ROOT%

REM List of model directories
set MODELS=model1 model2 model3 model4 model5 model7 model8

for %%M in (%MODELS%) do (
    echo [INFO] Parsing logs for %%M

    python "%LOGS_ROOT%\parse_trainer_log.py" ^
        "%LOGS_ROOT%\%%M\trainer_log.jsonl" ^
        "%LOGS_ROOT%\%%M\metrics.csv" ^
        --summary-json "%LOGS_ROOT%\%%M\all_results.json" ^
        --memory-log "%LOGS_ROOT%\%%M\gpu_mem_%%M.log"

    if errorlevel 1 goto :error

    echo [INFO] Plotting metrics for %%M
    python "%LOGS_ROOT%\plot_metrics.py" ^
        "%LOGS_ROOT%\%%M\metrics.csv" ^
        --summary-json "%LOGS_ROOT%\%%M\metrics_summary.json" ^
        --out-dir "%LOGS_ROOT%\%%M\charts"

    if errorlevel 1 goto :error
)

echo [INFO] Running speedup_summary.py
python "%LOGS_ROOT%\speedup_summary.py" --logs-root "%LOGS_ROOT%"
if errorlevel 1 goto :error

echo [INFO] Running merge_metrics.py
python "%LOGS_ROOT%\merge_metrics.py" --logs-root "%LOGS_ROOT%"
if errorlevel 1 goto :error

echo [INFO] Running experiments_summary.py
python "%LOGS_ROOT%\experiments_summary.py" --logs-root "%LOGS_ROOT%" --output experiments_summary.csv
if errorlevel 1 goto :error

echo [INFO] All analysis steps completed.
goto :eof

:error
echo [ERROR] One of the analysis steps failed. See output above.
exit /b 1

endlocal
