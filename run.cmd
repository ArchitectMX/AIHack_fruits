@echo off
setlocal
pushd "%~dp0" || exit /b 1

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\launch.py %*
) else (
    py -3.12 --version >nul 2>nul
    if errorlevel 1 (
        python scripts\launch.py %*
    ) else (
        py -3.12 scripts\launch.py %*
    )
)
set "result=%ERRORLEVEL%"
popd
if not "%result%"=="0" echo Startup failed. See the error above. Install Python 3.12 if needed.
exit /b %result%
