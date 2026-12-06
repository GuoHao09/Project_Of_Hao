@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"

if exist "%~dp0..\.venv\Scripts\python.exe" (
    "%~dp0..\.venv\Scripts\python.exe" "%~dp0app.py" %*
    goto :after_run
)
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0app.py" %*
    goto :after_run
)
where python >nul 2>nul
if not errorlevel 1 (
    python "%~dp0app.py" %*
    goto :after_run
)
py -3 "%~dp0app.py" %*

:after_run
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start app.py.
    echo         Make sure Python 3.9+ is installed and on PATH ^(https://www.python.org/downloads/^).
    echo         Missing packages are installed automatically on first run, or manually via:
    echo             python -m pip install -r requirements.txt
    pause
)
endlocal
