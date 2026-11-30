@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
where python >nul 2>nul
if %errorlevel%==0 (
    python "%~dp0app.py" %*
) else (
    py -3 "%~dp0app.py" %*
)
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start app.py.
    echo         Make sure Python 3.9+ is installed and on PATH ^(https://www.python.org/downloads/^).
    echo         Missing packages are installed automatically on first run, or manually via:
    echo             python -m pip install -r requirements.txt
    pause
)
endlocal
