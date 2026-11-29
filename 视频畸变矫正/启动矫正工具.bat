@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
where python >nul 2>nul
if %errorlevel%==0 (
    python "%~dp0app.py"
) else (
    py -3 "%~dp0app.py"
)
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start app.py. Please check Python packages: opencv-python, numpy, pillow, imageio-ffmpeg.
    pause
)
endlocal
