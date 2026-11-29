@echo off
chcp 65001 >nul
cd /d "%~dp0"
python "%~dp0app.py"
if errorlevel 1 (
    echo.
    echo 程序运行出错，请检查 Python 环境（需安装 opencv-python, numpy, pillow, imageio-ffmpeg）。
    pause
)
