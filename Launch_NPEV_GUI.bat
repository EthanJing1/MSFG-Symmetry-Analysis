@echo off
cd /d "%~dp0"
where py >NUL 2>NUL
if %errorlevel% equ 0 (
    py -3 NPEV_Route2_GUI.py
) else (
    python NPEV_Route2_GUI.py
)
if errorlevel 1 (
    echo.
    echo Make sure Python 3.10+ and dependencies are installed.
    echo Install dependencies with: python -m pip install -r NPEV_Route2_requirements.txt
    pause
)
