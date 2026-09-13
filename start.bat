@echo off
REM ============================================================
REM  AIproject03 - MNIST homework web app (one-click runner)
REM  Double-click to: check env -> create venv -> install deps ->
REM                   start uvicorn -> open browser
REM
REM  IMPORTANT: this .bat is pure ASCII on purpose.
REM  cmd.exe parses .bat files with the legacy code page (GBK on a
REM  Chinese Windows), so any non-ASCII text here gets garbled.
REM ============================================================
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
setlocal
cd /d "%~dp0"

echo [start.bat] working dir: %CD%
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found on PATH. Please install Python 3.12+ first.
    pause
    exit /b 1
)

start "" http://127.0.0.1:8010/
python start.py
if errorlevel 1 (
    echo [ERROR] start.py failed. Read the output above.
    pause
    exit /b 1
)
pause
endlocal
