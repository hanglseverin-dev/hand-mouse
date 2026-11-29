@echo off
cd /d "%~dp0"
call :setup || exit /b 1
if /i "%~1"=="--install-only" exit /b 0
".venv\Scripts\python.exe" hand_mouse_jarvis.py %*
if errorlevel 1 (
  echo.
  echo Hand Mouse wurde mit einem Fehler beendet - Details in hand_mouse_log.txt
  pause
)
exit /b 0

:setup
findstr /x /c:"req-v3" ".venv\installed.txt" >NUL 2>&1 && exit /b 0
echo Installiere / aktualisiere Pakete (nur einmal)...
if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv 2>NUL || python -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip >NUL
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Installation fehlgeschlagen - siehe Fehler oben.
  pause
  exit /b 1
)
>".venv\installed.txt" echo req-v3
exit /b 0
