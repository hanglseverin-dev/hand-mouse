@echo off
cd /d "%~dp0"
findstr /x /c:"req-v3" ".venv\installed.txt" >NUL 2>&1 || call start_hand_mouse.bat --install-only || exit /b 1
start "" ".venv\Scripts\pythonw.exe" hand_mouse_jarvis.py --no-preview %*
