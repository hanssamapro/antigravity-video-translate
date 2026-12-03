@echo off
title Video Translate Studio
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
start "" http://127.0.0.1:8765
python "%~dp0skills\video-translate\scripts\ui.py" --workdir "%~dp0workspace" --port 8765 --no-open
pause
