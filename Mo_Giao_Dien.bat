@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:8765
python "%~dp0skills\video-translate\scripts\ui.py" --workdir "%~dp0workspace" --port 8765 --no-open
pause
