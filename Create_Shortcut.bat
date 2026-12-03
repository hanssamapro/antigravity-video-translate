@echo off
set "VT_ROOT=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$root = $env:VT_ROOT.TrimEnd('\'); $ws = New-Object -ComObject WScript.Shell; $targets = @((Join-Path $root 'Video Translate.lnk'), (Join-Path ([Environment]::GetFolderPath('Desktop')) 'Video Translate.lnk')); foreach ($path in $targets) { $sc = $ws.CreateShortcut($path); $sc.TargetPath = Join-Path $root 'VideoTranslate.bat'; $sc.WorkingDirectory = $root; $sc.IconLocation = (Join-Path $root 'assets\app.ico') + ',0'; $sc.Description = 'Launch Video Translate Studio (localhost:8765)'; $sc.Save(); Write-Host ('Created shortcut: ' + $path) }"
pause
