@echo off
title BD-29 experiment - KEEP THIS WINDOW OPEN
cd /d "%~dp0"
if not exist logs mkdir logs
echo BD-29: starting. Keep this window open, laptop plugged in, sleep = Never.
echo If asked for your Ubuntu password, type it (invisible) and press Enter.
echo.
wsl -l -v > logs\launcher_wsl_list.txt 2>&1
wsl -d Ubuntu-22.04 -- bash -lc "cd /mnt/c/Users/Home/Documents/BD-29 && { echo launcher started: $(date); (python3 -m venv --help >/dev/null 2>&1 && python3 -c 'import ensurepip' 2>/dev/null) || sudo apt-get install -y python3-venv python3.10-venv; bash scripts/run_all.sh; } 2>&1 | tee -a logs/launcher.log"
echo wsl exit code %ERRORLEVEL% > logs\launcher_exit.txt
echo.
echo ======================================================
echo The BD-29 window has stopped. Check logs\launcher.log.
echo Keep this window open until the logs are checked.
echo ======================================================
pause
