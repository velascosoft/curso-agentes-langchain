@echo off
setlocal
cd /d "%~dp0.."
set "VIRTUAL_ENV="
uv run python "Clase_09_Final_RIoja_Tour_Agent\src\main.py" %*
