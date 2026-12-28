@echo off
setlocal
cd /d "%~dp0.."
set "VIRTUAL_ENV="
uv run python "Clase_05_Flujos_multiagentes\src\main.py" %*
