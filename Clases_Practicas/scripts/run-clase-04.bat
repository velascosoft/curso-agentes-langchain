@echo off
setlocal
cd /d "%~dp0.."
set "VIRTUAL_ENV="
uv run python "Clase_04_Construir_flujos_de_trabajo_con_agentes\src\main.py" %*
