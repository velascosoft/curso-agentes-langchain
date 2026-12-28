@echo off
setlocal
cd /d "%~dp0.."
set "VIRTUAL_ENV="
uv run python "Clase_03_Monitoreo_y_evaluacion_de_agentes\src\main.py" %*
