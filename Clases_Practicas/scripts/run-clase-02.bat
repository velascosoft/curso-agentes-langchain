@echo off
setlocal
cd /d "%~dp0.."
set "VIRTUAL_ENV="
uv run python "Clase_02_Contexto_y_memoria_para_agentes\src\main.py" %*
