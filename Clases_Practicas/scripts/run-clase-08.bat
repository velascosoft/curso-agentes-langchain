@echo off
setlocal
cd /d "%~dp0.."
set "VIRTUAL_ENV="
uv run python "Clase_08_Potencia_tus_agentes_con_MCP\src\main.py" %*
