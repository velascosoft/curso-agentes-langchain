@echo off
setlocal
cd /d "%~dp0.."
set "VIRTUAL_ENV="
uv run python "Clase_07_Seguridad_en_agentes\src\main.py" %*
