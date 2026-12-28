@echo off
setlocal
cd /d "%~dp0.."
set "VIRTUAL_ENV="
uv run python "Clase_01_Construye_tu_primer_agente_en_Python\src\main.py" %*
