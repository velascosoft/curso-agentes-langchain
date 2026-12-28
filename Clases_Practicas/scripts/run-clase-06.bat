@echo off
setlocal
cd /d "%~dp0.."
set "VIRTUAL_ENV="
uv run python "Clase_06_Human_in_the_loop\src\main.py" %*
