#!/bin/sh
set -e

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(dirname "$SCRIPT_DIR")

cd "$PROJECT_DIR"
unset VIRTUAL_ENV

exec uv run python "Clase_01_Construye_tu_primer_agente_en_Python/src/main.py" "$@"
