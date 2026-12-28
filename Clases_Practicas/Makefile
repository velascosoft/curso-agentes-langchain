.PHONY: setup activate check-uv info clean run-clase-01 run-clase-02 run-clase-03 \
        run-clase-04 run-clase-05 run-clase-06 run-clase-07 run-clase-08 run-clase-09

ifeq ($(OS),Windows_NT)
    SHELL := cmd.exe
    .SHELLFLAGS := /C
    UNSET_VIRTUAL_ENV := set VIRTUAL_ENV=&&
    BLANK := echo.
    CHECK_UV := where uv >NUL 2>&1 || (echo ❌ uv is not installed. & $(BLANK) & echo Please install uv first: & echo   https://docs.astral.sh/uv/getting-started/installation/ & $(BLANK) & echo Or via pip: & echo   pip install uv & $(BLANK) & exit /B 1)
    FIND_NAME := findstr /B /C:"name = " pyproject.toml
    FIND_VERSION := findstr /B /C:"version = " pyproject.toml
    ACTIVATE_CHECK := if not exist ".venv\Scripts\activate.bat" (echo ❌ No existe .venv. Ejecuta primero: make setup & exit /B 1)
    ACTIVATE_CMD := cmd /K ".venv\Scripts\activate.bat"
    RUN_CLASE = scripts\run-clase-$(1).bat
    CLEAN_CACHE := for /d /r . %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d"
    CLEAN_EGG := for /d /r . %%d in (*.egg-info) do @if exist "%%d" rd /s /q "%%d"
    CLEAN_FILES := if exist build rd /s /q build & if exist dist rd /s /q dist & if exist .pytest_cache rd /s /q .pytest_cache & if exist .coverage del /q .coverage & if exist htmlcov rd /s /q htmlcov
else
    UNSET_VIRTUAL_ENV := unset VIRTUAL_ENV &&
    BLANK := echo
    CHECK_UV := command -v uv >/dev/null 2>&1 || { echo "❌ uv is not installed."; $(BLANK); echo "Please install uv first:"; echo "  https://docs.astral.sh/uv/getting-started/installation/"; $(BLANK); echo "Or via pip:"; echo "  pip install uv"; $(BLANK); exit 1; }
    FIND_NAME := grep '^name = ' pyproject.toml
    FIND_VERSION := grep '^version = ' pyproject.toml
    ACTIVATE_CHECK := test -f .venv/bin/activate || { echo "❌ No existe .venv. Ejecuta primero: make setup"; exit 1; }
    ACTIVATE_CMD := . .venv/bin/activate && exec "$${SHELL:-/bin/sh}"
    RUN_CLASE = scripts/run-clase-$(1).sh
    CLEAN_CACHE := find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    CLEAN_EGG := find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
    CLEAN_FILES := find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true; rm -rf build/ dist/ .pytest_cache/ .coverage htmlcov/
endif

APP_NAME := $(strip $(subst name = ,,$(subst ",,$(shell $(FIND_NAME)))))
APP_VERSION := $(strip $(subst version = ,,$(subst ",,$(shell $(FIND_VERSION)))))

setup: check-uv
	@echo 🛠️ Iniciando setup en modo desarrollo ...
	@$(BLANK)
	@echo 🚀 Setting up ...
	@$(BLANK)
	@echo 📦 Installing dependencies...
	@$(UNSET_VIRTUAL_ENV) uv sync --all-groups
	@$(BLANK)
	@echo ✅ Setup complete!
	@$(BLANK)
	@echo To run a class:
	@echo   make run-clase-01
	@$(BLANK)

activate:
	@echo 🔄 Activando entorno virtual ...
	@$(ACTIVATE_CHECK)
	@$(ACTIVATE_CMD)

check-uv:
	@$(CHECK_UV)
	@echo ✅ Found uv version:
	@uv --version

run-clase-01:
	@echo ▶️ Iniciando Clase 01 ...
	@$(call RUN_CLASE,01)

run-clase-02:
	@echo ▶️ Iniciando Clase 02 ...
	@$(call RUN_CLASE,02)

run-clase-03:
	@echo ▶️ Iniciando Clase 03 ...
	@$(call RUN_CLASE,03)

run-clase-04:
	@echo ▶️ Iniciando Clase 04 ...
	@$(call RUN_CLASE,04)

run-clase-05:
	@echo ▶️ Iniciando Clase 05 ...
	@$(call RUN_CLASE,05)

run-clase-06:
	@echo ▶️ Iniciando Clase 06 ...
	@$(call RUN_CLASE,06)

run-clase-07:
	@echo ▶️ Iniciando Clase 07 ...
	@$(call RUN_CLASE,07)

run-clase-08:
	@echo ▶️ Iniciando Clase 08 ...
	@$(call RUN_CLASE,08)

run-clase-09:
	@echo ▶️ Iniciando Clase 09 ...
	@$(call RUN_CLASE,09)

clean:
	@echo 🧹 Limpiando archivos temporales ...
	@$(CLEAN_CACHE)
	@$(CLEAN_EGG)
	@$(CLEAN_FILES)
	@echo ✅ Limpieza completa

info:
	@echo 📋 Informacion del Proyecto:
	@echo  Nombre: ${APP_NAME}
	@echo  Version: ${APP_VERSION}


.DEFAULT_GOAL := info
