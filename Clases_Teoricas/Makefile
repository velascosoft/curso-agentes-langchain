.PHONY: setup activate notebook check-uv info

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
else
    UNSET_VIRTUAL_ENV := unset VIRTUAL_ENV &&
    BLANK := echo
    CHECK_UV := command -v uv >/dev/null 2>&1 || { echo "❌ uv is not installed."; $(BLANK); echo "Please install uv first:"; echo "  https://docs.astral.sh/uv/getting-started/installation/"; $(BLANK); echo "Or via pip:"; echo "  pip install uv"; $(BLANK); exit 1; }
    FIND_NAME := grep '^name = ' pyproject.toml
    FIND_VERSION := grep '^version = ' pyproject.toml
    ACTIVATE_CHECK := test -f .venv/bin/activate || { echo "❌ No existe .venv. Ejecuta primero: make setup"; exit 1; }
    ACTIVATE_CMD := . .venv/bin/activate && exec "$${SHELL:-/bin/sh}"
endif

APP_NAME := $(strip $(subst name = ,,$(subst ",,$(shell $(FIND_NAME)))))
APP_VERSION := $(strip $(subst version = ,,$(subst ",,$(shell $(FIND_VERSION)))))

setup: check-uv
	@echo 🛠️ Iniciando setup en modo desarrollo ...
	@$(BLANK)
	@echo 🚀 Setting up ...
	@$(BLANK)
	@echo 📦 Installing dependencies...
	@$(UNSET_VIRTUAL_ENV) uv sync
	@$(BLANK)
	@echo 📚 Downloading NLP resources...
	@echo Downloading spaCy Spanish model...
	@$(UNSET_VIRTUAL_ENV) uv run python -m spacy download es_core_news_sm
	@echo Downloading NLTK resources...
	@$(UNSET_VIRTUAL_ENV) uv run python -c "import nltk; nltk.download('stopwords')"
	@$(UNSET_VIRTUAL_ENV) uv run python -c "import nltk; nltk.download('punkt_tab')"
	@echo Registering Jupyter kernel for .venv...
	@$(UNSET_VIRTUAL_ENV) uv run python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (.venv)"
	@$(BLANK)
	@echo ✅ Setup complete!
	@$(BLANK)

activate:
	@echo 🔄 Activando entorno virtual ...
	@$(ACTIVATE_CHECK)
	@$(ACTIVATE_CMD)

notebook:
	@echo 📓 Iniciando Jupyter Lab ...
	@$(UNSET_VIRTUAL_ENV) uv run python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (.venv)"
	@echo Copiá la URL con token que aparece abajo y abrila en tu navegador.
	@$(UNSET_VIRTUAL_ENV) uv run jupyter lab --no-browser

check-uv:
	@$(CHECK_UV)
	@echo ✅ Found uv version:
	@uv --version

info:
	@echo 📋 Informacion del Proyecto:
	@echo  Nombre: ${APP_NAME}
	@echo  Version: ${APP_VERSION}


.DEFAULT_GOAL := info
