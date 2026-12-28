# Clases Teóricas

Notebooks de la Clase 00 sobre introducción a los LLMs: reglas lingüísticas, One-Hot, Bag of Words, TF-IDF, cadenas de Markov, Word2Vec, RNN/LSTM, BERT, GPT-2 y embeddings.

El proyecto se ejecuta en `Clases_Teoricas/` y usa [`uv`](https://docs.astral.sh/uv/) para gestionar Python y las dependencias.

## Requisitos

- **`uv`** instalado (ver más abajo).
- **Python no hace falta instalarlo manualmente**: `uv` lee la versión fijada en `.python-version` (`3.12.10`) y la descarga automáticamente si no está instalada. Si ya tenés Python instalado, `uv` lo utiliza o descarga la versión gestionada que coincide con `.python-version`; no necesitás reinstalar nada.
- **`make`** (opcional): los comandos con Makefile son la forma más cómoda, pero también se puede hacer todo con comandos directos (ver más abajo).
- Conexión a internet la primera vez para descargar dependencias, modelos y recursos.

### Instalar `uv`

**Linux / macOS:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

También se puede instalar con `pipx install uv` o `pip install uv` si ya tenés Python y `pip`.

Comprobar la instalación:

```bash
uv --version
```

### Instalar `make` (opcional)

- **Linux:** normalmente viene con el sistema o se instala con el gestor de paquetes (`sudo apt install make`, etc.).
- **macOS:** viene con las Command Line Tools de Xcode (`xcode-select --install`).
- **Windows:** instalar GNU Make (por ejemplo con MSYS2, Chocolatey o Scoop) y ejecutar `make` desde CMD/PowerShell. Si preferís no instalarlo, usá los comandos directos de las secciones siguientes.

## Setup del proyecto

El setup sincroniza las dependencias y descarga los recursos de NLP:

- `uv sync` (incluye Jupyter Lab en las dependencias de desarrollo)
- Modelo de spaCy: `es_core_news_sm`
- Recursos de NLTK: `stopwords` y `punkt_tab`
- Registro del kernel de Jupyter `python3` apuntando explícitamente al Python de `.venv`

### Con Makefile

```bash
cd Clases_Teoricas
make setup
```

### Con comandos directos

**Linux / macOS:**

```bash
cd Clases_Teoricas
unset VIRTUAL_ENV
uv sync
uv run python -m spacy download es_core_news_sm
uv run python -c "import nltk; nltk.download('stopwords')"
uv run python -c "import nltk; nltk.download('punkt_tab')"
uv run python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (.venv)"
```

**Windows (PowerShell):**

```powershell
cd Clases_Teoricas
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
uv sync
uv run python -m spacy download es_core_news_sm
uv run python -c "import nltk; nltk.download('stopwords')"
uv run python -c "import nltk; nltk.download('punkt_tab')"
uv run python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (.venv)"
```

**Windows (CMD):**

```cmd
cd Clases_Teoricas
set VIRTUAL_ENV=
uv sync
uv run python -m spacy download es_core_news_sm
uv run python -c "import nltk; nltk.download('stopwords')"
uv run python -c "import nltk; nltk.download('punkt_tab')"
uv run python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (.venv)"
```

> `uv sync` crea `.venv/` usando la versión de Python de `.python-version`. No es necesario activar el entorno para usar `uv run`.

## Ejecutar los notebooks

Los notebooks están en `Clase_00_Introduccion_a_los_LLMs/`.

### Con Makefile

Abrir una shell con el entorno activado:

```bash
cd Clases_Teoricas
make activate
```

O iniciar Jupyter Lab directamente:

```bash
cd Clases_Teoricas
make notebook
```

`make notebook` registra/actualiza el kernel `python3` apuntando al Python de `.venv` y luego inicia Jupyter Lab (instalado en `.venv`) con `--no-browser`: no intenta abrir el navegador automáticamente (evita que el sistema abra otra aplicación, como Bruno). Copiá la URL con token que aparece en la terminal y pegala manualmente en tu navegador.

El kernel aparece en Jupyter como **Python 3 (.venv)** y su ejecutable es `.venv/bin/python` (Linux/macOS) o `.venv\Scripts\python.exe` (Windows). Los notebooks ya usan el kernel `python3`, por lo que quedan apuntando a `.venv` automáticamente.

### Con comandos directos

**Linux / macOS:**

```bash
cd Clases_Teoricas
unset VIRTUAL_ENV
uv run jupyter lab --no-browser
```

**Windows (PowerShell):**

```powershell
cd Clases_Teoricas
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
uv run jupyter lab --no-browser
```

**Windows (CMD):**

```cmd
cd Clases_Teoricas
set VIRTUAL_ENV=
uv run jupyter lab --no-browser
```

Luego abrí en el navegador la URL con token que imprime la terminal. Si todavía no registraste el kernel de `.venv`, ejecutá primero `make setup` o el comando `ipykernel install --sys-prefix` correspondiente.

También podés abrir los notebooks desde VS Code/otro editor y seleccionar como intérprete `.venv/bin/python` (Linux/macOS) o `.venv\Scripts\python.exe` (Windows).

Luego, si querés ejecutar comandos dentro del entorno activado:

- **Linux / macOS:** `make activate`
- **Windows:** `make activate` (abre CMD con el entorno activado)

## Usar GPU AMD (ROCm)

### ¿Qué es ROCm?

**ROCm** (Radeon Open Compute) es la plataforma de AMD para cómputo en GPU, equivalente a CUDA de NVIDIA. PyTorch puede usar una GPU AMD mediante ROCm para acelerar el entrenamiento e inferencia de modelos.

### Consideraciones importantes

- ROCm para PyTorch **solo funciona en Linux**.
- **Windows y macOS no tienen soporte ROCm**, por lo que con una GPU AMD en esos sistemas se usará la **CPU**.
- Si no tenés una GPU NVIDIA compatible con CUDA (o no habilitás ROCm en Linux), PyTorch usará la **CPU**.
- Si tenés una GPU NVIDIA y los drivers CUDA correspondientes, la instalación estándar de PyTorch puede usar la GPU NVIDIA automáticamente.
- Para usar ROCm necesitás una GPU AMD compatible, Linux y los drivers/ROCm del sistema instalados.

### Cómo habilitar ROCm

Por defecto está deshabilitado. En `Clases_Teoricas/pyproject.toml` descomentá el bloque de ROCm:

```toml
[tool.uv.sources]
torch = [{ index = "rocm" }]

[[tool.uv.index]]
name = "rocm"
url = "https://download.pytorch.org/whl/rocm10.2"
explicit = true
```

Después volvé a ejecutar el setup para que `uv` reinstale PyTorch con ROCm:

```bash
cd Clases_Teoricas
make setup
```

o, sin Make:

```bash
uv sync
```

> Si tu versión de ROCm es distinta, ajustá la URL del índice (`rocmXX.Y`) a la versión compatible con tu GPU/drivers.

Para verificar si PyTorch detecta la GPU AMD:

```bash
uv run python -c "import torch; print('GPU disponible:', torch.cuda.is_available()); print('ROCm/HIP:', torch.version.hip)"
```

Si querés volver a la instalación estándar (CPU/NVIDIA), volvé a comentar el bloque y ejecutá nuevamente `make setup` o `uv sync`.

## Comandos del Makefile

```bash
make setup     # Instala dependencias y descarga recursos de NLP
make activate  # Abre una shell con .venv activado
make notebook  # Registra el kernel de .venv e inicia Jupyter Lab
make info      # Muestra nombre y versión del proyecto
```
