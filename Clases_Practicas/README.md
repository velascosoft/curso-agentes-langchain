# Clases Prácticas

Proyectos prácticos del curso: cada carpeta `Clase_XX_*` contiene una aplicación FastAPI (`src/main.py`) que expone una API de agente turístico para La Rioja Tours.

Todas las clases comparten las dependencias definidas en `Clases_Practicas/pyproject.toml` y se ejecutan desde la raíz de `Clases_Practicas/` usando [`uv`](https://docs.astral.sh/uv/).

## Clases disponibles

| Comando | Carpeta |
| --- | --- |
| `make run-clase-01` | `Clase_01_Construye_tu_primer_agente_en_Python` |
| `make run-clase-02` | `Clase_02_Contexto_y_memoria_para_agentes` |
| `make run-clase-03` | `Clase_03_Monitoreo_y_evaluacion_de_agentes` |
| `make run-clase-04` | `Clase_04_Construir_flujos_de_trabajo_con_agentes` |
| `make run-clase-05` | `Clase_05_Flujos_multiagentes` |
| `make run-clase-06` | `Clase_06_Human_in_the_loop` |
| `make run-clase-07` | `Clase_07_Seguridad_en_agentes` |
| `make run-clase-08` | `Clase_08_Potencia_tus_agentes_con_MCP` |
| `make run-clase-09` | `Clase_09_Final_RIoja_Tour_Agent` |

## Requisitos

- **`uv`** instalado (ver más abajo).
- **Python no hace falta instalarlo manualmente**: `uv` lee la versión fijada en `.python-version` (`3.12.10`) y la descarga automáticamente si no está instalada. Si ya tenés Python instalado, `uv` lo utiliza o descarga la versión gestionada que coincide con `.python-version`; no necesitás reinstalar nada.
- **`make`** (opcional): los comandos con Makefile son la forma más cómoda, pero también se puede hacer todo con comandos directos o con los scripts de `scripts/`.
- Conexión a internet la primera vez para descargar dependencias.
- Una API key de OpenRouter para ejecutar la aplicación.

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
- **Windows:** instalar GNU Make (por ejemplo con MSYS2, Chocolatey o Scoop) y ejecutar `make` desde CMD/PowerShell. Si preferís no instalarlo, usá los scripts `.bat` o los comandos directos.

## Configurar `.env`

El archivo `.env` debe estar en la **raíz de `Clases_Practicas/`** (no dentro de cada clase), porque las apps y los scripts se ejecutan desde esa carpeta:

```text
Clases_Practicas/
├── .env
├── pyproject.toml
└── Clase_01_.../
```

Contenido mínimo de `Clases_Practicas/.env`:

```env
OPENROUTER_API_KEY=tu_api_key_aqui
LLM_MODEL=tu_modelo_aqui
```

`OPENROUTER_API_KEY` es obligatoria. `LLM_MODEL` es opcional (la app tiene un valor por defecto).

## Setup del proyecto

El setup sincroniza todas las dependencias (`uv sync --all-groups`).

### Con Makefile

```bash
cd Clases_Practicas
make setup
```

### Con comandos directos

**Linux / macOS:**

```bash
cd Clases_Practicas
unset VIRTUAL_ENV
uv sync --all-groups
```

**Windows (PowerShell):**

```powershell
cd Clases_Practicas
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
uv sync --all-groups
```

**Windows (CMD):**

```cmd
cd Clases_Practicas
set VIRTUAL_ENV=
uv sync --all-groups
```

## Ejecutar una clase

Cada clase levanta su servidor FastAPI en `http://127.0.0.1:8000` (la documentación interactiva queda en `http://127.0.0.1:8000/docs`).

### Con Makefile

```bash
cd Clases_Practicas
make run-clase-01
```

Cambiá `01` por el número de la clase que quieras ejecutar (`run-clase-01` … `run-clase-09`).

Para abrir una shell con el entorno virtual activado:

```bash
make activate
```

### Con scripts incluidos

Los scripts cambian automáticamente a la raíz de `Clases_Practicas/` y usan `uv run`.

**Linux / macOS:**

```bash
cd Clases_Practicas
./scripts/run-clase-01.sh
```

**Windows (CMD):**

```cmd
cd Clases_Practicas
scripts\run-clase-01.bat
```

**Windows (PowerShell):**

```powershell
cd Clases_Practicas
.\scripts\run-clase-01.bat
```

### Con comandos directos

**Linux / macOS:**

```bash
cd Clases_Practicas
unset VIRTUAL_ENV
uv run python "Clase_01_Construye_tu_primer_agente_en_Python/src/main.py"
```

**Windows (PowerShell):**

```powershell
cd Clases_Practicas
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
uv run python "Clase_01_Construye_tu_primer_agente_en_Python\src\main.py"
```

**Windows (CMD):**

```cmd
cd Clases_Practicas
set VIRTUAL_ENV=
uv run python "Clase_01_Construye_tu_primer_agente_en_Python\src\main.py"
```

Cambiá la carpeta `Clase_01_...` por la clase correspondiente de la tabla anterior.

> Si preferís activar el entorno manualmente, podés usar `make activate` y luego ejecutar `python "Clase_01_.../src/main.py"` dentro de esa shell.

## Comandos del Makefile

```bash
make setup           # Instala todas las dependencias
make activate        # Abre una shell con .venv activado
make run-clase-01    # Ejecuta la Clase 01 (hasta run-clase-09)
make clean           # Limpia cachés y archivos temporales
make info            # Muestra nombre y versión del proyecto
```
