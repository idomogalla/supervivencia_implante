# Predicción de supervivencia de implantes dentales

Este repositorio contiene el código, los notebooks, los análisis en R y la documentación del trabajo final sobre la predicción de supervivencia y falla de implantes dentales a diez años.

El análisis utiliza un conjunto de datos sintético con variables demográficas, clínicas, del implante y del procedimiento. Se estudian perfiles exploratorios mediante K-Means y Análisis de Correspondencias Múltiples, y se comparan una regresión logística y un ensamble LightGBM. Los resultados deben interpretarse como evidencia exploratoria sobre datos sintéticos, no como una herramienta clínica validada.

## Estructura principal

- `main.py` y `src/`: flujo principal de preprocesamiento, optimización, entrenamiento y evaluación en Python.
- `Clustering.ipynb`, `EDA.ipynb` y `RegLog.ipynb`: análisis exploratorios y modelos supervisados.
- `R/`: análisis de correspondencias y análisis factorial reproducibles mediante `renv`.
- `config.yaml`: configuración principal, con umbral manual de 0,5.
- `config_090.yaml`: configuración alternativa con umbral manual de 0,9.
- `config_f1.yaml`: configuración alternativa que selecciona el umbral mediante la maximización de F1 en predicciones fuera de muestra del conjunto de entrenamiento/desarrollo.
- `docs/`: informe, bibliografía y figuras del trabajo.

El dataset y los resultados generados no forman parte del repositorio. Para ejecutar el flujo es necesario disponer localmente del dataset esperado por la configuración, con la variable target disponible.

## Instalación de Python con uv

Se requiere Python 3.12 o una versión compatible con `pyproject.toml` y [uv](https://docs.astral.sh/uv/).

Desde la raíz del repositorio:

```bash
uv sync
```

Este comando crea o actualiza el entorno virtual y utiliza `uv.lock` para resolver las versiones fijadas. Para ejecutar el flujo principal:

```bash
uv run python main.py
```

Para abrir los notebooks:

```bash
uv run jupyter notebook
```

También puede utilizarse `uv run jupyter lab` si se prefiere JupyterLab.

## Instalación de R con renv

El análisis en R utiliza el lockfile `R/renv.lock`. Se requiere R 4.6.0 o una versión compatible.

Desde la carpeta `R/`, instalar `renv` si todavía no está disponible y restaurar el entorno:

```bash
Rscript -e "install.packages('renv', repos = 'https://cloud.r-project.org')"
Rscript -e "renv::restore(prompt = FALSE)"
```

También se puede abrir `R/R.Rproj` en RStudio. El proyecto utiliza `renv` para activar el entorno y restaurar las versiones registradas en el lockfile. Las carpetas internas del entorno de `renv` no deben subirse al repositorio.

Los documentos R Markdown principales son:

```bash
Rscript -e "rmarkdown::render('ACM.Rmd')"
Rscript -e "rmarkdown::render('FAMD_HCPC.Rmd')"
```

Estos comandos deben ejecutarse desde la carpeta `R/`.

## Configuraciones de LightGBM

`main.py` carga `config.yaml` de forma predeterminada. Para reproducir los escenarios alternativos, se debe utilizar temporalmente la configuración correspondiente como `config.yaml` antes de ejecutar el programa.

Configuración principal:

```bash
uv run python main.py
```

Esta ejecución utiliza el umbral manual 0,5.

Configuración con umbral 0,9 en PowerShell:

```powershell
Copy-Item config.yaml config.yaml.backup
Copy-Item config_090.yaml config.yaml -Force
uv run python main.py
Move-Item -Force config.yaml.backup config.yaml
```

Configuración con umbral seleccionado por F1 en PowerShell:

```powershell
Copy-Item config.yaml config.yaml.backup
Copy-Item config_f1.yaml config.yaml -Force
uv run python main.py
Move-Item -Force config.yaml.backup config.yaml
```

La configuración F1 deja sin definir el umbral manual. El flujo genera predicciones out-of-fold sobre el conjunto de entrenamiento/desarrollo, evalúa los valores posibles de probabilidad y selecciona el umbral que maximiza el F1 de la clase falla. El holdout se utiliza después para la evaluación final.

Cada configuración define su propio espacio de resultados para evitar sobrescribir el experimento principal. Antes de ejecutar una configuración alternativa, se recomienda conservar una copia de los archivos originales y restaurar `config.yaml` al finalizar.

## Reproducibilidad y alcance

El flujo utiliza una semilla común, una partición estratificada de entrenamiento/desarrollo y holdout, validación cruzada estratificada y un ensamble de 50 boosters LightGBM. Los resultados dependen de que se utilicen las mismas versiones de Python, paquetes, R y paquetes de R registradas en `uv.lock` y `R/renv.lock`.

El proyecto no constituye una validación clínica. La naturaleza sintética de los datos, la ausencia de validación externa y la falta de una definición clínica de costos para falsos positivos y falsos negativos limitan la interpretación de las probabilidades y de los umbrales.
