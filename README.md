# Estimador de nota IMDb (Mflix)

Aplicación educativa con **Árbol de Decisión**, **Random Forest**, una **red neuronal MLP** y un **sistema experto de reglas**. Usa el dataset tabular Mflix del archivo `archive (1).zip` para estimar la nota IMDb de una película a partir de sus metadatos.

![Aplicación: nota estimada, comparación de modelos y votos del bosque](docs/app.png)

> **Origen:** partí de la base del profesor, un detector de números escritos a mano con árbol de decisión y Random Forest, y la convertí en un predictor de notas de cine, con otros datos, otro entrenamiento y otra app. Añadí la red neuronal, el sistema experto, la prueba con películas de pocos votos y los tests.

## Qué predice

- **Objetivo:** `imdb.rating`, una variable numérica de 0 a 10; por eso se entrena como un problema de regresión.
- **Entradas:** año, duración, número de votos IMDb, premios ganados, nominaciones y género principal.
- Se usan únicamente películas (`type=movie`) con todos esos datos y una nota disponible. Las series y las filas incompletas se excluyen.
- El entrenamiento lee `mflix.movies.csv` directamente desde el ZIP; no hace falta descomprimir los más de 70 MB de datos.

## Modelos y teoría

- El árbol usa criterio de error cuadrático y profundidad limitada para reducir sobreajuste.
- El bosque entrena árboles con **bootstrap** y subconjuntos de variables. En regresión, el resultado es la **media aritmética** de las estimaciones individuales.
- La red neuronal es una MLP de dos capas ocultas (64 y 32 neuronas), con ReLU, Adam y regularización. Estandariza las entradas y activa parada temprana cuando el conjunto de entrenamiento tiene suficientes muestras.
- La evaluación usa un conjunto de prueba reservado: **MAE** (menor es mejor) y **R²** (más próximo a 1 es mejor). El bosque también informa el **R² OOB**.
- Como caso especial análogo a probar una imagen descentrada, se mide la robustez de la red en películas con pocos votos: se toma el cuartil inferior de votos del entrenamiento y se calcula el MAE de las películas de prueba que caen bajo ese umbral. El umbral se obtiene solo del entrenamiento para evitar fuga de información.
- El sistema experto mantiene una base de reglas `IF/THEN` legible que interpreta la estimación y los premios. Sus umbrales son didácticos y no alteran el resultado del modelo.

Su arquitectura se presenta como **hechos** (nota estimada y datos de premios), **base de conocimiento** (reglas R1–R7), **motor de inferencia** (condiciones IF/THEN) y **conclusión** (recomendación y reglas activadas).

La estimación es exploratoria y presupone que los votos y premios ya se conocen; no está diseñada para predecir películas futuras sin esos datos.

## Resultados

Medidos con las 4.113 películas de prueba (el 20 % de 20.563) del `modelo.joblib` incluido:

| Modelo | MAE | R² |
|---|---|---|
| **Random Forest** | **0,552** | **0,403** |
| Red neuronal MLP | 0,575 | 0,339 |
| Árbol de Decisión | 0,597 | 0,318 |

El bosque se equivoca de media en poco más de medio punto de nota y su R² OOB es 0,428. Los metadatos explican
alrededor del 40 % de la variación de las notas; el resto depende de cosas que el dataset no recoge.

## Instalación (Windows PowerShell)

Requiere Python 3.11 o posterior.


```powershell
cd "C:\ruta\al\proyecto"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Entrenamiento

Indica la ruta al ZIP que has descargado:

```powershell
python train.py --dataset-zip "C:\Users\lemvo\Downloads\archive (1).zip"
```

Por defecto se lee `mflix.movies.csv`. Para usar el CSV alternativo de películas embebidas:

```powershell
python train.py --dataset-zip "C:\ruta\archive (1).zip" --csv-name "mflix.embedded_movies.csv"
```

El entrenamiento crea o actualiza `modelo.joblib` en la raíz del proyecto e imprime MAE y R² para los tres modelos, el MAE de responder siempre la nota media (como referencia), además del MAE del caso de pocos votos y el OOB R² del bosque. La aplicación también carga artefactos de la versión anterior; para usar la red neuronal, vuelve a entrenar el modelo.

## Ejecución

```powershell
python -m streamlit run app.py
```

La aplicación permite introducir los metadatos de una película, comparar las estimaciones de los tres modelos, inspeccionar la media y dispersión de las predicciones de los árboles y ver las reglas expertas activadas. También muestra la métrica del caso especial con pocos votos.

## Tests

```powershell
python -m unittest discover tests
```

Comprueban la lectura del dataset, el entrenamiento completo con un ZIP de ejemplo, el sistema experto y que la aplicación arranca y reacciona a los controles.

## Estructura

```text
app.py             Interfaz Streamlit y comparación de predicciones
train.py           Lectura de Mflix, entrenamiento y evaluación
expert_system.py   Base de reglas IF/THEN del sistema experto
modelo.joblib      Artefacto generado por train.py
tests/             Tests automáticos
requirements.txt   Dependencias
```

## Deploy en Render

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

Render no entrena automáticamente el modelo. Entrena localmente y publica el `modelo.joblib` generado junto con la aplicación.
