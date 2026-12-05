# Serving real y orquestación final MLOps: despliegue, contenedores y monitoreo

API de inferencia con **FastAPI** para un modelo `RandomForestClassifier` (dataset Iris) registrado en **MLflow**, empaquetada con **Docker** y orquestada con **Docker Compose**.

- **Estudiante:** Erika Lorena Guzman Gonzalez
- **Curso:** Seminario de Grado II, Especialización en Ciencia de Datos, Universidad Santo Tomás
- **Dataset:** Iris (3 clases, 4 variables numéricas)

Este proyecto continúa la actividad anterior de estandarización de pipelines y control de calidad de datos: reutiliza el pipeline de entrenamiento, la validación de datos y el contrato de datos (`data_contract.json`), y agrega la API, los logs estructurados, el endpoint de metadatos y la contenedorización.

El trabajo anterior se encuentra en el enlace de GitHub https://github.com/Erika-GGz/EstandarizacionPipeline_ControlCalidadDatos

---

## 1. Arquitectura

```
┌─────────────────────────── Docker Compose ───────────────────────────┐
│                                                                       │
│  train (perfil "train")        mlflow  (mlflow-ui)        api (iris-api)
│  prepara, valida y entrena ──► servidor + UI :5000 ◄────── FastAPI :8000
│  registra run y modelo         BD SQLite + artefactos     carga el modelo
│                                (volumen mlflow_data)      por RUN_ID
└───────────────────────────────────────────────────────────────────────┘
```

| Servicio | Contenedor | Puerto | Función |
|---|---|---|---|
| `mlflow` | `mlflow-ui` | 5000 | Servidor de MLflow y UI. Guarda la base de datos y los artefactos en el volumen `mlflow_data`. |
| `api` | `iris-api` | 8000 | API FastAPI. Carga una sola vez el modelo desde MLflow usando el `RUN_ID`. |
| `train` | (temporal) | no aplica | Ejecuta `run_pipeline.py` dentro de Docker. Solo corre cuando se pide (perfil `train`). |

Los tres servicios usan la misma imagen (`iris-mlops:latest`), construida con el `Dockerfile` del repositorio sobre `python:3.12-slim`.

## 2. Estructura del repositorio

```
.
├── app.py                 # API FastAPI: /health, /predict, /model-info y logs estructurados
├── run_pipeline.py        # Orquesta: preparar datos, validar y entrenar
├── data_contract.json     # Contrato de datos de entrada y salida (v1.1.0)
├── requirements.txt       # Dependencias con versiones fijas
├── Dockerfile             # Imagen de la API (Python 3.12)
├── docker-compose.yml     # Servicios: mlflow, api y train
├── .dockerignore
├── .gitignore
├── src/
│   ├── prepare.py         # Genera data/processed/train.csv y test.csv
│   ├── validate_data.py   # Valida tipos, nulos y rangos con Python puro
│   └── train.py           # Entrena y registra el modelo en MLflow
└── pruebas/               # Entradas JSON de prueba para /predict
```

Los datos (`data/`), el entorno virtual (`venv/`), `mlruns/`, `mlflow.db` y el archivo `.env` se generan localmente y **no se versionan**.

## 3. Requisitos

- **Docker Desktop** con Docker Compose v2 (probado con Docker 29.10.1 y Compose 5.8.1).
- **Git**.
- Solo para la ejecución local sin Docker: **Python 3.12.8**.

Versiones fijadas en `requirements.txt`:

| Paquete | Versión |
|---|---|
| mlflow | 3.18.0 |
| scikit-learn | 1.9.1 |
| fastapi | 0.165.0 |
| uvicorn | 0.55.0 |
| pydantic | 2.14.4 |
| pytest | 9.2.0 |

## 4. Puesta en marcha con Docker (recomendada)

Con Docker Desktop abierto y su motor activo:

**1. Clonar el repositorio**

```bash
git clone https://github.com/Erika-GGz/Serving_Real_y_Orquestacion_final_MLOps.git
cd Serving_Real_y_Orquestacion_final_MLOps
```

**2. Levantar el servidor de MLflow**

```bash
docker compose up -d --build mlflow
```

La primera vez tarda unos minutos, porque descarga la imagen base e instala las dependencias.

**3. Entrenar el modelo dentro de Docker**

```bash
docker compose run --rm train
```

El pipeline prepara los datos, los valida, entrena y registra el modelo en el servidor de MLflow. Al final imprime el accuracy y el **Run ID**. Cópialo.

**4. Crear el archivo `.env`** en la raíz del proyecto, con una sola línea:

```
RUN_ID=<el Run ID del paso anterior>
```

En PowerShell se puede crear así (la codificación ASCII evita caracteres ocultos que Compose no lee):

```powershell
Set-Content -Path .env -Value "RUN_ID=<el Run ID del paso anterior>" -Encoding ascii
```

> El `RUN_ID` es distinto en cada entrenamiento, por lo que el `.env` no se sube al repositorio y cada persona crea el suyo.

**5. Desplegar el ecosistema**

```bash
docker compose up -d --build
```

**6. Verificar**

```bash
docker compose ps
```

Debe mostrar `mlflow-ui` (healthy) e `iris-api` (running).

| Recurso | URL |
|---|---|
| Documentación interactiva (Swagger UI) | http://localhost:8000/docs |
| Estado de la API | http://localhost:8000/health |
| Metadatos del modelo | http://localhost:8000/model-info |
| MLflow UI | http://localhost:5000 |

**7. Apagar**

```bash
docker compose down
```

Esto conserva el volumen con el run y el modelo. **No usar** `docker compose down -v` salvo que se quiera borrar: ya que esto implica volver a entrenar (paso 3) y actualizar el `.env`.

## 5. Ejecución local sin Docker (opcional)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_pipeline.py                  # imprime el Run ID
$env:RUN_ID = "<Run ID impreso>"
uvicorn app:app --port 8000
```

Para ver los experimentos locales en MLflow UI, desde la raíz del proyecto:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

> En local el modelo se registra con rutas absolutas del equipo, por lo que ese run no es transferible a otra máquina ni a Docker. Por eso el despliegue en contenedores entrena dentro de Docker.

## 6. Endpoints

### `GET /health`

Indica si la API está activa y si el modelo está cargado.

```json
{"status": "ok", "model_loaded": true}
```

### `GET /model-info`

Metadatos del modelo en uso, leídos de MLflow a partir del `RUN_ID`. La fecha de entrenamiento está en **UTC**.

```json
{
  "model_name": "iris_model",
  "algorithm": "RandomForestClassifier (scikit-learn)",
  "accuracy": 1.0,
  "training_date": "2026-12-05T21:35:37+00:00",
  "run_id": "<RUN_ID>"
}
```

### `POST /predict`

Recibe exactamente los cuatro campos del contrato de datos y devuelve la especie predicha.

Petición:

```json
{
  "sepal length (cm)": 5.1,
  "sepal width (cm)": 3.5,
  "petal length (cm)": 1.4,
  "petal width (cm)": 0.2
}
```

Respuesta (200):

```json
{"species": 0, "species_name": "setosa", "run_id": "<RUN_ID>"}
```

Ejemplo con `curl` (PowerShell, usando un archivo de `pruebas/`):

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@pruebas/p1_setosa.json"
```

Si la entrada no cumple el contrato (campo faltante, tipo incorrecto, valor fuera de rango o campos extra), la API responde **422** con el detalle del error (`type`, `loc`, `msg`, `input`).

## 7. Contrato de datos

Definido en `data_contract.json` (v1.1.0). La API lo aplica con Pydantic en modo estricto (`strict`) y sin campos adicionales (`extra="forbid"`). Las características se entregan al modelo **por posición**, en el orden de `feature_order`.

| Campo | Tipo | Mínimo | Máximo |
|---|---|---|---|
| `sepal length (cm)` | float | 3.0 | 9.0 |
| `sepal width (cm)` | float | 1.0 | 6.0 |
| `petal length (cm)` | float | 0.5 | 8.0 |
| `petal width (cm)` | float | 0.1 | 3.5 |

Salida: `species` (entero): 0 = setosa, 1 = versicolor, 2 = virginica.

## 8. Monitoreo y logs estructurados

Cada predicción válida escribe en la salida estándar **una línea JSON** con la fecha (UTC), la entrada, el resultado, el `run_id` del modelo y la latencia. Al iniciar, la API registra un evento `startup` con el `run_id`, el `model_uri` y el accuracy.

```json
{"timestamp": "2026-12-05T22:06:42.591+00:00", "level": "INFO", "event": "prediction", "input": {"sepal length (cm)": 5.1, "sepal width (cm)": 3.5, "petal length (cm)": 1.4, "petal width (cm)": 0.2}, "species": 0, "species_name": "setosa", "run_id": "<RUN_ID>", "latency_ms": 12.35}
```

Para consultarlos:

```bash
docker compose logs api --tail 30
```

Las peticiones rechazadas (422) aparecen como líneas de acceso de uvicorn, sin evento `prediction`, porque se descartan antes de ejecutar el modelo.

## 9. Pruebas de la API

La carpeta `pruebas/` contiene las entradas usadas en la verificación (6 casos, 3 repeticiones cada uno):

| Archivo | Caso | Resultado esperado |
|---|---|---|
| `p1_setosa.json` | Setosa | 200, `setosa` |
| `p2_versicolor.json` | Versicolor | 200, `versicolor` |
| `p3_virginica.json` | Virginica | 200, `virginica` |
| `p4_limite.json` | Valores en los límites del contrato | 200 |
| `p5_invalida.json` | `sepal length (cm)` = 50.0 | 422 |
| `p6_campo_faltante.json` | Falta un campo obligatorio | 422 |

Para medir el tiempo de respuesta de cada petición:

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@pruebas/p1_setosa.json" -w "\nHTTP %{http_code} - tiempo: %{time_total} s\n"
```

## 10. Reproducibilidad y gobernanza

- **Versiones fijas** de todas las dependencias y una imagen base de Python 3.12 explícita.
- **Semillas fijas** en la partición de datos random_state=24 y en el modelo random_state=42.
- **Contrato de datos versionado** que valida las entradas de la API y del pipeline.
- **Trazabilidad del modelo:** el mismo `RUN_ID` identifica el run en MLflow UI, los metadatos de `/model-info`, las respuestas de `/predict` y cada línea de log.
- **Registro de experimentos** en MLflow (parámetros, métrica y modelo) con almacenamiento persistente en un volumen de Docker.

## 11. Solución de problemas

| Síntoma | Causa probable y solución |
|---|---|
| `docker` no se reconoce o no conecta | Docker Desktop no está abierto o su motor no ha terminado de iniciar. Espera a que indique que está activo y abre una terminal nueva. |
| El contenedor `iris-api` se reinicia o se detiene | `RUN_ID` ausente o mal copiado en `.env`. Revisa con `docker compose logs api`. |
| Puerto 5000 u 8000 ocupado | Cierra el proceso que lo usa (por ejemplo, un `uvicorn` o `mlflow ui` locales). |
| Error "Invalid Host header" en MLflow | El servidor rechaza el nombre de host. Verifica la opción `--allowed-hosts` del servicio `mlflow` en `docker-compose.yml`. |
| El `RUN_ID` dejó de existir tras `docker compose down -v` | El volumen se borró. Repite los pasos 2 a 5 de la sección 4. |

## 12. Uso de asistencia de inteligencia artificial

Para la construcción de este repositorio se utilizó **Claude** (Anthropic) como asistente. Claude orientó el paso a paso de la actividad y colaboró en la redacción de `app.py`, el `Dockerfile`, el `docker-compose.yml` y este README, además de ayudar a diagnosticar errores durante la implementación. La ejecución, las pruebas, la verificación de los resultados y las decisiones de diseño fueron realizadas y validadas por la autora.