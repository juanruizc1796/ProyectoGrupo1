
# Proyecto MLOps: Automatización, Registro y Despliegue de un Modelo de Clasificación

**Autores:** Yibby Gonzalez, Sebastian Ruiz & Adrian Tellez

Este proyecto implementa un **pipeline MLOps completo** para el entrenamiento, registro y despliegue de un modelo de clasificación supervisado utilizando **Airflow**, **MLflow**, **FastAPI** y **Streamlit**, todo bajo una infraestructura **contenedorizada con Docker Compose**.

El flujo simula un entorno de *aprendizaje incremental*, donde los datos llegan en **batches programados**, el modelo se entrena y se registra en MLflow, y finalmente se despliega automáticamente para servir predicciones mediante una API REST y una interfaz gráfica.


## 1. Arquitectura General

El ecosistema está compuesto por los siguientes servicios:

| Servicio | Rol | Tecnologías clave |
|-----------|-----|------------------|
| **Airflow** | Orquestación de tareas y entrenamiento automatizado | DAGs, Scheduler, Webserver |
| **MLflow** | Registro y versionamiento de modelos | MySQL (tracking DB), MinIO (artefact store) |
| **MinIO** | Almacenamiento tipo S3 para artefactos | API S3 |
| **FastAPI** | API REST para predicciones | Uvicorn, scikit-learn, Pydantic |
| **Streamlit** | Interfaz gráfica para predicciones | Streamlit, Requests |
| **MySQL** | Base de datos de soporte para MLflow y Airflow | SQL backend |

Graficamente, la arquitectura general tiene la siguiente forma:

```mermaid
flowchart TD
    A[Airflow DAG] -->|Registra métricas| B[MLflow]
    B -->|Artefactos| C[MinIO]
    B -->|Modelo final| D[FastAPI]
    D -->|Predicciones| E[Streamlit]
```

## 2. Instalación y Levantamiento del Entorno

### 📁 Estructura de carpetas

```
Proyecto/
│
├── airflow/
│   ├── dags/
│   │   ├── train_forest_cover_dag.py      # DAG principal
│   │   └── modelo_final/                  # Modelo entrenado final
│   ├── logs/
│   ├── plugins/
│   └── requirements.txt
│
├── fastapi/
│   ├── Dockerfile
│   └── main.py                            # API del modelo
│   └── requirements.txt
├── streamlit/
│   ├── Dockerfile
│   └── app_streamlit.py                   # Interfaz gráfica
│
├── mlflow/
│   ├── Dockerfile
│
├── init-sql/
│   └── setup.sql                          # Configuración inicial de MySQL
│
└── docker-compose.yml
```

---

### Levantar el ecosistema

Se debe Ejecuta el docker compose:

```bash
docker compose up -d --build
```

Esto desplegará todos los servicios. Adicionalmente, se verifica el estado de cada una de las instancias por medio de:

```bash
docker ps
```

Una vez desplegado exitosamente, los servicios estarán disponibles en las siguientes URL's:

| Servicio | URL local |
|-----------|------------|
| Airflow Web UI | [http://localhost:8080](http://localhost:8080) |
| MLflow Tracking | [http://localhost:5050](http://localhost:5050) |
| MinIO Console | [http://localhost:9005](http://localhost:9005) |
| FastAPI Docs | [http://localhost:8000/docs](http://localhost:8000/docs) |
| Streamlit App | [http://localhost:8501](http://localhost:8501) |


## 3. Flujo de Entrenamiento Automatizado con Airflow

El DAG (`train_forest_cover_dag.py`) ejecuta dos tareas principales:

### Tarea 1: `descargar_datos`
- Consulta un endpoint simulado que entrega un nuevo lote cada 5 minutos.
- Detecta si el lote es nuevo antes de procesarlo.
- Acumula los datos en un archivo `data.csv`
- Cuando alcanza el `batch 10`, detiene la simulación.

### Tarea 2: `entrenar_modelo`
- Lee el dataset acumulado.
- Entrena un modelo **Random Forest**.
- Calcula métricas (`accuracy`, `f1_score`).
- Registra resultados y artefactos en **MLflow**, junto con el tamaño de la información utilizada para el calculo del modelo.
- Al finalizar el `batch 10`, guarda el modelo.

En la siguiente visual se muestran las 10 ejecuciones correspondientes a las tareas *descargar_datos* y *entrenar_modelo*. Se puede observar que las primeras ejecuciones fueron más lentas debido a que, en la primera tarea, se implementó un control que impedía almacenar los datos hasta que la API generara un nuevo lote. A partir de la cuarta ejecución, el proceso se estabilizó y los tiempos de ejecución se redujeron significativamente.
![Texto alternativo](Airflow.png)

---

## 4. Registro y Seguimiento en MLflow

Cada corrida del DAG se registra en MLflow con un nombre de ejecución `rf_batch_X`.  
Se almacenan los siguientes elementos:

- **Parámetros:** configuración del modelo.
- **Métricas:** exactitud, F1-score y tamaño del dataset.
- **Artefactos:** modelo serializado (pickle) y metadatos.

En la siguiente visual se presentan las 10 ejecuciones del modelo Random Forest, resultantes de la ejecución automatizada del DAG orquestado mediante Apache Airflow. Cada ejecución corresponde a un lote (batch) incremental de datos proveniente de la API.

![Texto alternativo](MLflow.png)

En el siguiente panel grafico, se observa una tendencia positiva en la métrica F1-Score y Accuracy, que refleja una mejora continua del desempeño del modelo a medida que aumenta la cantidad de datos disponibles. Inicialmente, el modelo alcanzó un F1-Score de 0.89 y accuracy de 0.90, y conforme se fueron incorporando nuevos lotes, logró capturar patrones más complejos y representativos de la muestra. Finalmente, en el décimo lote, se obtuvo un F1-Score y accuracy de 0.98, evidenciando la capacidad del modelo para generalizar mejor conforme dispone de mayor volumen y diversidad de información. 

![Texto alternativo](MLflow2.png)

## 5. Despliegue del Modelo con FastAPI

El modelo final se carga automáticamente en el contenedor de **FastAPI**.  
Los endpoints disponibles son:

| Endpoint | Método | Descripción |
|-----------|---------|-------------|
| `/predict` | POST | Realiza predicciones a partir de los datos enviados |
| `/reload` | POST | Recarga el modelo desde `modelo_final` |
| `/health` | GET | Verifica si el modelo está cargado |
| `/model-info` | GET | Muestra información del modelo cargado |

### Ejemplo de uso:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "0": 2811, "1": 18, "2": 14, "3": 285,
  "4": 54, "5": 1883, "6": 208, "7": 210,
  "8": 136, "9": 2948, "10": "Rawah", "11": "C7746"
}'
```

Output esperado:

![Texto alternativo](PeticionAPI.png)


## 6. Interfaz de Usuario (Streamlit)

La aplicación **Streamlit** permite realizar predicciones en tiempo real de forma visual e intuitiva.  
Cuenta con un formulario donde el usuario puede ingresar los valores de las variables y obtener la predicción sin escribir código, como se observa en la siguiente visual:

![Texto alternativo](InterfazGrafica.png)


## 7. Reentrenamiento y Actualización del Modelo

Cuando se genera un nuevo modelo, se puede recargar sin reiniciar el contenedor usando:

```bash
curl -X POST http://localhost:8000/reload
```

Esto permite actualizar el modelo de producción en segundos.


## 8. Conclusiones y Trabajos Futuros

Este proyecto demuestra cómo construir una arquitectura MLOps completa, modular y reproducible.  
Integra automatización (Airflow), versionamiento (MLflow), almacenamiento (MinIO) y despliegue (FastAPI y Streamlit).
