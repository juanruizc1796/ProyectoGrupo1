from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import os
import requests
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import mlflow.sklearn


# Configuración de MLflow
mlflow.set_tracking_uri("http://mlflow:5050")
mlflow.set_experiment("forest-cover-pipeline")


# Descargar datos con control de batch y reintentos

def descargar_datos():
    url = "http://10.43.100.103:8080/data"

    #  rutas
    output_dir = "/opt/airflow/dags/data"
    os.makedirs(output_dir, exist_ok=True)
    file_path = f"{output_dir}/data.csv"

    # Último batch registrado
    ultimo_batch = 0
    if os.path.exists(file_path):
        try:
            df_existente = pd.read_csv(file_path)
            ultimo_batch = int(df_existente["batch_number"].max())
            print(f"Último batch registrado: {ultimo_batch}")
        except Exception as e:
            print(f"No se pudo leer el archivo existente: {e}")

    # Intentar hasta 5 veces detectar un nuevo batch
    for intento in range(5):
        response = requests.get(url, params={"group_number": 1})
        response.raise_for_status()

        payload = response.json()
        data = payload["data"]
        batch_number = payload["batch_number"]

        if batch_number > 10:
            print("Batch 10 alcanzado. Fin de simulación.")
            return

        if batch_number > ultimo_batch:
            print(f"Nuevo batch detectado: {batch_number}")
            break

        print(f"Mismo batch ({batch_number}), esperando 60 s antes de reintentar ({intento+1}/5)...")
        time.sleep(60)
    else:
        print("No se detectó un nuevo batch tras 5 intentos. Se detiene ejecución.")
        return

    # Crear DataFrame con columnas fijas
    columnas = ["0","1","2","3","4","5","6","7","8","9","10","11","12"]
    df = pd.DataFrame(data, columns=columnas)
    df["batch_number"] = batch_number

    # 🧹 Eliminar primera fila si parece encabezado
    if df.iloc[0].astype(str).str.contains("[A-Za-z]").any():
        df = df.iloc[1:].reset_index(drop=True)
        print("Primera fila eliminada (encabezado repetido detectado).")

    print(f"Lote {batch_number} descargado con {df.shape[0]} filas.")

    # Acumular o crear nuevo CSV
    if os.path.exists(file_path):
        df_final = pd.concat([df_existente, df], ignore_index=True)
        print(f"Se agregaron {len(df)} filas nuevas. Total acumulado: {len(df_final)}.")
    else:
        df_final = df
        print("Archivo inicial creado.")

    # Guardar actualizado
    df_final.to_csv(file_path, index=False)
    print(f"Guardado exitoso ({df_final.shape[0]} filas totales).")


# Entrenar modelo
def entrenar_modelo():
    file_path = "/opt/airflow/dags/data/data.csv"
    if not os.path.exists(file_path):
        print("No existe data.csv aún. Se omite entrenamiento.")
        return

    df = pd.read_csv(file_path).dropna()
    print(f"Datos cargados tras limpieza: {df.shape}")

    if "batch_number" in df.columns:
        X = df.drop(columns=["12", "batch_number"])
    else:
        X = df.drop(columns=["12"])
    y = df["12"]

    # Detectar tipo de columnas
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

    print(f"{len(num_cols)} columnas numéricas | {len(cat_cols)} categóricas")

    # Pipeline
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # Entrenamiento
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"🏁 Accuracy: {acc:.3f} | F1: {f1:.3f} | Datos: {len(df)} filas")

    # Registro MLflow
    with mlflow.start_run(run_name=f"rf_batch_{df['batch_number'].max()}"):
        mlflow.log_param("n_estimators", 100)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("dataset_size", len(df))
        mlflow.sklearn.log_model(model, "model")

        # Guardar modelo final
        if df["batch_number"].max() == 10:
            final_model_path = "/opt/airflow/dags/modelo_final"
            mlflow.sklearn.save_model(model, final_model_path)
            print(f"💾 Modelo final guardado en {final_model_path} listo para FastAPI 🚀")


# Configuración DAG
default_args = {
    "owner": "juan_ruiz",
    "start_date": datetime(2025, 10, 1),
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

with DAG(
    "train_forest_cover_dag",
    default_args=default_args,
    schedule_interval="*/5 * * * *",  # cada 5 minutos
    catchup=False,
    tags=["ml", "training", "mlflow"],
) as dag:

    t1 = PythonOperator(
        task_id="descargar_datos",
        python_callable=descargar_datos,
    )

    t2 = PythonOperator(
        task_id="entrenar_modelo",
        python_callable=entrenar_modelo,
    )

    t1 >> t2
