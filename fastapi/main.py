import os
from typing import List, Union
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import mlflow.pyfunc

# Configuración: Ubicación del modelo final
MODEL_DIR = os.getenv("MODEL_DIR", "/opt/airflow/dags/modelo_final")

# Columnas esperadas por el modelo
FEATURE_COLUMNS = [str(i) for i in range(10)] + ["10", "11"] 

app = FastAPI(title="Modelo API", version="1.0")

# CORS: para que Streamlit pueda llamar a la API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carga del modelo
_model = None

def load_model():
    global _model
    if not os.path.exists(MODEL_DIR):
        raise FileNotFoundError(f"No existe el directorio del modelo: {MODEL_DIR}")
    _model = mlflow.pyfunc.load_model(MODEL_DIR)

# Cargar al iniciar
@app.on_event("startup")
def on_startup():
    try:
        load_model()
    except Exception as e:
        # Impedir la predicción hasta que haya modelo
        print(f"No se pudo cargar el modelo al iniciar: {e}")

# Esquema:
class PredictItem(BaseModel):
    f0: float = Field(alias="0")
    f1: float = Field(alias="1")
    f2: float = Field(alias="2")
    f3: float = Field(alias="3")
    f4: float = Field(alias="4")
    f5: float = Field(alias="5")
    f6: float = Field(alias="6")
    f7: float = Field(alias="7")
    f8: float = Field(alias="8")
    f9: float = Field(alias="9")
    f10: str = Field(alias="10")  
    f11: str = Field(alias="11")  

    class Config:
        populate_by_name = True

def items_to_df(items: List[PredictItem]) -> pd.DataFrame:
    rows = [it.model_dump(by_alias=True) for it in items]
    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    return df

# Endpoints 
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}

@app.get("/model-info")
def model_info():
    return {
        "model_dir": MODEL_DIR,
        "loaded": _model is not None,
        "expected_features": FEATURE_COLUMNS,
    }

@app.post("/reload")
def reload_model():
    try:
        load_model()
        return {"reloaded": True, "model_dir": MODEL_DIR}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"No se pudo recargar el modelo: {e}")

@app.post("/predict")
def predict(payload: Union[PredictItem, List[PredictItem]]):
    if _model is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado aún. Usa /reload cuando esté disponible.")

    # Normalizar a lista
    items = payload if isinstance(payload, list) else [payload]
    if not items:
        raise HTTPException(status_code=400, detail="Payload vacío")

    # df con las columnas esperadas
    df = items_to_df(items)

    try:
        preds = _model.predict(df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en predicción: {e}")

    # Convertimos a lista “plain”
    if hasattr(preds, "tolist"):
        preds = preds.tolist()

    return {
        "predictions": preds
    }
