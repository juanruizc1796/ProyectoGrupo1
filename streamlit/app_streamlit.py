import streamlit as st
import requests

# Configuración de la API
API_URL = "http://fastapi:8000/predict"

st.set_page_config(page_title="Predicción Forest Cover", layout="wide")

st.title("Modelo Predictivo - Forest Cover")
st.markdown("Interfaz para realizar predicciones en tiempo real usando el modelo desplegado en FastAPI.")

st.subheader("Predicción Interactiva")

col1, col2 = st.columns(2)
with col1:
    f0 = st.number_input("Elevation", value=3000.0)
    f1 = st.number_input("Aspect", value=150.0)
    f2 = st.number_input("Slope", value=10.0)
    f3 = st.number_input("Horizontal Distance To Hydrology", value=200.0)
    f4 = st.number_input("Vertical Distance To Hydrology", value=25.0)
    f5 = st.number_input("Horizontal Distance To Roadways", value=4200.0)
with col2:
    f6 = st.number_input("Hillshade 9am", value=220.0)
    f7 = st.number_input("Hillshade Noon", value=230.0)
    f8 = st.number_input("Hillshade 3pm", value=140.0)
    f9 = st.number_input("Horizontal Distance To Fire Points", value=3100.0)
    f10 = st.text_input("Wilderness Area", value="Rawah")
    f11 = st.text_input("Soil Type", value="C7745")

if st.button("Predecir"):
    payload = {
        "0": f0, "1": f1, "2": f2, "3": f3, "4": f4,
        "5": f5, "6": f6, "7": f7, "8": f8, "9": f9,
        "10": f10, "11": f11
    }
    try:
        response = requests.post(API_URL, json=payload)
        if response.status_code == 200:
            result = response.json()
            st.success(f"Predicción del Cover Type: {result['predictions'][0]}")
        else:
            st.error(f"Error {response.status_code}: {response.text}")
    except Exception as e:
        st.error(f"Error al conectar con la API: {e}")
