FROM python:3.11-slim

# Carpeta de trabajo
WORKDIR /app

# Copiar todos los archivos al contenedor
COPY . /app

# Instalar dependencias
RUN pip install --no-cache-dir streamlit requests pandas

# Puerto por defecto de Streamlit
EXPOSE 8501

# Comando para ejecutar la app
CMD ["streamlit", "run", "app_streamlit.py", "--server.port=8501", "--server.address=0.0.0.0"]
