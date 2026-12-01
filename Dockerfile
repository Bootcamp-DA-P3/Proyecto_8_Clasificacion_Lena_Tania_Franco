# Imagen base: Python liviano (misma versión mayor que usamos en local)
FROM python:3.14-slim

# LightGBM necesita esta librería del sistema
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Carpeta de trabajo dentro del contenedor
WORKDIR /app

# Primero solo requirements: así Docker cachea las dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Después, el código, el modelo y los datos que usa la app
COPY src/ src/
COPY app/ app/
COPY models/ models/
COPY data/raw/ data/raw/

# Puerto de Streamlit
EXPOSE 8501

# Comando que arranca la app
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]