# Proyecto 8: Clasificación de inclusión financiera

Equipo: Lena, Tania, Franco

Modelo de clasificación que predice si una persona tiene cuenta financiera (`account`) a partir de su perfil, usando los microdatos de Global Findex 2025.

## 🚀 Aplicación web (Streamlit)

La aplicación interactiva está desplegada y disponible públicamente:
👉 **[Predictor de Inclusión Financiera en Streamlit Cloud](https://findex-financial-inclusion-predictor.streamlit.app/)**

Para ejecutarla en local:
```bash
streamlit run app/app.py
```

### 🐳 Ejecutar con Docker

No requiere instalar Python ni dependencias, solo [Docker Desktop](https://www.docker.com/products/docker-desktop/) abierto.

```bash
docker build -t findex-app .
docker run --rm -p 8501:8501 findex-app
```

Luego abrir **http://localhost:8501**. Para detenerlo: `Ctrl + C`.

## Estructura

```
data/raw/         CSV original de Findex 2025
data/processed/   Split train/test generado por src/preprocess.py (no se sube)
notebooks/        EDA y experimentos
src/              Código de preprocesado y entrenamiento
app/              App de predicción (Streamlit)
models/           Modelos entrenados
reports/          Informe técnico y presentaciones
tests/            Tests
docs/             Informe técnico y reglas del equipo
```

## Documentación

- [Informe técnico del modelado (PDF)](docs/Informe_tecnico_rendimiento_modelado.pdf)
- [Insights de negocio](reports/insights_negocio.md)
- [Cómo trabajamos: ramas, commits y PRs](docs/CONTRIBUTING.md)
