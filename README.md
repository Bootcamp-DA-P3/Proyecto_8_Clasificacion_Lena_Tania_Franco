# Proyecto 8: Clasificación de inclusión financiera

**Equipo:** Lena, Tania, Franco · Bootcamp Data Analytics (Factoría F5)

Modelo de clasificación que predice si una persona **tiene o no una cuenta financiera** (banco, cooperativa o dinero móvil) a partir de su perfil, usando los microdatos de **Global Findex 2025** del Banco Mundial (144.090 personas de 140 economías).

La clase que nos interesa es la **0, «sin cuenta»** (26,2 % de los encuestados): son las personas a las que se dirigen las campañas de inclusión financiera.

## 🚀 Aplicación web (Streamlit)

La app está desplegada y disponible públicamente:
👉 **[Predictor de Inclusión Financiera en Streamlit Cloud](https://findex-financial-inclusion-predictor.streamlit.app/)**

Se rellena el perfil de una persona (edad, sexo, estudios, quintil de ingreso, situación laboral, zona, uso de internet, región y país) y el modelo devuelve si probablemente tiene cuenta o no, con su probabilidad.

### 🐳 Ejecutar con Docker (recomendado)

No requiere instalar Python ni dependencias, solo [Docker Desktop](https://www.docker.com/products/docker-desktop/) abierto.

```bash
docker build -t findex-app .
docker run --rm -p 8501:8501 findex-app
```

Luego abrir **http://localhost:8501**. Para detenerlo: `Ctrl + C`.

### 💻 Ejecutar en local

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

> **Mac:** LightGBM necesita la librería OpenMP. Si al arrancar aparece un error con `libomp.dylib`, instalarla con `brew install libomp` o usar Docker.

## 📊 Resultados

**Modelo final:** LightGBM con `class_weight="balanced"`, hiperparámetros ajustados con `RandomizedSearchCV` y umbral de decisión **0,585** (elegido con predicciones out-of-fold del train para maximizar el F1, sin tocar el test).

Métricas en el **test** (28.818 personas que el modelo nunca vio), calculadas sobre la clase «sin cuenta»:

| Métrica | Valor | Qué significa |
|---|---|---|
| Recall | **0,773** | Encuentra a 77 de cada 100 personas sin cuenta |
| Precision | 0,603 | De las que marca como «sin cuenta», el 60 % lo son |
| F1 | **0,678** | Equilibrio entre recall y precision |
| ROC-AUC | **0,882** | Capacidad de ordenar por riesgo (0,5 = azar) |
| Accuracy | 0,807 | Frente a 0,738 de un modelo que siempre dice «tiene cuenta» |
| Overfitting (F1 train − F1 test) | **0,0066** | Muy por debajo del límite del 5 % |

### Comparación de modelos (validación cruzada, 5 folds)

| Modelo | ROC-AUC | F1 (sin cuenta) | Overfitting |
|---|---|---|---|
| **LightGBM** | **0,881** | **0,668** | 0,009 |
| HistGradientBoosting | 0,877 | 0,666 | 0,006 |
| XGBoost | 0,874 | 0,621 | 0,007 |
| Regresión logística (baseline) | 0,871 | 0,657 | 0,001 |
| Random Forest | 0,852 | 0,633 | 0,002 |
| Árbol de decisión | 0,835 | 0,615 | 0,003 |

**Criterio de elección:** mayor ROC-AUC entre los modelos con overfitting < 5 %. LightGBM gana también por F1.

### En qué se fija el modelo

Por importancia por permutación, lo que más pesa es el **país** y la **región**; después, el **uso de internet**, los **estudios** y la **edad**. El análisis completo de errores y limitaciones está en el [informe técnico](docs/Informe_tecnico_rendimiento_modelado.pdf).

## 🛡️ Sin data leakage: lista blanca de 9 variables

El dataset tiene 199 columnas, y muchas «chivan» la respuesta (por ejemplo `account_fin` o `dig_account`). Para evitarlo usamos una **lista blanca** con solo 9 variables del perfil:

| Tipo | Variables |
|---|---|
| Numéricas | `age`, `educ`, `inc_q` |
| Binarias | `female`, `emp_in`, `urban`, `internet_use` |
| Categóricas | `regionwb`, `economycode` |

Un test automático comprueba que ninguna variable prohibida entra en el modelo.

## 🔁 Reproducir el proyecto

1. **Preprocesado y split 80/20** (estratificado, `random_state=42`). Genera los CSV en `data/processed/`:
   ```bash
   python src/preprocess.py
   ```
2. **EDA:** [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).
3. **Modelado, validación cruzada, ajuste y evaluación:** [notebooks/02_modelado.ipynb](notebooks/02_modelado.ipynb). Guarda el modelo final en `models/`.

## ✅ Tests

```bash
pytest
```

9 tests en [tests/test_preprocess.py](tests/test_preprocess.py): recodificación de variables en `limpiar()`, lista blanca sin leakage, preprocesador sin nulos y que ignora categorías desconocidas.

## 📁 Estructura

```
app/              App de predicción (Streamlit)
data/raw/         CSV original de Findex 2025
data/processed/   Split train/test generado por src/preprocess.py (no se sube)
docs/             Informe técnico, presentaciones y reglas del equipo
models/           Modelo final (LightGBM), preprocesador y metadatos (umbral, features)
notebooks/        01_eda (análisis exploratorio) y 02_modelado (entrenamiento y evaluación)
reports/          Insights de negocio
src/              Preprocesado (limpieza, lista blanca y split)
tests/            Tests con pytest
Dockerfile        Imagen para ejecutar la app en contenedor
```

## 🎯 Niveles del brief

| Nivel | Qué hicimos |
|---|---|
| Esencial | EDA, modelo de clasificación, overfitting < 5 %, app de predicción, informe técnico |
| Medio | Modelos ensemble (Random Forest, boosting), validación cruzada, ajuste de hiperparámetros |
| Avanzado | Docker, despliegue en Streamlit Cloud, tests unitarios con pytest |

## 📚 Documentación

- [Informe técnico del rendimiento del modelo (PDF)](docs/Informe_tecnico_rendimiento_modelado.pdf)
- [Presentación de negocio](docs/Presentacion_Negocio.pptx) · [Presentación técnica](docs/Presentacion_Tecnica.pptx)
- [Insights de negocio](reports/insights_negocio.md)
- [Cómo trabajamos: ramas, commits y PRs](docs/CONTRIBUTING.md)
- Tablero de Trello: _(pendiente de añadir el enlace)_

## 👥 Equipo

| Persona | Parte principal |
|---|---|
| Lena | EDA, insights de negocio y app Streamlit |
| Tania | Modelado, evaluación e informe técnico |
| Franco | Limpieza y preprocesado, tests y Docker |

Flujo de trabajo: `main` ← `dev` ← `feature/…`, cada cambio por Pull Request revisado por otra persona.
