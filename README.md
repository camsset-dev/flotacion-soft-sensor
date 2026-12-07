# Soft sensor de sílice para una planta de flotación de hierro

**Proyecto integrador · Diploma Data Scientist · DMC Institute**
Autora: **Camila Lisset Saenz Velasquez**, ingeniera química (UNI)

> ¿Se puede saber si el concentrado saldrá fuera de especificación **antes** de que llegue el resultado del laboratorio?

---

## 1. Problema de negocio

En la flotación inversa de hierro, la amina hace flotar la sílice hacia la espuma y el almidón deprime el hierro. La calidad del concentrado (% SiO₂) se mide en el laboratorio, y ese resultado puede tardar **horas**. Mientras tanto, la planta opera sin saber si el producto cumple la especificación.

**Objetivo:** construir un *soft sensor* (sensor virtual) que, con las variables de operación y el último resultado de laboratorio conocido, anticipe si la hora actual saldrá **fuera de especificación de sílice**.

## 2. Datos

- **Fuente:** [Quality Prediction in a Mining Process (Kaggle)](https://www.kaggle.com/datasets/edumagalhaes/quality-prediction-in-a-mining-process). Datos reales de una planta de flotación, de marzo a septiembre de 2017.
- **737 453 registros × 24 columnas**, que quedan en 736 282 tras quitar 1 171 duplicados y sin valores nulos.
- Se agregan a **4 091 horas**, el mismo nivel en que reporta el laboratorio.

| Grupo | Variables |
|---|---|
| Alimentación (2) | `% Iron Feed`, `% Silica Feed` |
| Reactivos y pulpa (5) | `Starch Flow`, `Amina Flow`, `Ore Pulp Flow`, `Ore Pulp pH`, `Ore Pulp Density` |
| Columnas de flotación (14) | `Air Flow` y `Level` de las columnas 01–07 |
| Feature de laboratorio (1) | `silica_lag3`: % SiO₂ conocido de hace 3 horas |
| **Target** | `% Silica Concentrate` |
| Excluida | `% Iron Concentrate` (sale del laboratorio, sería fuga de información) |

> El CSV no se incluye en el repositorio por su tamaño. Descárgalo de Kaggle.

## 3. Planteamiento

| Tarea | Target | Técnicas |
|---|---|---|
| **Clasificación binaria** (principal) | `fuera_spec = 1` si % SiO₂ > **3.04 %** (P75 de train) | Logística, CART, C4.5, Random Forest, AdaBoost, GBM, XGBoost, red neuronal |
| Multiclase | Sílice baja / media / alta (terciles) | XGBoost |
| Regresión | % SiO₂ como número | Regresión lineal, perceptrón simple (TensorFlow) |
| No supervisado | Regímenes de operación | PCA, K-Means, DBSCAN |
| Big Data | Todo el pipeline | PySpark (Spark ML) |

**Decisiones clave**
- **Partición temporal 80/20** (3 272 horas de train y 819 de test). No se usa split aleatorio en datos de proceso.
- **Baseline ingenuo:** "la hora actual estará fuera de especificación si el último laboratorio conocido lo estaba".
- **Desbalance** (24.9 % de positivos): `class_weight`, `scale_pos_weight` y SMOTE.
- Clipping de outliers con percentiles de train. El lag de laboratorio respeta los huecos de tiempo.

Metodología: **CRISP-DM** organizado en sprints de Scrum.

### Flujo del proyecto

```mermaid
flowchart TD
    A["Datos crudos<br/>736 282 registros · Kaggle"] --> B["EDA y limpieza<br/>01 · calidad, outliers, correlación"]
    B --> C["Preparación<br/>01 · horario, lag, target, split"]
    C --> D["Supervisado<br/>02 · clasificación"]
    C --> E["No supervisado<br/>03 · PCA y clusters"]
    C --> F["Big Data<br/>04 · PySpark"]
    D --> G["Evaluación vs. baseline<br/>sensibilidad, F1, ROC-AUC"]
    E --> G
    F --> G
    G --> H["Soft sensor y conclusiones<br/>red neuronal + último laboratorio"]
```

## 4. Resultados

### Clasificación (test)

| Modelo | Sensibilidad | Especificidad | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Baseline: último laboratorio conocido | 0.647 | 0.898 | **0.647** | 0.826 |
| **Red neuronal (TensorFlow)** | **0.690** | 0.854 | 0.629 | **0.842** |
| Regresión logística | 0.647 | 0.857 | 0.604 | 0.801 |
| Random Forest | 0.522 | 0.923 | 0.584 | 0.827 |
| XGBoost | 0.565 | 0.888 | 0.579 | 0.807 |
| Árbol C4.5 (entropía) | 0.739 | 0.743 | 0.563 | 0.808 |
| GBM | 0.397 | 0.945 | 0.500 | 0.813 |

- **Modelo determinante: red neuronal densa.** Tiene la mayor sensibilidad (la métrica de negocio: no dejar pasar lotes malos) y el mejor ROC-AUC. En F1 empata con el baseline.
- **Desbalance:** `scale_pos_weight` sube la sensibilidad de XGBoost de 0.397 a 0.565.
- **Multiclase:** accuracy 0.49, F1 macro 0.50.
- **Regresión:** gana el baseline (R² 0.244) frente a la regresión lineal (0.236) y al perceptrón (0.226).

![Real vs. predicho](reports/figures/02_regresion_tiempo.png)

### Variables más importantes (XGBoost)

`silica_lag3` (0.203) pesa unas **4 veces** más que cualquier variable de proceso. Le siguen `% Silica Feed` (0.049), el nivel de la columna 05 (0.046), el aire de la columna 01 (0.045) y `% Iron Feed` (0.043).

![Importancia de variables](reports/figures/02_importancia.png)

### Regímenes de operación (K-Means, K = 2)

| Régimen | Horas | % fuera de especificación | Rasgo principal |
|---|---:|---:|---|
| 0 | 1 039 | **31.3 %** | Poco aire (−1.4 σ), nivel alto (+1.0 σ), menos almidón y amina |
| 1 | 3 052 | 22.1 % | Operación normal |

Con poco aire y nivel alto flota menos sílice a la espuma, así que esa sílice termina en el concentrado. Rand ajustado ≈ 0.04: el régimen cambia el riesgo, pero no explica la calidad por sí solo.

![Perfil de regímenes](reports/figures/03_perfil_regimenes.png)

### Big Data con PySpark

Con el dataset completo en Spark se obtienen el mismo umbral (3.04 %) y los mismos regímenes (31.5 % vs. 22.1 %). La regresión logística en Spark ML logra sensibilidad 0.659 y F1 0.622.

## 5. Conclusiones

1. **La sílice tiene memoria:** el último resultado de laboratorio es el mejor predictor individual.
2. La **red neuronal** detecta más lotes malos y ordena mejor el riesgo. Un soft sensor viable debe **combinar** la historia del laboratorio con las variables de operación.
3. El régimen **"poco aire / nivel alto"** es una palanca operativa concreta.
4. El pipeline **escala con PySpark** y reproduce los resultados.

**Próximos pasos:** más features temporales (varios lags y promedios móviles), datos de laboratorio sin interpolar, despliegue en tiempo real (sensores por MQTT hacia el modelo, con alertas) y validación del umbral con operaciones.

## 6. Estructura del repositorio

```
flotacion-soft-sensor/
├── notebooks/
│   ├── 00_verificacion.ipynb         # prueba del entorno
│   ├── 01_eda_preparacion.ipynb      # EDA, limpieza, agregación horaria, targets, split
│   ├── 02_modelos_supervisados.ipynb # clasificación, desbalance, CV, multiclase, redes neuronales
│   ├── 03_clustering_pca.ipynb       # PCA, K-Means, DBSCAN, evaluación interna y externa
│   └── 04_pyspark_bigdata.ipynb      # pipeline completo en Spark
├── src/config.py                     # rutas y parámetros
├── reports/figures/                  # gráficos
├── data/                             # (no versionado) raw / interim / processed
├── models/                           # (no versionado) modelos entrenados
└── requirements.txt
```

## 7. Cómo ejecutarlo (Google Colab)

1. Descarga el CSV de Kaggle y súbelo a Google Drive en `MyDrive/flotacion/`.
2. Abre los notebooks en Colab, **en orden** (01 → 04), y ejecuta todo. Cada uno monta Drive y guarda allí sus resultados (`processed/`, `figures/`, `metrics/`, `models/`).
3. El notebook 04 instala PySpark automáticamente. Para Databricks, cambia `RUTA_DATABRICKS` en la primera celda.

**Local:** Python 3.12 y `pip install -r requirements.txt`. Define la variable de entorno `FLOTACION_DIR` con la carpeta que contiene el CSV.

## 8. Tecnologías

Python · pandas · scikit-learn · imbalanced-learn · XGBoost · TensorFlow/Keras · PySpark · matplotlib/seaborn · Google Colab
