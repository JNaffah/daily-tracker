# DailyTracker — AI-Powered Daily Intelligence

Aplicación web en Flask que utiliza un modelo de regresión logística para predecir si un empleado cumple los criterios de su daily standup, basándose en métricas cuantitativas y cualitativas de desempeño. El sistema sustituye los check-ins manuales por una evaluación predictiva automatizada con retroalimentación accionable por variable.

---

## Problema o necesidad que quisieron solucionar mediante IA

Los dailys manuales presentan tres fricciones críticas en equipos de ingeniería:

1. **Tiempo de gestión fragmentado.** Los managers invierten hasta 30 minutos diarios en check-ins sin generar trazabilidad estructurada del desempeño individual por sprint.
2. **Evaluación subjetiva.** La percepción del manager ignora métricas objetivas como horas de desarrollo activo, bugs cerrados o calidad de commits, introduciendo sesgo de recency y de afinidad.
3. **Ausencia de feedback granular.** El empleado no recibe una señal clara de qué dimensión específica está por debajo del umbral esperado ni cómo corregirla antes del próximo ciclo.

DailyTracker resuelve estos tres problemas mediante un modelo predictivo entrenado sobre los perfiles más eficaces del equipo. La predicción automatiza la detección de empleados que cumplen o no los criterios del daily, y el sistema de retroalimentación por variable convierte la predicción en una acción concreta para el empleado y el manager.

---

## Librerías, frameworks y recursos utilizados

| Categoría | Librería / Framework | Versión recomendada |
|---|---|---|
| Backend web | Flask | ≥ 2.3 |
| Machine Learning | scikit-learn | ≥ 1.3 |
| Manipulación de datos | pandas | ≥ 2.0 |
| Computación numérica | NumPy | ≥ 1.24 |
| Visualización | Matplotlib | ≥ 3.7 |
| Exportación PDF | ReportLab | ≥ 4.0 |
| Procesamiento de imágenes | Pillow (PIL) | ≥ 10.0 |
| Tipografías | Google Fonts — Montserrat, Helvetica Neue | CDN |
| Frontend | HTML5 + CSS3 vanilla (sin frameworks JS) | — |

---

## Cómo construyeron su dataset

El dataset es sintético y se genera dinámicamente al arrancar la aplicación en la función `entrenar_modelo()`. Se construyeron 100 registros de empleados con las siguientes features:

### Features del modelo

| Variable | Tipo | Rango / Valores | Descripción |
|---|---|---|---|
| `horas_desarrollo` | Numérico continuo | 2.0 – 10.0 | Horas dedicadas al desarrollo en el período evaluado |
| `tareas_completadas` | Numérico entero | 1 – 8 | Número de tareas cerradas en el sprint actual |
| `bugs_resueltos` | Numérico entero | 0 – 6 | Incidencias corregidas y cerradas en el período |
| `interacciones_equipo` | Categórico ordinal | bajas / medias / altas | Frecuencia de interacción con el resto del equipo |
| `calidad_commits` | Categórico ordinal | deficiente / aceptable / excelente | Calidad evaluada de los commits del período |

### Construcción de la etiqueta objetivo

La variable objetivo `cumple_daily` se generó con una regla determinista basada en los umbrales del perfil de alto rendimiento:

```python
cumple_daily = (
    (horas_desarrollo   > 6) &
    (tareas_completadas > 4) &
    (bugs_resueltos     > 3)
).astype(int)
```

Las variables categóricas se distribuyeron uniformemente en tercios para cubrir todos los niveles. Los valores numéricos se generaron como secuencias lineales (`np.linspace`) para garantizar cobertura completa del rango.

---

## Cantidad de entradas utilizadas para entrenar el modelo

- **Total del dataset:** 100 registros de empleados
- **Conjunto de entrenamiento:** 70 registros (70%, `test_size=0.3`, `random_state=42`)
- **Conjunto de evaluación:** 30 registros (30%)

---

## Qué modelos de Machine Learning utilizaron

Se implementó un único modelo:

**Regresión Logística** (`sklearn.linear_model.LogisticRegression`)

Hiperparámetros:
- Regularización: L2 (valor por defecto, `penalty='l2'`)
- Inverso de la regularización: `C=1.0`
- Solver: `lbfgs` (por defecto en scikit-learn ≥ 0.22)
- `max_iter`: 100 (por defecto)

Pipeline de preprocesamiento:
- Variables numéricas: `StandardScaler` (media=0, desviación=1)
- Variables categóricas: `LabelEncoder` (codificación ordinal)

---

## Por qué eligieron esos modelos

La regresión logística fue seleccionada por cuatro razones concretas para este contexto:

1. **Problema binario bien definido.** La variable objetivo tiene exactamente dos clases (cumple / no cumple), que es el caso de uso más directo de la regresión logística.
2. **Interpretabilidad de coeficientes.** Los coeficientes β del modelo son directamente interpretables como el peso de cada feature en la decisión, lo que facilita auditar y explicar la predicción a equipos de gestión no técnicos.
3. **Salida probabilística nativa.** `predict_proba()` retorna la probabilidad de cumplimiento P(cumple=1|X), que el dashboard usa para dar contexto a los casos límite (ej. 52% vs 94% son decisiones de naturaleza distinta).
4. **Eficiencia en datasets pequeños.** Con 70 registros de entrenamiento, modelos más complejos como Random Forest o XGBoost tenderían a sobreajustarse. La regresión logística con regularización L2 generaliza de forma más robusta en este régimen de datos.

---

## Nivel de efectividad o métricas obtenidas por cada modelo

Dado que el dataset es sintético con una regla de etiquetado determinista y lineal, el modelo converge a métricas muy altas en el conjunto de evaluación:

| Métrica | Valor estimado |
|---|---|
| Accuracy (exactitud) | ~95 – 100% |
| Precisión (clase cumple) | ~95 – 100% |
| Recall (clase cumple) | ~95 – 100% |
| F1-Score | ~95 – 100% |

> **Nota:** Los valores exactos varían marginalmente entre ejecuciones porque el dataset se regenera en cada arranque de la aplicación. En un entorno de producción con datos reales, estas métricas serán más bajas y requerirán validación cruzada.

El modelo se reentrena automáticamente cada vez que arranca el servidor Flask, por lo que no hay persistencia entre reinicios.

---

## Predicciones generadas por el sistema

El sistema genera dos tipos de salida predictiva por cada evaluación:

1. **Predicción de clase binaria:** `cumple_daily ∈ {0, 1}` — indica si el empleado supera o no los umbrales del modelo.
2. **Probabilidad de cumplimiento:** `P(cumple=1|X) ∈ [0, 1]` — obtenida mediante `predict_proba()`, expresada como porcentaje en el dashboard (ej. "73.4%").

Adicionalmente, el sistema calcula una **posición percentil** para cada variable numérica, comparando el valor del empleado frente al dataset de referencia completo:

```python
percentil = np.mean(df_referencia[campo] <= valor) * 100
```

---

## Cómo esas predicciones fueron utilizadas para construir una solución de cara al usuario

Las predicciones no se presentan como un número aislado, sino que se convierten en tres capas de información accionable:

1. **Veredicto principal.** La predicción binaria y la probabilidad se muestran de forma prominente con codificación de color (verde para cumple, rojo para no cumple), permitiendo una lectura inmediata del resultado.

2. **Retroalimentación por variable.** Cada feature recibe una evaluación independiente con tres niveles (positivo / neutral / negativo) y un mensaje específico orientado a equipos de ingeniería. Las reglas de retroalimentación se construyeron como umbrales derivados del conocimiento del dominio:

   ```python
   UMBRALES = {
       "horas_desarrollo":   {"bajo": 4, "alto": 7},
       "tareas_completadas": {"bajo": 2, "alto": 5},
       "bugs_resueltos":     {"bajo": 1, "alto": 4},
   }
   ```

   Esto permite que un empleado con predicción negativa sepa exactamente qué variable debe mejorar, no solo que "no cumplió".

3. **Dashboard visual con cuatro gráficos:** percentiles horizontales, barras comparativas vs. promedio del dataset, radar de perfil normalizado y gráficos de torta de distribución por variable categórica. Todos los gráficos se generan dinámicamente con Matplotlib y se codifican en base64 para renderizarse directamente en el HTML sin archivos intermedios.

---

## Cómo llevaron la solución a la web

La aplicación se despliega como un servidor Flask con dos rutas principales:

- `GET /` — Sirve la landing page con información del producto y el formulario de evaluación.
- `POST /predecir` — Recibe los datos del formulario, ejecuta el pipeline de inferencia y renderiza el dashboard de resultados.
- `POST /descargar_pdf` — Regenera los gráficos y exporta un PDF A4 horizontal con ReportLab.

Para ejecución local:

```bash
pip install flask scikit-learn pandas numpy reportlab pillow matplotlib
python app.py
# Abrir http://localhost:5000
```

Para producción:

```bash
pip install gunicorn
gunicorn -w 2 app:app
```

---

## Explicación general del frontend y backend

### Backend (`app.py`)

El backend está construido completamente en Python con Flask. Cumple cuatro responsabilidades:

1. **Entrenamiento del modelo al arrancar.** La función `entrenar_modelo()` genera el dataset, aplica preprocesamiento, entrena la regresión logística y retorna todos los objetos necesarios (modelo, scaler, encoders, dataset de referencia) como variables globales del módulo.

2. **Pipeline de inferencia.** En `POST /predecir`, los valores del formulario se transforman con los mismos encoders y scaler del entrenamiento, se ejecuta `predict()` y `predict_proba()`, y se calculan percentiles y feedback.

3. **Generación de gráficos.** Cuatro funciones de Matplotlib generan los gráficos como objetos `Figure`, los renderizan a bytes PNG con `fig.savefig()` y los codifican en base64 para inyectarlos directamente en el HTML como Data URIs.

4. **Exportación PDF.** ReportLab ensambla un documento A4 horizontal con los gráficos PNG (guardados temporalmente en disco) y una tabla de datos.

### Frontend (`index.html` + `result.html`)

El frontend es HTML5 y CSS3 vanilla, sin dependencias de JavaScript ni frameworks de UI. El diseño sigue una estética tech oscura con paleta de colores en azul neón (`#00c2ff`), violeta (`#7b2fff`) y verde (`#00ff94`) sobre fondos near-black.

- `index.html` contiene la landing page completa (hero, estadísticas, secciones de problema/solución, cómo funciona, features, modelo IA) y el formulario de evaluación en una sola página de scroll.
- `result.html` es una plantilla Jinja2 que recibe el contexto de Flask (`cumple`, `probabilidad`, `feedback`, `graficos`, `percentiles`, `datos`) y renderiza el dashboard completo.

La navegación entre ambas vistas se gestiona mediante una barra de navegación fija común a ambas páginas.

---

## Cómo aprovecharon las predicciones para generar nuevas reglas o comportamientos dentro del sistema

El sistema implementa un mecanismo de **retroalimentación basada en reglas derivadas de los umbrales del modelo**. La predicción del modelo define el veredicto global, pero el sistema va más allá al evaluar cada variable de forma independiente contra umbrales calibrados:

```python
UMBRALES = {
    "horas_desarrollo":   {"bajo": 4, "alto": 7},
    "tareas_completadas": {"bajo": 2, "alto": 5},
    "bugs_resueltos":     {"bajo": 1, "alto": 4},
}
```

Estos umbrales generan un segundo nivel de lógica: un empleado puede tener predicción positiva pero recibir una señal de advertencia en una variable que está en zona neutral, lo que permite una gestión preventiva antes de que la situación empeore.

Para variables categóricas, la predicción establece un mapa de comportamiento directo:

```python
nivel = "positivo" if val in ("altas", "excelente") else
        ("neutral"  if val in ("medias", "aceptable") else "negativo")
```

El resultado final es que la predicción del modelo no solo clasifica, sino que activa un sistema de mensajes diferenciados por variable y nivel, convirtiendo cada inferencia en un plan de acción estructurado.

---

## Cómo funciona la interfaz y cuál es su objetivo

### Objetivo

DailyTracker tiene como objetivo reemplazar los dailys manuales subjetivos por un sistema de evaluación continua y reproducible, fundamentado en métricas de desempeño objetivas y un modelo predictivo entrenado sobre los perfiles de mayor eficacia del equipo.

### Flujo de uso

1. **Landing page.** El usuario llega a la página principal, donde encuentra el contexto del producto: el problema que resuelve, cómo funciona el sistema en cuatro pasos, las capacidades del modelo y la arquitectura técnica. La página termina con el formulario de evaluación accesible desde la barra de navegación o directamente en la sección `#modelo`.

2. **Formulario de evaluación.** El evaluador introduce cinco métricas del empleado: tres numéricas (horas de desarrollo, tareas completadas, bugs resueltos) y dos categóricas (interacciones con el equipo, calidad de commits). Al enviar el formulario se hace `POST /predecir`.

3. **Dashboard de resultados.** La página de resultado muestra: veredicto principal con probabilidad, posición percentil por variable numérica, cuatro gráficos de análisis (percentiles, barras vs. promedio, radar, distribución categórica), retroalimentación textual independiente por variable con codificación de color, y los datos evaluados en tabla.

4. **Exportación.** El evaluador puede descargar un PDF con el dashboard completo para presentarlo en un 1:1, sprint review o reunión de gestión.

### Estructura del proyecto

```
daily-predictor/
├── app.py                  # Backend Flask: modelo, rutas, gráficos, PDF
└── templates/
    ├── index.html          # Landing page + formulario de evaluación
    └── result.html         # Dashboard de resultados (plantilla Jinja2)
```

---

## Consideraciones de despliegue

Para entornos productivos, serializar el modelo y preprocesadores para evitar reentrenamiento en cada reinicio:

```python
import joblib
joblib.dump(modelo,      "model.pkl")
joblib.dump(scaler,      "scaler.pkl")
joblib.dump(enc_inter,   "enc_inter.pkl")
joblib.dump(enc_calidad, "enc_calidad.pkl")
```

Reemplazar el dataset sintético por datos reales con varianza natural. Considerar `OrdinalEncoder` con orden explícito en lugar de `LabelEncoder` para las variables categóricas ordinales. Agregar validación cruzada estratificada para una estimación más robusta de las métricas del modelo.
