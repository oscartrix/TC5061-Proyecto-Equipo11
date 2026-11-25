# Model Card — MiBici (Equipo 11)

Documentación del modelo en servicio (`mibici-equipo11-p1-demanda`) y resumen de gobernanza para los modelos complementarios registrados en MLflow (`mibici-equipo11-p2-riesgo` y `mibici-equipo11-p3-grupos`).

## 1. Modelo principal en servicio (P1 — Demanda diaria)

| Campo | Valor |
|---|---|
| Nombre en Model Registry | `mibici-equipo11-p1-demanda` |
| Alias en producción | `@champion` (versión 1, promovida mediante `mi_bici/modeling/register.py`) |
| Familia y arquitectura | `HistGradientBoostingRegressor` en pipeline de `scikit-learn` (`StandardScaler` + `OneHotEncoder`) |
| Motor de inferencia | ONNX Runtime (`model.onnx`, `opset 17`, `intra_op_num_threads=1`) con respaldo automático a `sklearn` (`MLflow pyfunc`) |
| Entorno y reproducibilidad | Python 3.13, `random_seed=42`, `MLproject` + `python_env.yaml`, imagen multi-arquitectura en GHCR (`ghcr.io/oscartrix/mibici-api:latest`) |
| Linaje de datos | `data_version`: `a6306ebfef13` (33 meses, `2024-01` a `2026-09`, 12 539 260 viajes limpios, 470 estaciones activas) |
| Responsables | Equipo 11 (Jimena Suárez, Jesús Carrillo, Luis Cárdenas y Oscar Valenzuela) |

## 2. Uso previsto y alcance

- **Usuario objetivo:** Equipo de operaciones del sistema MiBici en el Área Metropolitana de Guadalajara (AMG).
- **Decisión apoyada:** Estimar cuántos viajes se iniciarán al día siguiente en cada estación (`trips_count >= 0`) para planear la dotación diaria de bicicletas y ventanas de mantenimiento.
- **Interfaz de servicio:** API REST en FastAPI (`/p1/predict` síncrono de 1 a 500 filas y `/p1/predict-async` + `/jobs/{job_id}` con Redis/RQ para lotes en segundo plano).
- **Fuera de alcance:**
  - Predicción intradía o minuto a minuto (la granularidad es diaria por estación).
  - Estaciones recién inauguradas sin al menos 21 días de historial (`lag_21d`).
  - Decisiones automáticas de retiro permanente de estaciones o fijación de tarifas sin revisión humana.

## 3. Datos, partición temporal y privacidad

- **Fuente:** Portal de Datos Abiertos de MiBici (`config/sources.yaml`), verificada con hashes SHA-256 en `config/data_manifest.json`.
- **Partición temporal estricta (sin fuga del futuro):**
  - Entrenamiento (`train`): `2024-01-01` a `2025-12-31` (24 meses, dos ciclos anuales completos).
  - Validación (`val`): `2026-01-01` a `2026-06-30` (6 meses, 67 360 filas en P1).
  - Prueba (`test`): `2026-07-01` a `2026-09-30` (3 meses, 40 861 filas en P1).
- **Variables de entrada (11 campos obligatorios):** `lag_1d`, `lag_7d`, `lag_14d`, `lag_21d`, `rolling_mean_7d`, `capacity`, `day_of_week`, `month`, `is_weekend`, `is_holiday`, `zone` (`GDL`, `ZPN`, `TLQ`).
- **Privacidad y exclusión de PII:** Las columnas personales (`Usuario_Id`, `Genero`, `Año_de_nacimiento`) se descartan durante la lectura inicial del CSV en `mi_bici/data/readers.py`. Nunca se escriben en Parquet, ni se registran en MLflow ni se exponen en la API.

## 4. Evaluación y desempeño cuantitativo

Evaluación del champion contra el baseline *Seasonal Naive* (`lag_7d`) sobre las mismas observaciones (`docs/evidencia/05_evaluacion.txt`):

| Conjunto | Filas | MAE Champion | MAE Baseline | Reducción MAE | RMSE Champion | WAPE Champion | Sesgo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validación (`val`) | 67 360 | 5.9221 | 8.3919 | −29.43 % | 11.2815 | 19.16 % | +0.0479 |
| Prueba (`test`) | 40 861 | 5.8974 | 7.4816 | −21.17 % | 11.1964 | 19.11 % | −0.9308 |

- **Paridad ONNX vs sklearn:** ONNX Runtime opera en `float32`. Sobre el conjunto de prueba, la diferencia media entre ambos motores es de **0.14 viajes** (p99 de 1.19). `scripts/export_onnx.py` detiene el pipeline si la diferencia media supera `0.25`.
- **Desempeño operativo (réplica de 1 vCPU y 1 GB):** Con ONNX Runtime (1 hilo) alcanza al menos **189 req/s** (616 filas/s), latencia p95 de **43 ms** con 400 usuarios, 0 % de errores y ~133 MB de RAM. Con `sklearn` se satura antes de 100 usuarios (60 req/s y p95 de 3 300 ms con 400 usuarios).
- **Costo de operación (FinOps):** Al 100 % de uso, 1 millón de filas cuesta **0.020 USD** con ONNX frente a 0.150 USD con sklearn. Con la demanda real de 470 estaciones al día, conviene ejecutar el lote diario como tarea programada (~0.05 USD/mes) o ajustar la réplica a 0.25 vCPU (9.01 USD/mes). Detalle en [`docs/finops.md`](finops.md).

## 5. Limitaciones, riesgos y consideraciones éticas

- **Desempeño desigual por estación:** Aunque el MAE global mejora 21.17 % en prueba, 7 de las 469 estaciones evaluadas empeoran respecto al baseline semanal (el mayor deterioro ocurre en la estación 51). Se recomienda revisar `reports/evaluation/p1/by_station.csv` antes de automatizar la asignación en estaciones atípicas.
- **Cobertura geográfica desbalanceada:** La red concentra 357 estaciones en Guadalajara (`GDL`), 110 en Zapopan (`ZPN`) y solo 17 en Tlaquepaque (`TLQ`). Las zonas con menos estaciones tienen menor representación en el entrenamiento y pueden mostrar mayor varianza ante eventos locales.
- **Eventos no observados en los datos:** No se incluyen variables meteorológicas (lluvias intensas), cierres viales ni eventos masivos locales. En días extraordinarios, el error puede subir por encima del MAE promedio.
- **Validación de entrada y seguridad:** La API rechaza con código `422` valores fuera de rango, inconsistencias entre `day_of_week` e `is_weekend`, campos extra o valores no finitos (`NaN`/`Infinity`). El código y las dependencias se auditan en CI con `bandit` y `pip-audit`, y el contenedor corre con usuario sin privilegios (`appuser`).

## 6. Monitoreo y política de mantenimiento

- **Compuerta de calidad y drift en CI (`make validate`):** Contratos estrictos por columna y cheques de DeepChecks (`Kolmogorov-Smirnov` y `Cramér's V`: advertencia desde `0.20`, bloqueo desde `0.50`).
- **Disparador de revisión de P1:** Reentrenamiento mensual al publicarse un nuevo CSV oficial de MiBici o si el WAPE semanal/mensual sube más de 5 puntos porcentuales respecto al 19.1 % de referencia.
- **Gobernanza de versiones:** Ninguna versión nueva reemplaza el alias `@champion` sin pasar el pipeline automatizado de evaluación contra el baseline y la prueba de paridad ONNX.

## 7. Resumen de gobernanza para P2 y P3

Los otros dos modelos del proyecto viven en el mismo Model Registry bajo las mismas reglas de linaje y exclusión de PII:

| Modelo | Familia (`@champion`) | Resultado en test / holdout | Riesgos, drift y decisión vigente |
|---|---|---|---|
| `mibici-equipo11-p2-riesgo` | `hgb_balanced` (clasificación horaria a 3 h en top 50 estaciones) | Recall déficit **0.775** (vs 0.406 baseline), F1 macro **0.549** (vs 0.588), 3.48 falsas alertas extra por déficit evitado. | Drift detectado con Evidently en 4 variables de presión (`0.115`–`0.125`, umbral `0.10`), con correlación `−0.93` entre `pressure_last_3h` y precisión de déficit. En A/B testing pareado por bloques estación-día (`docs/monitoreo.md`), reentrenar con ventana acumulada no mejoró F1 ni precisión; se mantiene **v1 como `@champion`** y se define reentrenar solo si `pressure_last_3h >= 0.15` o precisión mensual `< 0.246`. |
| `mibici-equipo11-p3-grupos` | `kmeans_usage` ($k=6$ en el registro, perfiles de uso de estaciones) | Silhouette holdout (comunes) **0.1659** vs 0.0694 del baseline geográfico; Davies–Bouldin 1.4586. | Separación modesta entre grupos; pensado como insumo diagnóstico trimestral para planeación urbana, no como clasificación rígida. Recalibrar cuando cambie el catálogo de estaciones activas. |
