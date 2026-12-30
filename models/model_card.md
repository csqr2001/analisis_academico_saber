# Ficha del modelo: LightGBM para el puntaje de lenguaje Saber 5.° y 9.° (Medellín, 2017)

Versión 1.0, diciembre de 2026. Formato basado en Mitchell et al. (2019).

## 1. Nombre y tipo

- **Nombre:** `modelo_final_lgbm.joblib`
- **Tipo:** regresión con árboles potenciados por gradiente (LightGBM 4.6.0, `LGBMRegressor`) precedida de una selección de variables con Lasso.
- **Responsables:** equipo del proyecto de la Especialización en Analítica de Datos (CUN): Edwin Javier López Corrales, Jessica Loraine Pérez Zarate, Laura Vanessa González Beltrán y Cristian Stiven Quitian Rojas. Director: Andrés Felipe Solís Pino.

## 2. Objetivo

Estimar el puntaje promedio en lenguaje de un colegio de Medellín en las pruebas Saber 5.° o 9.° de 2017 a partir de variables de contexto (grado, sector, comuna y oferta del colegio), con dos propósitos: medir cuánto del puntaje queda explicado por el contexto y alimentar un tablero exploratorio que compare lo observado con lo esperado para colegios de contexto parecido.

## 3. Datos

- **Fuente:** resultados agregados por colegio de las pruebas Saber 3.°, 5.° y 9.° publicados por la Alcaldía de Medellín en MEData (2.150 registros, licencia abierta).
- **Conjunto de modelado:** 689 registros de lenguaje (5.° y 9.°) de 370 colegios, tomados de la base limpia `data/processed/saber59_medellin_2017_limpio.csv` (1.378 registros).
- **Variable objetivo:** `puntaje_promedio` en lenguaje (escala 100 a 500).
- **Datos personales:** ninguno. La unidad de análisis es el colegio y la base no contiene información de estudiantes.

## 4. Variables

Candidatas (28): `grado_9`, `sector_privado`, `sector_contratacion`, 21 indicadoras de comuna o corregimiento, `zona_urbana`, `ofrece_5_y_9`, `prop_privado_comuna` y `media_comuna_suav`.

Las dos últimas se calculan solo con los colegios de entrenamiento; `media_comuna_suav` usa además codificación cruzada en cinco grupos de colegios para evitar fuga del puntaje del propio registro.

Seleccionadas por Lasso en el modelo final (25, alpha = 0,0205): todas menos `comuna_5`, `comuna_12` y `zona_urbana`.

## 5. Entrenamiento

1. Construcción de variables (`Caracteristicas` en `src/comun.py`).
2. Selección con `LassoCV` (variables estandarizadas, cinco particiones agrupadas por colegio).
3. Optimización con Optuna (muestreador TPE, 60 ensayos, validación interna `GroupKFold(5)`, semilla 42).
4. Hiperparámetros finales: `n_estimators` = 153, `learning_rate` = 0,0443, `num_leaves` = 46, `min_child_samples` = 8, `subsample` = 0,729 (`subsample_freq` = 1), `colsample_bytree` = 0,372, `reg_lambda` = 2,444.
5. Ajuste con los 689 registros (tiempo 8,9 s en 4 vCPU).

## 6. Validación

Validación cruzada agrupada por código DANE, con 5 repeticiones de 10 particiones (50 particiones, semillas 42 a 46). Dentro de cada partición se hacen la construcción de variables, la selección Lasso y la optimización con Optuna (validación interna de 4 particiones agrupadas), de modo que el conjunto de prueba nunca participa en ninguna decisión.

## 7. Métricas

RMSE (principal), MAE y R², en puntos de la escala Saber.

## 8. Resultados

| Modelo | RMSE medio | IC 95 % RMSE | MAE | R² | Rango medio |
|---|---|---|---|---|---|
| Línea base (media del grado) | 32,95 | 30,21 a 35,69 | 26,09 | −0,01 | 5,00 |
| Regresión lineal múltiple | 24,92 | 22,85 a 27,00 | 19,28 | 0,41 | 2,82 |
| Bosque aleatorio | 24,71 | 22,79 a 26,63 | 19,17 | 0,42 | 2,36 |
| **LightGBM (este modelo)** | **24,60** | **22,57 a 26,62** | **19,08** | **0,43** | **2,22** |
| Red neuronal MLP | 25,10 | 23,01 a 27,20 | 19,38 | 0,40 | 2,60 |

- Las comparaciones pareadas usan la prueba t corregida para validación cruzada repetida de Nadeau y Bengio (2003), con ajuste de Holm para las diez comparaciones. Los cuatro modelos predictivos superan a la línea base; no se encontraron diferencias significativas entre los cuatro modelos predictivos.
- La prueba de Friedman sobre las 50 particiones rechaza que los cinco modelos rindan igual (χ² = 104,21; 4 grados de libertad; p < 0,001). El post hoc de Nemenyi separa a la línea base de los otros cuatro y no encuentra diferencias entre ellos.
- LightGBM presenta un RMSE medio 8,36 puntos menor que la línea base; el intervalo corregido del 95 % para la diferencia (LightGBM menos línea base) va de −10,41 a −6,30.
- Según SHAP, los bloques que más pesan son el sector (13,6 puntos en promedio), la comuna (9,8) y el grado (4,2). La zona no aporta nada una vez está la comuna.
- En la ablación, quitar el sector sube el RMSE a 29,25 (+4,66; p ajustado < 0,001). Quitar la comuna aumenta 0,94 puntos, pero la diferencia no es concluyente tras el ajuste de Holm; quitar la zona no cambia el resultado porque Lasso no la seleccionó.

## 9. Ventajas

- El error es un 25,4 % menor que el de la línea base y es estable entre particiones.
- Las explicaciones SHAP son exactas para árboles y se pueden agregar por bloques de variables.
- El modelo es ligero: se entrena en segundos y no necesita GPU.

## 10. Limitaciones

- El RMSE de unos 25 puntos es grande frente al ancho de los niveles de desempeño de 9.° (80 a 100 puntos). En 9.°, el 27 % de los colegios queda en una banda predicha distinta a la observada y el 65 % está a menos de un RMSE de un corte de nivel. **No sirve para clasificar colegios individualmente.**
- Usa solo datos de 2017 y solo de Medellín. No hay validación temporal ni con otras ciudades.
- El error es mayor en colegios privados (RMSE 30,0) y de contratación (33,5) que en los oficiales (20,0).
- Las variables describen el contexto, no las causas. Las contribuciones SHAP son asociaciones, no efectos causales.
- No hay variables socioeconómicas de los estudiantes, que la literatura señala como determinantes del desempeño.

## 11. Consideraciones éticas

- Un puntaje esperado bajo no debe usarse para etiquetar a un colegio ni para recortarle recursos. Debe leerse junto con su contexto.
- La diferencia entre lo observado y lo predicho puede orientar preguntas, por ejemplo qué hacen los colegios que superan lo esperado, pero no sirve para evaluar el desempeño de docentes o directivos.
- Al publicar resultados por colegio hay que respetar la Ley 1581 de 2012 aunque los datos sean agregados.

## 12. Uso previsto

- **Previsto:** análisis exploratorio y académico. Sirve para describir cuánto del puntaje se asocia al contexto y para alimentar el tablero de la sección 11.3 del documento.
- **No previsto:** clasificar o sancionar colegios, predecir resultados de estudiantes y usarlo en otros años o ciudades sin volver a validarlo.

## 13. Reproducción

```bash
pip install -r requirements.txt
bash run_all.sh
```

Los resultados por partición están en `results/metricas_por_particion.csv` y el registro completo de corridas en `results/experiments.csv`. Las comparaciones corregidas están en `results/tables/comparaciones_t_corregida_holm.csv`; los intervalos corregidos de métricas y brechas por colegio están en `results/tables/ic95_corregidos_validacion_repetida.csv` y `results/tables/ic95_brechas_bootstrap_colegio.csv`.
