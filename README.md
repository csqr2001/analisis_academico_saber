# Desempeño académico en Saber 5.° y 9.° · Medellín 2017

Repositorio técnico del Proyecto de la Especialización en Analítica de Datos (CUN). **Versión v1.0** (ACA 3).

Equipo: Edwin Javier López Corrales,  Laura Vanessa González Beltrán, Jessica Loraine Pérez Zarate, y Cristian Stiven Quitian Rojas. Director: Andrés Felipe Solís Pino.

## 1. Descripción general

**Objetivo.** Analizar el desempeño académico de los estudiantes de 5.° y 9.° grado en Medellín a partir de los resultados de las pruebas Saber 2017, mediante técnicas de ciencia de datos, para identificar patrones y brechas entre colegios, sectores y zonas de la ciudad.

El proyecto sigue la metodología CRISP-DM y se desarrolló en dos entregas:

- **ACA 2 (v0.1 y v0.2).** Integración y limpieza de los datos, análisis descriptivo, comparación entre grupos con pruebas no paramétricas y tres modelos (línea base, regresión lineal y bosque aleatorio).
- **ACA 3 (v1.0).** Variables de contexto, selección con Lasso, LightGBM y red neuronal MLP, optimización con Optuna, comparación estadística corregida, intervalos de confianza, ablación, SHAP, importancia por permutación y tablero interactivo en Power BI.

El documento académico se entrega por separado y no forma parte del repositorio.

### Resultado principal

Validación repetida de 5 × 10 particiones agrupadas por colegio:

| Modelo | RMSE medio | MAE medio | R² medio |
|---|---:|---:|---:|
| Línea base (media del grado) | 32,95 | 26,09 | −0,009 |
| Regresión lineal múltiple | 24,92 | 19,28 | 0,414 |
| Bosque aleatorio | 24,71 | 19,17 | 0,424 |
| **LightGBM (modelo final)** | **24,60** | **19,08** | **0,428** |
| Red neuronal MLP | 25,10 | 19,38 | 0,402 |

Los cuatro modelos superan a la línea base, pero entre ellos no hay diferencias estadísticamente significativas. La prueba t corregida con Holm y la de Friedman con post hoc de Nemenyi (χ² = 104,21; 4 grados de libertad; p < 0,001) llegan a la misma conclusión. El RMSE de 24,51 que aparece en el ACA 2 corresponde a la regresión lineal evaluada en diez particiones, no al modelo final.

### Estructura

```text
├── README.md, CHANGELOG.md, LICENSE, requirements.txt, run_all.sh
├── data/
│   ├── raw/            base original de MEData, sin modificar
│   └── processed/      base limpia que produce el ETL
├── docs/               bitácora de decisiones, diccionario de datos y registro del ETL
│   ├── entorno_aca2/          librerías del entorno de Colab del ACA 2
│   └── registros_ejecucion/   registro y tiempos de la ejecución original del 16/12/2026
├── dashboard/          tablero de Power BI (.pbix), su guía y los archivos con los que se construyó
├── notebooks/          los tres cuadernos, ejecutados y con resultados visibles
├── src/                cinco pasos del ACA 3, módulo común y verificación
├── models/             modelo final y su ficha
└── results/
    ├── aca2/           figuras y métricas del ACA 2
    ├── experimentos/   registro de entrenamientos de los pasos 1 y 3
    ├── tables/         tablas del ACA 3
    ├── figures/        figuras del ACA 3
    ├── tablero/        indicadores del paso 4
    └── tiempos/        duración y equipo de la última ejecución de cada paso
```

## 2. Datos

| Archivo | Contenido | Procedencia |
|---|---|---|
| `data/raw/resultados_pruebas_saber_3_5_y_9.csv` | Base original: 2.150 registros y 14 columnas. Cada fila es un colegio en un grado y un área, año 2017 | ICFES, publicada por la Alcaldía de Medellín en [MEData](https://medata.app.medellin.gov.co/dataset/1-011-08-000080). Descargada el 13/11/2026 |
| `data/processed/saber59_medellin_2017_limpio.csv` | Base limpia: 1.378 registros y 18 columnas, 370 colegios | Cuaderno `notebooks/Objetivo1_ETL_Saber59_Medellin.ipynb` |
| `docs/diccionario_datos.csv` | Tipo, descripción y rol de cada variable de la base limpia | Equipo del proyecto, ACA 2 |
| `docs/registro_etl.csv` | Registros que entran y salen en cada paso de la limpieza | Mismo cuaderno del ETL |
| `docs/bitacora_decisiones.md` | Veintiuna decisiones con fecha y justificación | Equipo del proyecto, ACA 2 y ACA 3 |

**Limpieza y transformación** (cuaderno del Objetivo 1):

1. Estandarización de nombres y textos. `nivel_superior` pasa a `nivel_insuficiente` porque su correlación con el puntaje es de −0,76.
2. Búsqueda de duplicados: no hay.
3. Exclusión de 744 registros de 3.°, fuera del alcance: quedan 1.406.
4. Exclusión de 28 registros sin puntaje publicado, sin imputarlos: quedan 1.378.
5. Validación de rangos: todos cumplen.
6. Creación de `zona`, `nombre_comuna`, `pct_bajo`, `pct_alto` y la marca `atipico`.

Las variables del ACA 3 (`ofrece_5_y_9`, `prop_privado_comuna` y `media_comuna_suav`) no se guardan en la base. Se calculan dentro de cada partición, solo con datos de entrenamiento, en `src/comun.py`.

**Privacidad y licencia.** Los datos están agregados por colegio y no contienen información de estudiantes. La página de MEData muestra la licencia CC BY 4.0 y los metadatos del portal registran CC BY-SA 4.0; en ambos casos el uso es libre citando la fuente. El código tiene licencia MIT (`LICENSE`).

## 3. Cómo reproducir los resultados

**Requisitos.** Python 3.13 y las versiones exactas de `requirements.txt` (numpy 2.5.3, pandas 3.0.5, scipy 1.16.3, scikit-learn 1.6.1, lightgbm 4.6.0, optuna 5.1.0, shap 0.54.1, statsmodels 0.15.0, matplotlib 3.10.0). No se necesita GPU.

```bash
git clone https://github.com/csqr2001/analisis_academico_saber.git
cd analisis_academico_saber
python -m venv .venv && source .venv/bin/activate    # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Orden de ejecución**

| Orden | Archivo | Necesita | Produce |
|---|---|---|---|
| ACA 2, 1 | `notebooks/Objetivo1_ETL_Saber59_Medellin.ipynb` | Base original | Base limpia y registro del ETL |
| ACA 2, 2 | `notebooks/Objetivo2y3_Analisis_Saber59_Medellin.ipynb` | Base limpia | Pruebas, modelos y métricas del ACA 2 |
| Paso 1 | `src/01_modelado_optuna.py` | Base limpia | `results/experimentos/paso1_comparacion.csv`, `results/metricas_por_particion.csv`, `results/predicciones_oof.csv`, `results/optuna_trials.csv` |
| Paso 2 | `src/02_pruebas_estadisticas.py` | Paso 1 | Tablas estadísticas y figuras 9, 11 y 12 |
| Paso 3 | `src/03_modelo_final_shap_ablacion.py` | Pasos 1 y 2 | `results/experimentos/paso3_ablacion_y_modelo_final.csv`, ablación, SHAP y `models/modelo_final_lgbm.joblib` |
| Paso 4 | `src/04_tablero.py` | Pasos 2 y 3 | `results/tablero/`, con los indicadores de la tabla 30 |
| Paso 5 | `src/05_friedman_niveles_estabilidad.py` | Pasos 1 y 2 | Friedman con Nemenyi, niveles de 5.° y 9.°, error por subgrupo y estabilidad por semilla |

Para correr los cinco pasos y la revisión final: `bash run_all.sh`. El cuaderno `notebooks/ACA3_Saber59_Medellin.ipynb` ejecuta los mismos cinco pasos y muestra todos los resultados; se puede abrir desde la raíz o desde `notebooks/`.

- **Los pasos se pueden repetir.** Cada uno reemplaza solo sus propios archivos, nunca agrega filas; la única excepción es `results/experiments.csv`, que reconstruyen los pasos 1 y 3. El paso 2 no lee nada del paso 3, así que repetirlo después no altera nada. Si falta un archivo, el script indica qué paso ejecutar antes.
- `results/experiments.csv` (851 filas: 400 de la comparación, 450 de la ablación y 1 del modelo final) es la unión de los registros de los pasos 1 y 3. Se reconstruye completo y ningún paso lo usa como entrada.
- **Prueba rápida:** `python src/01_modelado_optuna.py 2` usa solo dos particiones y escribe en `results/prueba_rapida/`.
- **Verificación:** `python src/verificar_repositorio.py` revisa archivos, cuadernos y tablas. Con `--paso2` además repite el paso 2 en una copia temporal, sin tocar el repositorio, y comprueba que:
  - los archivos de otros pasos, el modelo, los experimentos, los datos y los cuadernos quedan idénticos byte a byte;
  - las tablas del paso 2 conservan sus valores, con vacíos en las mismas celdas y una tolerancia de una parte en mil millones;
  - las tres figuras del paso 2 son imágenes válidas, dibujan los mismos datos y coinciden con las tablas.

  Los bytes de las tablas y figuras del paso 2 sí pueden cambiar entre equipos, por el último decimal o por la tipografía instalada; el script lo informa sin marcarlo como error. Las dos órdenes devuelven código 0 si todo está bien y 1 si algo falla.
- Los cuadernos del ACA 2 guardan sus CSV en la carpeta desde la que se ejecutan. Son copias de los que ya están en `data/processed/`, `docs/` y `results/aca2/tables/`.

**Alcance de la reproducción.** Las semillas están fijas (42 a 46). En un equipo como el descrito abajo los resultados salen iguales. En otro procesador puede haber diferencias mínimas: la validación interna de Lasso reparte los colegios empatados según el orden de NumPy, que depende del procesador. Al simular procesadores sin AVX-512 y sin AVX2, el RMSE medio de la regresión pasó de 24,9238 a 24,9234 y 24,9229.

## 4. Origen de cada tabla y figura

La numeración es la del documento del ACA 3. «Celda [n]» es el número de ejecución que muestra el cuaderno. Los cuadernos se abrevian así:

- **Cuaderno 1:** `notebooks/Objetivo1_ETL_Saber59_Medellin.ipynb`
- **Cuaderno 2:** `notebooks/Objetivo2y3_Analisis_Saber59_Medellin.ipynb`
- **Cuaderno 3:** `notebooks/ACA3_Saber59_Medellin.ipynb`, que muestra todas las tablas y figuras de los pasos 1 a 5

### Tablas

| Tabla | Nombre | Se genera en | Archivo de salida |
|---|---|---|---|
| Tabla 1 | Árbol de problemas | Redacción del equipo, sin código | Solo en el documento |
| Tabla 2 | Cronograma de actividades | Redacción del equipo, sin código | Solo en el documento |
| Tabla 3 | Presupuesto y planeación de recursos | Redacción del equipo, sin código | Solo en el documento |
| Tabla 4 | Ficha del dataset | Cuaderno 1, celdas [1] y [2] (conteos); el resto, metadatos de MEData | `data/raw/resultados_pruebas_saber_3_5_y_9.csv` |
| Tabla 5 | Registro del proceso ETL | Cuaderno 1, celda [11]; se exporta en la [18] | `docs/registro_etl.csv` |
| Tabla 6 | Registros del conjunto final por grado, área y sector | Cuaderno 1, celda [12] | Visible en el cuaderno; no genera archivo |
| Tabla 7 | Bitácora de decisiones | Registro manual del equipo | `docs/bitacora_decisiones.md` |
| Tabla 8 | Diccionario de datos del conjunto final | Registro manual del equipo | `docs/diccionario_datos.csv` |
| Tabla 9 | Variables creadas, fórmula y justificación | Redacción del equipo; cálculo en cuaderno 1, celdas [9] y [10], y en `src/comun.py` (`Caracteristicas`) | Cinco columnas en `data/processed/saber59_medellin_2017_limpio.csv`; las del ACA 3 se calculan en cada partición |
| Tabla 10 | Frecuencia de selección con Lasso | `src/02_pruebas_estadisticas.py` | `results/tables/seleccion_lasso_frecuencia.csv` |
| Tabla 11 | Estadísticos descriptivos por grado y área | Cuaderno 1, celda [13] | Visible en el cuaderno; no genera archivo |
| Tabla 12 | Porcentaje de estudiantes por nivel de desempeño | Cuaderno 1, celda [14] | Visible en el cuaderno; no genera archivo |
| Tabla 13 | Número de colegios por sector y zona | Cuaderno 1, celda [15] | Visible en el cuaderno; no genera archivo |
| Tabla 14 | Normalidad de Shapiro-Wilk | Cuaderno 2, celda [2] | Visible en el cuaderno; no genera archivo |
| Tabla 15 | Comparación por área y por grado, U de Mann-Whitney | Cuaderno 2, celda [4] | Visible en el cuaderno; no genera archivo |
| Tabla 16 | Comparación entre sectores, Kruskal-Wallis | Cuaderno 2, celda [5], primera tabla | Visible en el cuaderno; no genera archivo |
| Tabla 17 | Comparaciones por pares entre sectores, Bonferroni | Cuaderno 2, celda [5], segunda tabla | Visible en el cuaderno; no genera archivo |
| Tabla 18 | Zona urbana y rural, con y sin control del sector | Cuaderno 2, celda [6] | Visible en el cuaderno; no genera archivo |
| Tabla 19 | Modelos del ACA 2 en diez particiones | Cuaderno 2, celda [9] | `results/aca2/tables/metricas_por_particion.csv` |
| Tabla 20 | Modelos del ACA 2 contra la línea base | Cuaderno 2, celda [10] | Se calcula con `results/aca2/tables/metricas_por_particion.csv` |
| Tabla 21 | Estabilidad y sensibilidad del modelo del ACA 2 | Cuaderno 2, celda [11] | `results/aca2/tables/metricas_por_particion.csv` |
| Tabla 22 | Espacio de búsqueda y valores ganadores de Optuna | Rangos en `src/01_modelado_optuna.py` (`ESPACIO`); medianas en `src/02_pruebas_estadisticas.py`; modelo final en `src/03_modelo_final_shap_ablacion.py` | `results/tables/hiperparametros_por_particion.csv` y `results/tables/modelo_final.json` |
| Tabla 23 | RMSE antes y después de Optuna | `src/02_pruebas_estadisticas.py` | `results/tables/antes_despues_optuna.csv` |
| Tabla 24 | Desempeño de los cinco modelos en 50 particiones | `src/02_pruebas_estadisticas.py` | `results/tables/resumen_modelos.csv` |
| Tabla 25 | Peso de cada variable en los modelos del ACA 2 | Cuaderno 2, celda [12] | Visible en el cuaderno; no genera archivo |
| Tabla 26 | Ablación por bloques de LightGBM | `src/03_modelo_final_shap_ablacion.py` | `results/tables/ablacion.csv` |
| Tabla 27 | Comparación por pares con t corregida y Holm | `src/02_pruebas_estadisticas.py` | `results/tables/comparaciones_t_corregida_holm.csv` |
| Tabla 28 | Intervalos de confianza corregidos de las métricas | `src/02_pruebas_estadisticas.py` | `results/tables/ic95_corregidos_validacion_repetida.csv` |
| Tabla 29 | Intervalos de las brechas en lenguaje | `src/02_pruebas_estadisticas.py`, bootstrap por colegio | `results/tables/ic95_brechas_bootstrap_colegio.csv` |
| Tabla 30 | Indicadores del tablero | Definiciones del equipo; valores en `src/04_tablero.py` | `results/tablero/kpi.csv` y `results/tablero/indicadores_grupo.csv` |
| Tabla 31 | Entorno de cómputo y versiones | Registro de la ejecución del 16/12/2026 | `requirements.txt` y `docs/registros_ejecucion/tiempos_2026-12-16.txt` |
| Tabla 32 | Ficha resumida del modelo final | Redacción del equipo con los resultados de los pasos 2 y 3 | `models/model_card.md` |
| Tabla 33 | Prueba de Friedman y rangos medios | `src/05_friedman_niveles_estabilidad.py` | `results/tables/friedman_nemenyi.csv` |
| Tabla 34 | Puntaje de los colegios frente a los rangos de desempeño | `src/05_friedman_niveles_estabilidad.py` | `results/tables/niveles_5_y_9.csv` |
| Tabla 35 | Error de LightGBM por subgrupo | `src/05_friedman_niveles_estabilidad.py` | `results/tables/error_por_subgrupo.csv` |

**Otras tablas de apoyo del apartado 10.3:** `results/tables/error_y_niveles.csv` y `results/tables/matriz_bandas_9.csv`, generadas por `src/02_pruebas_estadisticas.py`.

**Tablero de Power BI.** `dashboard/Tablero_Saber_Medellin.pbix` se abre con Power BI Desktop. Tiene siete páginas: Resumen, Grados y áreas, Sector y zona, Comunas, Instituciones, Modelo predictivo y Notas. Lleva dentro una copia exacta de la base limpia y de siete tablas de `results/tables/`, así que no necesita otros archivos. La guía de uso y la definición de cada medida están en `dashboard/Guia_tablero.pdf`. En `dashboard/auxiliares/` están el código con el que se construyó (`construir_tablero.py` y `modelo.py`), el proyecto en archivos de texto (`proyecto_pbip.zip`) y la verificación: `dashboard/auxiliares/verificacion_cifras.csv` compara 123 cifras del tablero con las del documento y todas coinciden.

**Análisis complementarios.** Los genera `src/05_friedman_niveles_estabilidad.py`:

| Contenido | Archivo de salida |
|---|---|
| Prueba de Friedman y rangos medios, con las 50 particiones y con cada repetición | `results/tables/friedman_nemenyi.csv` |
| Comparaciones de Nemenyi entre pares de modelos | `results/tables/nemenyi_pares.csv` |
| Diagrama de diferencia crítica | `results/figures/figura_diferencia_critica.png` |
| Puntaje promedio de los colegios frente a los rangos de 5.° y 9.° | `results/tables/niveles_5_y_9.csv` y `results/figures/figura_error_niveles_5_y_9.png` |
| Comprobación de los cortes oficiales con los datos de la base | `results/tables/verificacion_cortes.csv` |
| Error de LightGBM por sector, grado, zona, cuartil y comuna | `results/tables/error_por_subgrupo.csv` |
| RMSE de LightGBM con diez semillas | `results/tables/estabilidad_semillas.csv` |

### Figuras

| Figura | Nombre | Se genera en | Archivo de imagen |
|---|---|---|---|
| Figura 1 | Flujo del proceso ETL | Imagen original del ACA 2 (*). Conteos en cuaderno 1, celda [11] | `results/aca2/figures/figura1_flujo_etl.png` |
| Figura 2 | Fragmento del código del ETL | Texto tomado del cuaderno 1, celdas [1] a [9] | No es una imagen |
| Figura 3 | Distribución del puntaje por grado y área | Cuaderno 1, celda [16] | `results/aca2/figures/figura3_histogramas.png` |
| Figura 4 | Correlaciones de Spearman | Imagen original del ACA 2 (*). Valores en cuaderno 2, celda [8] | `results/aca2/figures/figura7_correlaciones.png` |
| Figura 5 | Puntaje en lenguaje por sector y grado | Imagen original del ACA 2 (*). Medianas en cuaderno 2, celda [5] | `results/aca2/figures/figura4_lenguaje_por_sector.png` |
| Figura 6 | Niveles de desempeño por sector y grado | Imagen original del ACA 2 (*). Se calcula con las columnas `nivel_*` de la base limpia | `results/aca2/figures/figura5_niveles_por_sector.png` |
| Figura 7 | Puntaje por comuna y corregimiento | Imagen original del ACA 2 (*). Valores en cuaderno 2, celda [7] | `results/aca2/figures/figura6_comunas.png` |
| Figura 8 | RMSE de los modelos del ACA 2 por partición | Imagen original del ACA 2 (*). Valores en cuaderno 2, celda [9] | `results/aca2/figures/figura8_rmse_particiones.png` |
| Figura 9 | RMSE de los cinco modelos con IC del 95 % | `src/02_pruebas_estadisticas.py` | `results/figures/figura_rmse_ic95.png` |
| Figura 10 | Observado frente a predicho y residuos, ACA 2 | Imagen original del ACA 2 (*). Regresión lineal del cuaderno 2, celda [9] | `results/aca2/figures/figura9_residuos.png` |
| Figura 11 | Puntajes de 9.° frente a los cortes de nivel | `src/02_pruebas_estadisticas.py` | `results/figures/figura_error_niveles_9.png` |
| Figura 12 | Diferencias de RMSE entre modelos | `src/02_pruebas_estadisticas.py` | `results/figures/figura_diferencias_rmse_corregidas.png` |
| Figura 13 | Resumen de SHAP | `src/03_modelo_final_shap_ablacion.py` | `results/figures/figura_shap_resumen.png` |
| Figura 14 | Importancia por bloque según SHAP | `src/03_modelo_final_shap_ablacion.py` | `results/figures/figura_shap_bloques.png` |
| Figura 15 | Dependencia SHAP | `src/03_modelo_final_shap_ablacion.py` | `results/figures/figura_shap_dependencia.png` |
| Figura 16 | SHAP en tres casos individuales | `src/03_modelo_final_shap_ablacion.py` | `results/figures/figura_shap_casos.png` |
| Figura 17 | SHAP y permutación | `src/03_modelo_final_shap_ablacion.py` | `results/figures/figura_shap_vs_permutacion.png` |
| Figura 18 | Tablero exploratorio en Power BI | Capturas de `dashboard/Tablero_Saber_Medellin.pbix` | `dashboard/Captura_tablero.png` y `dashboard/Captura_modelo.png` |
| Figura 19 | Diagrama de diferencia crítica de Nemenyi | `src/05_friedman_niveles_estabilidad.py` | `results/figures/figura_diferencia_critica.png` |
| Figura 20 | Puntajes de 5.° y 9.° frente a los cortes de nivel | `src/05_friedman_niveles_estabilidad.py` | `results/figures/figura_error_niveles_5_y_9.png` |

El paso 4 también dibuja `results/figures/figura_tablero_maqueta.png`, la maqueta con la que se diseñó el tablero. No aparece en el documento.

(*) Son las imágenes que el equipo publicó en la v0.2 y están idénticas en el documento. El código con el que se dibujaron no quedó guardado en los cuadernos; se indica dónde están los valores que muestran.

Los nombres de archivo de las imágenes del ACA 2 conservan la numeración de esa entrega. La Figura 9 del documento muestra los mismos valores que la imagen del repositorio, con otro estilo de ejes y títulos.

## 5. Entorno de ejecución y tiempos

| Componente | Ejecución de esta versión (2026-12-24) |
|---|---|
| Procesador | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 núcleos virtuales |
| Memoria RAM | 15,7 GB |
| Sistema operativo | Ubuntu 24.04 LTS, 64 bits (`Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39`) |
| Tarjeta gráfica | No se usó |
| Python | 3.13.18 |
| Disco y marca del equipo físico | No documentado: es una máquina virtual en la nube |

La ejecución original del 16/12/2026 se hizo en un equipo de iguales características (4 núcleos Intel Xeon a 2,30 GHz, 15 GB de RAM, Linux de 64 bits). El entorno de Colab del ACA 2 solo quedó documentado por sus librerías, en `docs/entorno_aca2/requirements_colab.txt`; su procesador, memoria y tiempos no están documentados.

**Tiempo de cada modelo**, en segundos por partición. En «optimizado» incluye la búsqueda con Optuna y el ajuste final.

| Modelo | Configuración | Ensayos por partición | 16/12/2026 | Esta versión | Suma de las 50 particiones |
|---|---|---:|---:|---:|---:|
| Línea base (media del grado) | sin hiperparámetros | — | 0,001 | 0,001 | 0,1 |
| Regresión lineal múltiple | sin hiperparámetros | — | 0,067 | 0,088 | 4,4 |
| Bosque aleatorio | por defecto | — | 0,266 | 0,345 | 17,3 |
| Bosque aleatorio | optimizado con Optuna | 25 | 21,864 | 29,240 | 1462,0 |
| LightGBM | por defecto | — | 0,021 | 0,026 | 1,3 |
| LightGBM | optimizado con Optuna | 40 | 4,520 | 5,756 | 287,8 |
| Red neuronal MLP | por defecto | — | 0,153 | 0,148 | 7,4 |
| Red neuronal MLP | optimizado con Optuna | 25 | 21,820 | 21,589 | 1079,5 |

El tiempo de la regresión lineal incluye la selección con Lasso, que se hace una vez por partición. Las particiones corren en paralelo en 4 procesos, por eso la suma es mayor que la duración real. Los datos están en `results/tables/tiempos_por_modelo.csv`.

**Duración de cada paso**

| Paso | 16/12/2026 | Esta versión |
|---|---:|---:|
| 1. Selección, entrenamiento y 4.500 ensayos de Optuna | 629,4 s | 730,3 s |
| 2. Pruebas estadísticas | No documentado | 1,6 s |
| 3. Paso completo | No documentado | 23,5 s |
| 3a. Ablación, 450 entrenamientos | 8,0 s | 9,7 s |
| 3b. Optuna (60 ensayos) y ajuste del modelo final | 8,9 s | 10,7 s |
| 4. Tablero | No documentado | 0,3 s |
| **Total de los pasos 1 a 4** | **Unos 11 minutos** | **12,6 minutos** |

El paso 5 se agregó el 29/12/2026. Se ejecutó en otra máquina virtual, de 2 núcleos, sobre los resultados ya guardados de los pasos 1 y 2, y tardó 15,1 s.

Cada paso guarda su duración y el equipo en `results/tiempos/`, y esos archivos cambian en cada ejecución. El registro de la ejecución original está en `docs/registros_ejecucion/`.

## 6. Versión

v1.0. Los cambios frente a la v0.2 están en `CHANGELOG.md`.

