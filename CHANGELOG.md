# Historial de versiones

## v1.0 · ACA 3

**Correcciones**

- Paso 2: leía `results/experiments.csv`, que después del paso 3 también contiene 450 filas de ablación y el modelo final de LightGBM. Al filtrar por «distinto de por defecto», esas filas entraban en los cálculos de LightGBM y alteraban `antes_despues_optuna.csv` (R² y tiempo) e `hiperparametros_por_particion.csv` (medianas y cuartiles). Ahora cada paso escribe solo sus archivos: el paso 1 guarda `results/experimentos/paso1_comparacion.csv`, el paso 3 guarda `results/experimentos/paso3_ablacion_y_modelo_final.csv`, y `results/experiments.csv` se reconstruye completo con esas dos partes sin que ningún paso lo use como entrada.
- Las dos tablas afectadas se regeneraron y coinciden con las Tablas 22 y 23 del documento.
- Paso 1: la prueba rápida con pocas particiones escribe en `results/prueba_rapida/` y ya no reemplaza los resultados definitivos.
- `Objetivo2y3_Analisis_Saber59_Medellin.ipynb`: el archivo publicado en v0.2 había perdido los saltos de línea y cada celda quedaba en un solo renglón, sin resultados. Se restauraron los saltos y se ejecutó. En la celda [9] se fijó el orden de desempate de las diez particiones, que cambiaba según el procesador; con ello se recuperan exactamente las 210 filas de métricas publicadas en v0.2.
- `ACA3_Saber59_Medellin.ipynb`: ejecutado de principio a fin, con tablas y figuras visibles.
- `src/verificar_repositorio.py --paso2`: comparaba huellas SHA256 de todos los resultados y fallaba en equipos donde el paso 2 produce los mismos valores con otro último decimal u otra tipografía. Ahora exige igualdad byte a byte solo en los archivos ajenos al paso 2, compara sus tablas por valor y sus figuras por los datos dibujados, que el paso 2 guarda dentro de cada PNG.

**Agregados**

- Carpeta `src/` con los cinco pasos del ACA 3, ficha del modelo, tiempos por modelo, equipo de ejecución y `src/verificar_repositorio.py`.
- Paso 5, `src/05_friedman_niveles_estabilidad.py`: prueba de Friedman con post hoc de Nemenyi y diagrama de diferencia crítica, niveles de 5.° y 9.°, error por subgrupo y estabilidad por semilla. No modifica los resultados de los demás pasos.
- Tablero interactivo de siete páginas en `dashboard/Tablero_Saber_Medellin.pbix`, con su guía, el código de construcción y la verificación de 123 cifras.
- `LICENSE` nombra a los cuatro integrantes del equipo.
- Decisiones 15 a 21 en la bitácora.

**Archivos que cambiaron de lugar frente a v0.2**

| Ruta en v0.2 | Ruta en v1.0 |
|---|---|
| `models/bitacora_decisiones.md` | `docs/bitacora_decisiones.md` |
| `models/diccionario_datos.csv` | `docs/diccionario_datos.csv` |
| `models/registro_etl.csv` | `docs/registro_etl.csv` |
| `requirements.txt` (entorno de Colab) | `docs/entorno_aca2/requirements_colab.txt` |
| `results/figures/figura*.png` (8 imágenes) | `results/aca2/figures/` |
| `results/tables/metricas_por_particion.csv` | `results/aca2/tables/metricas_por_particion.csv` |

Las ocho imágenes de v0.2 pueden conservarse también en `results/figures/`; son iguales a las de `results/aca2/figures/`.

**Retirados**: el documento Word, que se entrega aparte, y la copia repetida de `metricas_por_particion.csv` en `results/tables/`.

## v0.2 · ACA 2

Caracterización de los patrones y evaluación de su solidez (objetivos específicos 2 y 3).

## v0.1 · ACA 2

Integración y limpieza de los datos (objetivo específico 1).
