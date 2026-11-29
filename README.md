# Proyecto 2 · Desempeño en Saber 5.° y 9.° · Medellín 2017

Especialización en Analítica de Datos (CUN). Análisis del desempeño académico en lenguaje y matemáticas de los colegios de Medellín con los resultados de las pruebas Saber 2017, siguiendo CRISP-DM.

## Estructura
- `data/raw/`: base original descargada de datos abiertos.
- `data/processed/`: base limpia que sale del ETL.
- `notebooks/01_ETL_Saber59_Medellin.ipynb`: ingesta, limpieza, conteos, análisis univariado y revisión de fuga de información.
- `notebooks/02_Analisis_Obj2y3_Saber59_Medellin.ipynb`: comparación entre grupos, análisis multivariado, modelos, validación cruzada e intervalos de confianza.
- `docs/`: diccionario de datos, registro del ETL y bitácora de decisiones.
- `results/tables/`: métricas de cada modelo en cada partición de la validación cruzada.
- `reports/figuras/`: figuras del informe.

## Cómo ejecutar
1. Abrir los cuadernos en Google Colab o Jupyter, en orden.
2. Correr todas las celdas. El cuaderno 01 busca la base en `data/raw/` y el 02 en `data/processed/`.
3. La semilla está fijada en 42, así que los resultados se repiten en cualquier equipo.

## Versión
v0.2 · Caracterización de los patrones y evaluación de su solidez (objetivos específicos 2 y 3).

## Fuente y uso
Resultados de las pruebas Saber 3.°, 5.° y 9.° del ICFES para los colegios de Medellín, publicados por la Alcaldía de Medellín en su portal de datos abiertos Medata.

- Página del conjunto de datos: https://medata.app.medellin.gov.co/dataset/1-011-08-000080
- Archivo descargado el 13 de noviembre de 2026.
- Licencia: la página muestra Atribución 4.0 Internacional (CC BY 4.0) y los metadatos del portal registran Atribución-CompartirIgual 4.0 (CC BY-SA 4.0). En los dos casos el uso es libre citando la fuente.

Los datos están agregados por colegio, grado y área. No contienen información personal de estudiantes.

La base nacional de Saber 3.°, 5.° y 9.° ya no está disponible en el Portal Nacional de Datos Abiertos: sus direcciones de descarga responden con error y el catálogo no devuelve resultados. El ICFES trasladó esos microdatos al repositorio DataIcfes, que exige registro previo.
