#!/usr/bin/env bash
# Reproduce todos los resultados del ACA 3 en orden. Tiempo aproximado: 12 minutos con 4 núcleos.
set -e
cd "$(dirname "$0")"
python src/01_modelado_optuna.py               # validación 5x10, Lasso, Optuna anidado
python src/02_pruebas_estadisticas.py          # t corregida + Holm, IC corregidos, bootstrap por colegio
python src/03_modelo_final_shap_ablacion.py    # ablación, permutación, modelo final, SHAP
python src/04_tablero.py                       # tablas e indicadores del tablero
python src/05_friedman_niveles_estabilidad.py  # Friedman + Nemenyi, niveles, error por subgrupo, semillas
python src/verificar_repositorio.py            # revisión final
