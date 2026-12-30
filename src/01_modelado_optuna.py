"""ACA 3 · Paso 1. Selección de variables, entrenamiento y optimización anidada.

Para cada una de las 50 particiones (5 repeticiones x 10 particiones agrupadas
por colegio):
  1. Se construyen las variables con datos de entrenamiento (clase Caracteristicas).
  2. Se seleccionan variables con LassoCV dentro del entrenamiento.
  3. Se entrenan la línea base, la regresión lineal, el bosque aleatorio, LightGBM
     y la red MLP, primero con la configuración por defecto y luego con los
     hiperparámetros que encuentra Optuna con una validación interna agrupada.
  4. Se evalúa en la partición de prueba y se registra todo.

Salidas: results/experimentos/paso1_comparacion.csv, results/metricas_por_particion.csv,
results/optuna_trials.csv, results/tables/seleccion_lasso_por_particion.csv,
results/predicciones_oof.csv, results/tables/tiempos_por_modelo.csv y
results/tiempos/paso1.json. Al final reconstruye results/experiments.csv.

Prueba rápida: `python src/01_modelado_optuna.py 2` corre solo 2 particiones y
escribe en results/prueba_rapida/, sin tocar los resultados definitivos.
"""
import json
import os
import sys

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from comun import (EXP_PASO1, NOMBRES_MODELOS, RES, SEMILLA, TAB, Caracteristicas, Cronometro,
                   cargar_lenguaje, consolidar_experimentos, crear_modelo, guardar_csv, metricas,
                   particiones_repetidas, registrar_tiempo, seleccionar_lasso)

optuna.logging.set_verbosity(optuna.logging.ERROR)

N_TRIALS = {"rf": 25, "lgbm": 40, "mlp": 25}
ESPACIO = {  # se documenta en la Tabla del apartado 10.2
    "rf": {"n_estimators": ("int", 100, 600), "max_depth": ("int", 2, 20),
           "min_samples_leaf": ("int", 1, 20), "max_features": ("float", 0.2, 1.0)},
    "lgbm": {"n_estimators": ("int", 50, 600), "learning_rate": ("logfloat", 0.01, 0.3),
             "num_leaves": ("int", 4, 64), "min_child_samples": ("int", 5, 50),
             "subsample": ("float", 0.5, 1.0), "colsample_bytree": ("float", 0.3, 1.0),
             "reg_lambda": ("logfloat", 0.001, 10.0)},
    "mlp": {"n_capas": ("int", 1, 2), "neuronas": ("int", 8, 128),
            "alpha": ("logfloat", 1e-5, 1.0), "learning_rate_init": ("logfloat", 1e-4, 1e-2)},
}


def sugerir(trial, modelo):
    p = {}
    for nombre, (tipo, lo, hi) in ESPACIO[modelo].items():
        if tipo == "int":
            p[nombre] = trial.suggest_int(nombre, lo, hi)
        elif tipo == "float":
            p[nombre] = trial.suggest_float(nombre, lo, hi)
        else:
            p[nombre] = trial.suggest_float(nombre, lo, hi, log=True)
    return p


def a_params(modelo, p):
    p = dict(p)
    if modelo == "lgbm":
        p["subsample_freq"] = 1
    if modelo == "mlp":
        n, u = p.pop("n_capas"), p.pop("neuronas")
        p["capas"] = (u,) if n == 1 else (u, max(4, u // 2))
    return p


def optimizar(modelo, X, y, grupos, semilla, n_trials, inner_k=4):
    cv = list(GroupKFold(n_splits=inner_k, shuffle=True, random_state=semilla).split(X, y, grupos))

    def objetivo(trial):
        p = a_params(modelo, sugerir(trial, modelo))
        errores = []
        for tr, va in cv:
            m = crear_modelo(modelo, p).fit(X.iloc[tr], y[tr])
            errores.append(metricas(y[va], m.predict(X.iloc[va]))["RMSE"])
        return float(np.mean(errores))

    estudio = optuna.create_study(direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=semilla))
    estudio.optimize(objetivo, n_trials=n_trials)
    return estudio


def correr_particion(df, rep, k, tr, te, exp_id0):
    optuna.logging.set_verbosity(optuna.logging.ERROR)  # también en los procesos en paralelo
    filas, trials, sel_filas, preds = [], [], [], []
    dtr, dte = df.iloc[tr], df.iloc[te]
    with Cronometro() as c_sel:
        fe = Caracteristicas().fit(dtr)
        Xtr_all, Xte_all = fe.transform(dtr, entrenamiento=True), fe.transform(dte)
        ytr, yte, gtr = dtr["puntaje_promedio"].values, dte["puntaje_promedio"].values, dtr["codigo_dane"].values
        elegidas, alfa = seleccionar_lasso(Xtr_all, ytr, gtr)
    for v in Xtr_all.columns:
        sel_filas.append({"repeticion": rep, "particion": k, "variable": v, "seleccionada": int(v in elegidas), "alpha": alfa})
    Xtr, Xte = Xtr_all[elegidas], Xte_all[elegidas]
    semilla = SEMILLA + 100 * rep + k
    eid = exp_id0

    def registrar(modelo, config, params, pred, seg, extra=None):
        nonlocal eid
        eid += 1
        fila = {"id_experimento": f"E{eid:05d}", "modelo": NOMBRES_MODELOS[modelo], "clave_modelo": modelo,
                "configuracion": config, "hiperparametros": json.dumps(params, default=str),
                "repeticion": rep, "particion": k, "semilla": semilla,
                "n_entrenamiento": len(tr), "n_prueba": len(te),
                "n_variables": 1 if modelo == "base" else len(elegidas),
                "seleccion": "ninguna" if modelo == "base" else "Lasso", **metricas(yte, pred),
                "tiempo_s": round(seg, 3)}
        fila.update(extra or {})
        filas.append(fila)
        for idx, p_ in zip(dte.index, pred):
            preds.append({"repeticion": rep, "particion": k, "indice": idx, "modelo": modelo,
                          "configuracion": config, "prediccion": p_})

    # Línea base: media del grado en el entrenamiento
    with Cronometro() as c:
        medias = dtr.groupby("grado")["puntaje_promedio"].mean()
        pred = dte["grado"].map(medias).values
    registrar("base", "sin hiperparámetros", {}, pred, c.seg)
    # Regresión lineal múltiple (sin hiperparámetros que optimizar)
    with Cronometro() as c:
        m = crear_modelo("rlm").fit(Xtr, ytr)
        pred = m.predict(Xte)
    registrar("rlm", "sin hiperparámetros", {}, pred, c.seg + c_sel.seg)
    for modelo in ["rf", "lgbm", "mlp"]:
        with Cronometro() as c:
            m = crear_modelo(modelo).fit(Xtr, ytr)
            pred = m.predict(Xte)
        registrar(modelo, "por defecto", {}, pred, c.seg)
        with Cronometro() as c:
            est = optimizar(modelo, Xtr, ytr, gtr, semilla, N_TRIALS[modelo])
            p = a_params(modelo, est.best_params)
            m = crear_modelo(modelo, p).fit(Xtr, ytr)
            pred = m.predict(Xte)
        registrar(modelo, "optimizado con Optuna", {**est.best_params}, pred, c.seg,
                  {"ensayos_optuna": len(est.trials), "rmse_validacion_interna": est.best_value})
        for t in est.trials:
            trials.append({"repeticion": rep, "particion": k, "modelo": NOMBRES_MODELOS[modelo],
                           "ensayo": t.number, "rmse_validacion_interna": t.value, **t.params})
    return filas, trials, sel_filas, preds


def main():
    df = cargar_lenguaje()
    parts = particiones_repetidas(df)
    prueba = len(sys.argv) > 1
    res_dir, tab_dir, ruta_exp = RES, TAB, EXP_PASO1
    if prueba:
        parts = parts[: int(sys.argv[1])]
        res_dir = tab_dir = os.path.join(RES, "prueba_rapida")
        os.makedirs(res_dir, exist_ok=True)
        ruta_exp = os.path.join(res_dir, "paso1_comparacion.csv")
    with Cronometro() as total:
        res = Parallel(n_jobs=-1, verbose=5)(
            delayed(correr_particion)(df, rep, k, tr, te, i * 100) for i, (rep, k, tr, te) in enumerate(parts))
    exp, trials, sel, preds = (pd.concat([pd.DataFrame(r[j]) for r in res], ignore_index=True) for j in range(4))
    guardar_csv(exp, ruta_exp, index=False)
    guardar_csv(trials, f"{res_dir}/optuna_trials.csv", index=False)
    guardar_csv(sel, f"{tab_dir}/seleccion_lasso_por_particion.csv", index=False)
    guardar_csv(preds, f"{res_dir}/predicciones_oof.csv", index=False)
    # Métricas por partición: la configuración final de cada modelo
    fin = exp[(exp.configuracion != "por defecto")]
    mpp = fin[["repeticion", "particion", "modelo", "configuracion", "semilla", "n_entrenamiento",
               "n_prueba", "n_variables", "RMSE", "MAE", "R2"]]
    guardar_csv(mpp, f"{res_dir}/metricas_por_particion.csv", index=False)
    # Tiempo de cada modelo. En "optimizado con Optuna" incluye la búsqueda y el ajuste final.
    tiempos = (exp.groupby(["modelo", "configuracion"], sort=False)["tiempo_s"]
               .agg(entrenamientos="count", segundos_medio="mean", segundos_suma="sum").round(3))
    guardar_csv(tiempos, f"{tab_dir}/tiempos_por_modelo.csv")
    print(exp.groupby(["modelo", "configuracion"])[["RMSE", "MAE", "R2", "tiempo_s"]].mean().round(3).to_string())
    print(f"Tiempo total: {total.seg/60:.1f} min")
    if not prueba:
        consolidar_experimentos()
        registrar_tiempo(1, total.seg)


if __name__ == "__main__":
    main()
