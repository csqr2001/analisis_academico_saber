"""ACA 3 · Paso 3. Modelo final, SHAP, importancia por permutación y ablación.

1. Ablación por bloques con el mismo esquema de 50 particiones.
2. Importancia por permutación por bloques en las particiones de prueba.
3. Ajuste del modelo final con todos los datos (Optuna con validación agrupada).
4. Explicabilidad SHAP: global, dependencia y casos individuales.

Entradas: del paso 1, results/experimentos/paso1_comparacion.csv y
results/metricas_por_particion.csv; del paso 2, results/tables/mejor_modelo.json y
results/tables/predicciones_mejor_modelo.csv.
Los entrenamientos de este paso se guardan en
results/experimentos/paso3_ablacion_y_modelo_final.csv. El registro del paso 1 no se
modifica; results/experiments.csv se reconstruye con las dos partes.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from scipy import stats
from statsmodels.stats.multitest import multipletests

import importlib
paso1 = importlib.import_module("01_modelado_optuna")
from comun import (BLOQUES, CREADAS, EXP_PASO1, EXP_PASO3, FIG, MODELS, NOMBRES_MODELOS, RES, SEMILLA, TAB,
                   Caracteristicas, Cronometro, cargar_lenguaje, consolidar_experimentos, crear_modelo,
                   guardar_csv, metricas, particiones_repetidas, registrar_tiempo, requerir, seleccionar_lasso)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
PASTEL = ["#A7C7E7", "#F4C2C2", "#B5E3C9", "#FFE5B4", "#D7C4F0", "#C9E4DE"]
NOM_BLOQUE = {"grado": "Grado", "sector": "Sector", "comuna": "Comuna (incluye variables de contexto de la comuna)",
              "zona": "Zona", "oferta": "Oferta de 5.° y 9.°"}
rng = np.random.default_rng(SEMILLA)

INICIO = time.perf_counter()
df = cargar_lenguaje()
mejor = json.load(open(requerir(f"{TAB}/mejor_modelo.json", 2), encoding="utf-8"))["mejor_por_rango_medio"]
CLAVE = {v: k for k, v in NOMBRES_MODELOS.items()}[mejor]
exp = pd.read_csv(requerir(EXP_PASO1, 1))
OPT = CLAVE in ("rf", "lgbm", "mlp")
params_part = {}
if OPT:
    e = exp[(exp.clave_modelo == CLAVE) & (exp.configuracion == "optimizado con Optuna")]
    params_part = {(r.repeticion, r.particion): paso1.a_params(CLAVE, json.loads(r.hiperparametros)) for r in e.itertuples()}
print("Modelo final:", mejor)

VARIANTES = [
    ("Modelo completo", [], True, True),
    ("Sin zona", BLOQUES["zona"], True, True),
    ("Sin sector", BLOQUES["sector"], True, True),
    ("Sin comuna", BLOQUES["comuna"], True, True),
    ("Sin comuna ni zona", BLOQUES["comuna"] + BLOQUES["zona"], True, True),
    ("Sin grado", BLOQUES["grado"], True, True),
    ("Sin variables creadas", CREADAS, True, True),
    ("Sin selección Lasso", [], False, True),
]
if OPT:
    VARIANTES.append(("Sin optimización de hiperparámetros", [], True, False))


def ablacion_particion(rep, k, tr, te):
    dtr, dte = df.iloc[tr], df.iloc[te]
    fe = Caracteristicas().fit(dtr)
    Xtr_all, Xte_all = fe.transform(dtr, entrenamiento=True), fe.transform(dte)
    ytr, yte, gtr = dtr.puntaje_promedio.values, dte.puntaje_promedio.values, dtr.codigo_dane.values
    filas = []
    for nombre, excl, usa_sel, usa_opt in VARIANTES:
        with Cronometro() as c:
            if usa_sel:
                cols, _ = seleccionar_lasso(Xtr_all, ytr, gtr, excluir=excl)
            else:
                cols = [x for x in Xtr_all.columns if x not in excl]
            p = params_part.get((rep, k)) if (OPT and usa_opt) else None
            m = crear_modelo(CLAVE, dict(p) if p else None).fit(Xtr_all[cols], ytr)
            pred = m.predict(Xte_all[cols])
        filas.append({"variante": nombre, "repeticion": rep, "particion": k, "n_variables": len(cols),
                      **metricas(yte, pred), "tiempo_s": c.seg,
                      "hiperparametros": json.dumps(p or {}, default=str)})
    return filas


def permutacion_particion(rep, k, tr, te, n_rep=30):
    dtr, dte = df.iloc[tr], df.iloc[te]
    fe = Caracteristicas().fit(dtr)
    Xtr_all, Xte_all = fe.transform(dtr, entrenamiento=True), fe.transform(dte)
    ytr, yte, gtr = dtr.puntaje_promedio.values, dte.puntaje_promedio.values, dtr.codigo_dane.values
    cols, _ = seleccionar_lasso(Xtr_all, ytr, gtr)
    p = params_part.get((rep, k))
    m = crear_modelo(CLAVE, dict(p) if p else None).fit(Xtr_all[cols], ytr)
    base = metricas(yte, m.predict(Xte_all[cols]))["RMSE"]
    r = np.random.default_rng(SEMILLA + k)
    filas = []
    for b, vars_b in BLOQUES.items():
        presentes = [v for v in vars_b if v in cols]
        aumentos = []
        for _ in range(n_rep):
            Xp = Xte_all[cols].copy()
            if presentes:
                idx = r.permutation(len(Xp))
                Xp[presentes] = Xp[presentes].values[idx]  # se permuta el bloque completo a la vez
            aumentos.append(metricas(yte, m.predict(Xp))["RMSE"] - base)
        filas.append({"repeticion": rep, "particion": k, "bloque": b, "aumento_RMSE": float(np.mean(aumentos))})
    return filas


if __name__ == "__main__":
    parts = particiones_repetidas(df)
    # ---------------- 1. Ablación ----------------
    with Cronometro() as t_abl:
        res = Parallel(n_jobs=-1)(delayed(ablacion_particion)(rep, k, tr, te) for rep, k, tr, te in parts)
    abl = pd.DataFrame([f for r in res for f in r])
    abl.to_csv(f"{TAB}/ablacion_por_particion.csv", index=False)
    comp = abl[abl.variante == "Modelo completo"].set_index(["repeticion", "particion"])["RMSE"]
    # Nadeau-Bengio correction for repeated grouped cross-validation.
    met_part = pd.read_csv(requerir(f"{RES}/metricas_por_particion.csv", 1))
    ratio = float((met_part["n_prueba"] / met_part["n_entrenamiento"]).mean())
    N = len(comp)
    crit = stats.t.ppf(0.975, N - 1)
    filas = []
    for nombre, excl, usa_sel, usa_opt in VARIANTES:
        v = abl[abl.variante == nombre].set_index(["repeticion", "particion"])["RMSE"].reindex(comp.index)
        dif = v - comp
        sd_v = float(v.std(ddof=1))
        se_v = float(np.sqrt((1.0 / N + ratio) * sd_v**2))
        if nombre == "Modelo completo" or np.allclose(dif.values, 0):
            p, t_corr, dif_lo, dif_hi = (np.nan, np.nan, 0.0, 0.0) if nombre == "Modelo completo" else (1.0, 0.0, 0.0, 0.0)
        else:
            sd_d = float(dif.std(ddof=1))
            se_d = float(np.sqrt((1.0 / N + ratio) * sd_d**2))
            t_corr = float(dif.mean() / se_d) if se_d else 0.0
            p = float(2 * stats.t.sf(abs(t_corr), N - 1))
            dif_lo = float(dif.mean() - crit * se_d)
            dif_hi = float(dif.mean() + crit * se_d)
        filas.append({"variante": nombre,
                      "variables_excluidas": ", ".join(excl) if excl else ("ninguna (sin filtro Lasso)" if not usa_sel else
                                                                          ("ninguna (hiperparámetros por defecto)" if not usa_opt else "ninguna")),
                      "metrica": "RMSE", "RMSE_medio": v.mean(), "IC95_inf": v.mean() - crit * se_v,
                      "IC95_sup": v.mean() + crit * se_v, "R2_medio": abl[abl.variante == nombre].R2.mean(),
                      "diferencia_vs_completo": dif.mean(), "dif_IC95_inf": dif_lo, "dif_IC95_sup": dif_hi,
                      "particiones_que_empeora": int((dif > 0).sum()), "t_corregida": t_corr,
                      "p_sin_ajustar": p, "n_variables_medio": abl[abl.variante == nombre].n_variables.mean()})
    tabla = pd.DataFrame(filas)
    mask = tabla.p_sin_ajustar.notna()
    tabla.loc[mask, "p_holm"] = multipletests(tabla.loc[mask, "p_sin_ajustar"], method="holm")[1]
    tabla.to_csv(f"{TAB}/ablacion.csv", index=False)
    print(tabla.round(3).to_string())
    # Registro de los entrenamientos de la ablación
    reg = abl.copy()
    reg["id_experimento"] = [f"A{i+1:05d}" for i in range(len(reg))]
    reg["modelo"] = mejor; reg["clave_modelo"] = CLAVE
    reg["configuracion"] = "ablación: " + reg["variante"]
    reg["seleccion"] = np.where(reg.variante == "Sin selección Lasso", "ninguna", "Lasso")
    reg = reg.drop(columns=["variante"])

    # ---------------- 2. Importancia por permutación ----------------
    rep1 = [p for p in parts if p[0] == 1]
    res = Parallel(n_jobs=-1)(delayed(permutacion_particion)(rep, k, tr, te) for rep, k, tr, te in rep1)
    perm = pd.DataFrame([f for r in res for f in r])
    perm_res = perm.groupby("bloque")["aumento_RMSE"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    perm_res.to_csv(f"{TAB}/importancia_permutacion.csv")
    print(perm_res.round(3))

    # ---------------- 3. Modelo final con todos los datos ----------------
    fe = Caracteristicas().fit(df)
    X_all = fe.transform(df, entrenamiento=True)
    y, g = df.puntaje_promedio.values, df.codigo_dane.values
    cols, alfa = seleccionar_lasso(X_all, y, g)
    pd.DataFrame({"variable": X_all.columns, "seleccionada": [int(c in cols) for c in X_all.columns]}).to_csv(
        f"{TAB}/seleccion_lasso_modelo_final.csv", index=False)
    X = X_all[cols]
    final_params = {}
    with Cronometro() as c_fin:
        if OPT:
            est = paso1.optimizar(CLAVE, X, y, g, SEMILLA, 60, inner_k=5)
            final_params = est.best_params
            modelo = crear_modelo(CLAVE, paso1.a_params(CLAVE, final_params)).fit(X, y)
            pd.DataFrame([{"ensayo": t.number, "rmse_validacion": t.value, **t.params} for t in est.trials]).to_csv(
                f"{RES}/optuna_trials_modelo_final.csv", index=False)
            cv_final = est.best_value
        else:
            modelo = crear_modelo(CLAVE).fit(X, y)
            cv_final = np.nan
    ajuste = metricas(y, modelo.predict(X))
    import joblib, os
    os.makedirs(MODELS, exist_ok=True)
    joblib.dump({"caracteristicas": fe, "variables": cols, "modelo": modelo},
                f"{MODELS}/modelo_final_{CLAVE}.joblib")
    info = {"modelo": mejor, "clave": CLAVE, "alpha_lasso": alfa, "variables_seleccionadas": cols,
            "variables_descartadas": [c for c in X_all.columns if c not in cols],
            "hiperparametros": final_params, "rmse_validacion_interna_optuna": cv_final,
            "ajuste_en_entrenamiento": ajuste, "tiempo_s": c_fin.seg}
    json.dump(info, open(f"{TAB}/modelo_final.json", "w"), ensure_ascii=False, indent=2, default=float)
    print(json.dumps(info, ensure_ascii=False, default=float, indent=1))
    fila_final = pd.DataFrame([{"id_experimento": "F00001", "modelo": mejor, "clave_modelo": CLAVE,
                                "configuracion": "modelo final con todos los datos",
                                "hiperparametros": json.dumps(final_params), "repeticion": 0, "particion": 0,
                                "semilla": SEMILLA, "n_entrenamiento": len(y), "n_prueba": 0, "n_variables": len(cols),
                                "seleccion": "Lasso", "RMSE": ajuste["RMSE"], "MAE": ajuste["MAE"], "R2": ajuste["R2"],
                                "tiempo_s": c_fin.seg, "rmse_validacion_interna": cv_final}])
    guardar_csv(pd.concat([reg, fila_final], ignore_index=True), EXP_PASO3, index=False)
    consolidar_experimentos()

    # ---------------- 4. SHAP ----------------
    if CLAVE in ("rf", "lgbm"):
        explainer = shap.TreeExplainer(modelo)
        sv = explainer.shap_values(X)
        base_val = float(np.ravel(explainer.expected_value)[0])
    elif CLAVE == "rlm":
        explainer = shap.LinearExplainer(modelo, X)
        sv = explainer.shap_values(X); base_val = float(explainer.expected_value)
    else:
        fondo = shap.kmeans(X, 40)
        explainer = shap.KernelExplainer(modelo.predict, fondo)
        sv = explainer.shap_values(X, nsamples=300, silent=True); base_val = float(explainer.expected_value)
    sv = pd.DataFrame(sv, columns=cols, index=df.index)
    sv.to_csv(f"{TAB}/shap_valores.csv", index=False)
    pred = modelo.predict(X)
    print("Comprobación de aditividad (máx. diferencia):", float(np.max(np.abs(sv.sum(axis=1) + base_val - pred))))
    blo = pd.DataFrame({b: sv[[c for c in v if c in cols]].sum(axis=1) for b, v in BLOQUES.items()})
    imp_shap = blo.abs().mean().sort_values(ascending=False)
    imp_shap.rename("media_abs_SHAP").to_csv(f"{TAB}/shap_importancia_bloques.csv")
    sv.abs().mean().sort_values(ascending=False).rename("media_abs_SHAP").to_csv(f"{TAB}/shap_importancia_variables.csv")
    print(imp_shap.round(3))

    # Figura resumen (beeswarm de las variables del modelo)
    plt.figure()
    shap.summary_plot(sv.values, X, feature_names=cols, max_display=12, show=False, plot_size=(8, 5.5))
    plt.xlabel("Valor SHAP (puntos que suma o resta a la predicción)")
    cb = plt.gcf().axes[-1]
    cb.set_ylabel("Valor de la variable", fontsize=10)
    cb.set_yticks(cb.get_yticks()[[0, -1]] if len(cb.get_yticks()) > 1 else cb.get_yticks())
    cb.set_yticklabels(["Bajo", "Alto"])
    plt.tight_layout(); plt.savefig(f"{FIG}/figura_shap_resumen.png", dpi=300, bbox_inches="tight"); plt.close()
    # Figura de importancia global por bloque
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    s = imp_shap.sort_values()
    ax.barh([NOM_BLOQUE[i] for i in s.index], s.values, color=PASTEL[:len(s)][::-1], edgecolor="#555")
    for i, v in enumerate(s.values):
        ax.text(v + 0.2, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlabel("Media del valor SHAP absoluto (puntos)")
    fig.tight_layout(); fig.savefig(f"{FIG}/figura_shap_bloques.png", dpi=300); plt.close(fig)

    # Dependencia: tres bloques principales
    top3 = list(imp_shap.index[:3])
    etiquetas = {"grado": df.grado.map({5: "5.°", 9: "9.°"}),
                 "sector": df.sector_educativo.map({"oficial": "Oficial", "contratacion": "Contratación", "privado": "Privado"}),
                 "comuna": df.nombre_comuna, "zona": df.zona.str.capitalize(),
                 "oferta": df.ofrece_5_y_9.map({1: "Ofrece 5.° y 9.°", 0: "Un solo grado"})}
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 2.4, 1]} if "comuna" in top3[1:2] else None)
    for ax, b in zip(axs, top3):
        cat = etiquetas[b]
        orden = blo[b].groupby(cat).median().sort_values().index.tolist()
        datos = [blo[b][cat == c].values for c in orden]
        bp = ax.boxplot(datos, vert=True, patch_artist=True, widths=0.6, showfliers=False)
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(PASTEL[i % len(PASTEL)])
        for i, d in enumerate(datos):
            ax.scatter(np.full(len(d), i + 1) + rng.uniform(-0.15, 0.15, len(d)), d, s=6, color="#333", alpha=0.5)
        ax.set_xticks(range(1, len(orden) + 1), orden, rotation=90 if b == "comuna" else 0, fontsize=8 if b == "comuna" else 10)
        ax.axhline(0, color="grey", lw=0.8, ls="--")
        ax.set_title(NOM_BLOQUE[b].split(" (")[0]); ax.set_ylabel("Valor SHAP del bloque (puntos)")
    fig.tight_layout(); fig.savefig(f"{FIG}/figura_shap_dependencia.png", dpi=300); plt.close(fig)

    # Casos individuales: un colegio oficial típico, uno privado alto y el mayor error
    pr = pd.read_csv(requerir(f"{TAB}/predicciones_mejor_modelo.csv", 2))
    df["pred_final"] = pred
    df["residuo_oof"] = pr["residuo"].values
    of = df[(df.sector_educativo == "oficial") & (df.grado == 9)]
    caso1 = (of.pred_final - of.pred_final.median()).abs().idxmin()
    pv = df[(df.sector_educativo == "privado") & (df.grado == 5)]
    caso2 = pv.pred_final.idxmax()
    caso3 = df.residuo_oof.abs().idxmax()
    casos = []
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for ax, (etq, i) in zip(axs, [("Caso A", caso1), ("Caso B", caso2), ("Caso C", caso3)]):
        fila = df.loc[i]
        contrib = blo.loc[i].sort_values()
        colores = [PASTEL[1] if v < 0 else PASTEL[2] for v in contrib.values]
        ax.barh([NOM_BLOQUE[c].split(" (")[0] for c in contrib.index], contrib.values, color=colores, edgecolor="#555")
        for j, v in enumerate(contrib.values):
            ax.text(v + (0.6 if v >= 0 else -0.6), j, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(f"{etq}: {fila.sector_educativo.capitalize().replace('Contratacion','Contratación')}, {fila.grado}.°, {fila.nombre_comuna}\n"
                     f"base {base_val:.1f} → predicho {pred[df.index.get_loc(i)]:.1f}; observado {fila.puntaje_promedio:.0f}", fontsize=9.5)
        casos.append({"caso": etq, "codigo_dane": fila.codigo_dane,
                      "sector": fila.sector_educativo, "grado": int(fila.grado), "comuna": fila.nombre_comuna,
                      "zona": fila.zona, "observado": fila.puntaje_promedio, "valor_base": base_val,
                      "prediccion_modelo_final": float(pred[df.index.get_loc(i)]),
                      "prediccion_validacion_cruzada": float(pr.loc[i, "pred"]),
                      **{f"shap_{b}": float(blo.loc[i, b]) for b in BLOQUES}})
    axs[1].set_xlabel("Aporte a la predicción (puntos)")
    for ax in axs:
        ax.set_xlim(-22, 50)
    fig.tight_layout(); fig.savefig(f"{FIG}/figura_shap_casos.png", dpi=300); plt.close(fig)
    pd.DataFrame(casos).to_csv(f"{TAB}/shap_casos.csv", index=False)
    print(pd.DataFrame(casos).T)

    # Comparación SHAP y permutación
    comp = pd.DataFrame({"SHAP_media_abs": imp_shap, "permutacion_aumento_RMSE": perm_res["mean"]})
    comp["rango_SHAP"] = comp.SHAP_media_abs.rank(ascending=False)
    comp["rango_permutacion"] = comp.permutacion_aumento_RMSE.rank(ascending=False)
    comp.to_csv(f"{TAB}/shap_vs_permutacion.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, colm, t, colr in [(axs[0], "SHAP_media_abs", "SHAP: media del valor absoluto (puntos)", PASTEL[4]),
                              (axs[1], "permutacion_aumento_RMSE", "Permutación: aumento del RMSE (puntos)", PASTEL[3])]:
        s = comp[colm].sort_values()
        ax.barh([NOM_BLOQUE[i].split(" (")[0] for i in s.index], s.values, color=colr, edgecolor="#555")
        for j, v in enumerate(s.values):
            ax.text(max(v, 0) + 0.15, j, f"{v:.2f}", va="center", fontsize=9)
        ax.set_xlabel(t)
    fig.tight_layout(); fig.savefig(f"{FIG}/figura_shap_vs_permutacion.png", dpi=300); plt.close(fig)
    print(comp.round(3))
    registrar_tiempo(3, time.perf_counter() - INICIO, ablacion_s=t_abl.seg, optuna_y_modelo_final_s=c_fin.seg)
