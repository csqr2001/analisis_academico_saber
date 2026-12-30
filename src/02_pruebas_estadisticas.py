"""ACA 3 · Paso 2. Comparación estadística de modelos e intervalos de confianza.

Entradas (todas del paso 1): results/metricas_por_particion.csv,
results/experimentos/paso1_comparacion.csv, results/predicciones_oof.csv y
results/tables/seleccion_lasso_por_particion.csv. No lee nada del paso 3, así que
da lo mismo ejecutarlo antes o después de él.

Con las 50 particiones hace:
  * Comparaciones pareadas con prueba t corregida para validación repetida (Nadeau-Bengio) y ajuste de Holm.
  * Intervalos de confianza del 95 % con error estándar corregido para validación repetida.
  * Intervalos de brechas descriptivas mediante bootstrap por colegio.
  * Comparación antes y después de Optuna.
  * Resumen de la selección de variables con Lasso.
  * Traducción del error a los niveles de desempeño de 9.° (cortes oficiales del Icfes).
"""
import itertools
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from comun import (EXP_PASO1, FIG, NOMBRES_MODELOS, RES, SEMILLA, TAB, cargar_lenguaje, registrar_tiempo,
                   requerir)

INICIO = time.perf_counter()

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
PASTEL = ["#A7C7E7", "#F4C2C2", "#B5E3C9", "#FFE5B4", "#D7C4F0", "#C9E4DE"]
ORDEN = [NOMBRES_MODELOS[k] for k in ["base", "rlm", "rf", "lgbm", "mlp"]]
rng = np.random.default_rng(SEMILLA)

def guardar_figura(fig, nombre):
    """Guarda la figura y, dentro del PNG, los datos leídos de los trazos ya dibujados.

    Con ellos src/verificar_repositorio.py comprueba qué representa la imagen aunque la tipografía
    o el suavizado cambien de un equipo a otro.
    """
    trazos = []
    for ax in fig.axes:
        for ln in ax.lines:
            trazos.append(["linea", np.asarray(ln.get_xydata(), float).tolist()])
        for col in ax.collections:
            if len(col.get_offsets()) > 1:
                trazos.append(["puntos", np.asarray(col.get_offsets(), float).tolist()])
            else:
                trazos.append(["barras_error", [np.asarray(r.vertices, float).tolist() for r in col.get_paths()]])
        for r in ax.patches:
            trazos.append(["rectangulo", [float(v) for v in (r.get_x(), r.get_y(), r.get_width(), r.get_height())]])
    fig.savefig(f"{FIG}/{nombre}", dpi=300, metadata={"DatosDibujados": json.dumps(trazos)})
    plt.close(fig)


mpp = pd.read_csv(requerir(f"{RES}/metricas_por_particion.csv", 1))
# Solo los 400 entrenamientos de la comparación. Antes se leía experiments.csv, que después del
# paso 3 también trae 450 filas de ablación y el modelo final de LightGBM: esas filas entraban en
# antes_despues_optuna.csv y en hiperparametros_por_particion.csv.
exp = pd.read_csv(requerir(EXP_PASO1, 1))
CONFIGURACIONES = {"sin hiperparámetros", "por defecto", "optimizado con Optuna"}
if set(exp.configuracion) != CONFIGURACIONES or exp.duplicated(["repeticion", "particion", "clave_modelo", "configuracion"]).any():
    raise ValueError("El registro del paso 1 tiene filas ajenas o repetidas; vuelva a ejecutar el paso 1.")
mpp["bloque"] = mpp["repeticion"].astype(str) + "-" + mpp["particion"].astype(str)
rmse = mpp.pivot(index="bloque", columns="modelo", values="RMSE")[ORDEN]
N, k = rmse.shape
if N != 50 or k != 5:
    raise ValueError(f"Se esperaban 50 particiones y 5 modelos; se encontraron {N} y {k}.")
ratio = float((mpp["n_prueba"] / mpp["n_entrenamiento"]).mean())

def t_corregida(x, alpha=0.05):
    """Prueba t corregida de Nadeau-Bengio para validación cruzada repetida."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    media = float(x.mean())
    se = float(np.sqrt((1.0 / len(x) + ratio) * np.var(x, ddof=1)))
    gl = len(x) - 1
    crit = float(stats.t.ppf(1 - alpha / 2, gl))
    t = media / se if se else 0.0
    p = float(2 * stats.t.sf(abs(t), gl)) if se else 1.0
    return media, se, float(t), gl, p, media - crit * se, media + crit * se

# ---------------- Resumen descriptivo de los modelos ----------------
resumen = mpp.groupby("modelo")[["RMSE", "MAE", "R2"]].agg(["mean", "std"]).reindex(ORDEN)
resumen.columns = [f"{a}_{b}" for a, b in resumen.columns]
rangos = rmse.rank(axis=1, method="average")
resumen["rango_medio"] = rangos.mean().reindex(ORDEN)
base = rmse[ORDEN[0]]
resumen["mejora_vs_base_%"] = [(base.mean() - rmse[m].mean()) / base.mean() * 100 for m in ORDEN]
resumen["particiones_que_gana_a_base"] = [int((rmse[m] < base).sum()) for m in ORDEN]
resumen.round(4).to_csv(f"{TAB}/resumen_modelos.csv")
print(resumen.round(3))

# ---------------- Comparaciones pareadas corregidas + Holm ----------------
filas = []
for a, b in itertools.combinations(ORDEN, 2):
    z = t_corregida((rmse[a] - rmse[b]).values)
    filas.append({"modelo_A": a, "modelo_B": b, "dif_media_RMSE_A_menos_B": z[0],
                  "t_corregida": z[2], "gl": z[3], "p_sin_ajustar": z[4],
                  "IC95_inf": z[5], "IC95_sup": z[6]})
comparaciones = pd.DataFrame(filas)
comparaciones["p_holm"] = multipletests(comparaciones["p_sin_ajustar"], method="holm")[1]
comparaciones["significativa_holm"] = comparaciones["p_holm"] < 0.05
comparaciones.to_csv(f"{TAB}/comparaciones_t_corregida_holm.csv", index=False)
print(comparaciones.round(4))

# Figura de diferencias pareadas con intervalos corregidos.
fig, ax = plt.subplots(figsize=(9, 5.2))
y = np.arange(len(comparaciones))
ax.axvline(0, color="#555", lw=1, ls="--")
for i, row in comparaciones.iterrows():
    ax.errorbar(row.dif_media_RMSE_A_menos_B, i,
        xerr=[[row.dif_media_RMSE_A_menos_B-row.IC95_inf], [row.IC95_sup-row.dif_media_RMSE_A_menos_B]],
        fmt="o", color=PASTEL[i % len(PASTEL)], ecolor="#444", capsize=3, markersize=5)
ax.set_yticks(y, [f"{r.modelo_A.replace(' (media del grado)','')} – {r.modelo_B.replace(' (media del grado)','')}" for _, r in comparaciones.iterrows()], fontsize=8)
ax.invert_yaxis(); ax.set_xlabel("Diferencia media de RMSE (A − B), puntos")
ax.set_title("Comparaciones pareadas con corrección para validación repetida")
ax.grid(axis="x", alpha=.2); fig.tight_layout()
guardar_figura(fig, "figura_diferencias_rmse_corregidas.png")

# ---------------- IC 95 % con error estándar corregido ----------------
filas = []
for m in ORDEN:
    sub = mpp[mpp.modelo == m].sort_values(["repeticion", "particion"])
    for met in ["RMSE", "MAE", "R2"]:
        z = t_corregida(sub[met].values)
        filas.append({"modelo": m, "metrica": met, "estimado": z[0], "IC95_inf": z[5], "IC95_sup": z[6],
                      "error_estandar_corregido": z[1], "gl": z[3], "ratio_prueba_entrenamiento": ratio})
mejor = resumen.drop(index=ORDEN[0])["rango_medio"].idxmin()
for ref in [ORDEN[0], NOMBRES_MODELOS["rlm"]]:
    if ref == mejor:
        continue
    z = t_corregida((rmse[mejor] - rmse[ref]).values)
    filas.append({"modelo": f"{mejor} menos {ref}", "metrica": "Diferencia de RMSE", "estimado": z[0],
                  "IC95_inf": z[5], "IC95_sup": z[6], "error_estandar_corregido": z[1], "gl": z[3],
                  "ratio_prueba_entrenamiento": ratio})
ic = pd.DataFrame(filas)
ic.to_csv(f"{TAB}/ic95_corregidos_validacion_repetida.csv", index=False)
with open(f"{TAB}/mejor_modelo.json", "w") as f:
    json.dump({"mejor_por_rango_medio": mejor}, f, ensure_ascii=False)
print(ic.round(3))

# Figura: RMSE por modelo con IC 95 % corregidos.
fig, ax = plt.subplots(figsize=(8, 4))
sub = ic[(ic.metrica == "RMSE") & ic.modelo.isin(ORDEN)].set_index("modelo").reindex(ORDEN)
for i, m in enumerate(ORDEN):
    vals = rmse[m].values
    ax.scatter(np.full(len(vals), i) + rng.uniform(-0.12, 0.12, len(vals)), vals, s=10, color=PASTEL[i],
               edgecolor="#666", lw=0.3, zorder=2)
    ax.errorbar(i, sub.loc[m, "estimado"], yerr=[[sub.loc[m, "estimado"]-sub.loc[m, "IC95_inf"]],
                [sub.loc[m, "IC95_sup"]-sub.loc[m, "estimado"]]], fmt="D", color="black", capsize=6, zorder=3)
ax.set_xticks(range(len(ORDEN)), [o.replace(" (media del grado)", "\n(media del grado)").replace("Regresión lineal múltiple", "Regresión lineal\nmúltiple") for o in ORDEN], fontsize=9)
ax.set_ylabel("RMSE (puntos de la escala Saber)")
fig.tight_layout(); guardar_figura(fig, "figura_rmse_ic95.png")

# ---------------- IC 95 % de las brechas con bootstrap por colegio ----------------
# Se remuestrean colegios completos con reemplazo dentro de cada grupo (20.000 remuestras, semilla del
# proyecto). Cada colegio aporta su promedio en lenguaje, de modo que sus registros nunca se separan.
B_BOOT = 20000
rng_boot = np.random.default_rng(SEMILLA)
leng_b = cargar_lenguaje()
prom_col = leng_b.groupby("codigo_dane").agg(puntaje=("puntaje_promedio", "mean"), zona=("zona", "first"),
                                             sector=("sector_educativo", "first"))
def medias_colegio(df):
    return df.groupby("codigo_dane")["puntaje_promedio"].mean().values
grupos_brecha = []
for g in [5, 9]:
    s = leng_b[leng_b.grado == g]
    grupos_brecha.append((f"{g}.°: privado frente a oficial", medias_colegio(s[s.sector_educativo == "privado"]),
                          medias_colegio(s[s.sector_educativo == "oficial"])))
grupos_brecha.append(("Urbana frente a rural, todos los colegios", prom_col[prom_col.zona == "urbana"].puntaje.values,
                      prom_col[prom_col.zona == "rural"].puntaje.values))
ofi = prom_col[prom_col.sector == "oficial"]
grupos_brecha.append(("Urbana frente a rural, solo oficiales", ofi[ofi.zona == "urbana"].puntaje.values,
                      ofi[ofi.zona == "rural"].puntaje.values))
filas = []
for nombre, a, b in grupos_brecha:
    dif = np.array([rng_boot.choice(a, len(a)).mean() - rng_boot.choice(b, len(b)).mean() for _ in range(B_BOOT)])
    li, ls = np.percentile(dif, [2.5, 97.5])
    filas.append({"brecha": nombre, "diferencia_puntos": a.mean() - b.mean(), "IC95_inf": li, "IC95_sup": ls,
                  "colegios_grupo_A": len(a), "colegios_grupo_B": len(b), "remuestras": B_BOOT})
brechas = pd.DataFrame(filas)
brechas.to_csv(f"{TAB}/ic95_brechas_bootstrap_colegio.csv", index=False)
print(brechas.round(2))

# ---------------- Antes y después de Optuna ----------------
ant = exp[exp.clave_modelo.isin(["rf", "lgbm", "mlp"])]
tab = ant.pivot_table(index=["repeticion", "particion"], columns=["modelo", "configuracion"], values="RMSE")
filas = []
for m in ["rf", "lgbm", "mlp"]:
    n = NOMBRES_MODELOS[m]
    a, d = tab[(n, "por defecto")], tab[(n, "optimizado con Optuna")]
    z = t_corregida((d - a).values)
    filas.append({"modelo": n, "RMSE_por_defecto": a.mean(), "RMSE_optimizado": d.mean(),
                  "diferencia": d.mean() - a.mean(), "particiones_que_mejora": int((d < a).sum()),
                  "t_corregida": z[2], "p_sin_ajustar": z[4], "IC95_inf": z[5], "IC95_sup": z[6],
                  "R2_por_defecto": ant[(ant.modelo == n) & (ant.configuracion == "por defecto")].R2.mean(),
                  "R2_optimizado": ant[(ant.modelo == n) & (ant.configuracion == "optimizado con Optuna")].R2.mean(),
                  "tiempo_medio_optuna_s": ant[(ant.modelo == n) & (ant.configuracion == "optimizado con Optuna")].tiempo_s.mean()})
antes_despues = pd.DataFrame(filas)
antes_despues["p_holm"] = multipletests(antes_despues["p_sin_ajustar"], method="holm")[1]
antes_despues.to_csv(f"{TAB}/antes_despues_optuna.csv", index=False)
print(antes_despues.round(3))

# Hiperparámetros elegidos en las 50 particiones
filas = []
for m in ["rf", "lgbm", "mlp"]:
    hp = pd.DataFrame([json.loads(s) for s in ant[(ant.clave_modelo == m) & (ant.configuracion == "optimizado con Optuna")].hiperparametros])
    for c in hp.columns:
        filas.append({"modelo": NOMBRES_MODELOS[m], "hiperparametro": c, "mediana_50_particiones": hp[c].median(),
                      "p25": hp[c].quantile(.25), "p75": hp[c].quantile(.75)})
pd.DataFrame(filas).to_csv(f"{TAB}/hiperparametros_por_particion.csv", index=False)

# ---------------- Selección de variables con Lasso ----------------
sel = pd.read_csv(requerir(f"{TAB}/seleccion_lasso_por_particion.csv", 1))
frec = sel.groupby("variable")["seleccionada"].mean().sort_values(ascending=False)
frec.rename("frecuencia_seleccion").to_csv(f"{TAB}/seleccion_lasso_frecuencia.csv")
nvars = sel.groupby(["repeticion", "particion"])["seleccionada"].sum()
print("Variables seleccionadas por partición: media", nvars.mean(), "min", nvars.min(), "max", nvars.max())
print(frec)

# ---------------- Traducción del error a niveles de desempeño ----------------
leng = cargar_lenguaje()
oof = pd.read_csv(requerir(f"{RES}/predicciones_oof.csv", 1))
CLAVE = {v: k for k, v in NOMBRES_MODELOS.items()}[mejor]
o = oof[(oof.modelo == CLAVE) & (oof.configuracion != "por defecto")]  # el registro oof es solo del paso 1
o = o.groupby("indice")["prediccion"].mean()  # promedio de las 5 repeticiones
leng["pred"] = o.reindex(leng.index).values
leng["residuo"] = leng["puntaje_promedio"] - leng["pred"]
cortes9 = [100, 236, 316, 416, 501]  # Icfes (2018), guía de interpretación Saber 9.°, lenguaje
etiquetas = ["Insuficiente", "Mínimo", "Satisfactorio", "Avanzado"]
n9 = leng[leng.grado == 9].copy()
n9["banda_obs"] = pd.cut(n9.puntaje_promedio, cortes9, right=False, labels=etiquetas)
n9["banda_pred"] = pd.cut(n9.pred, cortes9, right=False, labels=etiquetas)
rmse_mejor = resumen.loc[mejor, "RMSE_mean"]
q90, q95 = np.quantile(np.abs(leng.residuo), [0.90, 0.95])
dist_corte = np.min(np.abs(n9.puntaje_promedio.values[:, None] - np.array([236, 316, 416])[None, :]), axis=1)
res_niv = {
    "modelo": mejor, "RMSE_medio_50_particiones": rmse_mejor,
    "MAE_oof": np.abs(leng.residuo).mean(), "residuo_medio_oof": leng.residuo.mean(),
    "pct_abs_residuo_menor_25": (np.abs(leng.residuo) < 25).mean() * 100,
    "cuantil90_abs_residuo": q90, "cuantil95_abs_residuo": q95,
    "DE_entre_colegios_lenguaje_5": leng[leng.grado == 5].puntaje_promedio.std(),
    "DE_entre_colegios_lenguaje_9": leng[leng.grado == 9].puntaje_promedio.std(),
    "n_colegios_9": len(n9),
    "pct_9_obs_en_minimo": (n9.banda_obs == "Mínimo").mean() * 100,
    "pct_9_obs_en_satisfactorio": (n9.banda_obs == "Satisfactorio").mean() * 100,
    "pct_9_obs_en_avanzado": (n9.banda_obs == "Avanzado").mean() * 100,
    "pct_9_obs_en_insuficiente": (n9.banda_obs == "Insuficiente").mean() * 100,
    "pct_9_banda_pred_distinta": (n9.banda_obs != n9.banda_pred).mean() * 100,
    "n_9_banda_pred_distinta": int((n9.banda_obs != n9.banda_pred).sum()),
    "pct_9_a_menos_de_RMSE_de_un_corte": (dist_corte < rmse_mejor).mean() * 100,
    "pct_9_intervalo90_cruza_corte": (dist_corte < q90).mean() * 100,
    "mediana_9": n9.puntaje_promedio.median(),
}
pd.Series(res_niv).to_csv(f"{TAB}/error_y_niveles.csv", header=["valor"])
pd.crosstab(n9.banda_obs, n9.banda_pred, dropna=False).to_csv(f"{TAB}/matriz_bandas_9.csv")
print(pd.Series(res_niv))
print(pd.crosstab(n9.banda_obs, n9.banda_pred))
leng[["codigo_dane", "establecimiento_educativo", "grado", "sector_educativo", "nombre_comuna", "zona",
      "puntaje_promedio", "pred", "residuo"]].to_csv(f"{TAB}/predicciones_mejor_modelo.csv", index=False)

# Figura: distribución de los puntajes de 9.° frente a los cortes y el margen de error
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.hist(n9.puntaje_promedio, bins=range(230, 445, 5), color=PASTEL[0], edgecolor="white")
for c, t in zip([236, 316, 416], ["Mínimo", "Satisfactorio", "Avanzado"]):
    ax.axvspan(c - rmse_mejor, c + rmse_mejor, color=PASTEL[1], alpha=0.45, lw=0)
    ax.axvline(c, color="#8B0000", ls="--", lw=1)
    ax.text(c + 1, ax.get_ylim()[1] * 0.92, f"Inicio de\n{t} ({c})", fontsize=8.5)
ax.set_xlabel("Puntaje promedio del colegio en lenguaje, 9.°"); ax.set_ylabel("Número de colegios")
fig.tight_layout(); guardar_figura(fig, "figura_error_niveles_9.png")
print("Paso 2 terminado. Mejor modelo por rango medio:", mejor)
registrar_tiempo(2, time.perf_counter() - INICIO)
