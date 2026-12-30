"""ACA 3 · Paso 5. Friedman con post hoc de Nemenyi, error por subgrupo, niveles de 5.° y 9.° y estabilidad por semilla.

Se ejecuta después de los pasos 1 a 4. Usa sus archivos de results/ y no cambia ninguno de ellos.
Salidas en results/tables: friedman_nemenyi.csv, nemenyi_pares.csv, error_por_subgrupo.csv,
niveles_5_y_9.csv, verificacion_cortes.csv, estabilidad_semillas.csv
Figuras: figura_diferencia_critica.png, figura_error_niveles_5_y_9.png
"""
import importlib
import itertools
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.optimize import minimize_scalar

from comun import (FIG, NOMBRES_MODELOS, RES, SEMILLA, TAB, Caracteristicas, cargar_lenguaje, crear_modelo,
                   metricas, particiones_repetidas, registrar_tiempo, seleccionar_lasso)

INICIO = time.perf_counter()

paso1 = importlib.import_module("01_modelado_optuna")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
ORDEN = list(NOMBRES_MODELOS.values())
mpp = pd.read_csv(f"{RES}/metricas_por_particion.csv")
rmse = mpp.pivot(index=["repeticion", "particion"], columns="modelo", values="RMSE")[ORDEN]


# ---------------- 1. Friedman y Nemenyi ----------------
def friedman_nemenyi(M, etiqueta):
    n, k = M.shape
    chi2, p = stats.friedmanchisquare(*[M[c] for c in M])
    rangos = M.rank(axis=1).mean()
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    pares = []
    for a, b in itertools.combinations(M.columns, 2):
        d = abs(rangos[a] - rangos[b])
        z = d / np.sqrt(k * (k + 1) / (6 * n))
        pares.append({"analisis": etiqueta, "modelo_A": a, "modelo_B": b, "dif_rango": d,
                      "p_nemenyi": float(stats.studentized_range.sf(z * np.sqrt(2), k, np.inf)), "supera_DC": d > cd})
    fila = {"analisis": etiqueta, "bloques": n, "modelos": k, "chi2": chi2, "gl": k - 1, "p": p,
            "kendall_W": chi2 / (n * (k - 1)), "diferencia_critica": cd, **{f"rango_{c}": rangos[c] for c in M}}
    return fila, pares, rangos, cd


principal = friedman_nemenyi(rmse, "50 particiones (validación repetida)")
# Sensibilidad: solo 10 bloques por repetición, sin tratar las cinco repeticiones como réplicas nuevas
filas, pares = [principal[0]], list(principal[1])
for r in sorted(rmse.index.levels[0]):
    f, p_, _, _ = friedman_nemenyi(rmse.loc[r], f"Repetición {r} (10 particiones)")
    filas.append(f); pares += p_
pd.DataFrame(filas).to_csv(f"{TAB}/friedman_nemenyi.csv", index=False)
pares = pd.DataFrame(pares); pares.to_csv(f"{TAB}/nemenyi_pares.csv", index=False)
print(pd.DataFrame(filas).round(4).T.to_string()); print(pares.round(4).to_string())

_, _, rangos, cd = principal
s = rangos.sort_values()
fig, ax = plt.subplots(figsize=(8.5, 3.1))
ax.set_xlim(0.8, 5.2); ax.set_ylim(-3.6, 1.6); ax.axis("off")
ax.plot([1, 5], [0, 0], color="black", lw=1.2)
for t in range(1, 6):
    ax.plot([t, t], [0, 0.14], color="black", lw=1.2); ax.text(t, 0.24, str(t), ha="center", va="bottom")
ax.plot([1, 1 + cd], [1.05, 1.05], color="black", lw=2)
for x in (1, 1 + cd):
    ax.plot([x, x], [0.95, 1.15], color="black", lw=2)
ax.text(1 + cd + 0.08, 1.05, f"Diferencia crítica = {cd:.2f}".replace(".", ","), va="center")
izq = s.index[: (len(s) + 1) // 2]
for i, m in enumerate(s.index):
    y = -1.25 - 0.62 * (i if m in izq else len(s) - 1 - i)
    x = 0.95 if m in izq else 5.05
    ax.plot([s[m], s[m], x], [0, y, y], color="#444", lw=1)
    txt = f"{m.replace(' (media del grado)', '')} ({s[m]:.2f})".replace(".", ",")
    ax.text(x - 0.03 if m in izq else x + 0.03, y, txt, ha="right" if m in izq else "left", va="center")
grupos, v = [], s.values
for i in range(len(v)):
    j = max(k for k in range(len(v)) if v[k] - v[i] <= cd)
    if j > i and not any(a <= i and j <= b for a, b in grupos):
        grupos.append((i, j))
for g, (i, j) in enumerate(grupos):
    ax.plot([v[i] - 0.04, v[j] + 0.04], [-0.32 - 0.28 * g] * 2, color="#2F5D8C", lw=4, solid_capstyle="round")
fig.savefig(f"{FIG}/figura_diferencia_critica.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---------------- 2. Error por subgrupo ----------------
leng = cargar_lenguaje()
mejor = json.load(open(f"{TAB}/mejor_modelo.json"))["mejor_por_rango_medio"]
CLAVE = {v: k for k, v in NOMBRES_MODELOS.items()}[mejor]
oof = pd.read_csv(f"{RES}/predicciones_oof.csv")
o = oof[(oof.modelo == CLAVE) & (oof.configuracion != "por defecto")].groupby("indice")["prediccion"].mean()
leng["pred"] = o.reindex(leng.index).values
leng["res"] = leng.puntaje_promedio - leng.pred
leng["cuartil"] = pd.qcut(leng.puntaje_promedio, 4, labels=["Q1 (más bajo)", "Q2", "Q3", "Q4 (más alto)"]).astype(str)
sub = []
for col, nom in [("sector_educativo", "Sector"), ("grado", "Grado"), ("zona", "Zona"), ("cuartil", "Cuartil del puntaje"), ("nombre_comuna", "Comuna")]:
    for g, d in leng.groupby(col):
        sub.append({"grupo": nom, "categoria": g, "registros": len(d), "residuo_medio": d.res.mean(),
                    "RMSE": np.sqrt((d.res ** 2).mean()), "MAE": d.res.abs().mean()})
sub = pd.DataFrame(sub); sub.to_csv(f"{TAB}/error_por_subgrupo.csv", index=False); print(sub.round(2).to_string())

# ---------------- 3. Niveles de desempeño en 5.° y 9.° ----------------
# Inicio de los rangos mínimo, satisfactorio y avanzado en lenguaje.
# 5.°: Icfes (2017), Saber 5.° Guía de orientación, Tabla 8. 9.°: Icfes (2018), guía de interpretación.
CORTES = {5: [242, 319, 385], 9: [236, 316, 416]}
cols = ["nivel_insuficiente", "nivel_minimo", "nivel_satisfactorio", "nivel_avanzado"]
ver = []
for g, c in CORTES.items():
    d = leng[leng.grado == g]
    ac = d[cols].div(d[cols].sum(axis=1), axis=0).cumsum(axis=1).values
    for i, nom in enumerate(["mínimo", "satisfactorio", "avanzado"]):
        f = lambda x: ((stats.norm.cdf((x - d.puntaje_promedio) / d.desviacion) - ac[:, i]) ** 2).sum()
        ver.append({"grado": g, "inicio_del_rango": nom, "corte_oficial": c[i],
                    "corte_estimado_con_los_datos": minimize_scalar(f, bounds=(150, 480), method="bounded").x})
ver = pd.DataFrame(ver); ver.to_csv(f"{TAB}/verificacion_cortes.csv", index=False); print(ver.round(1).to_string())
R = rmse[mejor].mean(); niv = []
for g, c in CORTES.items():
    d = leng[leng.grado == g]
    ob, pr = np.searchsorted(c, d.puntaje_promedio, side="right"), np.searchsorted(c, d.pred, side="right")
    dist = np.abs(d.puntaje_promedio.values[:, None] - np.array(c)).min(axis=1)
    niv.append({"grado": g, "colegios": len(d), **{f"pct_{n}": (ob == i).mean() * 100 for i, n in enumerate(["insuficiente", "minimo", "satisfactorio", "avanzado"])},
                "n_rango_distinto": int((ob != pr).sum()), "pct_rango_distinto": (ob != pr).mean() * 100,
                "pct_a_menos_de_un_RMSE_de_un_corte": (dist < R).mean() * 100,
                "minimo_a_satisfactorio": int(((ob == 1) & (pr == 2)).sum()), "satisfactorio_a_minimo": int(((ob == 2) & (pr == 1)).sum()),
                "avanzado_a_satisfactorio": int(((ob == 3) & (pr == 2)).sum()), "satisfactorio_a_avanzado": int(((ob == 2) & (pr == 3)).sum()),
                "pct_si_siempre_el_rango_mas_comun": np.bincount(ob).max() / len(d) * 100})
niv = pd.DataFrame(niv); niv.to_csv(f"{TAB}/niveles_5_y_9.csv", index=False); print(niv.round(1).T.to_string())
fig, axs = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
for ax, (g, c) in zip(axs, CORTES.items()):
    d = leng[leng.grado == g].puntaje_promedio
    for x in c:
        ax.axvspan(x - R, x + R, color="#F4C2C2", alpha=.45, lw=0); ax.axvline(x, color="#444", ls="--", lw=1)
    ax.hist(d, bins=np.arange(230, 450, 6), color="#A7C7E7", edgecolor="#666", lw=.5)
    ax.set_xlim(210, 450); tope = ax.get_ylim()[1]; ax.set_ylim(0, tope * 1.22)
    for x, n in zip(c, ["mínimo", "satisfactorio", "avanzado"]):
        ax.text(x + 1.5, tope * 1.18, f"{n}\ndesde {x}", fontsize=8.5, va="top")
    ax.set_ylabel(f"Colegios de {g}.°")
axs[1].set_xlabel("Puntaje promedio del colegio en lenguaje")
fig.tight_layout(); fig.savefig(f"{FIG}/figura_error_niveles_5_y_9.png", dpi=300); plt.close(fig)

# ---------------- 4. Estabilidad frente a la semilla del modelo ----------------
exp = pd.read_csv(f"{RES}/experiments.csv")
e = exp[(exp.clave_modelo == CLAVE) & (exp.configuracion == "optimizado con Optuna")]
par = {(r.repeticion, r.particion): paso1.a_params(CLAVE, json.loads(r.hiperparametros)) for r in e.itertuples()}


def una(rep, k, tr, te):
    a, b = leng.iloc[tr], leng.iloc[te]
    fe = Caracteristicas().fit(a); Xa, Xb = fe.transform(a, entrenamiento=True), fe.transform(b)
    v, _ = seleccionar_lasso(Xa, a.puntaje_promedio.values, a.codigo_dane.values)
    return [{"semilla": s_, "repeticion": rep, "particion": k, **metricas(b.puntaje_promedio.values,
             crear_modelo(CLAVE, {**par[(rep, k)], "random_state": s_}).fit(Xa[v], a.puntaje_promedio.values).predict(Xb[v]))}
            for s_ in [42, 7, 123, 2024, 31, 99, 500, 1000, 2718, 3141]]


est = pd.DataFrame([f for r in Parallel(n_jobs=-1)(delayed(una)(*p) for p in particiones_repetidas(leng)) for f in r])
est = est.groupby("semilla")[["RMSE", "MAE", "R2"]].mean()
est["mejora_vs_base_%"] = 100 * (1 - est.RMSE / rmse[ORDEN[0]].mean())
est.to_csv(f"{TAB}/estabilidad_semillas.csv"); print(est.round(3).to_string())

registrar_tiempo(5, time.perf_counter() - INICIO)
