"""ACA 3 · Paso 4. Indicadores y maqueta del tablero exploratorio.

Calcula los indicadores del apartado 11.3, deja las tablas listas para cargarlas
en Power BI (results/tablero/) y dibuja una maqueta del tablero con datos reales.

Entradas: la base limpia, results/tables/predicciones_mejor_modelo.csv (paso 2) y
results/tables/shap_importancia_bloques.csv (paso 3).
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from comun import FIG, RES, RUTA_DATOS, TAB, registrar_tiempo, requerir

INICIO = time.perf_counter()

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 9})
OUT = os.path.join(RES, "tablero"); os.makedirs(OUT, exist_ok=True)
PASTEL = ["#A7C7E7", "#F4C2C2", "#B5E3C9", "#FFE5B4", "#D7C4F0", "#C9E4DE"]

df = pd.read_csv(RUTA_DATOS)
pred = pd.read_csv(requerir(f"{TAB}/predicciones_mejor_modelo.csv", 2))

# Indicadores por grado, área, sector y zona
ind = (df.groupby(["grado", "area", "sector_educativo", "zona"])
         .agg(colegios=("codigo_dane", "nunique"), puntaje_medio=("puntaje_promedio", "mean"),
              pct_bajo=("pct_bajo", "mean"), pct_alto=("pct_alto", "mean")).round(2).reset_index())
ind.to_csv(f"{OUT}/indicadores_grupo.csv", index=False)
df.to_csv(f"{OUT}/hechos_colegio_grado_area.csv", index=False)
pred.to_csv(f"{OUT}/observado_vs_predicho_lenguaje.csv", index=False)

kpi = {}
for g in [5, 9]:
    for a in ["lenguaje", "matematicas"]:
        s = df[(df.grado == g) & (df.area == a)]
        kpi[f"puntaje_{a}_{g}"] = s.puntaje_promedio.mean()
        kpi[f"pct_bajo_{a}_{g}"] = s.pct_bajo.mean()
    s = df[(df.grado == g) & (df.area == "lenguaje")]
    kpi[f"brecha_priv_of_leng_{g}"] = (s[s.sector_educativo == "privado"].puntaje_promedio.mean()
                                      - s[s.sector_educativo == "oficial"].puntaje_promedio.mean())
kpi["pct_pred_dentro_25"] = (pred.residuo.abs() < 25).mean() * 100
pd.Series(kpi).round(2).to_csv(f"{OUT}/kpi.csv", header=["valor"])
print(pd.Series(kpi).round(2))

# ----------------- Maqueta del tablero -----------------
fig = plt.figure(figsize=(13, 7.6))
fig.patch.set_facecolor("white")
ax0 = fig.add_axes([0, 0, 1, 1]); ax0.axis("off")
ax0.add_patch(FancyBboxPatch((0.01, 0.92), 0.98, 0.065, boxstyle="round,pad=0.003", fc="#E8EEF6", ec="#9AA9BC"))
ax0.text(0.02, 0.952, "Desempeño en Saber 5.° y 9.° · Medellín 2017 · Tablero exploratorio", fontsize=13, weight="bold", va="center")
ax0.text(0.98, 0.952, "Fuente: Icfes, publicado en Medata. Resultados agregados por colegio.", fontsize=8.5, va="center", ha="right")
# Filtros
ax0.add_patch(FancyBboxPatch((0.01, 0.03), 0.13, 0.87, boxstyle="round,pad=0.003", fc="#F7F7F7", ec="#BBBBBB"))
ax0.text(0.075, 0.875, "Filtros", ha="center", weight="bold", fontsize=11)
filtros = ["Grado: 5.° | 9.°", "Área: lenguaje | matemáticas", "Sector: oficial | privado |\ncontratación",
           "Zona: urbana | rural", "Comuna o corregimiento\n(21 opciones)", "Nivel de desempeño", "Colegio (búsqueda)"]
for i, f in enumerate(filtros):
    y = 0.80 - i * 0.105
    ax0.add_patch(FancyBboxPatch((0.02, y - 0.035), 0.11, 0.07, boxstyle="round,pad=0.003", fc="white", ec="#9AA9BC"))
    ax0.text(0.075, y, f, ha="center", va="center", fontsize=8)
# Tarjetas KPI
tarjetas = [(f"{kpi['puntaje_lenguaje_5']:.1f}", "Puntaje medio lenguaje 5.°"),
            (f"{kpi['puntaje_lenguaje_9']:.1f}", "Puntaje medio lenguaje 9.°"),
            (f"{kpi['pct_bajo_matematicas_5']:.1f} %", "Estudiantes en niveles bajos\nmatemáticas 5.°"),
            (f"+{kpi['brecha_priv_of_leng_5']:.1f}", "Brecha privado-oficial\nlenguaje 5.° (puntos)"),
            (f"{kpi['pct_pred_dentro_25']:.1f} %", "Predicciones a menos de\n25 puntos del valor real")]
for i, (v, t) in enumerate(tarjetas):
    x = 0.155 + i * 0.167
    ax0.add_patch(FancyBboxPatch((x, 0.78), 0.155, 0.12, boxstyle="round,pad=0.003", fc=PASTEL[i], ec="#888"))
    ax0.text(x + 0.0775, 0.855, v, ha="center", fontsize=15, weight="bold")
    ax0.text(x + 0.0775, 0.805, t, ha="center", fontsize=8)
# Visual 1: puntaje por sector y grado
leng = df[df.area == "lenguaje"]
a1 = fig.add_axes([0.18, 0.43, 0.24, 0.27])
sect = ["oficial", "contratacion", "privado"]
for j, g in enumerate([5, 9]):
    vals = [leng[(leng.grado == g) & (leng.sector_educativo == s)].puntaje_promedio.mean() for s in sect]
    a1.bar(np.arange(3) + j * 0.38, vals, width=0.36, color=PASTEL[j], edgecolor="#555", label=f"{g}.°")
a1.set_xticks(np.arange(3) + 0.19, ["Oficial", "Contratación", "Privado"]); a1.set_ylim(280, 370)
a1.set_title("Lenguaje por sector y grado", fontsize=10); a1.legend(fontsize=8, frameon=False)
# Visual 2: niveles de desempeño por sector
a2 = fig.add_axes([0.47, 0.47, 0.22, 0.23])
niv = ["nivel_insuficiente", "nivel_minimo", "nivel_satisfactorio", "nivel_avanzado"]
izq = np.zeros(3)
for k, n in enumerate(niv):
    v = np.array([leng[leng.sector_educativo == s][n].mean() for s in sect])
    a2.barh(["Oficial", "Contratación", "Privado"], v, left=izq, color=PASTEL[k + 1], edgecolor="#555",
            label=n.replace("nivel_", "").capitalize().replace("Minimo", "Mínimo"))
    izq += v
a2.set_title("Niveles de desempeño en lenguaje (%)", fontsize=10); a2.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
# Visual 3: ranking de comunas
a3 = fig.add_axes([0.78, 0.06, 0.2, 0.64])
com = leng.groupby("nombre_comuna").puntaje_promedio.mean().sort_values()
a3.barh(com.index, com.values, color=[PASTEL[2] if c not in ["Palmitas", "San Cristóbal", "Altavista", "San Antonio de Prado", "Santa Elena"] else PASTEL[3] for c in com.index], edgecolor="#777")
a3.axvline(leng.puntaje_promedio.mean(), color="#8B0000", ls="--", lw=0.8)
a3.set_xlim(280, 380); a3.tick_params(axis="y", labelsize=7); a3.set_title("Lenguaje por comuna y corregimiento", fontsize=10)
# Visual 4: observado frente a predicho
a4 = fig.add_axes([0.18, 0.07, 0.24, 0.27])
colmap = {"oficial": PASTEL[0], "contratacion": PASTEL[3], "privado": PASTEL[1]}
a4.scatter(pred.pred, pred.puntaje_promedio, s=7, c=pred.sector_educativo.map(colmap), edgecolor="#555", lw=0.2)
a4.plot([250, 450], [250, 450], ls="--", color="grey", lw=0.8)
a4.set_xlabel("Predicho"); a4.set_ylabel("Observado"); a4.set_title("Observado frente a predicho (validación cruzada)", fontsize=10)
# Visual 5: variables relevantes (SHAP)
a5 = fig.add_axes([0.5, 0.07, 0.2, 0.22])
imp = pd.read_csv(requerir(f"{TAB}/shap_importancia_bloques.csv", 3), index_col=0).iloc[:, 0].sort_values()
nombres = {"grado": "Grado", "sector": "Sector", "comuna": "Comuna", "zona": "Zona", "oferta": "Oferta 5.° y 9.°"}
a5.barh([nombres[i] for i in imp.index], imp.values, color=PASTEL[4], edgecolor="#555")
a5.set_title("Variables que más pesan (SHAP, puntos)", fontsize=10)
fig.savefig(f"{FIG}/figura_tablero_maqueta.png", dpi=250)
print("Maqueta guardada")
registrar_tiempo(4, time.perf_counter() - INICIO)
