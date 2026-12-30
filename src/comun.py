"""Funciones compartidas del ACA 3 (proyecto Saber 5.° y 9.°, Medellín 2017).

Este módulo reúne la carga de datos, la construcción de variables dentro de
cada partición, la selección de variables con Lasso, los modelos y el esquema
de validación. Lo usan los scripts 01 a 04 de la carpeta src/.
"""
from __future__ import annotations

import json
import os
import platform
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEMILLA = 42
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATOS = os.path.join(RAIZ, "data", "processed", "saber59_medellin_2017_limpio.csv")
RES = os.path.join(RAIZ, "results")
TAB = os.path.join(RES, "tables")
FIG = os.path.join(RES, "figures")
MODELS = os.path.join(RAIZ, "models")
# Registro de experimentos. Cada paso escribe SOLO su propia parte; results/experiments.csv
# es la unión de las dos y ningún paso lo usa como entrada (ver consolidar_experimentos).
PARTES = os.path.join(RES, "experimentos")
EXP_PASO1 = os.path.join(PARTES, "paso1_comparacion.csv")
EXP_PASO3 = os.path.join(PARTES, "paso3_ablacion_y_modelo_final.csv")
EXP_TODOS = os.path.join(RES, "experiments.csv")
TIEMPOS = os.path.join(RES, "tiempos")
for _d in (RES, TAB, FIG, PARTES, TIEMPOS):
    os.makedirs(_d, exist_ok=True)

# Variables originales que pueden entrar al modelo (ver revisión de fuga, apartado 8.3)
ORIGINALES = ["grado", "sector_educativo", "comuna"]
COMUNAS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 50, 60, 70, 80, 90]

# Bloques de variables para la ablación y para agrupar SHAP y la permutación
BLOQUES = {
    "grado": ["grado_9"],
    "sector": ["sector_privado", "sector_contratacion"],
    "comuna": [f"comuna_{c}" for c in COMUNAS] + ["media_comuna_suav", "prop_privado_comuna"],
    "zona": ["zona_urbana"],
    "oferta": ["ofrece_5_y_9"],
}
CREADAS = ["zona_urbana", "ofrece_5_y_9", "prop_privado_comuna", "media_comuna_suav"]
NOMBRES_MODELOS = {
    "base": "Línea base (media del grado)",
    "rlm": "Regresión lineal múltiple",
    "rf": "Bosque aleatorio",
    "lgbm": "LightGBM",
    "mlp": "Red neuronal MLP",
}


def requerir(ruta: str, paso: int) -> str:
    """Devuelve la ruta si existe; si no, dice qué paso la genera."""
    if not os.path.exists(ruta):
        raise SystemExit(f"Falta {os.path.relpath(ruta, RAIZ)}. Ejecute antes el paso {paso}.")
    return ruta


def guardar_csv(df: pd.DataFrame, ruta: str, **kw) -> None:
    """Escribe el CSV completo en un temporal y lo reemplaza de una vez (nunca agrega filas)."""
    tmp = f"{ruta}.tmp"
    df.to_csv(tmp, **kw)
    os.replace(tmp, ruta)


def consolidar_experimentos() -> pd.DataFrame:
    """Reconstruye results/experiments.csv desde cero con las partes de los pasos 1 y 3.

    El resultado depende solo de esas dos partes, no de cuántas veces ni en qué
    orden se ejecuten los pasos, y falla si algún identificador se repite.
    """
    partes = [pd.read_csv(r) for r in (EXP_PASO1, EXP_PASO3) if os.path.exists(r)]
    todos = pd.concat(partes, ignore_index=True)
    if todos["id_experimento"].duplicated().any():
        raise ValueError("Hay identificadores de experimento repetidos.")
    guardar_csv(todos, EXP_TODOS, index=False)
    return todos


def cargar_lenguaje() -> pd.DataFrame:
    """Carga la base limpia del ACA 2 y deja solo lenguaje (variable objetivo)."""
    df = pd.read_csv(RUTA_DATOS, encoding="utf-8")
    leng = df[df["area"] == "lenguaje"].copy().reset_index(drop=True)
    # Variable creada: el colegio tiene resultados publicados en 5.° y en 9.°
    n_grados = leng.groupby("codigo_dane")["grado"].transform("nunique")
    leng["ofrece_5_y_9"] = (n_grados == 2).astype(int)
    return leng


class Caracteristicas:
    """Construye la matriz de variables con información SOLO del entrenamiento.

    media_comuna_suav = (n_c * media_c + M * media_global) / (n_c + M), con M = 10.
    En las filas de entrenamiento se calcula con codificación cruzada en 5 grupos
    de colegios, para que el puntaje del registro no entre en su propia variable.
    prop_privado_comuna = colegios privados de la comuna / colegios de la comuna,
    contados en el entrenamiento.
    """

    M = 10

    def fit(self, tr: pd.DataFrame):
        self.media_global = tr["puntaje_promedio"].mean()
        g = tr.groupby("comuna")["puntaje_promedio"]
        self.suma_c, self.n_c = g.sum(), g.count()
        col = tr.drop_duplicates("codigo_dane")
        self.prop_priv = col.groupby("comuna")["sector_educativo"].apply(lambda s: (s == "privado").mean())
        self.prop_priv_global = (col["sector_educativo"] == "privado").mean()
        self.tr_index = set(tr.index)
        self._tr = tr
        return self

    def _media_suav(self, df: pd.DataFrame, entrenamiento: bool) -> np.ndarray:
        if not entrenamiento:
            suma = df["comuna"].map(self.suma_c).fillna(0).values.astype(float)
            n = df["comuna"].map(self.n_c).fillna(0).values.astype(float)
            return (suma + self.M * self.media_global) / (n + self.M)
        # En el entrenamiento se usa codificación cruzada en 5 grupos de colegios:
        # cada fila recibe la media de su comuna calculada SIN su grupo de colegios.
        # (Dejar fuera solo al propio colegio produce fuga: el puntaje se puede
        # despejar de la media y el modelo lo memoriza.)
        out = np.empty(len(df))
        cortes = GroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA).split(df, groups=df["codigo_dane"])
        for a, b in cortes:
            parte = df.iloc[a]
            g = parte.groupby("comuna")["puntaje_promedio"]
            mg = parte["puntaje_promedio"].mean()
            suma = df.iloc[b]["comuna"].map(g.sum()).fillna(0).values.astype(float)
            n = df.iloc[b]["comuna"].map(g.count()).fillna(0).values.astype(float)
            out[b] = (suma + self.M * mg) / (n + self.M)
        return out

    def transform(self, df: pd.DataFrame, entrenamiento: bool = False) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        X["grado_9"] = (df["grado"] == 9).astype(int)
        X["sector_privado"] = (df["sector_educativo"] == "privado").astype(int)
        X["sector_contratacion"] = (df["sector_educativo"] == "contratacion").astype(int)
        for c in COMUNAS:
            X[f"comuna_{c}"] = (df["comuna"] == c).astype(int)
        X["zona_urbana"] = (df["comuna"] < 50).astype(int)
        X["ofrece_5_y_9"] = df["ofrece_5_y_9"].astype(int)
        X["media_comuna_suav"] = self._media_suav(df, entrenamiento)
        X["prop_privado_comuna"] = df["comuna"].map(self.prop_priv).fillna(self.prop_priv_global).values
        return X


def seleccionar_lasso(X: pd.DataFrame, y: np.ndarray, grupos: np.ndarray, excluir=()) -> tuple[list, float]:
    """Selección de variables con LassoCV y validación interna agrupada por colegio."""
    cols = [c for c in X.columns if c not in excluir]
    Z = StandardScaler().fit_transform(X[cols])
    cortes = list(GroupKFold(n_splits=5).split(Z, y, grupos))  # validación interna por colegio
    las = LassoCV(cv=cortes, n_alphas=100, max_iter=50000, random_state=SEMILLA)
    las.fit(Z, y)
    elegidas = [c for c, b in zip(cols, las.coef_) if abs(b) > 1e-8]
    return elegidas, float(las.alpha_)


def crear_modelo(nombre: str, params: dict | None = None):
    p = dict(params or {})
    if nombre == "rlm":
        return LinearRegression()
    if nombre == "rf":
        base = dict(n_estimators=300, min_samples_leaf=5, random_state=SEMILLA, n_jobs=1)
        base.update(p)
        return RandomForestRegressor(**base)
    if nombre == "lgbm":
        from lightgbm import LGBMRegressor
        base = dict(random_state=SEMILLA, n_jobs=1, verbose=-1)
        base.update(p)
        return LGBMRegressor(**base)
    if nombre == "mlp":
        capas = p.pop("capas", None)
        if capas is None:
            capas = (64, 32)
        base = dict(hidden_layer_sizes=capas, early_stopping=True, validation_fraction=0.15,
                    n_iter_no_change=25, max_iter=3000, random_state=SEMILLA)
        base.update(p)
        red = Pipeline([("esc", StandardScaler()), ("red", MLPRegressor(**base))])
        return TransformedTargetRegressor(regressor=red, transformer=StandardScaler())
    raise ValueError(nombre)


def metricas(y, pred) -> dict:
    return {"RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "MAE": float(mean_absolute_error(y, pred)),
            "R2": float(r2_score(y, pred))}


def particiones_repetidas(df: pd.DataFrame, repeticiones: int = 5, k: int = 10):
    """Validación cruzada repetida y agrupada por colegio (5 x 10 = 50 particiones).

    Usa las mismas semillas del ACA 2 (42 a 46), por lo que reproduce exactamente
    la prueba de estabilidad de la Tabla 18 del documento anterior.
    """
    salida = []
    for rep in range(repeticiones):
        cv = GroupKFold(n_splits=k, shuffle=True, random_state=SEMILLA + rep)
        for j, (tr, te) in enumerate(cv.split(df, df["puntaje_promedio"], df["codigo_dane"])):
            salida.append((rep + 1, j + 1, tr, te))
    return salida


def particiones_aca2(df: pd.DataFrame, k: int = 10):
    """Reproduce las 10 particiones sin barajar del ACA 2 (orden estable de grupos)."""
    uniq, gi = np.unique(df["codigo_dane"].values, return_inverse=True)
    n_per = np.bincount(gi)
    idx = np.argsort(n_per, kind="stable")[::-1]
    carga, g2f = np.zeros(k), np.zeros(len(uniq), int)
    for g in idx:
        f = int(np.argmin(carga))
        carga[f] += n_per[g]
        g2f[g] = f
    fold = g2f[gi]
    return [(1, j + 1, np.where(fold != j)[0], np.where(fold == j)[0]) for j in range(k)]


class Cronometro:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seg = time.perf_counter() - self.t


def _procesador() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for linea in f:
                if linea.startswith("model name"):
                    return linea.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "no documentado"


def _memoria_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except (AttributeError, ValueError, OSError):
        return "no documentada"


def registrar_tiempo(paso: int, segundos: float, **detalle) -> None:
    """Guarda en results/tiempos/pasoN.json el tiempo medido y el equipo de esa ejecución."""
    info = {"paso": paso, "segundos": round(segundos, 1), **{k: round(v, 1) for k, v in detalle.items()},
            "fecha_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
            "equipo": {"procesador": _procesador(), "nucleos": os.cpu_count(), "memoria_gb": _memoria_gb(),
                       "sistema": platform.platform(), "python": platform.python_version()}}
    with open(os.path.join(TIEMPOS, f"paso{paso}.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
