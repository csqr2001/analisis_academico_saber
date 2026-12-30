"""Revisa que el repositorio esté completo y que sus resultados sean coherentes entre sí.

Uso: python src/verificar_repositorio.py            (revisión, unos segundos)
     python src/verificar_repositorio.py --paso2    (además repite el paso 2 y compara sus resultados)

La prueba --paso2 trabaja en una copia temporal, así que no modifica el repositorio. En la copia
borra los archivos propios del paso 2, lo ejecuta y exige que:
  * todos los demás archivos (otros pasos, modelo, experimentos, datos, cuadernos) queden idénticos
    byte a byte, sin archivos nuevos ni eliminados;
  * las tablas del paso 2 tengan los mismos valores, con vacíos en las mismas celdas;
  * las figuras del paso 2 sean válidas, dibujen los mismos datos y coincidan con las tablas.
No se comparan huellas de los archivos propios del paso 2, porque el último decimal de un cálculo o
la tipografía instalada cambian los bytes sin cambiar el resultado.
"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
RES, TAB = RAIZ / "results", RAIZ / "results" / "tables"
fallos = []


def revisar(nombre, condicion):
    print(("OK     " if condicion else "FALLA  ") + nombre)
    if not condicion:
        fallos.append(nombre)


# Únicos archivos que el paso 2 está autorizado a escribir. Tablas: columnas que identifican cada fila.
TABLAS_PASO2 = {
    "resumen_modelos.csv": ["modelo"],
    "comparaciones_t_corregida_holm.csv": ["modelo_A", "modelo_B"],
    "ic95_corregidos_validacion_repetida.csv": ["modelo", "metrica"],
    "ic95_brechas_bootstrap_colegio.csv": ["brecha"],
    "antes_despues_optuna.csv": ["modelo"],
    "hiperparametros_por_particion.csv": ["modelo", "hiperparametro"],
    "seleccion_lasso_frecuencia.csv": ["variable"],
    "error_y_niveles.csv": ["Unnamed: 0"],
    "matriz_bandas_9.csv": ["banda_obs"],
    "predicciones_mejor_modelo.csv": ["codigo_dane", "grado"],
}
FIGURAS_PASO2 = ["figura_diferencias_rmse_corregidas.png", "figura_rmse_ic95.png", "figura_error_niveles_9.png"]
PROPIOS_PASO2 = ({f"results/tables/{t}" for t in TABLAS_PASO2} | {f"results/figures/{f}" for f in FIGURAS_PASO2}
                 | {"results/tables/mejor_modelo.json", "results/tiempos/paso2.json"})
IGNORAR = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints", "prueba_rapida"}
# Tolerancia para diferencias de representación: 1 parte en mil millones.
RTOL, ATOL = 1e-9, 1e-12


def huellas(raiz):
    return {p.relative_to(raiz).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in raiz.rglob("*") if p.is_file() and not IGNORAR & set(p.relative_to(raiz).parts)}


def iguales(a, b):
    """Compara dos valores leídos como texto: vacío con vacío, número con número y texto con texto."""
    if a == b:
        return True
    try:
        return bool(np.isclose(float(a), float(b), rtol=RTOL, atol=ATOL))
    except ValueError:  # texto distinto, o un vacío frente a un valor
        return False


def comparar_tabla(antes, despues, clave):
    """Devuelve (diferencias, aviso). Las filas se emparejan por su clave, no por su posición."""
    a, b = (pd.read_csv(r, dtype=str, keep_default_na=False) for r in (antes, despues))
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return ["cambian las columnas o el número de filas"], ""
    ka, kb = (list(map(tuple, t[clave].to_numpy())) for t in (a, b))
    if len(set(ka)) != len(ka) or set(ka) != set(kb):
        return ["cambian las filas o hay filas repetidas"], ""
    aviso = ""
    if ka != kb:
        # Solo se admite otro orden entre variables con la misma frecuencia de selección (empates).
        if antes.name != "seleccion_lasso_frecuencia.csv" or not b.iloc[:, 1].astype(float).is_monotonic_decreasing:
            return ["cambia el orden de las filas"], ""
        aviso = "otro orden entre filas empatadas"
        b = b.iloc[[kb.index(k) for k in ka]].reset_index(drop=True)
    dif = [f"{'/'.join(ka[i])}, {c}: {a[c][i] or 'vacío'} -> {b[c][i] or 'vacío'}"
           for c in a.columns for i in range(len(a)) if not iguales(a[c][i], b[c][i])]
    return dif, aviso


def leer_figura(ruta):
    """Abre el PNG completo y devuelve (tamaño, tiene contenido, datos dibujados)."""
    with Image.open(ruta) as im:
        im.load()
        datos = json.loads(im.text["DatosDibujados"]) if "DatosDibujados" in im.text else None
        return im.size, len(im.convert("L").resize((200, 100)).getcolors()) > 10, datos


def parecido(a, b):
    """1 si los píxeles son idénticos; si no, correlación entre las dos imágenes reducidas."""
    with Image.open(a) as x, Image.open(b) as y:
        x, y = x.convert("L"), y.convert("L")
        if x.size == y.size and x.tobytes() == y.tobytes():
            return 1.0
        u, v = (np.asarray(im.resize((120, 60), Image.Resampling.BOX), float).ravel() for im in (x, y))
        return float(np.corrcoef(u, v)[0, 1])


def aplanar(datos):
    return [x for d in datos for x in aplanar(d)] if isinstance(datos, list) else [datos]


def mismos_datos(a, b):
    a, b = aplanar(a), aplanar(b)
    return len(a) == len(b) and all(x == y if isinstance(x, str) or isinstance(y, str)
                                    else np.isclose(x, y, rtol=RTOL, atol=ATOL) for x, y in zip(a, b))


def figura_coincide(nombre, datos, raiz):
    """Comprueba los datos dibujados contra las tablas del repositorio."""
    tab = raiz / "results/tables"
    de = lambda tipo: [d for t, d in datos if t == tipo]
    cerca = lambda x, y: np.shape(x) == np.shape(y) and np.allclose(x, y, rtol=RTOL, atol=ATOL)
    if nombre == "figura_rmse_ic95.png":
        ic = pd.read_csv(tab / "ic95_corregidos_validacion_repetida.csv").query("metrica == 'RMSE'")
        m = pd.read_csv(raiz / "results/metricas_por_particion.csv")
        puntos = [np.sort(np.array(p)[:, 1]) for p in de("puntos")]
        barras = [np.array(b[0])[:, 1] for b in de("barras_error")]
        medias = [ln[0][1] for ln in de("linea") if len(ln) == 1][::3]  # media, tope inferior y tope superior
        return (cerca(puntos, [np.sort(m[m.modelo == n].RMSE) for n in ic.modelo])
                and cerca(barras, ic[["IC95_inf", "IC95_sup"]].to_numpy()) and cerca(medias, ic.estimado.to_numpy()))
    if nombre == "figura_diferencias_rmse_corregidas.png":
        c = pd.read_csv(tab / "comparaciones_t_corregida_holm.csv")
        barras = [np.array(b[0])[:, 0] for b in de("barras_error")]
        medias = [ln[0][0] for ln in de("linea") if len(ln) == 1][::3]
        return cerca(barras, c[["IC95_inf", "IC95_sup"]].to_numpy()) and cerca(medias, c.dif_media_RMSE_A_menos_B.to_numpy())
    p = pd.read_csv(tab / "predicciones_mejor_modelo.csv").query("grado == 9").puntaje_promedio
    rmse = float(pd.read_csv(tab / "error_y_niveles.csv", index_col=0).valor["RMSE_medio_50_particiones"])
    r = np.array(de("rectangulo"))
    altos, bordes = np.histogram(p, bins=range(230, 445, 5))
    franjas = [[c - rmse, 2 * rmse] for c in (236, 316, 416)]
    return (cerca(r[:-3, 3], altos) and cerca(r[:-3, 0], bordes[:-1]) and cerca(r[-3:][:, [0, 2]], franjas)
            and cerca([ln[0][0] for ln in de("linea")], [236, 316, 416]))


def probar_paso2():
    with tempfile.TemporaryDirectory() as tmp:
        copia = Path(tmp) / "repositorio"
        shutil.copytree(RAIZ, copia, ignore=shutil.ignore_patterns(*IGNORAR))
        antes = huellas(copia)
        revisar(f"Están los {len(PROPIOS_PASO2)} archivos propios del paso 2", PROPIOS_PASO2 <= antes.keys())
        # Se borran para que un archivo viejo no pueda pasar por recién generado
        for ruta in PROPIOS_PASO2:
            (copia / ruta).unlink(missing_ok=True)
        r = subprocess.run([sys.executable, str(copia / "src/02_pruebas_estadisticas.py")], capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        revisar(f"El paso 2 termina sin errores {r.stderr[-600:] if r.returncode else ''}", r.returncode == 0)
        despues = huellas(copia)
        ajenos = sorted(k for k in (antes.keys() | despues.keys()) - PROPIOS_PASO2 if antes.get(k) != despues.get(k))
        revisar(f"Los {len(antes.keys() - PROPIOS_PASO2)} archivos ajenos al paso 2 quedan idénticos {ajenos or ''}", not ajenos)

        for nombre, clave in TABLAS_PASO2.items():
            a, b = RAIZ / "results/tables" / nombre, copia / "results/tables" / nombre
            if not (a.exists() and b.exists()):
                revisar(f"{nombre}: existe antes y después", False)
                continue
            dif, aviso = comparar_tabla(a, b, clave)
            bytes_iguales = a.read_bytes() == b.read_bytes()
            nota = "archivo idéntico" if bytes_iguales else aviso or "solo cambia la representación"
            revisar(f"{nombre}: " + (f"{len(dif)} diferencias, {dif[:3]}" if dif else f"mismos valores ({nota})"), not dif)
        a, b = RAIZ / "results/tables/mejor_modelo.json", copia / "results/tables/mejor_modelo.json"
        revisar("mejor_modelo.json: mismo contenido", a.exists() and b.exists()
                and json.loads(a.read_text(encoding="utf-8")) == json.loads(b.read_text(encoding="utf-8")))

        for nombre in FIGURAS_PASO2:
            a, b = RAIZ / "results/figures" / nombre, copia / "results/figures" / nombre
            try:
                (ta, ca, da), (tb, cb, db) = leer_figura(a), leer_figura(b)
            except (OSError, SyntaxError, ValueError) as e:
                revisar(f"{nombre}: PNG válido ({e})", False)
                continue
            revisar(f"{nombre}: PNG válido, con contenido y del mismo tamaño", ca and cb and ta == tb)
            # Con otra tipografía cambian los márgenes (0,65 o más); una imagen distinta queda cerca de 0
            sim = parecido(a, b)
            revisar(f"{nombre}: " + ("imagen idéntica" if sim == 1 else f"aspecto semejante, correlación {sim:.2f}"), sim >= 0.5)
            revisar(f"{nombre}: dibuja los mismos datos antes y después",
                    da is not None and db is not None and mismos_datos(da, db))
            revisar(f"{nombre}: los datos dibujados coinciden con las tablas",
                    all(d is not None and figura_coincide(nombre, d, raiz) for d, raiz in ((da, RAIZ), (db, copia))))


revisar("No hay documentos Word", not [*RAIZ.rglob("*.doc"), *RAIZ.rglob("*.docx")])

# Rutas citadas entre comillas invertidas en el README
texto = (RAIZ / "README.md").read_text(encoding="utf-8")
rutas = {r for r in re.findall(r"`([\w./-]+)`", texto) if re.match(r"(dashboard|data|docs|models|notebooks|results|src)/", r)}
faltan = sorted(r for r in rutas if not (RAIZ / r).exists() and "prueba_rapida" not in r)
revisar(f"Existen las {len(rutas)} rutas citadas en el README {faltan or ''}", not faltan)
numeros = lambda tipo: {int(n) for n in re.findall(rf"^\| {tipo} (\d+) \|", texto, flags=re.M)}
revisar("El README identifica las 35 tablas y las 20 figuras",
        numeros("Tabla") == set(range(1, 36)) and numeros("Figura") == set(range(1, 21)))

for ruta in sorted((RAIZ / "notebooks").glob("*.ipynb")):
    nb = nbformat.read(ruta, 4)
    nbformat.validate(nb)
    codigo = [c for c in nb.cells if c.cell_type == "code"]
    salidas = [o for c in codigo for o in c.outputs]
    revisar(f"{ruta.name}: válido, ejecutado y sin errores ({len(salidas)} salidas)",
            bool(salidas) and all(c.execution_count for c in codigo) and all(o.output_type != "error" for o in salidas))

crudo = pd.read_csv(RAIZ / "data/raw/resultados_pruebas_saber_3_5_y_9.csv")
limpio = pd.read_csv(RAIZ / "data/processed/saber59_medellin_2017_limpio.csv")
revisar("Base original 2.150 x 14 y base limpia 1.378 x 18", crudo.shape == (2150, 14) and limpio.shape == (1378, 18))

e1 = pd.read_csv(RES / "experimentos/paso1_comparacion.csv")
e3 = pd.read_csv(RES / "experimentos/paso3_ablacion_y_modelo_final.csv")
todos = pd.read_csv(RES / "experiments.csv")
revisar("Registro de experimentos: 400 + 451 = 851 filas sin repetidos",
        (len(e1), len(e3), len(todos)) == (400, 451, 851) and todos.id_experimento.is_unique)

resumen = pd.read_csv(TAB / "resumen_modelos.csv", index_col=0)
ad = pd.read_csv(TAB / "antes_despues_optuna.csv", index_col=0)
revisar("antes_despues_optuna.csv coincide con resumen_modelos.csv",
        np.allclose(ad.RMSE_optimizado, resumen.RMSE_mean.reindex(ad.index), atol=1e-4)
        and np.allclose(ad.R2_optimizado, resumen.R2_mean.reindex(ad.index), atol=1e-4))
abl = pd.read_csv(TAB / "ablacion.csv", index_col=0)
revisar("La ablación parte del mismo LightGBM de la comparación",
        np.isclose(abl.RMSE_medio["Modelo completo"], resumen.RMSE_mean["LightGBM"], atol=1e-4))

revisar("Están el tablero de Power BI, su guía y su verificación",
        all((RAIZ / "dashboard" / f).exists() for f in ("Tablero_Saber_Medellin.pbix", "Guia_tablero.pdf", "auxiliares/verificacion_cifras.csv")))
fr = pd.read_csv(TAB / "friedman_nemenyi.csv").iloc[0]
rangos = pd.read_csv(RES / "metricas_por_particion.csv").pivot(index=["repeticion", "particion"], columns="modelo", values="RMSE")
rangos = rangos.rank(axis=1).mean()
revisar("Friedman (paso 5) usa las 50 particiones y coincide con metricas_por_particion.csv",
        fr.bloques == 50 and all(np.isclose(fr[f"rango_{m}"], r) for m, r in rangos.items()))

if "--paso2" in sys.argv:
    print("\nPrueba del paso 2 en una copia temporal")
    probar_paso2()

print("\nTodo correcto." if not fallos else f"\n{len(fallos)} revisiones fallaron.")
sys.exit(bool(fallos))
