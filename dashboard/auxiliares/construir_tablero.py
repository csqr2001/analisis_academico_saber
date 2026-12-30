"""Genera el proyecto de Power BI (PBIP). Uso: python construir_tablero.py <repositorio> <salida> <tema_base.json>"""
import json, os, shutil, sys, uuid
import modelo
REPO, OUT, TEMA_BASE = sys.argv[1:4]
S = "https://developer.microsoft.com/json-schemas/fabric/"
AZUL, NARANJA, AGUA, TINTA, GRIS = "#257DE0", "#F47230", "#00B894", "#1B2A3D", "#5B6675"
SECTOR = {"Oficial": AZUL, "Contratación": NARANJA, "Privado": AGUA}
GRADO = {"5.°": "#8FB1D6", "9.°": "#2B4C7E"}
NIVEL = {"Insuficiente": "#DE958A", "Mínimo": "#F3D6CF", "Satisfactorio": "#C3D9EF", "Avanzado": "#7FB0DC"}
shutil.rmtree(OUT, ignore_errors=True)
R, M = f"{OUT}/Saber59.Report", f"{OUT}/Saber59.SemanticModel"
def w(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f: json.dump(o, f, ensure_ascii=False, indent=2)

# ---------- utilidades ----------
def lit(v):
    if isinstance(v, bool): s = "true" if v else "false"
    elif isinstance(v, int): s = f"{v}L"
    elif isinstance(v, float): s = f"{v:g}D"
    else: s = "'" + v.replace("'", "''") + "'"
    return {"expr": {"Literal": {"Value": s}}}
def color(h): return {"solid": {"color": lit(h)}}
def props(sel=None, **k):
    d = {"properties": {a: (color(b) if isinstance(b, str) and b.startswith("#") else b if isinstance(b, dict) else lit(b)) for a, b in k.items()}}
    if sel: d["selector"] = sel
    return d
def col(t, c): return {"Column": {"Expression": {"SourceRef": {"Entity": t}}, "Property": c}}
def med(c): return {"Measure": {"Expression": {"SourceRef": {"Entity": "Resultados"}}, "Property": c}}
def campo(x): return med(x) if isinstance(x, str) else col(*x)
def proy(x, nombre=None):
    t, c = ("Resultados", x) if isinstance(x, str) else x
    d = {"field": campo(x), "queryRef": f"{t}.{c}", "nativeQueryRef": c}
    if not isinstance(x, str): d["active"] = True
    if nombre: d["displayName"] = nombre
    return d
def filtro(t, c, vals, nombre):
    a = t[0].lower()
    return {"name": nombre, "field": col(t, c), "type": "Categorical", "howCreated": "User", "filter": en(t, c, vals)}
def en(t, c, vals):
    a = t[0].lower()
    return {"Version": 2, "From": [{"Name": a, "Entity": t, "Type": 0}],
            "Where": [{"Condition": {"In": {"Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": a}}, "Property": c}}],
                       "Values": [[{"Literal": {"Value": f"'{v}'"}}] for v in vals]}}}]}
def sel_valor(t, c, v):
    return {"data": [{"scopeId": {"Comparison": {"ComparisonKind": 0, "Left": col(t, c), "Right": {"Literal": {"Value": f"'{v}'"}}}}}]}

class Pagina:
    def __init__(s, id, titulo, sub): s.id, s.titulo, s.v = id, titulo, []; s.cabecera(titulo, sub)
    def add(s, tipo, x, y, an, al, roles=None, titulo=None, sub=None, objetos=None, orden=None, filtros=None, marco=True, extra=None):
        n = f"{s.id}_v{len(s.v)+1:02d}"
        vis = {"visualType": tipo}
        if roles:
            q = {"queryState": {r: {"projections": [proy(*c) if isinstance(c, list) else proy(c) for c in cs]} for r, cs in roles.items()}}
            if tipo == "tableEx":  # con "active", Power BI oculta las columnas de medidas
                for r in q["queryState"].values():
                    for c in r["projections"]: c.pop("active", None)
            if orden: q["sortDefinition"] = {"sort": [{"field": campo(orden[0]), "direction": orden[1]}]}
            vis["query"] = q
        if objetos: vis["objects"] = objetos
        co = {"background": [props(show=marco, **({"color": "#FFFFFF", "transparency": 0.0} if marco else {}))],
              "border": [props(show=marco, **({"color": "#D9DFE7", "radius": 6.0} if marco else {}))],
              "title": [props(show=bool(titulo), **({"text": titulo, "fontSize": 11.0, "bold": True, "fontColor": TINTA, "titleWrap": True} if titulo else {}))]}
        if sub: co["subTitle"] = [props(show=True, text=sub, fontSize=9.0, fontColor=GRIS, titleWrap=True)]
        vis["visualContainerObjects"] = co
        if extra: vis.update(extra)
        vis["drillFilterOtherVisuals"] = True
        d = {"$schema": S + "item/report/definition/visualContainer/2.0.0/schema.json", "name": n,
             "position": {"x": x, "y": y, "z": len(s.v) * 1000, "width": an, "height": al, "tabOrder": len(s.v) * 1000}, "visual": vis}
        if filtros: d["filterConfig"] = {"filters": filtros}
        s.v.append(d)
    def texto(s, x, y, an, al, parrafos, marco=False):
        ps = [{"textRuns": [{"value": t, "textStyle": {"fontSize": f"{tam}pt", "color": c, **({"fontWeight": "bold"} if neg else {})}}]} for t, tam, c, neg in parrafos]
        s.add("textbox", x, y, an, al, objetos={"general": [{"properties": {"paragraphs": ps}}]}, marco=marco)
    def cabecera(s, titulo, sub):
        s.texto(16, 6, 1248, 58, [(titulo, 18, TINTA, True), (sub, 10, GRIS, False)])
    def filtros(s, lista):
        y = 72
        for k in lista:
            t, c, grupo = FILTROS[k]
            gen = {}
            if k == "Área": gen["filter"] = {"filter": en(t, c, ["Lenguaje"])}
            if k == "Colegio": gen["selfFilterEnabled"] = True
            ob = {"data": [props(mode="Dropdown")], "header": [props(show=True, text=k, fontColor=TINTA, textSize=10.0)],
                  "selection": [props(strictSingleSelect=True) if k == "Área" else props(singleSelect=False, selectAllCheckboxEnabled=True)],
                  "items": [props(textSize=10.0, fontColor=TINTA)]}
            if gen: ob["general"] = [props(**gen)]
            s.add("slicer", 16, y, 184, 72, {"Values": [(t, c)]}, objetos=ob, extra={"syncGroup": {"groupName": grupo, "fieldChanges": True, "filterChanges": True}})
            y += 80
        return y
    def tarjeta(s, x, y, an, al, medida, titulo, acento=TINTA):
        s.add("card", x, y, an, al, {"Values": [medida]}, titulo=titulo,
              objetos={"labels": [props(fontSize=22.0, color=acento, labelDisplayUnits=1.0)], "categoryLabels": [props(show=False)]})
FILTROS = {"Grado": ("Grados", "Grado", "Grado"), "Área": ("Areas", "Área", "Area"), "Sector": ("Colegios", "Sector", "Sector"),
           "Zona": ("Colegios", "Zona", "Zona"), "Comuna": ("Colegios", "Comuna o corregimiento", "Comuna"),
           "Colegio": ("Colegios", "Colegio", "Colegio"), "Nivel": ("Niveles", "Nivel de desempeño", "Nivel")}
SEC, GRA, COM, GA = ("Colegios", "Sector"), ("Grados", "Grado"), ("Colegios", "Comuna o corregimiento"), ("Resultados", "Grado y área")
def ejes(ini=None, fin=None, valor=False, cat=True, eje_valor=True, leyenda=True, serie=None, extra=None, prec=1, etiquetas=True, letra=9.0):
    """Eje, leyenda y etiquetas comunes."""
    va = {"show": eje_valor, "showAxisTitle": False, "gridlineShow": eje_valor, "labelColor": GRIS}
    if ini is not None: va["start"] = float(ini)
    if fin is not None: va["end"] = float(fin)
    o = {"valueAxis": [props(**va)], "categoryAxis": [props(show=True, showAxisTitle=False, labelColor=TINTA, fontSize=letra)],
         "legend": [props(show=leyenda, position="Top", showTitle=False, fontSize=9.0)],
         "labels": [props(show=etiquetas, labelDisplayUnits=1.0, labelPrecision=prec, fontSize=9.0, color=TINTA)]}
    if serie:
        (t, c), m = serie; o["dataPoint"] = [props(sel_valor(t, c, v), fill=h) for v, h in m.items()]
    if extra: o.update(extra)
    return o
def uno(h): return {"dataPoint": [props(fill=h)]}
SEGUN = {"dataPoint": [{"properties": {"fill": {"solid": {"color": {"expr": med("Color diferencia")}}}}, "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}]}}]}
TAB = {"grid": [props(rowPadding=2.0, gridHorizontal=True, gridHorizontalColor="#E6EAF0", textSize=9.0)], "columnHeaders": [props(fontColor=TINTA, backColor="#E8EEF6", bold=True, wordWrap=True, fontSize=9.0)],
       "values": [props(fontColorPrimary=TINTA, fontColorSecondary=TINTA, backColorPrimary="#FFFFFF", backColorSecondary="#F7F9FC", fontSize=9.0)], "total": [props(totals=False)]}
MAT = {k: v for k, v in TAB.items() if k != "total"} | {"rowHeaders": [props(fontColor=TINTA, fontSize=9.0, stepped=False)], "subTotals": [props(rowSubtotals=False, columnSubtotals=False)]}
P = []
FUENTE = "Fuente: Icfes, publicado en MEData. Resultados agregados por colegio."

# ---------- 1. Resumen ----------
p = Pagina("p1", "Desempeño en Saber 5.° y 9.°. Medellín, 2017", FUENTE + " Las tarjetas ya indican su grado y área; responden a sector, zona, comuna y colegio."); P.append(p); p.nombre = "Resumen"
p.filtros(["Grado", "Área", "Sector", "Zona", "Comuna", "Colegio"])
for i, (m, t) in enumerate([("Colegios evaluados", "Colegios evaluados"), ("Lenguaje 5.°", "Puntaje lenguaje 5.°"), ("Lenguaje 9.°", "Puntaje lenguaje 9.°"), ("Matemáticas 5.°", "Puntaje matemáticas 5.°"),
                             ("Matemáticas 9.°", "Puntaje matemáticas 9.°"), ("% bajos matemáticas 5.°", "Niveles bajos, matem. 5.°"), ("Brecha lenguaje 5.°", "Brecha privado - oficial, leng. 5.°")]):
    p.tarjeta(212 + i * 151, 72, 145, 92, m, t)
p.add("clusteredColumnChart", 212, 174, 420, 262, {"Category": [SEC], "Series": [GRA], "Y": ["Puntaje promedio"]}, "Puntaje promedio por sector y grado", "Área elegida en el filtro. Eje desde 100, mínimo de la escala Saber.", ejes(100, serie=(GRA, GRADO)), orden=(SEC, "Ascending"))
p.add("barChart", 212, 446, 420, 262, {"Category": [SEC], "Series": [("Niveles", "Nivel de desempeño")], "Y": ["% promedio del nivel"]}, "Estudiantes por nivel de desempeño y sector (%)", "Promedio simple entre colegios.", ejes(0, 100, eje_valor=False, serie=(("Niveles", "Nivel de desempeño"), NIVEL)), orden=(SEC, "Ascending"))
p.add("clusteredBarChart", 642, 174, 622, 534, {"Category": [COM], "Y": ["Puntaje promedio"], "Tooltips": ["Diferencia con la ciudad", "Colegios evaluados"]}, "Puntaje promedio por comuna y corregimiento", "Azul: igual o por encima del promedio de la ciudad. Rojo: por debajo. Eje desde 100, mínimo de la escala.", ejes(100, leyenda=False, eje_valor=False, extra=SEGUN), orden=("Puntaje promedio", "Descending"))

# ---------- 2. Grados y áreas ----------
p = Pagina("p2", "Comparación por grado y área", "Las pruebas de 5.° y 9.° no son equivalentes punto a punto: la diferencia entre grados no mide avance de los estudiantes."); P.append(p); p.nombre = "Grados y áreas"
p.filtros(["Grado", "Nivel", "Sector", "Zona", "Comuna", "Colegio"])
p.add("clusteredColumnChart", 212, 72, 400, 264, {"Category": [("Areas", "Área")], "Series": [GRA], "Y": ["Puntaje promedio"]}, "Puntaje promedio por área y grado", "Eje desde 100, mínimo de la escala Saber.", ejes(100, serie=(GRA, GRADO)))
p.add("barChart", 622, 72, 642, 264, {"Category": [("Niveles", "Grado y área")], "Series": [("Niveles", "Nivel de desempeño")], "Y": ["% promedio del nivel"]}, "Estudiantes por nivel de desempeño (%)", "Promedio simple entre colegios. El filtro Nivel actúa sobre este gráfico.", ejes(0, 100, eje_valor=False, serie=(("Niveles", "Nivel de desempeño"), NIVEL)), orden=(("Niveles", "Grado y área"), "Ascending"))
for i, a in enumerate(["Lenguaje", "Matemáticas"]):
    p.add("clusteredColumnChart", [212, 685][i], 346, [463, 579][i], 210, {"Category": [("Resultados", "Rango de puntaje")], "Series": [GRA], "Y": ["Colegios evaluados"]}, f"Distribución de colegios por puntaje: {a.lower()}", None,
          ejes(prec=0, etiquetas=False, letra=8.0, serie=(GRA, GRADO)), orden=(("Resultados", "Rango de puntaje"), "Ascending"), filtros=[filtro("Areas", "Área", [a], f"p2area{i}")])
p.add("tableEx", 212, 566, 1052, 142, {"Values": [[GA, "Área y grado"], ["Registros", "n"], ["Puntaje promedio", "Media"], ["Desviación estándar", "DE"], "Mínimo", ["Cuartil 1", "Q1"], "Mediana", ["Cuartil 3", "Q3"], "Máximo", "% en niveles bajos", "% en niveles altos"]}, "Estadísticos del puntaje entre colegios", None, TAB, orden=(GA, "Ascending"))

# ---------- 3. Sector y zona ----------
p = Pagina("p3", "Diferencias por sector y zona", "Asociaciones, no causas: la base no mide el nivel socioeconómico ni las condiciones de cada colegio."); P.append(p); p.nombre = "Sector y zona"
p.filtros(["Grado", "Área", "Comuna"])
for i, (m, t) in enumerate([("Brecha privado - oficial", "Privado menos oficial (puntos)"), ("Brecha contratación - oficial", "Contratación menos oficial (puntos)"), ("Brecha urbana - rural", "Urbana menos rural, todos (puntos)"), ("Brecha urbana - rural, solo oficiales", "Urbana menos rural, solo oficiales (puntos)")]):
    p.tarjeta(212 + i * 265, 72, 257, 92, m, t)
p.add("clusteredColumnChart", 212, 174, 521, 270, {"Category": [SEC], "Series": [GRA], "Y": ["Mediana"]}, "Mediana del puntaje por sector y grado", "Área elegida en el filtro. Eje desde 100.", ejes(100, serie=(GRA, GRADO)), orden=(SEC, "Ascending"))
p.add("clusteredColumnChart", 743, 174, 521, 270, {"Category": [("Colegios", "Zona")], "Series": [SEC], "Y": ["Puntaje promedio"]}, "Puntaje promedio por zona y sector", "Rural tiene solo 2 colegios privados y 5 de contratación.", ejes(100, serie=(SEC, SECTOR)))
p.add("pivotTable", 212, 454, 330, 254, {"Rows": [SEC], "Columns": [("Colegios", "Zona")], "Values": ["Colegios evaluados"]}, "Número de colegios por sector y zona", None, MAT | {"subTotals": [props(rowSubtotals=True, columnSubtotals=True)]})
B = "BrechasIC"
p.add("tableEx", 552, 454, 712, 254, {"Values": [(B, "Brecha en lenguaje"), (B, "Diferencia (puntos)"), (B, "IC 95 % inferior"), (B, "IC 95 % superior"), [(B, "Lectura"), "¿Incluye cero?"]]}, "Brechas en lenguaje con intervalo de confianza del 95 %", "Bootstrap por colegio, 20.000 remuestras. Resultado para toda la ciudad: no cambia con los filtros.", TAB)

# ---------- 4. Comunas ----------
p = Pagina("p4", "Diferencias entre comunas y corregimientos", "Leer junto con el número de colegios y la proporción de privados. Palmitas, Santa Elena y Altavista tienen 5 colegios o menos."); P.append(p); p.nombre = "Comunas"
p.filtros(["Grado", "Área", "Sector", "Zona", "Comuna"])
p.add("clusteredBarChart", 212, 72, 500, 636, {"Category": [COM], "Y": ["Diferencia con la ciudad"], "Tooltips": ["Puntaje promedio", "Colegios evaluados"]}, "Diferencia con el promedio de la ciudad (puntos)", "Grado y área elegidos. Azul: por encima. Rojo: por debajo.", ejes(leyenda=False, eje_valor=False, extra=SEGUN), orden=("Diferencia con la ciudad", "Descending"))
p.add("tableEx", 722, 72, 542, 636, {"Values": [[COM, "Comuna"], ("Colegios", "Zona"), ["Colegios evaluados", "Colegios"], ["% de colegios privados", "% privados"], ["Puntaje promedio", "Puntaje"], "Mediana", ["% en niveles bajos", "% bajos"]]}, "Detalle por comuna y corregimiento", None, TAB, orden=("Puntaje promedio", "Descending"))

# ---------- 5. Instituciones ----------
p = Pagina("p5", "Resultados por institución educativa", "Compare cada colegio con otros de su sector y comuna. El residuo es una referencia de contexto y no sirve para calificar colegios."); P.append(p); p.nombre = "Instituciones"
p.filtros(["Colegio", "Sector", "Zona", "Comuna", "Grado"])
p.add("tableEx", 212, 72, 1052, 380, {"Values": [("Colegios", "Colegio"), ("Colegios", "Código DANE"), SEC, [COM, "Comuna"], "Lenguaje 5.°", "Lenguaje 9.°", ["Matemáticas 5.°", "Matem. 5.°"], ["Matemáticas 9.°", "Matem. 9.°"], ["% en niveles bajos", "% bajos"], ["Residuo", "Residuo leng."]]}, "Colegios", "Seleccione una fila para ver su detalle abajo. Las columnas de puntaje ya indican su grado y área.", TAB, orden=(("Colegios", "Colegio"), "Ascending"))
p.add("clusteredColumnChart", 212, 462, 340, 246, {"Category": [("Areas", "Área")], "Series": [GRA], "Y": ["Puntaje promedio"]}, "Puntaje de la selección", "Eje desde 100, mínimo de la escala.", ejes(100, serie=(GRA, GRADO)))
p.add("barChart", 562, 462, 400, 246, {"Category": [("Niveles", "Grado y área")], "Series": [("Niveles", "Nivel de desempeño")], "Y": ["% promedio del nivel"]}, "Niveles de desempeño de la selección (%)", None, ejes(0, 100, eje_valor=False, serie=(("Niveles", "Nivel de desempeño"), NIVEL)))
p.add("clusteredColumnChart", 972, 462, 292, 246, {"Category": [GRA], "Y": ["Observado", "Predicho"]}, "Lenguaje: observado y predicho", "Validación cruzada. Eje desde 100.", ejes(100, prec=0, extra={"dataPoint": [props({"metadata": "Resultados.Observado"}, fill="#2B4C7E"), props({"metadata": "Resultados.Predicho"}, fill="#B8C2CE")]}))

# ---------- 6. Modelo ----------
p = Pagina("p6", "Modelo predictivo de lenguaje: qué pesa y cuánto se equivoca", "LightGBM. Describe el contexto; no predice estudiantes ni clasifica colegios uno por uno."); P.append(p); p.nombre = "Modelo predictivo"
p.filtros(["Grado", "Sector", "Zona", "Comuna", "Colegio"])
for i, (m, t) in enumerate([("RMSE del modelo final", "RMSE, 50 particiones (fijo)"), ("R² del modelo final", "R², 50 particiones (fijo)"), ("% a menos de 25 puntos", "Predicciones a menos de 25 puntos"), ("Error absoluto percentil 90", "Margen del 90 % de los errores")]):
    p.tarjeta(212 + i * 265, 72, 257, 92, m, t)
p.add("scatterChart", 212, 174, 521, 330, {"Category": [("Predicciones", "Registro")], "Series": [SEC], "X": ["Predicho"], "Y": ["Observado"], "Tooltips": ["Residuo"]}, "Puntaje observado frente a predicho", "Cada punto es un colegio en un grado. Si observado supera a predicho, rinde por encima de lo esperado.",
      {"valueAxis": [props(start=220.0, end=460.0, showAxisTitle=True, gridlineColor="#E6EAF0")], "categoryAxis": [props(start=280.0, end=400.0, showAxisTitle=True, gridlineShow=False)], "legend": [props(show=True, position="Top", showTitle=False)],
       "dataPoint": [props(sel_valor(*SEC, v), fill=h) for v, h in SECTOR.items()], "bubbles": [props(bubbleSize=-20)]})
I = "ImportanciaBloques"
p.add("clusteredBarChart", 743, 174, 521, 160, {"Category": [(I, "Bloque")], "Y": ["Aporte SHAP"]}, "Aporte de cada bloque a la predicción (SHAP, puntos)", None, ejes(leyenda=False, eje_valor=False, extra=uno("#5B7FA8")), orden=("Aporte SHAP", "Descending"))
p.add("clusteredBarChart", 743, 344, 521, 160, {"Category": [("Ablacion", "Variante")], "Y": ["Aumento del RMSE"]}, "Cuánto aumenta el RMSE al retirar cada elemento", None, ejes(leyenda=False, eje_valor=False, prec=2, extra=uno("#5B7FA8")), orden=("Aumento del RMSE", "Descending"),
      filtros=[filtro("Ablacion", "Variante", ["Sin sector", "Sin comuna", "Sin grado", "Sin zona", "Sin variables creadas"], "p6abl")])
O = "Modelos"
p.add("tableEx", 212, 514, 1052, 194, {"Values": [(O, c) for c in ["Modelo", "RMSE", "IC 95 % inferior", "IC 95 % superior", "MAE", "R²", "Mejora frente a la base (%)"]]}, "Comparación de modelos en 50 particiones", "Los cuatro modelos superan a la línea base; entre ellos no hay diferencias significativas (prueba t corregida con ajuste de Holm).", TAB, orden=((O, "RMSE"), "Ascending"))

# ---------- 7. Notas ----------
p = Pagina("p7", "Notas para leer el tablero", FUENTE); P.append(p); p.nombre = "Notas"
def bloque(x, y, an, al, tit, filas): p.texto(x, y, an, al, [(tit, 13, TINTA, True)] + [(f, 11, TINTA, False) for f in filas], marco=True)
bloque(16, 72, 616, 310, "Datos", ["Base limpia del repositorio v1.0: 1.378 registros, 370 colegios, 18 variables. No se cambió ningún valor.",
  "Cada registro es un colegio en un grado y un área. Los promedios son simples entre registros: no se ponderan por número de estudiantes.",
  "Niveles bajos: insuficiente más mínimo. La suma de los cuatro niveles va de 99 a 102 por el redondeo de la fuente.",
  "La escala Saber va de 100 a 500. Por eso los ejes de puntaje empiezan en 100.",
  "El nombre del colegio se muestra con mayúscula inicial. El código DANE identifica a cada uno, porque hay un nombre repetido."])
bloque(648, 72, 616, 310, "Filtros", ["Los filtros de grado, área, sector, zona, comuna y colegio se comparten entre las páginas que los tienen.",
  "Área admite una sola opción, para no promediar lenguaje con matemáticas.",
  "Al hacer clic en una barra, un punto o una fila se filtran o resaltan los demás gráficos de la página.",
  "No cambian con los filtros: la tabla de intervalos de confianza, el RMSE, el R², SHAP, la ablación y la comparación de modelos. Son resultados calculados para toda la ciudad."])
bloque(16, 396, 616, 312, "Hallazgos que respalda el proyecto", ["Matemáticas está por debajo de lenguaje en los dos grados. Matemáticas de 5.° es el punto más crítico: 72,0 % en los dos niveles más bajos.",
  "El sector es lo que más separa los resultados: privados y oficiales difieren 51,3 puntos en lenguaje de 5.° y 45,5 en 9.°.",
  "La brecha entre zona urbana y rural baja de 16,8 a 4,7 puntos entre colegios oficiales, y su intervalo incluye cero.",
  "En el modelo pesan más el sector y la comuna. La zona no aporta."])
bloque(648, 396, 616, 312, "Límites", ["Son asociaciones de 2017 en Medellín, no causas. No se extienden a otros años ni ciudades.",
  "Faltan variables como el nivel socioeconómico, que pueden explicar parte de la diferencia entre sectores.",
  "El modelo explica cerca del 43 % de la variación entre colegios. El 90 % de sus errores llega hasta unos 40 puntos, así que no sirve para clasificar colegios.",
  "Las comunas con pocos colegios, como Palmitas, Santa Elena o Altavista, son solo indicativas."])

# ---------- archivos ----------
for p in P:
    d = f"{R}/definition/pages/{p.id}"
    w(f"{d}/page.json", {"$schema": S + "item/report/definition/page/1.4.0/schema.json", "name": p.id, "displayName": p.nombre, "displayOption": "FitToPage", "height": 720, "width": 1280,
       "objects": {"background": [props(color="#F3F5F8", transparency=0.0)]}})
    for v in p.v: w(f"{d}/visuals/{v['name']}/visual.json", v)
w(f"{R}/definition/pages/pages.json", {"$schema": S + "item/report/definition/pagesMetadata/1.0.0/schema.json", "pageOrder": [p.id for p in P], "activePageName": "p1"})
w(f"{R}/definition/version.json", {"$schema": S + "item/report/definition/versionMetadata/1.0.0/schema.json", "version": "2.0.0"})
w(f"{R}/definition/report.json", {"$schema": S + "item/report/definition/report/1.3.0/schema.json",
  "themeCollection": {"baseTheme": {"name": "CY24SU10", "reportVersionAtImport": "5.61", "type": "SharedResources"}, "customTheme": {"name": "TemaSaber59.json", "reportVersionAtImport": "5.61", "type": "RegisteredResources"}},
  "layoutOptimization": "None",
  "objects": {"outspacePane": [props(expanded=False, visible=True)]},
  "resourcePackages": [{"name": "SharedResources", "type": "SharedResources", "items": [{"name": "CY24SU10", "path": "BaseThemes/CY24SU10.json", "type": "BaseTheme"}]},
                       {"name": "RegisteredResources", "type": "RegisteredResources", "items": [{"name": "TemaSaber59.json", "path": "TemaSaber59.json", "type": "CustomTheme"}]}],
  "settings": {"useStylableVisualContainerHeader": True, "defaultDrillFilterOtherVisuals": True, "useEnhancedTooltips": True}})
w(f"{R}/StaticResources/RegisteredResources/TemaSaber59.json", {"name": "Saber59", "dataColors": [AZUL, NARANJA, AGUA, "#5B7FA8", "#2B4C7E", "#8FB1D6", "#C96A5B", "#EBBFB4"], "background": "#FFFFFF", "foreground": TINTA, "tableAccent": "#2B4C7E"})
os.makedirs(f"{R}/StaticResources/SharedResources/BaseThemes"); shutil.copy(TEMA_BASE, f"{R}/StaticResources/SharedResources/BaseThemes/CY24SU10.json")
w(f"{R}/definition.pbir", {"$schema": S + "item/report/definitionProperties/2.0.0/schema.json", "version": "4.0", "datasetReference": {"byPath": {"path": "../Saber59.SemanticModel"}}})
w(f"{M}/definition.pbism", {"$schema": S + "item/semanticModel/definitionProperties/1.0.0/schema.json", "version": "4.2", "settings": {}})
w(f"{M}/model.bim", modelo.construir(REPO))
for d, t in ((R, "Report"), (M, "SemanticModel")):
    w(f"{d}/.platform", {"$schema": S + "gitIntegration/platformProperties/2.0.0/schema.json", "metadata": {"type": t, "displayName": "Saber59"}, "config": {"version": "2.0", "logicalId": str(uuid.uuid5(uuid.NAMESPACE_URL, "saber59" + t))}})
w(f"{OUT}/Saber59.pbip", {"$schema": S + "pbip/pbipProperties/1.0.0/schema.json", "version": "1.0", "artifacts": [{"report": {"path": "Saber59.Report"}}], "settings": {"enableAutoRecovery": True}})
print("Páginas:", len(P), "Visuales:", sum(len(p.v) for p in P), "Medidas:", len(modelo.MEDIDAS))
