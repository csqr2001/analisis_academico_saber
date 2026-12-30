"""Modelo semántico (model.bim) del tablero Saber 5.° y 9.°. Medellín 2017."""
import base64, zlib, os

FUENTES = {
 "data/processed/saber59_medellin_2017_limpio.csv": "Base limpia",
 "results/tables/predicciones_mejor_modelo.csv": "Predicciones de validación cruzada",
 "results/tables/resumen_modelos.csv": "Desempeño de los modelos",
 "results/tables/ic95_corregidos_validacion_repetida.csv": "IC 95 % de las métricas",
 "results/tables/ic95_brechas_bootstrap_colegio.csv": "IC 95 % de las brechas",
 "results/tables/shap_importancia_bloques.csv": "SHAP por bloque",
 "results/tables/importancia_permutacion.csv": "Importancia por permutación",
 "results/tables/ablacion.csv": "Ablación",
}
BASE = "data/processed/saber59_medellin_2017_limpio.csv"

def b64(ruta):
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return base64.b64encode(c.compress(open(ruta, "rb").read()) + c.flush()).decode()

T = {"s": "string", "i": "int64", "d": "double", "b": "boolean"}
MT = {"s": "type text", "i": "Int64.Type", "d": "type number", "b": "type logical"}

def tabla(nombre, desc, cols, m, medidas=None, oculta=False):
    """cols: (nombre, tipo, opciones)"""
    cc = []
    for n, t, o in cols:
        c = {"name": n, "dataType": T[t], "sourceColumn": n, "summarizeBy": "none"}
        if t == "d": c["formatString"] = "#,0.0"
        if t == "i": c["formatString"] = "0"
        c.update(o); cc.append(c)
    d = {"name": nombre, "description": desc, "columns": cc,
         "partitions": [{"name": nombre, "mode": "import", "source": {"type": "m", "expression": m.strip("\n").split("\n")}}]}
    if medidas: d["measures"] = medidas
    if oculta: d["isHidden"] = True
    return d

H = {"isHidden": True}
def tipos(cols): return "{" + ", ".join('{"%s", %s}' % (n, MT[t]) for n, t, _ in cols) + "}"

def med(n, dax, fmt, carpeta, desc):
    return {"name": n, "expression": dax.strip("\n").split("\n") if "\n" in dax else dax,
            "formatString": fmt, "displayFolder": carpeta, "description": desc}

P1, PC, N0, S1 = "#,0.0", '#,0.0" %"', "#,0", "+#,0.0;-#,0.0;0.0"
def punt(area, g):
    return f'''
CALCULATE (
    [Puntaje promedio],
    REMOVEFILTERS ( Grados ), REMOVEFILTERS ( Areas ),
    Grados[Grado] = "{g}.°", Areas[Área] = "{area}"
)'''
SEC = "REMOVEFILTERS ( Colegios[Sector], Colegios[Orden sector] )"
def por_sector(s, base="[Puntaje promedio]"): return f'CALCULATE ( {base}, {SEC}, Colegios[Sector] = "{s}" )'
def brecha(a, b): return f'''
VAR A = {a}
VAR B = {b}
RETURN
    IF ( NOT ISBLANK ( A ) && NOT ISBLANK ( B ), A - B )'''
def por_zona(z, extra=""):
    return f'CALCULATE ( [Promedio por colegio], REMOVEFILTERS ( Colegios[Zona] ), Colegios[Zona] = "{z}"{extra} )'
SOLO_OF = f', {SEC}, Colegios[Sector] = "Oficial"'

G = "1. Desempeño"; F = "2. Tarjetas por grado y área"; B = "3. Brechas"; C = "4. Comunas"; E = "5. Modelo predictivo"; D = "6. Estadísticos"
MEDIDAS = [
 med("Colegios evaluados", "DISTINCTCOUNT ( Resultados[Código DANE] )", N0, G, "Número de colegios distintos con resultados."),
 med("Registros", "COUNTROWS ( Resultados )", N0, G, "Filas de la base limpia (colegio, grado y área)."),
 med("Puntaje promedio", "AVERAGE ( Resultados[Puntaje] )", P1, G, "Media simple de puntaje_promedio entre los registros filtrados. Tabla 30."),
 med("% en niveles bajos", "AVERAGE ( Resultados[% niveles bajos] )", PC, G, "Media de pct_bajo (insuficiente más mínimo). Tabla 30."),
 med("% en niveles altos", "AVERAGE ( Resultados[% niveles altos] )", PC, G, "Media de pct_alto (satisfactorio más avanzado)."),
 med("% promedio del nivel", "AVERAGE ( Niveles[Porcentaje] )", PC, G, "Porcentaje promedio de estudiantes en cada nivel. Tabla 12."),
 med("Mediana", "MEDIAN ( Resultados[Puntaje] )", P1, D, "Mediana del puntaje."),
 med("Desviación estándar", "STDEV.S ( Resultados[Puntaje] )", P1, D, "Desviación estándar entre colegios. Tabla 11."),
 med("Mínimo", "MIN ( Resultados[Puntaje] )", N0, D, "Puntaje mínimo."),
 med("Cuartil 1", "PERCENTILE.INC ( Resultados[Puntaje], 0.25 )", P1, D, "Primer cuartil."),
 med("Cuartil 3", "PERCENTILE.INC ( Resultados[Puntaje], 0.75 )", P1, D, "Tercer cuartil."),
 med("Máximo", "MAX ( Resultados[Puntaje] )", N0, D, "Puntaje máximo."),
 med("Lenguaje 5.°", punt("Lenguaje", 5), P1, F, "Puntaje promedio de lenguaje en 5.°. No depende de los filtros de grado y área."),
 med("Lenguaje 9.°", punt("Lenguaje", 9), P1, F, "Puntaje promedio de lenguaje en 9.°. No depende de los filtros de grado y área."),
 med("Matemáticas 5.°", punt("Matemáticas", 5), P1, F, "Puntaje promedio de matemáticas en 5.°. No depende de los filtros de grado y área."),
 med("Matemáticas 9.°", punt("Matemáticas", 9), P1, F, "Puntaje promedio de matemáticas en 9.°. No depende de los filtros de grado y área."),
 med("% bajos matemáticas 5.°", punt("Matemáticas", 5).replace("[Puntaje promedio]", "[% en niveles bajos]"), PC, F, "Estudiantes en los dos niveles más bajos de matemáticas de 5.°."),
 med("Promedio por colegio", "AVERAGEX ( VALUES ( Colegios[Código DANE] ), [Puntaje promedio] )", P1, B, "Promedia primero los registros de cada colegio y luego los colegios. Es el cálculo de la brecha por zona en la Tabla 29."),
 med("Brecha privado - oficial", brecha(por_sector("Privado"), por_sector("Oficial")), S1, B, "Puntaje medio de privados menos el de oficiales. No depende del filtro de sector."),
 med("Brecha contratación - oficial", brecha(por_sector("Contratación"), por_sector("Oficial")), S1, B, "Puntaje medio de contratación menos el de oficiales."),
 med("Brecha lenguaje 5.°", punt("Lenguaje", 5).replace("[Puntaje promedio]", "[Brecha privado - oficial]"), S1, B, "Brecha privado menos oficial en lenguaje de 5.°. Tabla 29: 51,30."),
 med("Brecha lenguaje 9.°", punt("Lenguaje", 9).replace("[Puntaje promedio]", "[Brecha privado - oficial]"), S1, B, "Brecha privado menos oficial en lenguaje de 9.°. Tabla 29: 45,50."),
 med("Brecha urbana - rural", brecha(por_zona("Urbana"), por_zona("Rural")), S1, B, "Urbana menos rural, todos los colegios. Cada colegio aporta su promedio. Tabla 29: 16,81 en lenguaje."),
 med("Brecha urbana - rural, solo oficiales", brecha(por_zona("Urbana", SOLO_OF), por_zona("Rural", SOLO_OF)), S1, B, "Urbana menos rural entre colegios oficiales. Tabla 29: 4,72 en lenguaje."),
 med("Puntaje promedio de la ciudad", "CALCULATE ( [Puntaje promedio], REMOVEFILTERS ( Colegios ) )", P1, C, "Promedio de todos los colegios para el grado y el área elegidos."),
 med("Diferencia con la ciudad", "IF ( NOT ISBLANK ( [Puntaje promedio] ), [Puntaje promedio] - [Puntaje promedio de la ciudad] )", S1, C, "Puntaje de la selección menos el promedio de la ciudad."),
 med("% de colegios privados", '''
DIVIDE (
    CALCULATE ( [Colegios evaluados], KEEPFILTERS ( Colegios[Sector] = "Privado" ) ) + 0,
    [Colegios evaluados]
) * 100''', PC, C, "Participación de los colegios privados. Ayuda a leer el orden de las comunas."),
 med("Color diferencia", 'IF ( [Diferencia con la ciudad] >= 0, "#2F6DA8", "#C96A5B" )', "", C, "Color de las barras: azul por encima del promedio, rojo por debajo."),
 med("Predicho", "AVERAGE ( Predicciones[Puntaje predicho] )", P1, E, "Puntaje predicho en validación cruzada."),
 med("Observado", "AVERAGE ( Predicciones[Puntaje observado] )", P1, E, "Puntaje observado en lenguaje."),
 med("Residuo", "AVERAGE ( Predicciones[Residuo del registro] )", S1, E, "Observado menos predicho. Positivo: por encima de lo esperado para su contexto."),
 med("% a menos de 25 puntos", '''
DIVIDE (
    CALCULATE ( COUNTROWS ( Predicciones ), KEEPFILTERS ( Predicciones[Error absoluto] < 25 ) ) + 0,
    COUNTROWS ( Predicciones )
) * 100''', PC, E, "Registros con residuo absoluto menor que 25 puntos. Word: 73,3 %."),
 med("Error absoluto percentil 90", "PERCENTILE.INC ( Predicciones[Error absoluto], 0.9 )", P1, E, "Margen que contiene el 90 % de los errores. Word: unos 40 puntos."),
 med("RMSE del modelo final", 'CALCULATE ( MAX ( Modelos[RMSE] ), REMOVEFILTERS ( Modelos ), Modelos[Modelo] = "LightGBM" )', "#,0.00", E, "RMSE medio de LightGBM en 50 particiones. Tabla 24: 24,60. No cambia con los filtros."),
 med("R² del modelo final", 'CALCULATE ( MAX ( Modelos[R²] ), REMOVEFILTERS ( Modelos ), Modelos[Modelo] = "LightGBM" )', "0.000", E, "R² medio de LightGBM en 50 particiones. Tabla 24: 0,428. No cambia con los filtros."),
 med("Aporte SHAP", "SUM ( ImportanciaBloques[SHAP] )", "#,0.0", E, "Media del valor SHAP absoluto por bloque, en puntos."),
 med("Aumento del RMSE", "SUM ( Ablacion[Aumento RMSE] )", "+0.00;-0.00;0.00", E, "RMSE de la variante menos el del modelo completo. Tabla 26."),
]

def construir(repo):
    datos = {r: b64(os.path.join(repo, r)) for r in FUENTES}
    incl = "[\n" + ",\n".join(f'    #"{r}" = "{v}"' for r, v in datos.items()) + "\n]"
    exprs = [
     {"name": "CarpetaDatos", "kind": "m", "description": "INCLUIDOS usa la copia de los CSV guardada en el archivo. Para actualizar, escriba la ruta de la carpeta del repositorio.",
      "expression": '"INCLUIDOS" meta [IsParameterQuery = true, Type = "Text", IsParameterQueryRequired = true]'},
     {"name": "DatosIncluidos", "kind": "m", "description": "Copia exacta de los CSV del repositorio v1.0, comprimida (Deflate) y codificada en Base64.", "expression": incl.split("\n")},
     {"name": "LeerCSV", "kind": "m", "description": "Lee un CSV del repositorio desde la copia incluida o desde CarpetaDatos.", "expression": '''(ruta as text) as table =>
let
    Contenido = if CarpetaDatos = "INCLUIDOS"
        then Binary.Decompress(Binary.FromText(Record.Field(DatosIncluidos, ruta), BinaryEncoding.Base64), Compression.Deflate)
        else File.Contents(CarpetaDatos & "\\" & Text.Replace(ruta, "/", "\\")),
    Tabla = Csv.Document(Contenido, [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Encabezados = Table.PromoteHeaders(Tabla, [PromoteAllScalars = true])
in
    Encabezados'''.split("\n")},
     {"name": "BaseLimpia", "kind": "m", "description": "Base limpia con sus 18 columnas y tipos. No cambia ningún valor.", "expression": f'''let
    Origen = LeerCSV("{BASE}"),
    Tipos = Table.TransformColumnTypes(Origen, {{{{"anio", Int64.Type}}, {{"codigo_dane", type text}}, {{"establecimiento_educativo", type text}}, {{"sector_educativo", type text}}, {{"comuna", Int64.Type}}, {{"nombre_comuna", type text}}, {{"zona", type text}}, {{"grado", Int64.Type}}, {{"area", type text}}, {{"puntaje_promedio", type number}}, {{"desviacion", type number}}, {{"nivel_insuficiente", type number}}, {{"nivel_minimo", type number}}, {{"nivel_satisfactorio", type number}}, {{"nivel_avanzado", type number}}, {{"pct_bajo", type number}}, {{"pct_alto", type number}}, {{"atipico", type logical}}}}, "en-US"),
    Grado = Table.AddColumn(Tipos, "Grado", each Text.From([grado]) & ".°", type text),
    Area = Table.AddColumn(Grado, "Área", each if [area] = "lenguaje" then "Lenguaje" else "Matemáticas", type text),
    GradoArea = Table.AddColumn(Area, "Grado y área", each [Área] & " " & [Grado], type text)
in
    GradoArea'''.split("\n")},
    ]
    for e in exprs:
        if e["name"] != "CarpetaDatos": e["queryGroup"] = "Fuentes"
    t = []
    c = [("Código DANE","s",{}),("Colegio","s",{}),("Sector","s",{"sortByColumn":"Orden sector"}),("Orden sector","i",H),
         ("Comuna o corregimiento","s",{}),("Código comuna","i",{}),("Zona","s",{})]
    t.append(tabla("Colegios","Dimensión: un registro por colegio (370).",c,'''
let
    Columnas = Table.SelectColumns(BaseLimpia, {"codigo_dane", "establecimiento_educativo", "sector_educativo", "nombre_comuna", "comuna", "zona"}),
    Unicos = Table.Distinct(Columnas, {"codigo_dane"}),
    Nombre = Table.TransformColumns(Unicos, {{"establecimiento_educativo", Text.Proper, type text}, {"zona", Text.Proper, type text}, {"sector_educativo", each if _ = "contratacion" then "Contratación" else Text.Proper(_), type text}}),
    Orden = Table.AddColumn(Nombre, "Orden sector", each if [sector_educativo] = "Oficial" then 1 else if [sector_educativo] = "Contratación" then 2 else 3, Int64.Type),
    Renombradas = Table.RenameColumns(Orden, {{"codigo_dane", "Código DANE"}, {"establecimiento_educativo", "Colegio"}, {"sector_educativo", "Sector"}, {"nombre_comuna", "Comuna o corregimiento"}, {"comuna", "Código comuna"}, {"zona", "Zona"}})
in
    Renombradas'''))
    t.append(tabla("Grados","Dimensión de grado.",[("Grado","s",{})],'''
let
    Origen = #table(type table [Grado = text], {{"5.°"}, {"9.°"}})
in
    Origen'''))
    t.append(tabla("Areas","Dimensión de área.",[("Área","s",{})],'''
let
    Origen = #table(type table [Área = text], {{"Lenguaje"}, {"Matemáticas"}})
in
    Origen'''))
    c = [("Código DANE","s",H),("Grado","s",H),("Área","s",H),("Grado y área","s",{}),("Puntaje","d",{}),("Desviación del colegio","d",{}),
         ("% niveles bajos","d",{}),("% niveles altos","d",{}),("Atípico","b",{}),("Rango de puntaje","s",{"sortByColumn":"Inicio del rango"}),("Inicio del rango","i",H)]
    t.append(tabla("Resultados","Hechos: un registro por colegio, grado y área (1.378).",c,'''
let
    Rango = Table.AddColumn(BaseLimpia, "Inicio del rango", each Number.RoundDown([puntaje_promedio] / 20) * 20, Int64.Type),
    Etiqueta = Table.AddColumn(Rango, "Rango de puntaje", each Text.From([Inicio del rango]) & " a " & Text.From([Inicio del rango] + 19), type text),
    Renombradas = Table.RenameColumns(Etiqueta, {{"codigo_dane", "Código DANE"}, {"puntaje_promedio", "Puntaje"}, {"desviacion", "Desviación del colegio"}, {"pct_bajo", "% niveles bajos"}, {"pct_alto", "% niveles altos"}, {"atipico", "Atípico"}}),
    Final = Table.SelectColumns(Renombradas, {"Código DANE", "Grado", "Área", "Grado y área", "Puntaje", "Desviación del colegio", "% niveles bajos", "% niveles altos", "Atípico", "Rango de puntaje", "Inicio del rango"})
in
    Final''', MEDIDAS))
    c = [("Código DANE","s",H),("Grado","s",H),("Área","s",H),("Grado y área","s",{}),("Nivel de desempeño","s",{"sortByColumn":"Orden nivel"}),("Porcentaje","d",{}),("Orden nivel","i",H)]
    t.append(tabla("Niveles","Hechos: porcentaje de estudiantes por nivel, en formato largo (5.512).",c,'''
let
    Columnas = Table.SelectColumns(BaseLimpia, {"codigo_dane", "Grado", "Área", "Grado y área", "nivel_insuficiente", "nivel_minimo", "nivel_satisfactorio", "nivel_avanzado"}),
    Largo = Table.Unpivot(Columnas, {"nivel_insuficiente", "nivel_minimo", "nivel_satisfactorio", "nivel_avanzado"}, "Variable", "Porcentaje"),
    Nivel = Table.AddColumn(Largo, "Nivel de desempeño", each Record.Field([nivel_insuficiente = "Insuficiente", nivel_minimo = "Mínimo", nivel_satisfactorio = "Satisfactorio", nivel_avanzado = "Avanzado"], [Variable]), type text),
    Orden = Table.AddColumn(Nivel, "Orden nivel", each Record.Field([nivel_insuficiente = 1, nivel_minimo = 2, nivel_satisfactorio = 3, nivel_avanzado = 4], [Variable]), Int64.Type),
    Renombradas = Table.RenameColumns(Orden, {{"codigo_dane", "Código DANE"}}),
    Final = Table.SelectColumns(Renombradas, {"Código DANE", "Grado", "Área", "Grado y área", "Nivel de desempeño", "Porcentaje", "Orden nivel"})
in
    Final'''))
    c = [("Código DANE","s",H),("Grado","s",H),("Registro","s",{}),("Puntaje observado","d",{}),("Puntaje predicho","d",{}),("Residuo del registro","d",{}),("Error absoluto","d",{})]
    t.append(tabla("Predicciones","Hechos: lenguaje observado y predicho por LightGBM en validación cruzada (689).",c,'''
let
    Origen = LeerCSV("results/tables/predicciones_mejor_modelo.csv"),
    Tipos = Table.TransformColumnTypes(Origen, {{"codigo_dane", type text}, {"grado", type text}, {"puntaje_promedio", type number}, {"pred", type number}, {"residuo", type number}}, "en-US"),
    Grado = Table.TransformColumns(Tipos, {{"grado", each _ & ".°", type text}}),
    Registro = Table.AddColumn(Grado, "Registro", each Text.Proper([establecimiento_educativo]) & " (" & [grado] & ", " & [codigo_dane] & ")", type text),
    Error = Table.AddColumn(Registro, "Error absoluto", each Number.Abs([residuo]), type number),
    Renombradas = Table.RenameColumns(Error, {{"codigo_dane", "Código DANE"}, {"grado", "Grado"}, {"puntaje_promedio", "Puntaje observado"}, {"pred", "Puntaje predicho"}, {"residuo", "Residuo del registro"}}),
    Final = Table.SelectColumns(Renombradas, {"Código DANE", "Grado", "Registro", "Puntaje observado", "Puntaje predicho", "Residuo del registro", "Error absoluto"})
in
    Final'''))
    f2, f3 = {"formatString":"#,0.00"}, {"formatString":"0.000"}
    c = [("Modelo","s",{}),("RMSE","d",f2),("IC 95 % inferior","d",f2),("IC 95 % superior","d",f2),("MAE","d",f2),("R²","d",f3),("Mejora frente a la base (%)","d",f2)]
    t.append(tabla("Modelos","Tablas 24 y 28 del Word: métricas en 50 particiones con IC 95 % corregido del RMSE.",c,'''
let
    Resumen = LeerCSV("results/tables/resumen_modelos.csv"),
    Intervalos = Table.SelectRows(LeerCSV("results/tables/ic95_corregidos_validacion_repetida.csv"), each [metrica] = "RMSE"),
    Union = Table.NestedJoin(Resumen, {"modelo"}, Intervalos, {"modelo"}, "ic", JoinKind.LeftOuter),
    Expandida = Table.ExpandTableColumn(Union, "ic", {"IC95_inf", "IC95_sup"}),
    Tipos = Table.TransformColumnTypes(Expandida, {{"RMSE_mean", type number}, {"MAE_mean", type number}, {"R2_mean", type number}, {"mejora_vs_base_%", type number}, {"IC95_inf", type number}, {"IC95_sup", type number}}, "en-US"),
    Renombradas = Table.RenameColumns(Tipos, {{"modelo", "Modelo"}, {"RMSE_mean", "RMSE"}, {"IC95_inf", "IC 95 % inferior"}, {"IC95_sup", "IC 95 % superior"}, {"MAE_mean", "MAE"}, {"R2_mean", "R²"}, {"mejora_vs_base_%", "Mejora frente a la base (%)"}}),
    Final = Table.SelectColumns(Renombradas, {"Modelo", "RMSE", "IC 95 % inferior", "IC 95 % superior", "MAE", "R²", "Mejora frente a la base (%)"})
in
    Final'''))
    c = [("Brecha en lenguaje","s",{}),("Diferencia (puntos)","d",f2),("IC 95 % inferior","d",f2),("IC 95 % superior","d",f2),("Lectura","s",{})]
    t.append(tabla("BrechasIC","Tabla 29 del Word: brechas en lenguaje con bootstrap por colegio (20.000 remuestras).",c,'''
let
    Origen = LeerCSV("results/tables/ic95_brechas_bootstrap_colegio.csv"),
    Tipos = Table.TransformColumnTypes(Origen, {{"diferencia_puntos", type number}, {"IC95_inf", type number}, {"IC95_sup", type number}}, "en-US"),
    Lectura = Table.AddColumn(Tipos, "Lectura", each if [IC95_inf] <= 0 and [IC95_sup] >= 0 then "Incluye cero" else "No incluye cero", type text),
    Renombradas = Table.RenameColumns(Lectura, {{"brecha", "Brecha en lenguaje"}, {"diferencia_puntos", "Diferencia (puntos)"}, {"IC95_inf", "IC 95 % inferior"}, {"IC95_sup", "IC 95 % superior"}}),
    Final = Table.SelectColumns(Renombradas, {"Brecha en lenguaje", "Diferencia (puntos)", "IC 95 % inferior", "IC 95 % superior", "Lectura"})
in
    Final'''))
    c = [("Bloque","s",{}),("SHAP","d",f2),("Permutación","d",f2)]
    t.append(tabla("ImportanciaBloques","Aporte de cada bloque de variables según SHAP y según permutación.",c,'''
let
    Shap = Table.RenameColumns(LeerCSV("results/tables/shap_importancia_bloques.csv"), {{"media_abs_SHAP", "SHAP"}}),
    Clave = Table.RenameColumns(Shap, {{Table.ColumnNames(Shap){0}, "clave"}}),
    Permutacion = LeerCSV("results/tables/importancia_permutacion.csv"),
    Union = Table.NestedJoin(Clave, {"clave"}, Permutacion, {"bloque"}, "p", JoinKind.LeftOuter),
    Expandida = Table.ExpandTableColumn(Union, "p", {"mean"}, {"Permutación"}),
    Tipos = Table.TransformColumnTypes(Expandida, {{"SHAP", type number}, {"Permutación", type number}}, "en-US"),
    Bloque = Table.AddColumn(Tipos, "Bloque", each Record.Field([sector = "Sector", comuna = "Comuna", grado = "Grado", oferta = "Oferta de 5.° y 9.°", zona = "Zona"], [clave]), type text),
    Final = Table.SelectColumns(Bloque, {"Bloque", "SHAP", "Permutación"})
in
    Final'''))
    c = [("Variante","s",{}),("RMSE de la variante","d",f2),("Aumento RMSE","d",f2),("p ajustado (Holm)","d",f3)]
    t.append(tabla("Ablacion","Tabla 26 del Word: cambio del RMSE al retirar cada bloque.",c,'''
let
    Origen = LeerCSV("results/tables/ablacion.csv"),
    SinReferencia = Table.SelectRows(Origen, each [variante] <> "Modelo completo"),
    Tipos = Table.TransformColumnTypes(SinReferencia, {{"RMSE_medio", type number}, {"diferencia_vs_completo", type number}, {"p_holm", type number}}, "en-US"),
    Renombradas = Table.RenameColumns(Tipos, {{"variante", "Variante"}, {"RMSE_medio", "RMSE de la variante"}, {"diferencia_vs_completo", "Aumento RMSE"}, {"p_holm", "p ajustado (Holm)"}}),
    Final = Table.SelectColumns(Renombradas, {"Variante", "RMSE de la variante", "Aumento RMSE", "p ajustado (Holm)"})
in
    Final'''))
    rel = []
    for h in ["Resultados","Niveles","Predicciones"]:
        rel.append((h,"Código DANE","Colegios","Código DANE")); rel.append((h,"Grado","Grados","Grado"))
        if h != "Predicciones": rel.append((h,"Área","Areas","Área"))
    return {"name": "Saber59", "compatibilityLevel": 1567, "model": {
        "culture": "es-CO", "sourceQueryCulture": "es-CO", "defaultPowerBIDataSourceVersion": "powerBI_V3",
        "dataAccessOptions": {"legacyRedirects": True, "returnErrorValuesAsNull": True},
        "queryGroups": [{"folder": "Fuentes", "annotations": [{"name": "PBI_QueryGroupOrder", "value": "0"}]}],
        "tables": t, "expressions": exprs,
        "relationships": [{"name": f"r{i+1}_{a}", "fromTable": a, "fromColumn": b, "toTable": c, "toColumn": d} for i,(a,b,c,d) in enumerate(rel)],
        "annotations": [{"name": "__PBI_TimeIntelligenceEnabled", "value": "0"}]}}
