"""Recalcula cada cifra del tablero desde los CSV incluidos en model.bim y la compara con el Word.
Uso: python verificar_cifras.py <repositorio> <proyecto> <salida.csv>. Las fórmulas replican las medidas DAX en pandas."""
import sys, json, re, base64, zlib, io, os, pandas as pd
repo, proy, sal = sys.argv[1:4]; F = []
m = json.load(open(proy + "/Saber59.SemanticModel/model.bim"))["model"]
emb = dict(re.findall(r'#"([^"]+)" = "([^"]+)"', "\n".join(next(e for e in m["expressions"] if e["name"] == "DatosIncluidos")["expression"])))
T = {}
for r, b in emb.items():
    x = zlib.decompress(base64.b64decode(b), -15); assert x == open(os.path.join(repo, r), "rb").read(), r; T[r.split("/")[-1][:-4]] = pd.read_csv(io.BytesIO(x), dtype={"codigo_dane": str})
print(len(emb), "CSV incluidos, idénticos byte a byte a los del repositorio")
d = T["saber59_medellin_2017_limpio"]; p = T["predicciones_mejor_modelo"]
def c(donde, que, val, word, dec): F.append((donde, que, val, word, bool(abs(val - word) <= .5 * 10**-dec + 1e-6)))
# Tolerancia: medio dígito de la última cifra publicada. Un empate exacto (338,25) puede verse 338,2 en el Word y 338,3 en Power BI.
A = {"L": "lenguaje", "M": "matematicas"}; N = {"L": "lenguaje", "M": "matemáticas"}
def s(g, a, sec=None): q = d[(d.grado == g) & (d.area == A[a])]; return q if sec is None else q[q.sector_educativo == sec]
c("Tabla 6", "Registros", len(d), 1378, 0); c("Tabla 13", "Colegios", d.codigo_dane.nunique(), 370, 0)
for (g, a), v in {(5,"L"):(360,319.1,34.3,259,293.0,312.0,338.2,444),(5,"M"):(360,298.2,39.6,227,269.8,291.0,315.2,444),(9,"L"):(329,328.5,31.7,240,308.0,323.0,345.0,436),(9,"M"):(329,311.6,41.1,227,285.0,301.0,329.0,496)}.items():
    x = s(g, a).puntaje_promedio
    for n, r, w, k in zip(["n","Media","DE","Mín.","Q1","Mediana","Q3","Máx."], [len(x),x.mean(),x.std(),x.min(),x.quantile(.25),x.median(),x.quantile(.75),x.max()], v, [0,1,1,0,1,1,1,0]): c("Tabla 11", f"{N[a]} {g}.° {n}", r, w, k)
for (g, a), v in {(5,"L"):(12.0,40.4,30.2,17.7),(5,"M"):(43.8,28.2,15.4,12.7),(9,"L"):(7.3,34.7,48.2,9.9),(9,"M"):(20.8,50.4,21.1,7.8)}.items():
    for n, w in zip(["insuficiente","minimo","satisfactorio","avanzado"], v): c("Tabla 12", f"{N[a]} {g}.° {n}", s(g, a)["nivel_"+n].mean(), w, 1)
u = d.drop_duplicates("codigo_dane")
for (sec, z), w in {("oficial","urbana"):195,("oficial","rural"):33,("privado","urbana"):103,("privado","rural"):2,("contratacion","urbana"):32,("contratacion","rural"):5}.items(): c("Tabla 13", f"Colegios {sec} {z}", ((u.sector_educativo==sec)&(u.zona==z)).sum(), w, 0)
for (g, a), v in {(5,"L"):(302,324,353),(5,"M"):(279,304,335),(9,"L"):(315,333,359),(9,"M"):(292,320,345)}.items():
    for sec, w in zip(["oficial","contratacion","privado"], v): c("Tabla 16", f"Mediana {N[a]} {g}.° {sec}", s(g, a, sec).puntaje_promedio.median(), w, 0)
b = lambda g: s(g,"L","privado").puntaje_promedio.mean() - s(g,"L","oficial").puntaje_promedio.mean()
L = d[d.area == "lenguaje"]; z = lambda q: (lambda h: h["urbana"] - h["rural"])(q.groupby(["zona","codigo_dane"]).puntaje_promedio.mean().groupby("zona").mean())
c("Tabla 29","Brecha privado - oficial 5.°",b(5),51.30,2); c("Tabla 29","Brecha privado - oficial 9.°",b(9),45.50,2)
c("Tabla 29","Urbana - rural, todos",z(L),16.81,2); c("Tabla 29","Urbana - rural, solo oficiales",z(L[L.sector_educativo=="oficial"]),4.72,2)
for i, v in enumerate([(51.30,44.32,58.29),(45.50,38.49,52.56),(16.81,9.00,24.46),(4.72,-1.91,11.10)]):
    r = T["ic95_brechas_bootstrap_colegio"].iloc[i]
    for k, w in zip(["diferencia_puntos","IC95_inf","IC95_sup"], v): c("Tabla 29", f"{r.brecha}: {k}", r[k], w, 2)
q = L.groupby("nombre_comuna").puntaje_promedio.mean()
for n, w in {"El Poblado":370.4,"Laureles-Estadio":369.6,"Altavista":298.3,"Villa Hermosa":301.0,"San Cristóbal":301.2}.items(): c("Figura 7", "Lenguaje "+n, q[n], w, 1)
for (g, sec), w in {(5,"oficial"):62.7,(5,"privado"):30.3,(5,"contratacion"):47.8,(9,"oficial"):49.9,(9,"privado"):23.0,(9,"contratacion"):39.9}.items(): c("Figura 6", f"% bajos lenguaje {g}.° {sec}", s(g,"L",sec).pct_bajo.mean(), w, 1)
c("Apartado 11.3","% bajos matemáticas 5.°",s(5,"M").pct_bajo.mean(),72.0,1); c("Apartado 11.3","% a menos de 25 puntos",(p.residuo.abs()<25).mean()*100,73.3,1)
c("Apartado 10.3","Percentil 90 del error absoluto",p.residuo.abs().quantile(.9),40,0)
R = T["resumen_modelos"].set_index("modelo"); I = T["ic95_corregidos_validacion_repetida"]; I = I[I.metrica=="RMSE"].set_index("modelo")
for n, v in {"Línea base (media del grado)":(32.95,26.09,-.009),"Regresión lineal múltiple":(24.92,19.28,.414),"Bosque aleatorio":(24.71,19.17,.424),"LightGBM":(24.60,19.08,.428),"Red neuronal MLP":(25.10,19.38,.402)}.items():
    for k, w, e in zip(["RMSE_mean","MAE_mean","R2_mean"], v, [2,2,3]): c("Tabla 24", f"{n} {k}", R.loc[n,k], w, e)
c("Tabla 28","LightGBM RMSE IC inferior",I.loc["LightGBM","IC95_inf"],22.57,2); c("Tabla 28","LightGBM RMSE IC superior",I.loc["LightGBM","IC95_sup"],26.62,2)
B = T["ablacion"].set_index("variante")
for n, w in {"Sin sector":4.66,"Sin comuna":.94,"Sin grado":.52,"Sin zona":0,"Sin variables creadas":.40}.items(): c("Tabla 26", n, B.loc[n,"diferencia_vs_completo"], w, 2)
P = T["importancia_permutacion"].set_index("bloque")
for n, w in {"sector":9.15,"comuna":3.14,"grado":1.03}.items(): c("Figura 17", "Permutación "+n, P.loc[n,"mean"], w, 2)
assert set(p.codigo_dane) <= set(d.codigo_dane) and u.shape[0] == 370 and not d.duplicated(["codigo_dane","grado","area"]).any()
o = pd.DataFrame(F, columns=["origen_word","indicador","valor_datos","valor_word","coincide"]); o.to_csv(sal, index=False, encoding="utf-8-sig")
print(len(o), "cifras comparadas,", (~o.coincide).sum(), "no coinciden"); print(o[~o.coincide].to_string()); print("P90", p.residuo.abs().quantile(.9), "niveles suma", d.filter(like="nivel_").sum(axis=1).agg(["min","max"]).tolist(), "obs", p.puntaje_promedio.agg(["min","max"]).tolist(), p.pred.agg(["min","max"]).tolist())
