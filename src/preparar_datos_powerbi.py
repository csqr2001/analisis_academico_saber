"""Prepara dashboard/Datos_tablero_PowerBI.xlsx, el archivo que carga el tablero de Power BI.

Une los resultados por colegio con lo que predijo el modelo y pone nombres claros a las columnas.
Se ejecuta después del paso 4: python src/preparar_datos_powerbi.py
"""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.worksheet.table import Table, TableStyleInfo

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "results"
clave = ["codigo_dane", "grado", "area"]
hechos = pd.read_csv(RES / "tablero/hechos_colegio_grado_area.csv", dtype={"codigo_dane": str})
modelo = pd.read_csv(RES / "tablero/observado_vs_predicho_lenguaje.csv", dtype={"codigo_dane": str}).assign(area="lenguaje")
m = hechos.merge(modelo[[*clave, "pred", "residuo"]], on=clave, how="left", validate="1:1")

datos = pd.DataFrame({
    "Código DANE": m.codigo_dane, "Colegio": m.establecimiento_educativo.str.title(),
    "Sector": m.sector_educativo.map({"oficial": "Oficial", "privado": "Privado", "contratacion": "Contratación"}),
    "Comuna": m.nombre_comuna, "Zona": m.zona.str.title(), "Grado": m.grado.map({5: "5.°", 9: "9.°"}),
    "Área": m.area.map({"lenguaje": "Lenguaje", "matematicas": "Matemáticas"}), "Puntaje": m.puntaje_promedio,
    "Insuficiente": m.nivel_insuficiente, "Mínimo": m.nivel_minimo, "Satisfactorio": m.nivel_satisfactorio,
    "Avanzado": m.nivel_avanzado, "Niveles bajos": m.pct_bajo, "Predicho": m.pred.round(1), "Residuo": m.residuo.round(1),
    # 1 si la predicción quedó a menos de 25 puntos del valor real; vacío en matemáticas, que no se modeló
    "Acierto 25": (m.residuo.abs() < 25).astype(int).where(m.pred.notna())})
nombres = {"sector": "Sector", "comuna": "Comuna", "grado": "Grado", "oferta": "Oferta de 5.° y 9.°", "zona": "Zona"}
s = pd.read_csv(RES / "tables/shap_importancia_bloques.csv", index_col=0).iloc[:, 0]
shap = pd.DataFrame({"Variable": s.index.map(nombres), "Peso SHAP": s.round(2).values})

libro = Workbook()
libro.remove(libro.active)
for nombre, tabla in {"Datos": datos, "Shap": shap}.items():
    hoja = libro.create_sheet(nombre)
    hoja.append(list(tabla.columns))
    for fila in tabla.astype(object).where(tabla.notna(), None).values.tolist():
        hoja.append(fila)
    t = Table(displayName=nombre, ref=hoja.dimensions)
    t.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    hoja.add_table(t)
    hoja.freeze_panes = "A2"
    for col in hoja.columns:
        hoja.column_dimensions[col[0].column_letter].width = min(45, max(len(str(c.value or "")) for c in col[:200]) + 4)
salida = RAIZ / "dashboard/Datos_tablero_PowerBI.xlsx"
salida.parent.mkdir(exist_ok=True)
libro.save(salida)
print(f"{salida.relative_to(RAIZ)}: {len(datos)} registros y {len(shap)} variables")
