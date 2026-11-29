# Bitácora de decisiones

| N.° | Fecha | Fase CRISP-DM | Decisión | Justificación |
|---|---|---|---|---|
| 1 | 31/10/2026 | Comprensión del problema | Dejar por fuera las encuestas del DANE | No comparten llave de unión con las bases del ICFES y describen hogares |
| 2 | 13/11/2026 | Comprensión de los datos | Usar la base de Medellín 2017 | La base nacional no se pudo descargar completa |
| 3 | 13/11/2026 | Preparación | Renombrar nivel_superior como nivel_insuficiente | Correlación de −0,76 con el puntaje promedio |
| 4 | 13/11/2026 | Preparación | No usar promedio_establecimiento | Valores de 0 a 36, fuera de la escala y sin documentación |
| 5 | 13/11/2026 | Preparación | Excluir los 744 registros de 3.° | El proyecto se centra en 5.° y 9.° |
| 6 | 13/11/2026 | Preparación | Excluir 28 registros sin puntaje y no imputarlos | Puntaje no publicado por pocos evaluados |
| 7 | 13/11/2026 | Preparación | Conservar los 47 atípicos | Son datos reales que muestran la brecha |
| 8 | 13/11/2026 | Preparación | Crear zona, nombre_comuna, pct_bajo y pct_alto | Facilitar las comparaciones por grupos |
| 9 | 13/11/2026 | Modelado | Validación agrupada por colegio y sin variables derivadas del puntaje | Evitar fuga de información |
| 10 | 26/11/2026 | Modelado | Usar pruebas no paramétricas en todas las comparaciones | La prueba de Shapiro-Wilk rechaza la normalidad en los cuatro grupos de grado y área |
| 11 | 26/11/2026 | Modelado | Comparar la zona solo entre colegios oficiales | La zona y el sector están mezclados y la brecha urbana-rural podía ser un efecto del sector |
| 12 | 26/11/2026 | Modelado | Dejar la regresión lineal como modelo de referencia | Empata con el bosque aleatorio, p de 0,432, y permite leer el peso de cada variable |
| 13 | 26/11/2026 | Evaluación | Repetir la validación cruzada y correrla sin atípicos | Comprobar que la mejora frente a la línea base no depende de una partición ni de los valores extremos |
| 14 | 26/11/2026 | Evaluación | Acompañar cada brecha con un intervalo de confianza | Un valor p no indica el tamaño de la diferencia ni su margen de error |
