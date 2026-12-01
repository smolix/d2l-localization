# Notes on chapter_linear-regression/synthetic-regression-data.md#u01 (codex gpt-6.2-astra (medium))

- 26bd0fb8: La fórmula de la covarianza es condicional a la matriz de diseño. Se conserva la fórmula y se explicita esa condición en el texto.
- 4d99c362, 7fb8973a, a571df4e: La pérdida mínima es un límite en esperanza. La pérdida observada fluctúa, y una implementación correcta puede superar por azar la tolerancia de tres errores estándar.
- 0e314633: El original afirma que reutilizar la clave produciría valores idénticos. Como `X` y `eps` tienen formas distintas, la coincidencia no está garantizada. La traducción describe la reutilización de la fuente de aleatoriedad.
- 7c7cd578: El original llama «coordenada» al término ponderado. La traducción distingue la coordenada omitida de su contribución a la dispersión vertical.
- 2eff2f8a: El vector de parámetros verdaderos se cancela al formar el error de estimación, tal como muestra la ecuación de la diapositiva.
- 3168b44a: La fórmula es la media muestral de los cuadrados, es decir, el segundo momento muestral. Estima la varianza porque la media poblacional es cero. La varianza muestral habitual se calcula respecto a la media muestral.
- ba157fba: La varianza de las estimaciones aumenta en las direcciones que los datos determinan peor al acercarse las características a la colinealidad. Con colinealidad exacta, la inversa de la fórmula no existe.
- 628ea3a3: El factor aproximado de siete se aplica al error estándar de cada peso. El error observado en una realización concreta puede ser mayor o menor.
- b068f1be: La ortogonalidad respecto a la segunda característica requiere además su independencia de la primera y su media cero, propiedades del generador de esta sección.
- b38b5dce: La varianza de la diferencia sin normalizar es 2(1 − ρ). El valor 1 − ρ corresponde a la proyección sobre el eje unitario en esa dirección. Con correlación 0.99, la diferencia de los pesos aún contribuye a las predicciones.
- 8c48b484: El sesgo absorbe la media del término cuadrático omitido. La parte de ese término que varía de un ejemplo a otro sigue contribuyendo al residuo.
