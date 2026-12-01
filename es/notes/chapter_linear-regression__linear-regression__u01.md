# Notes on chapter_linear-regression/linear-regression.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:21 UTC)

- efe96852: El aviso sobre «prediction» se debía a que el borrador expresaba la predicción con el verbo «predice». La redacción corregida usa «la predicción» al definir el modelo.
- efe96852, 74986b90: La fórmula define una función afín de las características. «Combinación afín», en sentido matemático estricto, exigiría que los coeficientes sumaran uno.
- 84734df4: El original llama distancia vertical al residuo. Se precisa «distancia vertical con signo» porque la diferencia indicada puede ser negativa.
- 5520ff09: Con el error absoluto, lo que crece linealmente con la magnitud del residuo es la penalización. Para una característica fija, la magnitud de la derivada respecto a la pendiente es constante mientras el residuo sea distinto de cero.
- f6d5945c: «Alignment» describe la compatibilidad de las dimensiones en un producto matricial. La entrada «alineación» del glosario se refiere a la correspondencia entre posiciones de dos secuencias.
- 9c1433cd: La normalización conserva la escala por ejemplo. El valor numérico de la pérdida y el de sus gradientes pueden cambiar si se añaden ejemplos distintos.
- 5d02493e: Los valores ±1 corresponden al subgradiente del error absoluto individual respecto a la predicción para un residuo distinto de cero. Al promediar aparece un factor 1/n y, al derivar respecto a la pendiente, aparece además la característica del ejemplo.
- 73692f61: La expresión que el original llama «término cruzado» es uno de sus factores. La traducción indica que el término se anula porque ese factor es cero.
- e1970266: La garantía de norma mínima depende del algoritmo que utilice `lstsq`. El controlador `gels` de PyTorch, por ejemplo, presupone rango completo. En este bloque «returns» significa «devuelve», el verbo de la API.
