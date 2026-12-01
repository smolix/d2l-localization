# Notes on chapter_builders-guide/custom-layers.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- c7d93d64: TensorFlow puede devolver ceros para los gradientes desconectados. Esos ceros coinciden con la derivada matemática en los puntos del ejemplo. En los saltos del redondeo, la derivada no existe.
- 2b442889: Quien devuelve `(output, grad_fn)` es el cuerpo de la función que se entrega al decorador. Quien llama a la función ya decorada recibe la salida.
- 0f66e764: Redondear cada peso verdadero por separado puede dar el óptimo entero en algunos casos. El original expresa como imposibilidad lo que es una falta de garantía.
- c96fb68c: La expresión mostrada usa la identidad como sustituta. Para otras reglas se puede personalizar toda la pasada hacia atrás, aunque el original exagera al afirmar que siempre es necesario. Por ejemplo, una operación de recorte diferenciable por tramos también puede aportar la derivada sustituta en una expresión con detención del gradiente.
- c9a34505: La pendiente es cero en el interior de cada escalón. Una diferencia finita que cruce un salto puede dar un valor distinto de cero.
- 7a0d7179: El código restaura el cabezal en un modelo que contiene una capa `RandomFeatures` nueva. La magnitud que aumenta es el error cuadrático medio.
- 028570e3: El recuento de 65 capas confirma que hay dos por bloque y una sola capa final para todo el modelo. Se conserva «8B» en el nombre Llama 3 8B y se expresa la cantidad como «8000 millones».
- 8917d87d: «8000 millones» expresa la cantidad abreviada como «8B» en el original. El porcentaje y el recuento dentro de las fórmulas se conservan literalmente.
- 3c243253: El checkpoint queda incompleto porque omite el búfer. El error de ejecución se produce al operar con tensores que quedaron en dispositivos distintos.
