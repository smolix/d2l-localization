# Notes on chapter_builders-guide/model-construction.md#u01 (codex gpt-6.2-astra (medium))

- 7d9b893f: El aviso numérico se debe a la traducción de «8 billion» como «8000 millones». Ambas expresiones representan la misma cantidad.
- 3e7fa56c, d311ca34: «Edge» designa una arista del árbol de módulos. La entrada «borde» corresponde a imágenes. En el pie de figura, «camino» designa el recorrido por las aristas. En la diapositiva, «ruta» designa el identificador formado por los nombres.
- 1edf8555: `X` precede a $2 \times 20$ para presentar el lote por su nombre antes de indicar su tamaño.
- 62645375: El aviso sobre «initialization» es un falso positivo. «Conservan sus valores iniciales» expresa que los pesos mantienen los valores que recibieron al inicializarse.
- 885a4b19: El aviso sobre «initialization» es un falso positivo. «Inicializarlo» expresa la operación y mantiene el paralelismo con los demás infinitivos.
- 58cac2e5: En el original, «its weights» también aparece como sujeto de «keep training-mode Dropout/BatchNorm». El modo de entrenamiento corresponde a Dropout y BatchNorm.
- 7b7d3c1c: `nnx.state(net, nnx.Param)` muestra los parámetros de los módulos hijos registrados. La traducción precisa qué aparece en ese estado y reserva `nnx.Dict` para las colecciones con claves.
3e7fa56c, d311ca34: La nota anterior sobre «camino» en el pie de figura queda sustituida. Ambos bloques usan «ruta» para la sucesión de nombres que identifica un parámetro desde la raíz.
