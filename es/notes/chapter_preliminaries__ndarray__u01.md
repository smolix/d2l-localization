# Notes on chapter_preliminaries/ndarray.md#u01 (codex gpt-6.2-astra (medium))

- 81342bbc: El aviso sobre la cifra 1 corresponde a «1-tuple». «Una tupla con un solo componente» expresa esa cantidad. El vector tiene 12 elementos.
- 2d211507: El comprobador interpreta «slices» como el sustantivo «rebanadas». Aquí es un verbo y «con `images[:32]` seleccionamos las primeras $32$ imágenes» describe la operación.
- 09daef49, e717b5a8: `X` precede a $3 \times 4$ para presentar el nombre de la matriz antes de sus dimensiones.
- 0e43cefb: «One or more axes» excluye los tensores escalares de cero ejes que se introducen en 406bcdec. La traducción evita imponer ese mínimo.
- 019626e5: `tf.random.set_seed` restablece la semilla global que usan las operaciones aleatorias de TensorFlow. Describirlo como un reinicio del objeto generador global confunde dos API distintas.
- 5f2e805b: Un cambio de forma conserva el orden de los elementos. En el ejemplo, mover un eje de longitud uno puede dar exactamente los mismos valores y la misma forma que una transposición. Se evita la afirmación absoluta «can never».
- 2b63bbe6: Los ocho bits de exponente evitan la pérdida de rango asociada a un exponente más corto. El formato aún puede desbordarse.
- d23bfc02: La unidad contiene la respuesta 2, pero las expresiones que se pide analizar pasan de la 1 a la 3. Conviene comprobar que la segunda expresión figure en la diapositiva renderizada.
- e04a7045, e6c6443f, d23bfc02: La selección determina la forma de salida en todos los frameworks del ejemplo. Compartir el búfer mediante una vista y sus strides depende de la implementación.
- 41758b1c: La compilación puede reutilizar un búfer para la actualización. Conservar un argumento de entrada que todavía se necesita puede exigir una copia.
- f0185de3: La selección de un elemento por fila se debe a los índices concretos del ejemplo. En general, los índices de fila pueden repetirse u omitir filas.
- 3e65fa0e: Un tensor no contiguo también puede admitir un cambio de forma sin copia si sus strides son compatibles con la forma solicitada.
