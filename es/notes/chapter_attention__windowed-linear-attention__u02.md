# Notes on chapter_attention/windowed-linear-attention.md#u02 (codex gpt-6.2-astra (low))

- 1bd57f3e: La fórmula da el campo receptivo teórico. La sección precedente distingue ese alcance de la influencia efectiva de los tokens lejanos.
- 5486f914: Se especifica que el entero es positivo porque una ventana de anchura cero no satisface la fórmula del recuento.
- 5486f914: La advertencia «numbers not found: 1,000» es un falso positivo. La edición española escribe 1000 sin separador de millares en números de cuatro cifras.
- 371f2083: Se mantiene «en general» porque el mapa ReLU sí puede producir un vector one-hot si solo una clave tiene producto interno positivo con la consulta transformada.
- ffa857b6: Al contar ambos componentes del estado, la igualdad exacta de memoria se daría a una longitud no entera de 2113.0078125 tokens. El ejercicio pide la primera longitud entera a la que la caché ocupa al menos la misma memoria.
En 5486f914 se explicita una condición que falta en el original. La fórmula de la ventana supone que cada bloque tiene más de un elemento por lado. Si el bloque contiene un solo elemento, cada consulta abarca como máximo su propia posición y las k − 1 anteriores.
