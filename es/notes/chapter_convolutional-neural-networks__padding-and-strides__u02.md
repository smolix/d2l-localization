# Notes on chapter_convolutional-neural-networks/padding-and-strides.md#u02 (codex gpt-6.2-astra (medium))

- b8c52bcd: La distribución del relleno y el desplazamiento del centro corresponden al núcleo de tamaño 3 del ejemplo anterior. La cantidad de relleno depende del tamaño del núcleo.
- 1efa53f7: Las ventanas sin relleno cubren toda la entrada solo si cada dimensión espacial es múltiplo del tamaño del núcleo en ese eje. El ejemplo cumple esta condición.
- f1d9d49c, ed79abf2: El «2.» que abre el segundo bloque completa la comparación del primero. Conviene unirlos en el original para evitar que Markdown lo interprete como un elemento de lista.
- 3e852a96: El factor 16 describe la reducción del número de posiciones de la salida final en 2D al omitir los efectos de borde. El ahorro de cálculo de toda la pila depende también del costo de las capas anteriores.
- d7036035: En la respuesta (2), las dos primeras igualdades equiparan una longitud escalar con una forma bidimensional. Se conservaron las expresiones protegidas. Las longitudes por eje son 112 y 56, respectivamente.
- b8219f6e: El factor cuadrático corresponde a aplicar el mismo stride en los dos ejes espaciales. La reducción puede ser aproximada por el redondeo del número de posiciones en cada eje.
- 53776224: La fila inglesa omite la condición del ejemplo. El crecimiento exponencial descrito se obtiene al duplicar la dilatación en cada capa.
- 5c6bc7dd: El aviso sobre «pooling layers» es un falso positivo. En «capas convolucionales y de pooling», ambas expresiones comparten el sustantivo «capas».
b3e58ac7 — El stride 1 conserva el espaciado entre posiciones de salida. Para conservar también la altura y la anchura de la entrada, hace falta el relleno correspondiente al tamaño efectivo del núcleo.
c8829717 — El original llama «offsets» a las coordenadas de las posiciones muestreadas. Los desplazamientos respecto al centro son los incrementos de cada coordenada.
5ec9d0bc — El producto de los números de canales de entrada y de salida interviene en el costo de cálculo y en la memoria de los pesos. La memoria de las activaciones depende de la forma de los mapas de características.
