# Notes on chapter_builders-guide/custom-layers.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- 9beb757b: El aviso sobre la cifra 8 es un falso positivo. «8 billion» equivale a «8000 millones».
- 113b57c0, 7cb19041: Con ganancia unitaria y una constante positiva en el denominador, la media cuadrática de la salida se aproxima a uno cuando la media de los cuadrados de la entrada es mucho mayor que esa constante. Para entradas muy pequeñas puede ser cercana a cero.
- a452fff6, eb7a5f86: La proyección geométrica exacta corresponde a dividir una entrada no nula por su media cuadrática sin añadir la constante de estabilización.
- 7cb19041, 4ce1f4b3, c8f365f4: Con el épsilon positivo del código, las salidas para los dos vectores del ejemplo coinciden al redondearlas a tres decimales. La invariancia exacta ante cambios de escala positivos corresponde al caso de épsilon cero y entrada no nula.
- c8f365f4: Los avisos sobre «1» e «initialization» son falsos positivos. «Un solo paso del optimizador» conserva el recuento, y «su valor inicial» identifica el valor asignado a cada parámetro durante la inicialización.
- 2c2d5101: El original atribuye la aproximación a los parámetros aleatorios fijos. Como muestra el ejercicio de esta página, son los productos escalares entre vectores de características los que aproximan los valores de la función núcleo.
