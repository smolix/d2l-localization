# Notes on chapter_computational-performance/sharding.md#u01 (codex gpt-6.2-astra (low))

- 4cf89bb8: El aviso de que falta «1» es un falso positivo. «1B» equivale a «1000 millones» y «1.92B» a «1920 millones» de parámetros.
- d07e7ede: El aviso de que falta «1.92» es un falso positivo. «1.92 billion» equivale a «1920 millones».
- 146dff2a: El original agrupa las dos pasadas en una sola oración. El ciclo de vida de la figura aclara que reduce-scatter se aplica a los gradientes al terminar la pasada hacia atrás del bloque.
- 66919a60: El original describe el volumen transferido como una «sum». Las fórmulas indican el número de bytes que transfiere cada GPU para calcular la suma.
- 974ac1de: «1B» se expresa como «1000 millones». Se conserva la notación de las fórmulas y se nombra la RTX 4090 antes de indicar su capacidad.
- 378ce7de: El aviso de que falta «1» es un falso positivo. «1.9B» equivale a «1900 millones» de parámetros.
- e71ed503: El aviso sobre «predictions» es un falso positivo. Aquí «paper predictions» designa estimaciones teóricas de memoria y tiempo, y la entrada «predicción» del glosario se refiere a la salida de un modelo para una entrada dada.
- `ffae7134` — El aviso sobre «prediction» es un falso positivo. Aquí se calcula una estimación teórica del pico de memoria a partir del estado, las activaciones y los pesos reunidos. La entrada «predicción» del glosario corresponde a la salida de un modelo para una entrada dada.
