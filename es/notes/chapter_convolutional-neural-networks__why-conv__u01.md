# Notes on chapter_convolutional-neural-networks/why-conv.md#u01 (codex gpt-6.2-astra (medium))

- eef99ec7: «Unordered vector» se traduce como «vector de números sin estructura espacial». El aplanamiento conserva el orden de los elementos, pero el vector por sí solo no indica qué píxeles eran vecinos en la cuadrícula.
- f4f8e981: El recuento supone que las unidades de salida se evalúan dentro de la imagen original. La demostración precedente admite cualquier posición de la cuadrícula infinita.
- 1eac75f5: Las dos cifras cuentan únicamente los pesos. El número total de parámetros también incluye los sesgos, como indica el párrafo anterior.
- 3a97f384: Los 36 TB del original presuponen tres canales tanto en la entrada como en la salida. Así se obtienen nueve veces los 4 TB del caso de un solo canal.
- a41b1c52: «Commutation invariant» designa aquí la igualdad entre los resultados de los dos caminos del diagrama. La propiedad demostrada es la conmutación del filtro con la traslación.
- 8371d424: El símbolo $\mathbf{W}$ precede al tamaño $8 \times 8$ según la convención española para nombrar matrices. El cambio de orden conserva ambos tokens.
- 46b9cb0b: La diapositiva omite el paso que relaciona los dos pares de índices. En la demostración se toman las coordenadas iniciales del impulso como desplazamientos relativos.
- 15bdabe2: El original dice «linear layer». La proposición admite un sesgo escalar distinto de cero, por lo que la capa descrita es afín.
- d1306670 y 19279bc2: En la matriz finita del panel (c), la primera y la última fila contienen solo dos de los tres pesos del núcleo. La compartición consiste en usar el mismo peso para un mismo desplazamiento donde exista la muestra correspondiente.
