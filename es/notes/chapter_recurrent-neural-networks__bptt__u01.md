# Notes on chapter_recurrent-neural-networks/bptt.md#u01 (codex gpt-6.2-astra (low))

- 73cf4fb4: Se incluye el caso del último estado, que recibe una sola contribución, de acuerdo con el pie de figura y la condición terminal de la recurrencia.
- 8dd8a3d1, e8de1fc6 y d8f2b09c: Para un minilote, cada paso aporta a cada gradiente de parámetros un producto matricial que suma un producto exterior por secuencia. El original dice «one outer product per step», formulación que corresponde a una sola secuencia.
- d041f7cf, 4c93226c y 411a1b53: El radio espectral determina la tasa exponencial asintótica. Los bloques de Jordan pueden introducir factores polinómicos, y la explosión de una contribución concreta requiere una componente en una dirección expansiva. Las fórmulas se conservan.
- ba77ea2b: Falso positivo del glosario. «Flattens out» describe la estabilización de la pérdida de validación por posición, por lo que corresponde «se estabilizaba». «Aplanar» se reserva para cambiar la forma de un array o tensor.
- bb10d0ce y 7a492e95: La única GEMM que se cuenta por paso es la multiplicación recurrente. La recurrencia también contiene el producto correspondiente a la salida, que puede calcularse por separado.
- 249fccea: Se omite «estricta» porque la derivada de tanh vale uno en el origen y allí conserva la magnitud del gradiente.
- 2f5122d5: Se matiza la atribución causal. La medición limita el alcance plausible del gradiente, pero el texto principal aclara que no demuestra por qué se estabiliza la pérdida después de dos o tres tokens.
- e9eb2e91: Se acota la afirmación a la protección frente a una actualización desmesurada. Limitar cada paso no garantiza por sí solo que toda la trayectoria permanezca acotada.
- d4306b64 y 4308db6a: La fila de la RNN básica presenta una contracción, por lo que el encabezado también admite ese caso. El factor cercano a 0.5 procede de la estimación para el experimento. La saturación por sí sola no determina ese factor.
- 2e2b0097: La ecuación del estado de celda corresponde a la LSTM. La GRU también tiene puertas, pero carece de un estado de celda separado. La jacobiana indicada corresponde al camino aditivo directo.
- 566c7afb: Se conserva «al disco unidad» porque la desigualdad del original sitúa los valores propios dentro del disco o en su frontera.
- 957d7954: Falso positivo del glosario. «Slices» es el verbo que describe cómo se divide la secuencia en segmentos contiguos. «Rebanada» designa una porción seleccionada de un array o una secuencia.
- 8fb22010: La independencia de los minilotes se presenta como supuesto para el SGD. El barajado por sí solo no garantiza independencia, por ejemplo, si se muestrea sin reemplazo.
- 83dedc98 y 85faa7e0: Se especifica una dirección propia dominante. El radio espectral por sí solo no determina cuánto cambia la norma de un gradiente general después de 31 transiciones.
- c0b51654: El crecimiento descrito presupone que el grafo se conserva para volver a recorrerlo. Si el framework libera los valores intermedios tras cada pasada hacia atrás, la siguiente pasada puede fallar antes de que se agote la memoria.
- 8593d284: Se explicita que el resultado depende de que la atenuación medida con ventanas de 32 tokens se mantenga tras volver a entrenar con ventanas de 128. El ejercicio de la página propone comprobar esa predicción.
- 83dedc98: Se conserva «en una dirección propia dominante», condición implícita en la respuesta que calcula el factor a partir del radio espectral.
a795fbbb. El costo $O(T^2)$ del original presupone reutilizar productos parciales. Si se evalúa cada producto desde cero, el número total de multiplicaciones crece como $O(T^3)$. Conviene precisar en el original qué se cuenta.
27d22530. Se especifica que el último estado recibe una sola contribución, en consonancia con el pie de figura y la condición terminal.
8d6f10ae. El retardo describe el origen temporal de una contribución al gradiente de los pesos compartidos. La diapositiva mide la norma del gradiente respecto al estado oculto y solo aporta una indicación indirecta de la magnitud de esa contribución.
