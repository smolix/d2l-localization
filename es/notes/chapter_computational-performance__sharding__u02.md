# Notes on chapter_computational-performance/sharding.md#u02 (codex gpt-6.2-astra (low))

- 982e1a82: El original atribuye las tres mediciones al proceso 0. La traducción sigue el código, que calcula `peak_bytes` como el máximo entre todos los procesos y toma `times` y `comm` del proceso 0.
- b010f490, 9256a6b5: La descripción del original supone que existe un eje de tamaño divisible por $k$. El código usa `P()` y replica el tensor si no encuentra ninguno.
- a083b8f3: Falso positivo del glosario para «prediction → predicción». Aquí se trata de una estimación teórica del tiempo de ejecución, expresada con «predijimos en el cálculo teórico».
- 104ab75c, 982e1a82, 1f9dc34e: «Rank» designa un proceso distribuido. Las entradas «rango» de una matriz y «orden» de un tensor corresponden a otros sentidos.
- 1148a2a5, a083b8f3, 8f6ea900: Los «kernels» de NCCL son rutinas de GPU. La entrada «núcleo» corresponde al sentido convolucional.
- 8f3c0a63: La tabla citada indica el estado por GPU al final de la pasada hacia atrás. Para comparar las operaciones colectivas y el pico de memoria hacen falta datos adicionales.
- d13a5945: «Unidimensional» conserva el significado de «1D». Si el control numérico señala la ausencia del dígito, se trata de un falso positivo.
- f98d8942: «2,048» se escribe «2048» en español. «Schedule» designa aquí la planificación de las operaciones para solapar comunicación y cálculo.
- b42d90d7: El factor dos entre el tamaño del resultado HLO y los bytes enviados corresponde a all-gather. Para reduce-scatter, el original indica 3.8 GB tanto de resultado como de envío. Se conservan las cifras de la diapositiva, que usa 11.3 GB en el total frente a los 11.5 GB del cálculo anterior.
- 30c55f2f: Los 21.4 GiB de los dos estados caben por sí solos en 24 GiB. El fallo que afirma el original depende también de la memoria que ocupen las otras asignaciones.
- 5f61af62: La ocultación completa se refiere a la transferencia solapada del bloque siguiente. El all-gather inicial de la pasada queda fuera de ese solapamiento, como muestra la fórmula del ejercicio 4.
- 4c286512: «1B» se expresa como «1000 millones» según la convención española. Si el control numérico señala la ausencia de «1», se trata de un falso positivo.
- 273274b6: Las cifras describen las fases de comunicación del paso. Cada fase agrupa las operaciones correspondientes a los bloques del modelo.
- f7c44630: El 90 % se refiere al tiempo transcurrido del paso en la GPU 0, según el desglose de la diapositiva. El pico de memoria se expresa por GPU.
