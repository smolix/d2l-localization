# Notes on chapter_recurrent-modern/linear-recurrence.md#u02 (codex gpt-6.2-astra (low))

- 9229226f, 96784ed1, 23b396e6, aa6883e8, 4fa8a54c: Las decisiones de página recogen «eficiente en trabajo» y «de trabajo óptimo» para *work-efficient*. Se aplica la decisión específica para algoritmos paralelos, «de trabajo óptimo», que indica que el trabajo total tiene el mismo orden asintótico que en el algoritmo secuencial óptimo.
- 388695b3, 01a6b062, 01a6b062-2: La linealidad se refiere al costo por secuencia. Al mantener fijo el número de tokens por lote, duplicar la longitud reduce a la mitad el número de secuencias.
- 2cde00c0, 4c1e8020: El original menciona solo las puertas. La derivación anterior también elimina la dependencia del candidato respecto al estado previo. Se explicita esa condición para que el resumen concuerde con la recurrencia afín.
- 23b396e6, 403d9a05, efc0d2c6: Los $T - 1$ pasos cuentan las combinaciones del barrido secuencial cuando el primer elemento ya es el primer prefijo. El bucle de recurrencia del código, que parte de un estado inicial, ejecuta $T$ actualizaciones. Se conserva $16{,}383$ en la respuesta y se precisa qué se cuenta.
- 5918dffe, 86ea1fb2: La duplicación describe el modelo de latencia fija por paso de la ruta crítica. La medición presentada en la página sigue esa tendencia de forma aproximada.
- 031dfb5f: El original omite el sujeto de «flat wall-clock time». La comparación empírica atribuye la curva plana al barrido en árbol de XLA y registra un aumento de tiempo para el barrido por duplicación de PyTorch.
- 437c2a0c, 86ea1fb2: Una advertencia que exija «núcleo» sería un falso positivo. *Kernel* designa aquí una rutina de GPU y el préstamo está previsto en la guía.
- 8351519d: Una advertencia por *split* sería un falso positivo. Es el verbo «divida» aplicado a una secuencia. La entrada «partición» designa un subconjunto de datos.
- c6872e78, 23b396e6: Una advertencia por *count* sería un falso positivo. La consigna pide contar operaciones o rondas y se traduce con el imperativo «cuente». La entrada «recuento» corresponde al sustantivo.
- 587b593e: Una advertencia por el cambio de `16,384` a `16 384` sería un falso positivo. El título aplica la agrupación española de millares. Las cifras dentro de las fórmulas conservan la grafía original.
2cde00c0 — El tamaño del estado es constante respecto a la longitud de la secuencia. La tabla de costos expresa su dependencia de la anchura como $O(d)$.
36fa3d1f — El costo indicado corresponde a una combinación de dos pares. Componer un segmento completo requiere combinar los resultados de sus pasos.
