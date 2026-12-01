# Notes on chapter_computational-performance/memory-precision.md#u01 (codex gpt-6.2-astra (low))

- 1b1b676a, 5ada6313 y b2e03f3d — «1B» se expresa como «1000 millones» o «mil millones» según el formato del bloque.
- b0871f33 — Falso positivo del aviso «numbers not found: 0 0». «~0.9B» y «~0.1B» equivalen a «unos 900 millones» y «unos 100 millones». La «M» que sigue a la fórmula se traduce como «millones» y la fórmula conserva su aproximación.
- aa99f4a4, eb40a02d y 4310cb60 — El original sitúa el pico al inicio de la pasada hacia atrás. El ejercicio `ex_mp-peak` acota esa conclusión para su modelo de capas idénticas, en el que la ubicación del pico depende de la relación entre los bytes de activaciones liberados y los bytes de gradientes reservados por capa.
- 618cc827 — La fórmula protegida omite el factor 4. Cada vector tiene anchura de ocho tercios de d y los cuatro suman aproximadamente 10.7d valores. La prosa atribuye el total al conjunto y conserva la fórmula del original.
- af24509a — El aviso de glosario sobre «batch sizes» marcaba «tamaños de lote», que expresaba el concepto. La edición incorpora la forma vinculante «tamaño del lote» mediante «dos valores del tamaño del lote».
- ba423f7c — Las cifras redondeadas de 905 y 511 KiB dan una diferencia de 394 KiB. Se mantienen los 393 KiB del original, que concuerdan con el tamaño aproximado de los dos tensores temporales.
- e1cca555 — El original presenta las tres técnicas como necesarias para alcanzar lotes globales de ese orden. Más adelante, la misma página alcanza 524 288 tokens con precisión mixta y acumulación de gradientes sin guardado selectivo de activaciones. Se conserva la afirmación de la diapositiva para que el editor resuelva la discrepancia en el original.
- 35341447 — Falso positivo del aviso «numbers not found: 1». «1.01B» equivale a «1010 millones».
- 2329f2cf — Los ordinales «1st & 2nd» se escriben con palabras en español, «primer y segundo».
- dfccf841 — La prosa inglesa menciona una multiplicación por la entrada. La traducción precisa que se usa su traspuesta, como indica la fórmula protegida.
- e4ccda04 — Los $4d$ corresponden al total de entradas residuales y salidas normalizadas que se conservan. El desglose del texto principal atribuye el guardado de las salidas a las proyecciones que las reciben.
- a3355120 y 7d0ef0b7 — El título explicita que 18.7d es el recuento de valores por token y por bloque. Los 149 KiB por token corresponden a ese recuento en fp32, con redondeo. Se conserva la expresión protegida de la viñeta.
- 08d5b1b3, 7a2b720e, a6e49bce, b2e03f3d, fab1402d, 082055f1 y 2a7f20b3 — Se usa «estado de entrenamiento» para el conjunto de pesos, gradientes y estado del optimizador, en consonancia con el título «Partición del estado de entrenamiento».
- 48502b17 — La fórmula protegida usa $a$ para un recuento de valores por token y por bloque. En 7a2b720e y fab1402d, $a$ se define en bytes por token y por bloque. Conviene distinguir ambas magnitudes en el original.
