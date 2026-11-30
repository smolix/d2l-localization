# Notes on chapter_convolutional-modern/efficient-convnets.md#u01 (codex gpt-6.2-astra (medium))

- a3a1ebfa: Los avisos sobre 15.3 y 460 se deben al cambio de escala. «15.3 billion» equivale a «15 300 millones» y «460 billion», a «460 000 millones».
- 9f0aa01c: El original califica de exacto el factor 8.4. El cociente entre 147 456 y 17 536 es aproximadamente 8.41, por lo que se presenta la cifra redondeada como aproximación.
- 2e418b6b: El aviso sobre 0.57 se debe al cambio de escala. «0.57 billion» equivale a «570 millones».
- 9bb59df6: El intervalo de resoluciones que cita el original va de 96 × 96 a 24 × 24. El código también aplica convoluciones densas a 12 × 12 en la última etapa de `VGGSmall`. Conviene revisar el extremo inferior en la fuente.
- 58314379: La abreviatura «15B» del título equivale a «15 000 millones».
- 62dd1f60: La diferencia entre el 70.6 % y el 71.5 % es de −0.9 puntos porcentuales. Se conserva el signo de porcentaje de la expresión matemática protegida. En esta diapositiva, la B dentro de las expresiones matemáticas representa mil millones.
- 0b190196: La fórmula cuenta todos los pesos, pero solo las MAC de una posición espacial de salida. Para obtener las MAC de la capa completa habría que multiplicar por el número de posiciones.
- 1145c70e: «Speedup» designa aquí la reducción teórica del número de operaciones. La medición del tiempo de ejecución se presenta por separado.
- 0e5df5cd: El factor de 8.8 compara los números de pesos de los siete bloques. Los 542 474 parámetros corresponden a toda la red.
- af9cadc9: El aviso sobre 49 es un falso positivo. «49.1M MACs» figura como «49.1 millones de MAC», con el mismo valor y la misma unidad.
- 4de6e61c: Los factores elevados a φ se aplican a las dimensiones de la arquitectura de base y expresan el cambio acumulado tras φ pasos.
- c3fd22ce y 768dd916. Al nombrar las dos operaciones en la introducción, sus primeras menciones pasan a c3fd22ce. Añádanse allí las glosas «(en inglés, depthwise convolution)» y «(en inglés, pointwise convolution)».
- 8f1af9d0. El original menciona tanto ResNet como ResNeXt, pero describe la convolución espacial de ambas como densa. En ResNeXt esa convolución es agrupada.
- 75e96104. La dimensión de las imágenes precede al nombre del modelo en la traducción para que «en Fashion-MNIST» identifique el conjunto de evaluación.
- 350d827e y 75e96104. El identificador protegido `VGG-style, narrow` corresponde a la fila «Estilo VGG, estrecha» de la tabla.
