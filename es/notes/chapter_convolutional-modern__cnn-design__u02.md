# Notes on chapter_convolutional-modern/cnn-design.md#u02 (codex gpt-6.2-astra (medium))

- be3dded9: El encabezado inglés habla de abundancia de principios. La explicación y la analogía se refieren a la abundancia de redes que dan buenos resultados al seguir esos principios.
- ddfa313d: El aviso sobre «probability» era léxico. «Es más probable» expresaba la comparación y la revisión usa «probabilidad» de forma explícita. La ventaja es estricta en los umbrales donde las CDF se separan. En los extremos pueden coincidir.
- 1d6667d3, f3c273f3, 079fb53d, cb4d12bb: Para «bottleneck ratio», las decisiones de la página registran «factor», «razón» y «relación de compresión del cuello de botella». Se unifica esta unidad con «relación», la última forma registrada. La definición anterior de la página aún usa «factor».
- 622424c3: La fórmula del ejercicio redondea el logaritmo de la anchura relativa. Por eso el nivel geométrico más cercano se determina en escala logarítmica.
- d62d4759: El aviso de que falta «8» es un falso positivo. El extremo superior de «4.8--8.3M» se conserva en «entre 4.8 y 8.3 millones de parámetros».
- e9af2c80: Según el texto principal, la diferencia inferior a un punto porcentual corresponde a los errores medios. No se da una medida de la distancia entre las curvas.
- cb48bc48, 0f27bf18: El mínimo del 18 % en A frente al 19 % en B impide que B domine a A en todos los umbrales. Además, desde el mayor error observado ambas CDF valen 1. La pregunta y la respuesta limitan la desigualdad estricta al intervalo de interés por encima del 20 %. El original no especifica su extremo superior.
- d75d9eb7: Pasar de 16 a 10 hiperparámetros libres reduce su número en un 37.5 %. Sin una medida de la complejidad de búsqueda, no se deduce que esta se reduzca a la mitad. La traducción conserva la reducción que sí establece la tabla.
- 1d6667d3, f3c273f3, 079fb53d y cb4d12bb. La fórmula `groups = (c_i / b) // g` da la anchura interna como `c_i / b`. Por tanto, «factor de compresión del cuello de botella» sustituye a «relación de compresión» en la nota anterior. `g` cuenta canales por grupo.
- fa285b89: El aviso es un falso positivo. La forma vinculante para «coupled weight decay» es «decaimiento acoplado de pesos». El adjetivo «acoplado» impide que el comprobador encuentre la secuencia literal «decaimiento de pesos».
