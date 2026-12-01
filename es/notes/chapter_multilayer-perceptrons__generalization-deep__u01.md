# Notes on chapter_multilayer-perceptrons/generalization-deep.md#u01 (codex gpt-6.2-astra (medium))

- 252d352b: «Por qué estos modelos generalizan» expresa el sustantivo inglés «generalization» mediante el verbo. La dimensión VC es la medida de capacidad en la que se basan las cotas citadas.
- 749683d0: La conclusión de norma mínima presupone una inicialización en cero. Con la pérdida logística en datos separables, la pérdida tiene ínfimo cero y el resultado de convergencia se refiere a la dirección de los pesos.
- a90b446d: La dependencia exclusiva respecto de la clase de hipótesis se refiere al término adicional una vez fijados el tamaño de la muestra y el nivel de confianza.
- f8ea95b9, 3fc66d3e: El singular de «clasificador del vecino más cercano» expresa el 1 del nombre inglés. La ausencia del dígito en español es intencional.
- f2d17f43, bb639f5f: El producto de la inversa por la matriz de etiquetas es la solución exacta del sistema. La división por el menor valor singular afecta a la componente del ruido en la dirección singular correspondiente.
- f2d17f43, 9aeadd02: La dimensión indicada corresponde al espacio afín de soluciones para cada salida. Las diferencias entre esas soluciones forman el espacio nulo.
- 62e29c84, f32160e9: La fórmula da la norma al cuadrado. La comparación entre las normas sí es estricta. En f32160e9, «al converger» expresa «at convergence» mediante el verbo.
- 13a028a2, 15bbbbb2, 04fe0a0e: La dirección del vector de pesos converge a la normal al hiperplano separador. Se precisa esta relación geométrica en el texto, la figura y la diapositiva.
- ca0aa3db: El término adicional también depende del nivel de confianza, que se mantiene fijo al comparar los dos etiquetados.
- 0c91e187: La diapositiva inglesa atribuye a los MLP generales los resultados exactos de norma mínima y margen máximo. El texto los demuestra para modelos lineales y muestra experimentalmente el aprendizaje de la señal antes que el ruido en el MLP.
- 5b849fbd: «Traces a U-curve» significa «describe una curva en U». La coincidencia con el término matricial «traza» es un falso positivo.
- aa3f1bc5: Que el descenso de gradiente encuentre el mismo interpolador explica cómo obtenerlo sin regularización explícita. Por sí solo, ese resultado no explica su error de prueba. Se ajusta la pregunta a la demostración que sigue.
- 3fc66d3e: La suavidad local se refiere a las probabilidades de clase en torno a la entrada. Las regiones de Voronoi determinan qué vecino se elige.
- 29a93567: El factor exponencial describe la contribución asintótica de cada ejemplo al gradiente. La convergencia de la dirección permite que el error de prueba siga bajando, sin garantizar un descenso continuo.
- El título «Summary: Generalization in Deep Learning» figura en el índice del capítulo y carece de ancla en esta unidad. Le corresponde «Resumen de la generalización en el aprendizaje profundo».
