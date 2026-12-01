# Notes on chapter_multilayer-perceptrons/mlp.md#u01 (codex gpt-6.2-astra (medium))

- f0655a23, 5cf723dc: La monotonía también admite una puntuación constante cuando el peso de la coordenada es cero.
- bc5dfcbc: El conjunto de pares binarios contiene los cuatro vértices del cuadrado unitario. El original identifica el cuadrado entero con ese conjunto.
- 10a4ad8a: Los 203 530 parámetros corresponden al MLP completo, incluida la capa de salida. La razón respecto a los 7850 parámetros de la regresión softmax es aproximadamente 26.
- a0d650b2: La advertencia sobre el numeral «1» es un falso positivo. «Una sola unidad oculta» conserva la cantidad y el énfasis del rótulo.
- 7a38b314: Todas las bisagras indicadas tienen pendiente cero a la izquierda del primer nudo. El sesgo fija la altura. Para representar cualquier pendiente inicial hace falta además un término lineal.
- 5d6319af: La advertencia sobre el numeral «1» es un falso positivo. «De una sola capa oculta» conserva la cantidad. Se explicita que la tolerancia se fija antes de elegir el MLP.
- 811c3435: Los 1024 tramos exigen 1023 cambios de pendiente. El recuento demuestra una cota inferior para el número de unidades, como indica el cuerpo de la sección.
- 8c5f46ca: Se explicita la continuidad de la activación, hipótesis del teorema enunciado en 5d6319af que el original omite aquí.
- 0eb4ee53: Las activaciones se saturan en ambas colas y sus derivadas tienden a cero, como indica la fórmula.
- f2e3aa81: El mínimo cercano a −0.75 corresponde a GELU. SiLU alcanza su mínimo cerca de −1.28.
- b3822f9b: La fracción del gradiente que se conserva tiene una cota superior, ya que cada derivada aporta un factor de como máximo un cuarto.
- c1c560ad: La derivada de GELU en +4 vale aproximadamente 1.00050 y se redondea a 1.001 con tres decimales. La igualdad del original se aplica a ReLU y ReLU con fuga.
- 34ab9199: El original exige una activación no lineal en toda capa oculta. La identidad demuestra que una capa afín puede combinarse con la transformación afín adyacente sin ampliar la clase de funciones representables.
- a6318691: El original usa K tanto para el conjunto compacto como para el número de capas. Se conservaron las fórmulas y se identificó cada sentido en el texto.
- 6e74a524: Las pendientes indicadas son exactas para ReLU. En GELU son límites cuando la entrada tiende a más o menos infinito. Ambas funciones evitan la saturación en la cola positiva.
- 3caa76ff: En este ejemplo se eligen los pesos explícitamente. La capa oculta transforma los puntos y la capa de salida distingue las clases mediante una recta en el espacio oculto.
- a3affb0c: El gradiente de los pesos de la unidad se anula mientras todas sus preactivaciones sean negativas. Los cambios en capas anteriores pueden modificar esas preactivaciones.
- c1458931: La sigmoide produce valores entre cero y uno, adecuados para probabilidades y puertas multiplicativas. La tangente hiperbólica admite valores negativos y se usa para acotar los valores candidatos del estado recurrente.
