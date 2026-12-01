# Notes on chapter_convolutional-neural-networks/conv-layer.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:45 UTC)

- 24a25ec4: Se coloca $\mathbf{Y}$ antes de $2 \times 2$ para nombrar la salida antes de indicar su tamaño.
- 405695e8: «Every unpadded convolution shrinks spatial dimensions» requiere una precisión. Con stride 1, un núcleo de anchura o altura 1 conserva la dimensión correspondiente. El detector de esta página, por ejemplo, conserva la altura.
- 92688a0c: `[1, -1]` precede al tamaño $1 \times 2$ para nombrar el núcleo antes de indicar sus dimensiones. La equivalencia al voltear el núcleo se refiere a la familia de funciones que se puede aprender. Un mismo núcleo fijo puede producir salidas distintas.
- 7f0defaa: Falso positivo del glosario. «Multiplicación por una matriz de pesos de Toeplitz» identifica la matriz que multiplica al vector de entrada. «Multiplicación de matrices» es el nombre genérico de la operación.
- e3aa1086: El aviso sobre la cifra 1 corresponde a «una sola», que concuerda con «activación» en la comparación.
- 293436eb: El aviso sobre la cifra 1 corresponde a «un solo camino», que conserva el énfasis del original.
- f47d181e: Se precisa «aproximadamente gaussiana», como en el texto de la sección. Con un número finito de capas, el perfil es discreto.
- 16976d18, 250d6877: Las fórmulas dan la profundidad mínima para que el lado teórico alcance al menos 28 píxeles. En ambos casos llega a 29. Si se pretende aplicar todas las capas a la imagen de 28 × 28, hace falta relleno para que exista la última unidad de salida. Se conserva la notación original y se identifica el mínimo en la respuesta.
- 3af8acd0: Se coloca $3 \times 3$ antes de la fórmula para indicar primero a qué capas se aplica la igualdad.
