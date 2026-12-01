# Notes on chapter_convolutional-modern/alexnet.md#u01 (codex gpt-6.2-astra (medium))

- dd27076e: se menciona primero el tamaño de la imagen de origen y después el del recorte para aclarar qué se extrae de qué. Por eso se invierte el orden de esas dos expresiones matemáticas.
- dd27076e, adbb222c: se conserva el recuento de 2048 vistas del original. Depende de que se admitan 32 posiciones iniciales por eje. Si se incluyen ambos extremos, un recorte de 224 píxeles en un lado de 256 tiene 33 posiciones posibles.
- 1f8fbf30: la cota sobre la derivada de la sigmoide implica una cota superior para el producto de las derivadas. El factor puede ser menor que $4^{-K}$.
- 84c209f6: «cosine warmup» abrevia la programación completa. El calentamiento es lineal y el decaimiento posterior es cosenoidal.
- f5026552: el aviso «numbers not found: 1» es un falso positivo. «1.2M images» se conserva como «1.2 millones de imágenes» y «one network» como «una sola red».
- 17fc5dc9: el factor $3\times$ corresponde al costo conjunto de las pasadas hacia adelante y hacia atrás. Según el texto y la fórmula de la página, la pasada hacia atrás por sí sola cuesta el doble que la pasada hacia adelante.
- 948d8324: «faster convergence» resume el experimento de CIFAR-10 citado en 1f8fbf30. El factor seis corresponde al tiempo necesario para alcanzar el mismo error de entrenamiento en la comparación con la tangente hiperbólica.
- 36bbc3db: con dropout de probabilidad 0.5, la mitad es una proporción esperada. La traducción lo precisa con «en promedio».
- 54722b4a y 3c73d9cc: la decisión editorial del capítulo resuelve la discrepancia con el registro anterior de AlexNet. MAC designa una operación de multiplicación y acumulación. Las tablas ca5784dc y fab4af05 cuentan «operaciones de multiplicación y suma», tal como indica su encabezado inglés «multiply-adds».
