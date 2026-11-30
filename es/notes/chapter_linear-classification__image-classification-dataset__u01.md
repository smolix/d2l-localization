# Notes on chapter_linear-classification/image-classification-dataset.md#u01 (codex gpt-6.2-astra (medium))

- 246f68c9: Las dos formas incluyen el eje de lote $n$. Por eso, la traducción atribuye esas formas al minilote completo y las dimensiones espaciales a cada imagen.
- 5d22d1a4: Fashion-MNIST publica una partición de entrenamiento y otra de prueba. El título indica el uso de ambas en esta sección para evitar que se interprete que existe una partición oficial de validación.
- 432b519e: El aviso sobre «batch sizes» correspondía a la variante «tamaños de lote». La revisión usa «tamaño del lote», tal como figura en el glosario, para los dos valores de la misma variable.
- 074c68ab: Comprobar `len(dataloader)` permite detectar la duplicación si aumenta el número de lotes. Si unas imágenes sustituyen a otras y se conserva la longitud, también hace falta comprobar los índices.
- 29bb5206: Los 188 MB corresponden solo a las imágenes de entrenamiento, como indica aa5474af. Se explicita el referente porque la fila incluye también la partición de validación.
- afc26c27: La desigualdad da una cota inferior para el tiempo por época y, para una cantidad fija de imágenes, una cota superior para el throughput.
6bf891a9: El destino de `chap_classification_generalization` aparece como una sección en el recorrido del capítulo, aunque el identificador lleva el prefijo `chap_`. La referencia entre paréntesis funciona con cualquiera de los dos rótulos.
