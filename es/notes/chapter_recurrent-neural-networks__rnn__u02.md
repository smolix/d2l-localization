# Notes on chapter_recurrent-neural-networks/rnn.md#u02 (codex gpt-6.2-astra (low))

- 4bf033dd: Falso positivo del glosario. «Pérdida media de entropía cruzada» conserva el término «pérdida de entropía cruzada» con el modificador que traduce «mean».
- 3dc8aab1: Falso positivo del glosario. «Transposes» funciona como verbo y corresponde a «transpone». La entrada «transpuesta» corresponde al sustantivo.
- 22d48032: La RNN reutiliza la función de transición, pero su matriz jacobiana puede variar de un paso a otro porque se evalúa en estados distintos. La traducción precisa qué se comparte.
- cfd7668e: Según el código, $T = 32$ indica el número de tokens de cada ventana. El tamaño del minilote se fija por separado con `batch_size=1024`.
- 24a5e874: «Half that value» tiene un antecedente ambiguo. La traducción toma como referencia la perplejidad de validación tras diez épocas y compara ambas perplejidades en el mismo punto del entrenamiento.
- 0a3bc933: Falso positivo del control numérico. «1027» conserva el valor de «1,027» sin separador de millares, como prescribe la guía para los números de cuatro cifras.
- d7067204: Falso positivo del glosario. «Transposes» funciona como verbo y corresponde a «transpone». La entrada «transpuesta» corresponde al sustantivo.
- c9f625f4: Los logits cercanos a cero dan probabilidades aproximadamente uniformes. La uniformidad exacta que indica el original requiere que todos los logits sean iguales.
- 16056a85: «223 000» y «50 000» desarrollan «223k» y «50k» con la agrupación española y conservan los valores del original.
- 0d4aa0ef: «Sparse» se refiere a las pocas posiciones que aportan gradiente a cada fila. Los vectores de la tabla de embeddings son densos.
- 2d97b70a: El aviso sobre «varianza» se debe a una imprecisión del original. Adam ajusta el tamaño de paso por coordenada mediante una estimación del segundo momento no centrado del gradiente. La traducción conserva esa corrección.
- 03bb7cbf emplea «desplazamiento euclidiano relativo», igual que 1fa5b557. Ambos bloques miden la norma del cambio de cada fila dividida por su norma inicial.
- e5c35f8b traduce «3-gram» como «modelo de trigramas», en consonancia con la sección de modelos de lenguaje. El 3 queda expresado en el nombre del modelo.
