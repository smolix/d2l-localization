# Notes on chapter_convolutional-modern/blocks.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:52 UTC)

- c178d69b: «Trace» significa aquí seguir los cambios de forma de los tensores a través de las capas. El aviso sobre «traza», la suma de la diagonal de una matriz, es un falso positivo.
- def88d1b: El programa del optimizador controla la tasa de aprendizaje. La traducción explicita ambos términos y conserva la distinción entre el programa común y la tasa máxima elegida para NiN.
- 39cf5573: «Se pueden concatenar a lo largo del eje de canales» expresa mediante un verbo la operación que el original llama «channel concatenation». El aviso por la ausencia del sustantivo «concatenación» es un falso positivo.
- 4b90a4d9: La última convolución produce puntuaciones por posición. Su media espacial da el logit de clase. La ReLU puede anular el gradiente respecto a los pesos del canal incluso cuando el gradiente de la pérdida respecto al logit es distinto de cero.
- e84c07b7: La condición debe cumplirse en todo el conjunto de datos. Que el gradiente de los pesos del canal sea cero en un paso no garantiza que la clase quede inactiva para siempre, pues las capas anteriores aún pueden cambiar sus entradas.
- c3881a33: Se conserva la salvedad de 9700d406. Los efectos del borde y del stride pueden cambiar las puntuaciones al trasladar el objeto, incluso con global average pooling.
- 9026cd16: Hay cuatro ramas y tres tamaños de ventana espacial. La convolución de 3×3 y el max pooling de 3×3 usan ventanas del mismo tamaño.
- 5f7fef73: «Network in Network (NiN)» coincide con el original porque es el nombre de la arquitectura.
- b3ed955f: Las 22 capas con pesos corresponden al camino más largo de toda la red, como precisa a9a0d159.
- 3ae062cf: «Cinco arquitecturas» cuenta las familias de redes. La tabla tiene seis filas de modelos porque presenta por separado VGG y PooledVGG.
