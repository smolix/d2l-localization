# Notes on chapter_builders-guide/init.md#u01 (codex gpt-6.2-astra (medium))

- 031a2497: La comparación y el código indican que «standard Gaussian» designa aquí la gaussiana sin truncar con la desviación estándar elegida para los pesos.
- 3070ac10: El aviso sobre «standard normal» se debe a una contradicción del original. La normal estándar tiene desviación estándar uno, mientras que el código usa 0.02. «Distribución normal» concuerda con el código y con el cálculo posterior.
- 708ae98b: El aviso sobre «kernel» usa la acepción convolucional. En esta capa densa de Keras corresponde «matriz de pesos».
- a166fe8a: El aviso sobre «kernel» usa la acepción convolucional. En esta capa lineal de NNX corresponde «matriz de pesos».
- aef389a6: El aviso sobre «kernels» usa la acepción convolucional. La diapositiva describe la forma de las matrices de pesos de las capas densas de Keras y NNX.
- 99a6e699: La ausencia de correlación es una propiedad de las señales. En el bloque analizado, la salida del cuerpo tiene media cero, por lo que también se suman las medias de los cuadrados.
- ed7d43e8: ReLU puede producir varios elementos iguales a cero. La inicialización aleatoria permite que los vectores de activación sean distintos de cero y difieran entre ejemplos. La pasada hacia atrás calcula el gradiente y la actualización posterior modifica la proyección.
- El título de cierre de init.md figura en el índice de títulos, pero su ancla corresponde a otra unidad. Allí debe quedar «Resumen: inicialización de parámetros».
