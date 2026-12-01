# Notes on chapter_multilayer-perceptrons/numerical-stability-and-init.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:34 UTC)

- 638f0ea2: El experimento demuestra que los pesos constantes conservan la simetría y que una inicialización aleatoria puede romperla. Una inicialización determinista asimétrica también puede romperla. La traducción circunscribe la afirmación a las dos opciones que compara el texto.
- ca9168f5, af5e246f: El aviso sobre «initialization» es un falso positivo. «Al inicializar una red» expresa con un verbo que la medición se hace en el momento de la inicialización.
- f8e3de8f, 4a136dca: El factor teórico constante produce una recta en escala semilogarítmica. Su pendiente depende del logaritmo del factor y del sentido en que se recorren las capas. En una red aleatoria de anchura finita, las mediciones solo siguen esa recta de forma aproximada.
- ef2affa7: La tangente hiperbólica tiene pendiente unitaria en el origen. La traducción precisa dónde se cumple esa condición.
- 17810156, 2eb8e19b, d6e96f7a, 178ca3f1, 3c42d7f9, e075bf74: Las cifras del experimento y los factores de atenuación corresponden a las medias de los cuadrados. La traducción identifica la magnitud medida.
- 77545992: «Training drops» se refiere a la pérdida de entrenamiento, la magnitud que se representa en el gráfico.
- edaf5129: El título inglés atribuye el desvanecimiento a la sigmoide. La explicación de la diapositiva muestra que la magnitud que se desvanece es el gradiente.
- 81af88af: El aviso sobre el número 22 es un falso positivo. «Catch-22» es una expresión idiomática que aquí significa «dilema».
- 822722b9: El título inglés dice «variance», pero el código calcula `(H ** 2).mean()`. La traducción nombra la media de los cuadrados de las activaciones.
- 395606e2: Flax usa por defecto una normal truncada con corrección de escala en `nnx.Linear`. La varianza indicada corresponde a ese inicializador, aunque la fórmula del original representa una normal sin truncar.
