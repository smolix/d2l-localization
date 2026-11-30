# Notes on chapter_linear-classification/generalization-classification.md#u01 (codex gpt-6.2-astra (medium))

- 81b11a8a, 2a25c91b, b0400748, 18299ba2 y fdcdeefb: «exact» indica que la garantía de Hoeffding vale para muestras finitas. La cobertura puede superar el nivel nominal.
- a91d8c3b: los 9604 ejemplos se obtienen con la aproximación normal. El verbo inglés «guaranteeing» está sujeto a esa aproximación. En «pin accuracy», «pin» significa estimar con un margen dado y pertenece a un sentido distinto del glosado para las versiones de dependencias.
- 2a25c91b y fe60825b: la varianza máxima de 1/4 se usa en el cálculo normal para el peor caso. Hoeffding usa la independencia y los límites de los indicadores, sin exigir una varianza de 1/4.
- 67475f41 y 9af34a50: la cobertura cercana al 63 % corresponde al conjunto de simulaciones para el tamaño pequeño. Cuando el error verdadero es positivo, ninguno de los intervalos degenerados obtenidos con cero errores lo contiene.
- 16125953: «simultaneous accuracy» significa cobertura simultánea de al menos $1 - \delta$. La curva describe la escala del máximo observado, que varía entre simulaciones.
- cd305990, 2cfadfe8, 288dfc5c y a82b325a: la desigualdad de Boole sigue siendo válida. La selección adaptativa impide aplicar directamente la garantía derivada para los candidatos fijados antes de observar el conjunto de prueba.
- 41523816 y b8b8637e: los indicadores individuales siguen distribuciones de Bernoulli y su suma sigue una distribución binomial. La esperanza y el error estándar indicados corresponden a la media de los indicadores.
- a729746a y 952fbd7f: el signo ± del original denota el margen a ambos lados de la estimación. El radio en sí es no negativo. Se conserva la notación matemática protegida.
- 952fbd7f: «pin» alude al margen de la estimación de la exactitud, un sentido distinto de «fijar» una versión.
- 27298152: «shattered independently» expresa que las etiquetas pueden elegirse de forma independiente para cada punto. La clase fragmenta el conjunto completo. «Vectores de la base canónica» incorpora el término vinculante «base canónica».
- f1d76ac9: «post-training» indica el momento de la evaluación. «Después del entrenamiento» evita confundirlo con la etapa técnica de postentrenamiento.
- f5a9eb3d y dedf2694: el encabezado inglés dice «quartering», pero pasar de 0.01 a 0.005 reduce el radio a la mitad. Se cuadruplica el tamaño muestral.
- fdcdeefb: en el fragmento protegido $n, \epsilon \in [0, 1]$, el intervalo corresponde únicamente a la probabilidad de error. El tamaño muestral puede ser cualquier entero positivo. Conviene separar los dos dominios en el original.
- a82b325a: los mil clasificadores forman el grupo inicial. Solo votan los que superan el umbral en el conjunto de prueba.
- 9308bae3: «redes profundas sobreparametrizadas» recoge la condición del texto principal. La profundidad por sí sola no basta para que la cota deje de aportar información.
dedf2694: «feature map» designa aquí la aplicación que transforma las coordenadas en características polinómicas. Se usa «transformación» para distinguirla del mapa de activaciones de una red.
