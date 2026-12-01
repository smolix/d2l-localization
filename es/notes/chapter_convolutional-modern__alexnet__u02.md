# Notes on chapter_convolutional-modern/alexnet.md#u02 (codex gpt-6.2-astra (medium))

- b960d7fa: A mitad del decaimiento, la tasa de aprendizaje vale $\eta_0/2$ y el coseno vale cero. Se explicita el referente de «it».
- 672d7973: Falso positivo del glosario. «Calibrate expectations» se refiere a los resultados que cabe esperar del experimento. «Esperanza» designaría una magnitud estadística.
- 54055dc7, 365da7d2: El código divide la media de los cambios absolutos por la media de las magnitudes iniciales. El 4 % aproxima ese cociente para el conjunto de pesos de la primera capa.
- 567ddc7c: El factor de $64\times$ corresponde al número de píxeles. El factor de $2{,}250\times$ compara el costo aritmético por imagen de AlexNet con el de LeNet.
- cd77233b: El título menciona los campos receptivos y el consumo de memoria. Las preguntas tratan de la intensidad aritmética y de las dimensiones de salida. Se conserva el título para revisión editorial.
- b561cecf: Falso positivo numérico. «De Dense1 a Dense3» conserva los dos extremos del intervalo inglés «Dense1–3». El 3 forma parte del identificador Dense3.
- 56d23347: La convolución inicial con stride 4 reduce el lado de 224 a 54. Solo las tres reducciones siguientes, a 26, 12 y 5, corresponden al max pooling. La traducción distingue ambas operaciones.
- e1879c70: Falso positivo numérico. «3.7 millones» conserva la cantidad «3.7M» del original. La fila no contiene un recuento independiente de 3.
- 661ef86f, b561cecf: «Entry» designa la versión presentada a la competición. El original no precisa en estas filas cuántos modelos la componen.
