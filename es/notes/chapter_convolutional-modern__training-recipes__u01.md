# Notes on chapter_convolutional-modern/training-recipes.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:52 UTC)

- c65e6b69: La entropía cruzada tiene cota inferior cero. Con logits finitos, la pérdida se acerca a cero sin alcanzarlo si el logit de la clase correcta aumenta y los demás permanecen fijos.
- 4066a510: Para que la pérdida tienda a cero deben crecer sin límite las diferencias entre el logit de la clase correcta y los demás. El límite absoluto de la diapositiva corresponde al caso en que los demás logits se mantienen fijos.
- 4faa31ef: La ecuación que sigue muestra la salida del bloque completo, incluida la conexión de identidad. La traducción introduce esa salida.
- e1d8c97f: La fórmula usa la tasa máxima. Durante el calentamiento y el decaimiento, la contracción por paso depende de la tasa de ese paso.
- f5eb25af: La expresión del original representa la fracción del área de la imagen que ocupa el parche, como se indica también en 5bb91583.
- 61e293f8: «Forces» sobrestima el efecto de Mixup. Entrenar con ejemplos interpolados favorece una variación lineal de las predicciones, como explica b675a511, sin garantizarla.
- 5cbb04ea: En la evaluación se conserva toda la rama y se omite el factor de escala del entrenamiento. Sustituir solo la máscara por uno en la fórmula de entrenamiento alteraría la salida esperada.
- 596e3671: La mitad es la proporción esperada de ejemplos que omiten la rama. Con 1000 entradas, la proporción observada es aproximada.
- 5ff67b96: Los dos avisos numéricos son falsos positivos. «11.2M» se conserva como «11.2 millones de parámetros», por lo que el 11 no es una cantidad independiente. El 1 de «1-hot» forma parte del nombre de la codificación, que el léxico fija como «one-hot».
