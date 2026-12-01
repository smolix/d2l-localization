# Notes on chapter_convolutional-neural-networks/why-conv.md#u02 (codex gpt-6.2-astra (medium))

- 6d41e24f, 21deb4f8: La ecuación de la capa incluye un sesgo aditivo. Solo la suma coincide con la convolución con el núcleo volteado o, de manera equivalente, con la correlación cruzada.
- 80c9ec72: El símbolo del núcleo precede a su tamaño por la convención española de escribir «un núcleo K de 3 × 3». Este cambio de orden conserva ambos tokens matemáticos.
- 054e1f79, be185e73, 904f7cf3, d78a6236: Se usa «Wally» según la decisión de la página. Dos bloques de una diapositiva anterior, fuera de esta unidad, aún dicen «Waldo».
- 994fc53e: La localidad determina qué elementos pueden ser distintos de cero. Los pesos libres también pueden valer cero.
- a755c6d5: El último apartado requiere que los cuatro sesgos sean iguales, incluido el caso en que todos valen cero. Con sesgos independientes, girar los núcleos no basta para que los mapas de salida se permuten como se pide.
- 5902303e: El aviso sobre «Pooling» es un falso positivo. «Pooling evidence» describe cómo el aprendizaje de los pesos compartidos combina información de distintas posiciones. También se precisa el alcance de «prevents overfitting», pues compartir pesos reduce el riesgo de sobreajuste sin garantizar que se evite.
- 773ee4fb: Una convolución 2D admite un espectrograma en escala lineal. El eje logarítmico sirve para que multiplicar todas las frecuencias por un mismo factor equivalga a una traslación. La escala mel solo aproxima ese comportamiento a frecuencias altas.
- 271fa928: La equivalencia de la fórmula presupone que el sesgo de cada canal de salida es constante en el espacio. Se explicita ese supuesto junto a la fórmula original.
ee05fe7a, 382d96cc, 271fa928: La demostración de equivarianza exacta se aplica a la cuadrícula infinita. En la imagen finita con relleno con ceros, el recuento corresponde a los desplazamientos relativos entre posiciones de entrada y de salida. El recorte puede romper la equivarianza en los márgenes.
