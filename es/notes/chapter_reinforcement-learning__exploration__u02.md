# Notes on chapter_reinforcement-learning/exploration.md#u02 (codex gpt-6.2-astra (low))

- 5a0fa5ad: El código genera 100 puntos equidistantes en escala logarítmica, los convierte en índices enteros de tirada y elimina los duplicados. La traducción atribuye el recuento de 100 a los puntos iniciales.
- be9bba45, 0a121051: La desigualdad de Hoeffding acota la probabilidad de una desviación de la media empírica a partir del intervalo de las recompensas. La varianza $1/4$ es la máxima de una distribución de Bernoulli. La traducción aclara que la cota general también cubre ese caso.
- 869a08a0, 51e34157, 86cd5bd4, ba4859cf: La cota de Lai y Robbins es asintótica y se refiere al número esperado de tiradas. Las cifras de unas 24 tiradas en el texto y de 24.4 tiradas y 7.3 de arrepentimiento en la diapositiva resultan de evaluar el término asintótico en la ronda 2000.
51e34157, 89bbdc51 y 630a2ada. La cota inferior se aplica a los algoritmos consistentes. La afirmación sobre la tasa óptima de UCB se limita a las variantes con garantía logarítmica. Para $\kappa = 0.5$, la unidad presenta resultados empíricos.
