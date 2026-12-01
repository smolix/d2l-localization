# Notes on chapter_reinforcement-learning/deep-rl.md#u03 (codex gpt-6.2-astra (low))

- 99aeec88, 57bc259f, caff372e, 1529d9e0 y 76f449c9: Una alerta por «kernel» como término de convolución sería un falso positivo. En 57bc259f y caff372e se trata del núcleo de transición. En los demás bloques es el núcleo tangente de la red.
- 650e4767, cf70873e, 06547cc1, 527fd6a1 y 906c2821: El bootstrap del aprendizaje por refuerzo usa una estimación de valor en el valor objetivo. Una alerta que exija el sentido estadístico de remuestreo sería un falso positivo.
- cf70873e, de6d416f, 98732b82, 461666ee, 19af135c, 55d843ff, 3e447af2 y 906c2821: «Replay» se refiere a reutilizar experiencia del agente. Una alerta que exija «reejecución», la decisión para trabajo capturado en GPU, sería un falso positivo.
- caff372e y 895a3690: «Ninguno» se refiere a los datos que preguntan las cabeceras. Los algoritmos sí usan cantidades conocidas del modelo.
- ff11e719: El original da $+0.50$ para la red sin indicar que es una aproximación. La diapositiva siguiente sitúa el aumento entre $+0.49$ y $+0.55$ para la red, mientras que el cambio de la tabla sí es exactamente $+0.50$.
- 16c22031: El código calcula por separado la media de los cambios en los diez estados más cercanos y en los diez más lejanos. La traducción explicita que los intervalos corresponden a esas medias. «Drift» describe aquí el cambio que produce un solo paso en las estimaciones, de modo que una alerta por la ausencia de «deriva» en el sentido de un proceso estocástico sería un falso positivo.
- ff5d2be7: «False negative advantage» describe una ventaja que resulta negativa de forma artificial por el truncamiento. Una alerta por la ausencia de «falso negativo» sería un falso positivo del término de clasificación.
- 709ee633: La explicación de los signos describe el comportamiento cerca de una acción óptima. La proximidad a la media por sí sola no determina el signo del peso de ventaja para una recompensa arbitraria.
- d364c075: En el punto de salto la derivada no existe. Como la distribución gaussiana continua asigna probabilidad cero a ese punto, «con probabilidad uno» precisa el alcance de «for every sample».
- d275f775: Las fórmulas calculan el score, es decir, derivadas logarítmicas de la política. Una alerta que exija «puntuación» sería un falso positivo.
- 687ab006: El factor $20\times$ es aproximado y corresponde al ejemplo cuadrático de la sección. El cociente de varianzas depende de la recompensa, de la desviación estándar y de la constante que se sume a la recompensa.
- 895a3690. El original agrupa LQR, iLQR y MPC bajo una misma afirmación de exactitud. La traducción limita esa afirmación al problema lineal cuadrático y explicita el uso de aproximaciones locales en el ejemplo no lineal.
- 2f69fceb. DECISIONS — slice (restriction of a function to one dimension) → corte. «Corte 1D» designa la restricción de la función de valor que se representa en la figura.
