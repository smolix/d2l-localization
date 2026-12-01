# Notes on chapter_reinforcement-learning/exploration.md#u03 (codex gpt-6.2-astra (low))

- e0b943ec, a95581ab: Una coincidencia del glosario con «returns» sería un falso positivo. La acción devuelve al agente al estado inicial y el verbo expresa un desplazamiento.
- 7114e044: «Builds» significa «construye» en este bloque. Una coincidencia con la acepción «compilación» sería un falso positivo. «Kernel» corresponde a la acepción de transición de Markov.
- 646f3dcb: «Draws» es el verbo de muestreo y se traduce como «extrae». Una coincidencia con el sustantivo «realización aleatoria» sería un falso positivo.
- cc862339: «Cell» se refiere a la celda del cuaderno y «cells», a las casillas del lago. Una coincidencia con «celda» para la segunda aparición sería un falso positivo.
- 80cb99f6, 24add65a, d096741b, 2d72f2bc: Las decisiones de la página daban dos formas para «count-based bonus». Se unificó como «bonificación por recuento de visitas».
- f4bdcad1: La igualdad con $\gamma$ exige que el máximo de los valores del estado siguiente siga siendo uno. La diapositiva inglesa la presenta sin esa condición. Además, los $8$ episodios corresponden a la mediana con inicialización optimista y los $46{,}000$, a la media con acciones aleatorias. La diapositiva inglesa omite esta distinción.
- 299f7116: «Greedy tie-breaking» se refiere a la regla voraz con desempate aleatorio durante el entrenamiento. El código comprueba si la política voraz final alcanza la meta por semilla y mide por separado la fracción de episodios de entrenamiento en que el agente la alcanza. El orden de las dos últimas cifras se cambió para agrupar primero los resultados del entrenamiento.
- `3e88f275`, `f4bdcad1`: Se identifica la mediana de episodios con inicialización optimista y la media con acciones aleatorias, de acuerdo con la distinción que recoge la nota de la diapositiva.
- `299f7116`: Se restableció el orden de las cifras del original. Cada cifra conserva su referente explícito: cobertura de pares, evaluación de la política voraz final y éxito durante el entrenamiento.
