# Notes on chapter_reinforcement-learning/baselines.md#u03 (codex gpt-6.2-astra (low))

- c9bad0fa, fd2fd487, e2aef09a: «Score» y «scores» designan el gradiente de la log-probabilidad de la política, según la decisión de la página. Una coincidencia del comprobador con la acepción «puntuación» sería un falso positivo.
- e2aef09a, bfb65ef8, 3f11e499: Se conserva `$2{,}000$` porque está dentro de una fórmula protegida. La agrupación española de cifras se aplica a la prosa.
- 0b15246c: «Núcleo de transición» corresponde a la acepción del MDP. Una comprobación basada en la entrada de «núcleo» para convoluciones no corresponde a este bloque.
- 724f49a6: La afirmación de que el carro nunca visita dos veces el mismo estado es una simplificación del original sobre el espacio de estados continuo. Se conserva la afirmación.
- 84b2f4b0: El factor $(n-1)/n$ es exacto para el centrado por trayectoria. La diapositiva resume un experimento con centrado por paso, para el que el texto presenta el factor observado como una aproximación.
- b5fe7f6d: La comparación de $3\times$ se refiere al centrado ($0.93$ frente a $0.32$). La diapositiva traducida hace explícita esa referencia, que el original deja implícita en el encabezado.
- 014739af: La diapositiva describe un bucle que termina en un agujero. El texto principal distingue dos desenlaces posibles, repetir un bucle hasta el límite de tiempo o caer en un agujero. Se conserva la formulación de la diapositiva.
- ae3a026b: El último peso está redondeado a cuatro decimales, aunque la fórmula del original usa el signo de igualdad. Se conserva la fórmula protegida.
- 3122838b: El factor de aproximadamente tres procede de la medición del experimento. La cota $\sigma \leq 0.5$ solo da un factor mínimo de dos si se omite la constante de estabilización.
- 4b0e8845: «Mayor varianza» resume el resultado empírico de la comparación. Como muestra 9ce86b21, omitir recompensas pasadas puede aumentar el ruido relativo en otras condiciones.
- bf628a1e: Se conserva $\sigma_x^{-1}$ como en el original. La fórmula de la misma fila incluye la constante de estabilización y usa exactamente el inverso de la suma de $\sigma_x$ y esa constante.
9a39e3c4, fd2fd487 y 195ffe22. Se conservan ambos recuentos. El encabezado de la sección cuenta las cinco ponderaciones enumeradas y la comparación con política fija incluye además la fila causal.
91564d7a y e3b70bbe. El original nombra la tasa de éxito en una descripción de `train` y el retorno medio en la otra. Se conserva la métrica de cada bloque. La correspondencia con las salidas de cada implementación queda pendiente de comprobar en el código.
