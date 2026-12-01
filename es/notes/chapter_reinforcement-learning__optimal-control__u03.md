# Notes on chapter_reinforcement-learning/optimal-control.md#u03 (codex gpt-6.2-astra (low), 2026-12-01 04:49 UTC)

- 23e91ca9, 726d12c5 y 44776645 — Las decisiones de la página recogen «recurrencia de Riccati» y «recursión de Riccati». Se mantiene «recursión de Riccati», la variante de la sección anterior y de la entrada posterior.
- f1f9ce22 — La desigualdad de sujeción estática describe una región. Su frontera se obtiene con la igualdad. Se conserva la expresión original, así como la desigualdad que expresa el límite del par.
- b7118125 — La diapositiva da 0.000 para ambos controladores. El bloque bf667b07 da −0.001 rad para el TV-LQR y +0.000 rad para el MPC. Se conserva la expresión matemática de la diapositiva.
- 933f09ed — La fórmula suma los costos por etapa y toma la esperanza del retorno descontado. La traducción explicita ambas operaciones.
- 43d673c8 — «Recuperación global» reproduce la afirmación del original. El experimento muestra la recuperación tras el impulso fuerte ensayado. Una garantía para cualquier estado inicial requeriría una demostración adicional.
- 474eb915 y 827bdd9c — «Drift» designa una deriva numérica en el primer bloque y se usa como verbo en el segundo. Cualquier aviso que exija las traducciones de los sentidos parámetro o factor por capa sería un falso positivo.
- bf667b07 — «Schedule» designa la secuencia de control precalculada. Las entradas de dilatación y de Optax corresponden a otros sentidos.
- 827bdd9c — «Scores» se usa como verbo para indicar cómo se calcula el retorno. Un aviso que exija «puntuación» sería un falso positivo.
- 827bdd9c, bf667b07, 9ba62eeb, a470ed08, 8097d6eb y 933f09ed — «Return» designa el retorno del aprendizaje por refuerzo. Un aviso que exija «rendimiento» por la entrada de inversiones sería un falso positivo.
- 799e1572 y be245716 — Las celdas pertenecen a una cuadrícula espacial. La referencia a los elementos matriciales se traduce como «elementos independientes» por la simetría de la matriz. Las acepciones de celda de cuaderno y de elemento matricial se aplican a referentes distintos.
