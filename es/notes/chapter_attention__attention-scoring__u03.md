# Notes on chapter_attention/attention-scoring.md#u03 (codex gpt-6.2-astra (low), 2026-12-01 03:19 UTC)

- a38a4d0f: La afirmación sobre la varianza unitaria presupone las condiciones del análisis anterior, con coordenadas independientes y centradas. La traducción explicita esa remisión.
- e148c7aa: La independencia respecto al sesgo de las claves en el segundo apartado se refiere a la puntuación por producto escalar que se pide desarrollar. En general, la afirmación no se extiende a la puntuación gaussiana presentada al comienzo del ejercicio.
- d9a976bb: Falso positivo del glosario para «trace → traza». Aquí «trace» es un verbo que pide explicar cómo se obtiene cada resultado al restar el máximo de la fila.
- d9a976bb: El original dice que la salida «se descarta», pero la propagación descrita presupone que la posición sigue en el tensor que alimenta la capa siguiente y se excluye mediante la máscara. Si se elimina o sustituye antes de calcular los valores, el NaN de esa posición no se propaga por esa vía.
- 3b849c69: El original no especifica cómo medir la diferencia entre dos filas de pesos. La traducción conserva esa libertad de elección.
- c83eee72: El último apartado admite dos lecturas. La imposibilidad que sugiere la pista se refiere a elegir la posición de origen. Si dos posiciones contienen el mismo token, acertar el token de salida no demuestra que se haya aprendido a elegir la posición correcta.
