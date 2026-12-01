# Notes on chapter_attention/positional-information.md#u02 (codex gpt-6.2-astra (low), 2026-12-01 03:19 UTC)

- 767d02ff: El original dice que ALiBi resta la penalización, pero muestra el término con signo negativo. La traducción explicita la suma de ese término, de acuerdo con la ecuación y el código.
- f3b22fbe: Se conserva la aclaración de que el desplazamiento entero buscado es positivo. El cero produciría una repetición exacta y la cota superior por sí sola admitiría enteros negativos sin límite.
- 767d02ff, 0de0f84e: Las decisiones previas recogen «cabeza» y «cabezal» para el mecanismo de atención. Se unifica en «cabeza», como en la explicación de ALiBi. «Cabezal» corresponde a los sentidos de salida del clasificador y del detector en el léxico vinculante.
- 317a171f: Las decisiones previas recogen «cambio de escala basado en el NTK» y «cambio de escala según el NTK» para el mismo método. Se unifica en la primera forma, que coincide con el cuerpo de la página y con el título de la diapositiva sobre YaRN y el NTK.
