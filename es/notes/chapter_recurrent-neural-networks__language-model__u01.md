# Notes on chapter_recurrent-neural-networks/language-model.md#u01 (codex gpt-6.2-astra (low))

- 3b9c2559: La lista de las diez palabras que muestra d5fef681 incluye «and» y «was». La enumeración del original se tradujo como una lista de ejemplos de palabras funcionales.
- 06fe742c: «Joint density» se tradujo como «probabilidad conjunta» porque los tokens son discretos y la ecuación factoriza la probabilidad de una secuencia.
- 816a4a7f, dfa57feb: Un par con un solo sucesor observado determina el token siguiente. El intervalo de 7 a 12 palabras describe una longitud habitual del tramo copiado más largo, según el texto principal.
- 7f06e922, 8ad9398e: El recuento de n-gramas distintos observados está acotado por el número de posiciones del corpus y, por tanto, crece como máximo linealmente con su longitud. La diapositiva inglesa deja implícita esa relación.
- 57bbbada: El 8.4 % se refiere a palabras del texto reservado que faltan en el vocabulario de entrenamiento. El código las sustituye por `<unk>` después de identificar cuáles faltan.
- 1370743d: El cociente de máxima verosimilitud da cero si el trigrama tiene recuento cero y su contexto tiene recuento positivo. Para un contexto ausente, el denominador también es cero y el cociente queda indefinido.
- d5fef681: La comparación se expresa como aproximada porque 2261 dividido por 440 es aproximadamente 5.14.
- 172bddaa: Falso positivo del glosario para «Flattening → aplanar». Aquí se describe la disminución del exponente de Zipf y, con ella, la del valor absoluto de la pendiente, que es −s. La entrada del glosario corresponde a una operación sobre arrays.
- 2abafb50: Se aplica al texto principal la precisión que ya figura en 1370743d. La estimación por máxima verosimilitud da probabilidad cero a una continuación ausente cuando el contexto tiene un recuento positivo.
- 188a391a, 083c66bf y dfa57feb: Una continuación única significa que solo se observó un sucesor distinto. Ese sucesor puede aparecer varias veces.
- 2abafb50: Se conserva la precisión «para un contexto observado», en consonancia con 1370743d. Si el contexto también está ausente del entrenamiento, el denominador es cero y el cociente queda indefinido.
