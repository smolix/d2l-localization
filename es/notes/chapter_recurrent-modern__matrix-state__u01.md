# Notes on chapter_recurrent-modern/matrix-state.md#u01 (codex gpt-6.2-astra (low))

- 1408ca56, 7f17cf58 y 02923d0a: Una coincidencia de «recall» con la entrada «exhaustividad» sería un falso positivo. «Associative recall» y «multi-query associative recall» nombran tareas de recuperación.
- 696b0e5a, 21174fba, af16c627, 41026ef0, da1bc446, 65db5244, fd43d6bc, 9fdd3f65 y 6b04a845: En esta memoria, «recall» y «recalled» se refieren a la recuperación de valores, a la proporción de consultas acertadas o a la capacidad que se deduce al fijar esa proporción. No se aplica la entrada «exhaustividad».
- 54eae992 y 696b0e5a: «Returns» indica que la consulta o la función devuelve un resultado. No se aplica la entrada «retorno».
- 7f17cf58: «Instances» significa «ejemplos» de una estructura y «scaling law» nombra una ley de escalado. Las entradas de «instance» para conjuntos de datos y programación, y las de «scaling» para características y anchura de capas ocultas, corresponden a otros sentidos.
- bec15793: «Target value» es el valor asociado a la clave consultada. No se aplica la entrada «valor objetivo» del aprendizaje supervisado.
- 47fc06ed: El producto exterior aplicado al vector de clave da el vector de valor multiplicado por el cuadrado de la norma de la clave. La formulación en términos de direcciones conserva el sentido sin presuponer que la clave sea unitaria.
- 59a81a77: La ortogonalidad mutua garantiza una lectura exacta para valores arbitrarios. Para valores particulares, las contribuciones de claves no ortogonales pueden cancelarse. La esperanza que calcula la proposición es la del cuadrado de la norma de la interferencia.
- 21174fba, e0bc942f y 78032b1c: La varianza de la proyección corresponde al modelo isotrópico. La reutilización de vectores de un libro de códigos finito puede introducir una contribución adicional en la dirección de un candidato, como examina el ejercicio :exref:`ex_ms-value-width`.
- 2808fd64: El ordinal «3rd» se escribe «tercera» según la convención española.
- aa7c9867 y 88fafa97: Las sumas geométricas del original son los límites en régimen estacionario. Para una secuencia finita y un decaimiento que satisface $0 < a < 1$, son cotas superiores de las sumas correspondientes.
- 01458323 y 086dc0b2: «Head» designa una cabeza de atención. Las entradas «cabezal» del clasificador y del detector de objetos corresponden a otros sentidos.
- ca65f455: La afirmación de rango uno se refiere a los bloques bajo la diagonal. Los bloques por encima de la diagonal son nulos por la máscara causal.
- 7f17cf58: La referencia a Mamba se adelanta al tamaño de la matriz para integrarla en la misma construcción que la referencia a la atención lineal. El comprobador puede advertir del cambio de orden.
- 5e3e535d: El producto protegido $(a_1\cdots a_t)$ debe interpretarse con índices locales al segmento. El estado al cierre del segmento anterior ya incorpora el decaimiento de las posiciones previas.
