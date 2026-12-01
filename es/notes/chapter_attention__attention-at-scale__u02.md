# Notes on chapter_attention/attention-at-scale.md#u02 (codex gpt-6.2-astra (low), 2026-12-01 03:19 UTC)

- 4277568f: La fórmula del resumen recoge los términos principales del recuento. El desglose anterior incluye además las operaciones de la función softmax, de orden $O(Hn^2)$.
- 4277568f, bb716442, c6f562c4: Las decisiones de página registran variantes de «online softmax» y «running maximum». Se unifican en «función softmax en línea» y «máximo acumulado», de acuerdo con las diapositivas correspondientes.
- c6f562c4: El original sitúa el umbral de redondeo a cero en el menor positivo de float16. Con redondeo al más cercano y desempate al par, el umbral es la mitad de ese valor, incluido el punto medio.
- c6f562c4: Falso positivo del glosario. «Trace» es un imperativo que pide seguir la evolución de tres variables durante dos iteraciones. La entrada «traza» corresponde a la suma de los elementos de la diagonal de una matriz.
- 54636535: La restricción $4bd_h \leq M$ contabiliza los bloques de consultas, claves y valores y el acumulador de salida. Si se almacena a la vez un bloque completo de puntuaciones, también se necesita espacio para sus $b^2$ elementos y para los estadísticos por consulta. El original no especifica cómo se reserva o reutiliza ese espacio al elegir el mayor bloque admisible.
- c6f562c4: El original da un umbral de redondeo a cero demasiado alto. Se conserva la corrección existente para el redondeo al más cercano con desempate al par, cuyo umbral es la mitad del menor valor positivo representable en float16, incluido el punto medio.
