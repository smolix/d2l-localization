# Notes on chapter_transformers/encoders-decoders.md#u01 (codex gpt-6.2-astra (low))

- 07f8da1a: El aviso del glosario se resuelve con «codificador del Transformer». «Con autoatención bidireccional» indica qué componente opera en ambos sentidos.
- 45be31d4: Falso positivo del glosario. «Traces» es el verbo «describe» aplicado a una curva. La acepción matricial «traza» no corresponde.
- 37481860: El original omite la magnitud que disminuye. La traducción explicita la pérdida de reconstrucción. El aviso numérico es un falso positivo porque «a un solo lado» y «a ambos lados» conservan las cantidades de «1-sided» y «2-sided».
- 4999b5af: «Uniquely pins» sugiere certeza, aunque la cifra indica una probabilidad del 96 al 97 %. «Candidato claro» conserva la fuerza de la predicción y la cifra exacta.
- b08140a8: La antidiagonal identifica la correspondencia de referencia. La información del token puede llegar al decodificador desde otra posición si el codificador la redistribuye, como se explica en 2537faaf.
- 88ab4966: La posición $S - 1$ corresponde al último token de origen cuando la secuencia ocupa toda la ventana. Con relleno, el último token válido está en la última posición sin relleno.
- 44e68c32: La independencia respecto de $N$ se refiere a la longitud de la salida latente. El costo de la lectura inicial mediante atención cruzada depende de la longitud de entrada, como indica 15e90338.
- 1208c7fa: Falso positivo numérico. «A ambos lados» conserva la cantidad de «2-sided».
- 64f43024, 2fc3049d: «Score pairs» se refiere a pares de consulta y clave, con una puntuación por par. La traducción explicita qué se cuenta por cabeza.
- `f37e8b4d`: Se precisa «en promedio» porque la proporción de contexto que oculta la máscara causal depende de la posición del token.
