# Notes on chapter_recurrent-neural-networks/text-sequence.md#u02 (codex gpt-6.2-astra (low))

- 3617e964, a5f32a6e: El «3.» que abre el segundo bloque completa «en el paso 3.» en el primero. Se conserva la división para mantener la alineación. Conviene unir los bloques en la fuente para evitar que Markdown interprete el número como inicio de una lista.
- 3b721bca: Falso positivo de «trace → traza». «This trace» remite a los pasos del ejemplo resuelto a mano. Se traduce por «al seguir estos pasos».
- 83cbadc7: Falso positivo de «trace → traza». «In the trace» remite al ejemplo manual de las fusiones. Se traduce por «en el ejemplo manual».
- 99666d17: Falso positivo de «trace → traza». «Our hand trace» designa los pasos de fusión que se obtuvieron a mano.
- 042232d7: Falso positivo de «trace → traza». «Matches our hand trace» compara la codificación con la que se obtuvo a mano.
- 42f1fc34, c7394c96: La afirmación sobre la tabla de fusiones describe la codificación BPE dentro de cada fragmento. El tokenizador completo también depende de la pretokenización, la correspondencia entre bytes e identificadores y la configuración de tokens especiales.
- 6b224def: Un vocabulario de 4096 tokens admite 3840 fusiones además de los 256 bytes de base. Se interpreta «the 4,000th merge» como la fusión con identificador 4000, en consonancia con la numeración de afddaa28.
- 29e155ff: La traducción corrige «rooted at the 256 raw bytes». Los bytes de base corresponden a las hojas y el token resultante ocupa la raíz de su árbol.
- 03b4d7c7: El ejemplo `b'door'` carece de espacio final. La traducción aclara que solo algunos de los tokens mostrados lo incluyen.
- 136b7699: El original dice «4,096 merges». El código fija un vocabulario de 4096 tokens, incluidos los 256 bytes de base, por lo que se aprenden 3840 fusiones. La traducción conserva 4096 como tamaño del vocabulario.
eebc07b5, b73e8d96. El título identifica los bytes por token como la magnitud que crece de forma aproximadamente logarítmica con el tamaño del vocabulario. Cada duplicación aporta una ganancia aproximadamente constante.
