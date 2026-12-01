# Notes on chapter_builders-guide/parameters-state-memory.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- 7cb5c687: El aviso numérico es un falso positivo. «8 billion» equivale a «8000 millones».
- eed1a964, 9050b697: «8B» también equivale a «8000 millones».
- 43c38c68: El aviso sobre «traces» es un falso positivo. Aquí el verbo significa «indica la ruta». Se precisó además la condición de PyTorch a la luz del ejemplo posterior de vinculación de pesos: `state_dict()` conserva ambos nombres de un parámetro compartido y `named_parameters()` omite los duplicados por defecto.
- cfd24575: La igualdad en Keras depende de que todas las variables sean entrenables. También puede haber pesos congelados en una capa sin búferes.
- 0fe480ac: El título inglés anuncia una clasificación de tensores en tres categorías, pero la diapositiva enumera parámetros, búferes y atributos ordinarios. La tabla del texto distingue cuatro tipos de valores e incluye las variables locales. Conviene revisar qué clasificación debe presentar la diapositiva.
- 5f95cc59: El original incluye el gradiente entre los ejemplos de parámetros. Se conservó la expresión matemática y se identificó cada símbolo para aclarar que el optimizador usa el gradiente para actualizar los pesos y los sesgos.
