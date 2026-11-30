# Notes on chapter_builders-guide/parameters-state-memory.md#u02 (codex gpt-6.2-astra (medium))

- 9d83423d, 155034f3, a10993aa: «8-billion-parameter» equivale a «de 8000 millones de parámetros». La advertencia sobre el numeral 8 se debe al cambio de escala.
- 1d1d7bd4, ee1b0f35: «8B» y «8-billion» se expresan como «8000 millones» cuando indican el número de parámetros. El numeral cambia, pero la cantidad se conserva. El nombre «Llama 3 8B» se mantiene íntegro.
- 32b688e3: «kernel» designa la matriz de pesos de la capa densa de Keras. La sugerencia «núcleo» corresponde al sentido convolucional. Una instancia de la capa puede existir antes de que Keras construya sus variables.
- c7b5488b, b2739b17: «traces» y «trace» son formas del verbo que describe el registro de operaciones durante la ejecución abstracta. La sugerencia «traza» corresponde al sustantivo matemático.
- 07c7fb3a: «Estado de entrenamiento con Adam» aclara que los 16 bytes por parámetro incluyen los pesos, los gradientes y los dos momentos. El estado propio del optimizador ocupa 8 bytes por parámetro.
- 40c60b82: La afirmación presupone que Adam ya ha dado un paso y ha reservado memoria para los momentos. La mera inclusión de un parámetro en el optimizador no garantiza esa reserva en todos los frameworks.
- b616b0f0, 11313ecb, a4f3296c, 3d7d486a: «8000 millones» expresa la cantidad abreviada como «8B» en el original.
- b616b0f0: Los 8000 millones de parámetros corresponden al modelo completo, incluido el cabezal. Se congela la red troncal y se entrena el cabezal, de acuerdo con el cálculo de la respuesta.
d092542b, 4415c3c7 y 815a4e91. Adam reserva dos tensores de momentos por tensor de parámetros. Las dos copias expresan una equivalencia en bytes con los pesos del modelo.
