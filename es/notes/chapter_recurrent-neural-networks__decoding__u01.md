# Notes on chapter_recurrent-neural-networks/decoding.md#u01 (codex gpt-6.2-astra (low))

- 1d6d7b00: Falso positivo del glosario. «Slice» significa aquí una fracción del árbol de búsqueda. «Rebanada» corresponde a una porción seleccionada de un array o una secuencia.
- 366c915e: Falso positivo numérico. «De una dimensión» conserva el 1 de «1-D» escrito con palabras.
- b61727ba: El original habla de bytes no imprimibles. `show` examina los caracteres del texto ya decodificado, conserva los saltos de línea para que `repr` los represente con `\n` y sustituye los demás caracteres no imprimibles.
- 0beb3d70: La mera proximidad a un estado anterior no garantiza periodicidad. La traducción indica que, al volver exactamente al mismo estado oculto, la recurrencia determinista con decodificación voraz repite la trayectoria.
- b8a8db5a: Las 25 evaluaciones del ejemplo cuentan candidatos puntuados. Una llamada al modelo por prefijo activo proporciona las puntuaciones de todas sus extensiones de un token.
- 9943224d: El original dice «cumulative likelihood». La fórmula interpola entre la suma de log-probabilidades y su media por token. La traducción nombra esas dos magnitudes.
- c3b39c67. El original agrupa la temperatura con los métodos de muestreo truncado. El escalado por temperatura modifica las probabilidades. El truncamiento descarta candidatos.
- En los títulos de contexto, faltan anclas para aplicar dos decisiones del capítulo. La diapositiva de verificación de `rnn.md` debe titularse «Verificación del entrenamiento y la perplejidad del RNNLM en su implementación concisa». En `decoding.md`, los cuatro títulos sobre los cortes del modelo entrenado, los cortes adaptativos, el repaso y sus respuestas deben usar «umbrales de corte».
