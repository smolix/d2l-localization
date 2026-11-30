# Notes on chapter_linear-regression/oo-design.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:21 UTC)

- 3f5404da: «Slices» es el verbo de «slices them into minibatches». «Los divide en minilotes» expresa la operación. El aviso del glosario corresponde al sustantivo «slice» («rebanada»).
- 33b56be3: El código desempaqueta las entradas con `*batch[:-1]` y accede al tensor de etiquetas con `batch[-1]`. La traducción distingue ambas operaciones, que el original agrupa bajo «unpack».
- e65b50a9: Se precisa que el cargador que vuelve a barajar los ejemplos es el de entrenamiento. El mismo método crea también el cargador de validación, que conserva el orden.
