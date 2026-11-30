# Notes on chapter_builders-guide/custom-layers.md#u03 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- f425b8b5: Se explicita que la entrada debe ser no nula. Con $\epsilon = 0$, RMSNorm divide por cero en el origen.
- b0c1b606: Se explicita que la fase aleatoria es independiente del vector de pesos, como en la implementación. La independencia entre los elementos del vector por sí sola no basta para deducir la identidad.
- b0c1b606: El aviso numérico es un falso positivo. «1,000» y «10,000» se escriben «1000» y «10 000» según la convención española de la edición. Ambos valores se conservan.
