# Notes on chapter_convolutional-neural-networks/pooling.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:45 UTC)

- 2d8be369: «The global maximum never moves» se refiere al valor escalar del máximo global. La posición del píxel que lo alcanza sí cambia.
- bb265c92: La condición sobre la última columna corresponde al desplazamiento hacia la derecha que muestra la figura.
- 2aaeb04a: El factor de atenuación general es $1/k^2$. El valor 0.25 corresponde al bloque de 2×2 del ejemplo.
- 083ee9ea: Las señales y el filtro del ejemplo son unidimensionales. Se presenta el average pooling de $2 \times 2$ como el equivalente bidimensional.
- 94f337bf: El recuento de 6 ventanas corresponde a un píxel del margen fuera de las esquinas. Como explica b33d7dbc, un píxel de una esquina participa en cuatro ventanas.
