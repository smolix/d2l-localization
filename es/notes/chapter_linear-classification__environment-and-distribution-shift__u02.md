# Notes on chapter_linear-classification/environment-and-distribution-shift.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:28 UTC)

- 6604117c: Con 400 camisas y 45 prendas de cada una de las otras nueve clases, la proporción es 400/805, aproximadamente el 49.69 %. Por eso se matiza el 50 % del original.
- 6604117c: `C` precede a $10 \times 10$ para dar el nombre de la matriz antes de su tamaño, como prescribe la guía. El cambio de orden de estos elementos protegidos es intencional.
- 6604117c: El aviso sobre «prediction» es un falso positivo. «Las frecuencias con que el clasificador predice cada clase» expresa qué cuenta `mu` en las imágenes de destino sin etiquetar.
- 189e12b9: El valor de referencia 0.50 es la proporción real de camisas redondeada a dos decimales.
- efe39533: Se explicita el supuesto de cambio de covariables. Para la igualdad del primer apartado, las distribuciones condicionales de la etiqueta dada la entrada deben coincidir en el soporte común.
- 02f1364c: El código selecciona las 5000 imágenes de origen al azar, sin estratificar por clase. El equilibrio en esa partición es aproximado, al igual que la proporción de camisas en destino.
- 1189f46d: La fórmula de la pregunta expresa el tamaño efectivo como fracción del tamaño total de la muestra. La traducción pide explícitamente esa fracción.
- 667fad3d: El original responde con el número de ejemplos efectivos para una muestra de 1000. Se explicita también el porcentaje solicitado en 1189f46d, aproximadamente el 1.83 %.
