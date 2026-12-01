# Notes on chapter_convolutional-neural-networks/lenet.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:45 UTC)

- ab4a5b04: «Initialized identically and independently» indica que los pesos iniciales se extraen de forma independiente de una misma distribución. El código superpone las dos curvas en una sola gráfica.
- 313a1350: El original atribuye el origen de la inestabilidad a las cuatro sigmoides. La duración de la meseta sí puede variar con el orden de los píxeles, como explica el mismo párrafo.
- b2578795, 10033a07: La invariancia se refiere a la distribución de los resultados al entrenar y validar con una misma permutación fija. Permutar solo la entrada de un MLP ya entrenado puede cambiar sus predicciones.
- 16a674c6: La tasa de aprendizaje es fija. «Explodes» se refiere a la divergencia del entrenamiento.
- 408688a4: «None» se refiere al submuestreo. El MLP sí tiene capas densas después del aplanamiento.
