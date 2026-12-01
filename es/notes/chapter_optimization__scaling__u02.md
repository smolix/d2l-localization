# Notes on chapter_optimization/scaling.md#u02 (codex gpt-6.2-astra (low))

- b6a05429: El original aplica la condición tanto a la matriz de pesos como a su actualización. La ecuación que sigue solo muestra explícitamente la norma de la actualización.
- fa248568: El original atribuye la norma espectral al factor escalar y deja implícita la magnitud que debe variar con la anchura. La traducción atribuye la norma a la actualización y la regla de escala a la tasa de aprendizaje. La afirmación de norma unitaria para la ortogonalización de Muon idealiza el resultado de un número finito de iteraciones.
- 21fa2891: Falso positivo del glosario para «initialization». En «output-layer initialization variance», «varianza inicial de la capa de salida» expresa la varianza con la que se inicializa la capa.
- 2edbcc08: El original llama «constant ratio» a las dos alternativas, aunque presenta la segunda como una escala inicial. «Factor constante» conserva ambas alternativas.
- 21fa2891: La sintaxis española sitúa $\Theta(\eta n)$ antes de $n$. El comprobador puede advertir del cambio de orden.
- 9e0d2250 y b1564ca7: La glosa «en inglés, weight decay» pasa a la primera aparición en prosa de la unidad.
