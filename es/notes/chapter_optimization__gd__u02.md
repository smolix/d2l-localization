# Notes on chapter_optimization/gd.md#u02 (codex gpt-6.2-astra (low))

- 70f552e9: La cota sobre la segunda derivada presupone que esta existe. Un gradiente lipschitziano por sí solo no garantiza su existencia en todos los puntos.
- 7e01987e, 1720bba9: Para una función no cuadrática, el factor dado describe la actualización linealizada y el criterio de repulsión es local. La traducción explicita ese alcance.
70f552e9: Se explicita la norma euclidiana implícita en el argumento de Cauchy-Schwarz, en consonancia con el tratamiento del máximo descenso en Muon.
c2b5109c, 998dde88: La traducción formula el criterio como condición necesaria para la atracción local. En el caso de igualdad, la linealización por sí sola deja abierta la estabilidad.
e5230551: Se limita la afirmación de la diapositiva a las ejecuciones que alcanzan el umbral, de acuerdo con las excepciones descritas en 3e5078ba y 621b785e.
