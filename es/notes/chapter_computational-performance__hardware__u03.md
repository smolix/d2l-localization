# Notes on chapter_computational-performance/hardware.md#u03 (codex gpt-6.2-astra (low), 2026-12-01 04:09 UTC)

- b1f04222, 2c201d4b, a983328c: Las decisiones de la página dan «dado» y «chip» para die. Se usa «dado» en las referencias a la pieza de silicio, de acuerdo con la introducción del término en el apartado sobre área y perímetro.
- b1f04222, 22ca7d18: Las decisiones de la página dan «punto de transición» y «punto de equilibrio» para ridge point. Se conserva «punto de transición», como en la tabla precedente.
- b1f04222: El original atribuye la reducción a la mitad del tráfico a formatos de menos bits en general. Se explicita el supuesto de que se reduce a la mitad el número de bits, tal como se formula en el apartado sobre formatos numéricos.
- a983328c: La tasa combinada de 8 TB/s y la frecuencia de acceso a cada mitad de la memoria dejan indeterminado el ancho de banda por sentido. Para obtener la misma cifra en ambos sentidos hace falta suponer que los dos dados leen el mismo volumen de datos por segundo y que las lecturas locales y remotas tienen el mismo tamaño medio.
- 5079d506: El efecto de las copias asíncronas sobre la duración del paso depende de cuánto se solapen con el cómputo. El ejercicio deja implícito ese supuesto.
- 22ca7d18: «Takes no longer than» incluye la igualdad de tiempos. «Alcanza o supera» conserva ese caso límite en la equivalencia, aunque el original diga «exceeds».
