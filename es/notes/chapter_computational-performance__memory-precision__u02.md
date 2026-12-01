# Notes on chapter_computational-performance/memory-precision.md#u02 (codex gpt-6.2-astra (low))

- a4c55054, d75918ce: La fórmula aplica el factor de bytes de bf16 a 18 vectores de anchura d. El total aproximado de 20d cuenta valores escalares. En d75918ce se mantiene el orden de los dos tokens matemáticos del original.
- a4c55054: La anchura d se explicita como símbolo en la traducción para aclarar el recuento. Si el verificador señala ese símbolo adicional, corresponde a la aclaración de la errata del original.
- 7bc14ba6: La fórmula suma términos en bytes por token. Por eso a designa la memoria de activaciones por token del bloque que se recalcula.
- bf3c5453: Falso positivo del recuento de números. «Un solo lote» conserva el valor de «1 batch» y hace explícita la comparación con los cuatro microlotes.
- f5931152, d94f017b, 8ad5e826: La B de «1B» y «52B» indica miles de millones. Las formas correspondientes son «mil millones» y «52 000 millones».
- c78cfbc1: Falso positivo del glosario. «Mejora sobre todo la velocidad» traduce «is primarily a speed optimization». Aquí la mejora se refiere al rendimiento de la ejecución.
- d9957b97: Falso positivo del glosario. «Los 40 KiB/token previstos» conserva la referencia a la predicción cuantitativa y su coincidencia exacta con la medición.
- ab201ab3: El original atribuye la mayor parte de la memoria de activaciones a las operaciones elemento a elemento. Conviene revisar el alcance de esa afirmación para el bloque fusionado, cuyo recuento atribuye unos 5d valores a la puerta activada y su producto de un total cercano a 20d.
- 22c48356: El texto principal y la derivación del costo atribuyen las tres transferencias a los microlotes posteriores al primero. La traducción conserva ese alcance.
- daa4fdef, e15ef5d1: El código comprueba un error relativo inferior a 1e-2 para cada tensor de gradientes. La traducción expresa equivalencia numérica. El pico medido se refiere a la memoria adicional a la de los pesos.
- 7b26f5c7: Los más de 25 días corresponden a los aproximadamente 22 segundos por paso con acumulación.
- a4c55054: «the remaining 18» se refiere a los 18 vectores restantes, como confirma la diapositiva de esta sección.
- 5e1bf855. El cálculo por grupos conserva la anchura del vocabulario. El pico que se evita corresponde a materializar a la vez los logits de todo el microlote.
