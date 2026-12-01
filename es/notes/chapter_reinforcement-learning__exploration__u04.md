# Notes on chapter_reinforcement-learning/exploration.md#u04 (codex gpt-6.2-astra (low))

af335427, d2ae0d50, eb69ac0a, 86533589, 94400018: «Identical» y «mixed» describen las puntuaciones dentro de cada grupo. Un grupo puede contener respuestas textualmente distintas con la misma puntuación.
eb69ac0a: Los dos prompts sin candidata correcta aportan la mitad de los grupos, todos con puntuaciones iguales. La fracción total con puntuaciones iguales puede superar la mitad, ya que también se obtienen grupos así con los otros dos prompts.
b8ed2967: «Safe» alude a la garantía logarítmica para la familia de bandidos con recompensas acotadas que se analiza en la página. «Slower» describe el mayor arrepentimiento observado con el coeficiente teórico en esta comparación.
0256cad4, cba4edf5: Una coincidencia de «schedule» con la entrada de Optax sería espuria. Aquí es la pauta de exploración. En 0256cad4, «rank» es el verbo «ordenar», «return» es el retorno del aprendizaje por refuerzo y «coverage» se refiere a los pares probados.
dd8fd72b: «Draws» es un verbo y se traduce por «extrae». La entrada nominal «draw → realización aleatoria» corresponde a otro uso.
cba4edf5, 739d9774: «Advantage» significa «ventaja» en ambos bloques. En el ejercicio es la ventaja práctica de la inicialización optimista y en la diapositiva es la magnitud del aprendizaje por refuerzo.
81b4334f, 4c1eb88f: Se conservan las aproximaciones del original. La cota de Lai y Robbins es asintótica, por lo que sustituir una ronda finita da una estimación orientativa.
1a309ed1: «Directed sweeps» designa recorridos de la cadena. Las entradas de «sweep» para la diferenciación automática y la búsqueda de hiperparámetros corresponden a otros sentidos.
- En `b8ed2967` se explicita la condición sobre el coeficiente del decaimiento de épsilon que figura en `e48bfc29`. El resumen inglés atribuye la tasa logarítmica al decaimiento como $1/t$ sin mencionar esa condición.
- En `e48bfc29`, la regla de selección inglesa solo indica la probabilidad de explorar. La rama restante elige la acción voraz, como en la regla con exploración fija. Conviene explicitarla en la tabla fuente.
