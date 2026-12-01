# Notes on chapter_reinforcement-learning/deep-rl.md#u01 (codex gpt-6.2-astra (low))

1dc26328: El símbolo de la tabla precede a sus dimensiones por la convención de nombre antes de tamaño. El producto del original da los valores de la fila como vector columna, tal como se explicita en la traducción.
0e0ccd61: El número de entradas precede al intervalo para que la condición «para una capa con» quede junto a la magnitud que la define.
99050266: El numeral 1 fuera del código se escribe «un solo» en el rótulo. El identificador `num_steps=1` se conserva literalmente. La diapositiva dice «return variance», pero la fórmula divide por la varianza de los valores objetivo, que pueden incluir la corrección por truncamiento.
c7c4d3c3: Las decisiones de página dan «par de fuerzas» y «par de torsión» para la misma acción del péndulo. Se adopta «par de fuerzas» en este bloque, de acuerdo con la explicación de la política gaussiana.
c7c4d3c3, 47345a73, 3120a937: Una advertencia que exija «puntuación» para «score» sería un falso positivo. Aquí se trata del gradiente logarítmico. En dd86ee45, «scored» se refiere a asignar puntuaciones a posiciones del tablero.
8f944e82: «Cells» designa casillas del lago. Una coincidencia con la acepción de celda de cuaderno sería un falso positivo.
1dc26328, 466175a3, 3566cc3e: «Row» identifica una fila completa y «entry» un elemento individual. El glosario de «entry» no se aplica a las menciones de filas.
6b1f5327, 28234f9a, 99050266: «Return» designa el retorno en aprendizaje por refuerzo. Una coincidencia con «rendimiento» en el sentido de inversión sería un falso positivo.
- c7c4d3c3. La decisión final de deep-rl.md fija «par de torsión» para la entrada de control del péndulo y sustituye la elección anterior de «par de fuerzas».
- 0e0ccd61. El intervalo y el símbolo del número de entradas vuelven a aparecer en el mismo orden que en el original.
- 8f944e82 y 2e9e7f94. Conviene confirmar si la ausencia de visitas repetidas en los mil episodios es un resultado observado. La continuidad del espacio de estados por sí sola no garantiza esa afirmación.
