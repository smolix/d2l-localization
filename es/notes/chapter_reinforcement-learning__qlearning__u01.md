# Notes on chapter_reinforcement-learning/qlearning.md#u01 (codex gpt-6.2-astra (low))

- 201cf635 y 9733aff9: El original abrevia el nombre de la función objetivo. La traducción explicita que se minimiza la media de los cuadrados, como indica la ecuación que contiene el factor $1/N$.
- eefb0cad: Los valores óptimos y el factor de descuento del ejemplo implican que las recompensas se obtienen al salir de los estados sucesores. La traducción precisa ese momento, que queda ambiguo en inglés.
- bc0244f5: La afirmación inglesa sobre el valor de continuación es categórica. La traducción expresa que el truncamiento no justifica fijar ese valor en cero, aunque su valor real pueda ser cero.
- 356fdf80: «Double-sampling bias» alude al sesgo que surge al reutilizar una sola muestra cuando se necesitan dos independientes. «Sesgo asociado al problema del doble muestreo» conserva esa relación.
- 498c3c69 y 28382a73: Los rótulos ingleses hablan de muestrear directamente los valores óptimos. Las fórmulas comparan las actualizaciones de Bellman y muestran en cuál basta una transición para obtener una estimación insesgada. Se conserva la precisión de los rótulos españoles.
- bff111d8: La identidad para la esperanza de $\delta$ depende de la definición del error. Mantener fijo el valor objetivo afecta al paso de semigradiente, por lo que la traducción evita presentar la identidad como consecuencia de esa decisión.
- 9bf2ec86: Se conserva «puede crecer exponencialmente», el alcance del resultado citado en el texto principal. La diapositiva inglesa presenta ese crecimiento como necesario.
- debee8b2: Con la regla por defecto, la razón exacta de los pesos consecutivos es $(k+10)/k$. La potencia de grado nueve describe el comportamiento asintótico, que se explicita en la traducción.
- La revisión suministrada no informa de avisos del comprobador. Si una comprobación por lema señala «casilla» en b1663aa0, 08c4aa20, dcdaea37, 50e0bd8c, bc0244f5 o 13ec2826, «cell» designa una posición del lago. La equivalencia «celda» corresponde a un cuaderno.
- 2c90a146 y a1f09f98: Una coincidencia de «bootstrap» con la entrada de remuestreo sería un falso positivo. En 2c90a146 se habla de dos sucesores independientes y de una red objetivo. En a1f09f98, «bootstrap» designa el término de bootstrapping del valor objetivo.
- 2f632049. El original remite al Q-learning profundo en el «próximo capítulo». El índice suministrado sitúa Exploración inmediatamente después de esta página. «Más adelante» conserva la transición temática sin asignar una ubicación exacta a esa explicación.
- 808dd994 y 337d4354. El factor de contracción acota el error máximo tras aplicar el operador a la tabla completa. Una actualización por muestreo modifica un solo elemento y puede dejar intacto el error máximo de la tabla.
- d593e228. La diapositiva inglesa abrevia el enunciado de 9d0da42b. La versión completa explicita que las recompensas están acotadas y que cada visita pertinente da lugar a una actualización.
