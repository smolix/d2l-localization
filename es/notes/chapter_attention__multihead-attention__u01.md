# Notes on chapter_attention/multihead-attention.md#u01 (codex gpt-6.2-astra (low))

- 1a0dcb62: Falso positivo de «trace → traza». El verbo se refiere a seguir paso a paso el funcionamiento de una cabeza de autoatención.
- e3e04557: Falso positivo de «trace → traza». El verbo se refiere a seguir paso a paso el cálculo de la ecuación en un ejemplo concreto.
- a840f332: El original habla de renormalizar las puntuaciones. El par final contiene los pesos que se obtienen al aplicar la función softmax a las puntuaciones de las dos posiciones permitidas.
- ece735db y 50fc153a: El original divide una fórmula en dos bloques. El signo «+» inicial de 50fc153a pertenece al denominador de la fracción. Se conserva el corte para mantener la alineación.
- f7b1f6f6: Falso positivo de «root-mean-square → media cuadrática». La expresión completa «root-mean-square relative error» se traduce como «raíz del error cuadrático medio relativo», en consonancia con la cota del error cuadrático relativo de la proposición.
- cb15d985: La fórmula del original muestra solo la contribución de los tres sustantivos. Se explicita ese alcance porque la salida completa incluye también «gave» y «the», cada uno con un peso de aproximadamente 0.07.
- 71066c75: La diapositiva llama «Theorem» al resultado que el cuerpo presenta como «Proposition». La pérdida de la mitad de la varianza corresponde al estimador óptimo bajo los supuestos de la tarea.
- 2ae790b2: El título especifica que la independencia respecto a H corresponde al recuento principal de operaciones. La fórmula excluye el costo de la función softmax, que sí depende de H.
- 55afb9a1: Falso positivo de «transposes → transpuesta». El verbo describe el intercambio de dos ejes de un tensor y se traduce como «intercambia los ejes».
- 50fc153a y 878adbad. El recuento de varianzas se expresa por cada par de coordenadas correspondientes. La demostración suma las contribuciones de los dos vectores para un mismo índice.
- 3cb86014 y 4b35ed12. La independencia lineal se precisa mediante los vectores de pesos y la invertibilidad de la matriz de mezcla. Esa propiedad garantiza la recuperación incluso con valores escalares.
