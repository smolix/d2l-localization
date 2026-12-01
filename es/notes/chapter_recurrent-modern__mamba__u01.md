# Notes on chapter_recurrent-modern/mamba.md#u01 (codex gpt-6.2-astra (low))

- d6694381 — «Overwrite the next» deja impreciso qué se sobrescribe. La puerta determina si el token actual sobrescribe la información guardada en el estado.
- c765368b — El aviso de número ausente es un falso positivo. «Un solo estado» conserva el valor de «1-state» y lo escribe con palabras.
- 7291086b — «From sequence to sequence» expresa variación entre secuencias. El aviso que pide «secuencia a secuencia» es un falso positivo. `copy_batch` coloca los símbolos en cuatro de las posiciones iniciales ocupadas por tokens `0`, sin aumentar la longitud del tramo.
- 07424092 — El aviso que pide «secuencia a secuencia» es un falso positivo. «De una secuencia a otra» describe cómo cambian las posiciones en la figura.
- ecb89d7b — «Recall» designa la tarea de recuerdo con retardo y «spans» se refiere a tramos de tokens de relleno. Las entradas estadísticas y algebraicas del glosario corresponden a otros sentidos.
- 1e1018f9 — La igualdad protegida $z_t = 0.99$ usa un valor redondeado. Con $z_t \approx 0.12$ queda aproximadamente el 12 % del estado anterior, por lo que la traducción explicita que se reemplaza la mayor parte.
- 8308fd11 — El aviso que pide «secuencia a secuencia» es un falso positivo. «De una secuencia a otra» indica que cambian las posiciones de los símbolos.
- 2393cf88 — Los símbolos marcados ocupan cuatro de las posiciones inicialmente asignadas al relleno. Así se conserva el total de 1028 tokens indicado en la diapositiva.
- ee45d29d — «Freeze» y «overwrite» describen comportamientos aproximados en este ejemplo. Los factores indicados conservan cerca del 99 % y del 12 % del estado anterior, respectivamente.
- 48b69c47 — El rango $R$ corresponde a la proyección que determina los tamaños de paso. La traducción explicita esa relación.
- 646bbaa1 — La expresión protegida presenta un producto cartesiano de espacios de matrices. El código representa la proyección mediante la composición de dos factores de las dimensiones indicadas.
- 63d58673 — La cifra de aproximadamente veinte se refiere a los tensores intermedios, como indica la diapositiva anterior. El número de rondas de duplicación es distinto del número de tensores que se guardan.
- ecb89d7b y d747e48e — Se aplica «recuerdo diferido» como nombre de la tarea y se conserva «retardo fijo» como condición experimental.
- 7681259a — «Naive autograd» se refiere a la implementación que guarda los tensores intermedios para la pasada hacia atrás. «Diferenciación automática directa» podía sugerir el modo hacia adelante.
