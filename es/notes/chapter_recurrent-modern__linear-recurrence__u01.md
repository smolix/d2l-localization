# Notes on chapter_recurrent-modern/linear-recurrence.md#u01 (codex gpt-6.2-astra (low))

- 734ee400: El original llama «media móvil» a una suma con pesos sin normalizar. La ecuación incluye la entrada del paso actual, de acuerdo con el límite superior de la suma y con la diapositiva sobre la recurrencia escalar.
- cd1cdd19 y 6d936477: Los recuentos $6d^2$ y $2d^2$ corresponden a los pesos matriciales. Las ecuaciones y la implementación también incluyen sesgos.
- 9edab3e0 y ea68843a: La combinación solo se realiza cuando existe una posición a la distancia indicada. Las primeras posiciones copian su valor, como muestran las flechas discontinuas y la condición $t > 2^r$ de la diapositiva.
- c677c2e4: El original describe todas las rondas como decrecientes. En el árbol de Blelloch el número de combinaciones por ronda disminuye durante el ascenso y aumenta durante el descenso.
- 807e44a0 y 3e07d0a3: El original abrevia la condición de linealización y el rótulo de la segunda diapositiva menciona solo las puertas. El tercer término recurrente pertenece al candidato, que también debe dejar de depender del estado anterior.
- 1c2fa51f: El original atribuye el cálculo completo a una operación GEMM. Es posible agrupar las proyecciones, pero aún se aplican las funciones no lineales y la combinación elemento a elemento. El código mostrado calcula las dos proyecciones por separado.
- 0ad40049: Con un coeficiente cercano a uno, el decaimiento es casi nulo. La retención exacta corresponde al caso límite.
- 049372e0: Falso positivo del comprobador de números. «De una sola capa» conserva el valor de «1-layer» con el numeral escrito en palabras.
- 09683d25 y e22d508e: Los avisos del glosario en el borrador se debían a que «inicializar» expresaba el mismo concepto que «inicialización».
- 09683d25 y 52dd5563. El cuerpo da un valor inicial aproximado del 1 %, mientras que la diapositiva indica un intervalo del 1 % al 2 %. Para que el aumento hasta aproximadamente el 18 % supere un factor de diez, la proporción inicial debe ser inferior a aproximadamente el 1.8 %. Conviene comprobar el valor de la tabla antes de ajustar la afirmación.
