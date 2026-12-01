# Notes on chapter_recurrent-neural-networks/decoding.md#u02 (codex gpt-6.2-astra (low))

- da32bd52: Las 125 secuencias son continuaciones completas de tres tokens. El total de 25 candidatos incluye los prefijos puntuados en los tres pasos, por lo que no constituye un subconjunto de esas 125 secuencias.
- 9ad4f8c0: «Nunca aumenta» conserva el sentido monótono débil. La suma puede permanecer igual si el token añadido tiene probabilidad uno.
- 854ff1b2: El código genera 30 tokens adicionales a partir de cada prompt. La longitud que interviene en el denominador es la de la continuación.
- 247e3da9: Una coincidencia del comprobador con «entry» o «head» sería de otro sentido. Aquí «entry» es un token del vocabulario y «head» remite a los tokens más probables de la distribución.
- 32830180: «Random generator» es el generador de números aleatorios de NumPy. Una coincidencia con las entradas de generador de Python o de modelo generativo sería espuria.
- 02e37da8: «1000» conserva el valor de «1,000» y sigue la norma española para los números de cuatro cifras.
- 26068160, 4c4c2c5a, c1bb947f, 3ce6ad75, 00c3c71b: «Rank» indica la posición de un token en el orden de probabilidad. Una advertencia que exija «rango» u «orden» aplicaría el sentido de matrices o tensores.
- 18aaf663: La ausencia de bucles en cada llamada describe el contraste observado en el ejemplo. El muestreo no garantiza que una continuación sea nueva ni que esté libre de repeticiones.
- 9d242715: El cálculo supone que la probabilidad de extraer un token de la cola se mantiene en el 10 % en cada paso, dado que hasta entonces no se ha extraído ninguno.
- 00c3c71b: «Cumulative area» se traduce como «masa acumulada». El código coloca el corte al sumar las probabilidades discretas de los tokens, con independencia de la escala logarítmica de los ejes.
- 45022ec3 y 09de5c76. El límite a temperatura cero coincide con la elección voraz determinista si hay un único logit máximo. Si hay empate, el límite de la distribución es uniforme entre los tokens empatados. La rama `temperature == 0` del código elige un índice.
- Los dos títulos de repaso sobre búsqueda en haz que figuran en el índice de títulos también requieren «umbrales de corte». Sus anclas quedan fuera de las filas suministradas.
- `68b42c71` — Falso positivo del glosario. «Likelihood» se refiere aquí a la probabilidad condicional que un modelo fijo asigna a cada continuación dado el prefijo. La entrada «verosimilitud» corresponde al sentido estadístico en el que la probabilidad de los datos observados se considera una función de los parámetros.
