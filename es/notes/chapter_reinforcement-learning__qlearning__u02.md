# Notes on chapter_reinforcement-learning/qlearning.md#u02 (codex gpt-6.2-astra (low))

10fd7323, 4e6e9d05 — Falso positivo del glosario. «Flattens» describe cómo se estabiliza una curva, mientras que «aplanar» corresponde al cambio de forma de un array.
51a44728 — El original habla de los pasos de una ejecución. La celda imprime la mediana del número de pasos entre semillas, que es la magnitud indicada en la traducción.
4a420ff4 — El arrepentimiento de esta diapositiva es la máxima pérdida de valor por la acción elegida en un estado. La tasa del 73.0 % corresponde a la política que optimiza el retorno descontado. El texto principal indica que una política que prescinde del descuento puede alcanzar una tasa mayor.
f5b9cabf — La diapositiva afirma que esos elementos solo se visitan en pasos de exploración. El texto principal dice «principalmente», lo que admite que una acción subóptima según Q* haya sido voraz según una estimación anterior.
f1846d16 — Si se cuenta el cero inicial como un valor objetivo adicional, cada observación pesa exactamente 1/(1+n) tras n visitas. Se conserva $1/n$ como orden de magnitud y se explicita que todos los valores objetivo tienen el mismo peso.
39bc8a82 — La independencia respecto de la política de comportamiento describe el valor objetivo de Q-learning. La convergencia a Q* requiere además que se visiten todos los pares y que los tamaños de paso satisfagan las condiciones indicadas en el texto.
41d76097 — La afirmación de convergencia de SARSA a los valores de la política de comportamiento se formula para una política fija en el texto principal.
6445e5cf — Falso positivo del glosario. «Trace» aquí es una curva de estimaciones a lo largo del entrenamiento. La diapositiva sitúa el intervalo de 0.22 a 0.33 entre los episodios 500 y 1500. El texto principal distingue la mediana durante ese periodo de los máximos de las ejecuciones completas.
d0e3f35c — La desigualdad de Jensen establece una relación en esperanza. En una actualización concreta, la acción seleccionada puede tener un error de estimación negativo.
- 1499f299, 12205e5f y 4a420ff4. Se explicita que el resultado de todas las semillas se refiere a la comparación mostrada. El texto también describe ejecuciones en las que queda alguna acción voraz subóptima.
- 2faf54a9. El original describe las tablas de Double Q-learning como independientes. Conviene precisar en el original si se refiere a que son tablas separadas, ya que sus actualizaciones pueden acoplar las estimaciones.
