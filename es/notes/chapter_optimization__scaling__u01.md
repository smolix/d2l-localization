# Notes on chapter_optimization/scaling.md#u01 (codex gpt-6.2-astra (low))

408dded7, 47f4466b, a5e071c9, 0ac8c2e6, 5a39ad1e, 40a09169: Las decisiones de la página alternaban «modelo sustituto» y «modelo de referencia» para proxy model. Se unificó en «modelo sustituto», la forma que se define en la primera aparición.
4a3d2cb3, 668c78db: El original resume la alineación de signos. La ecuación muestra que, para cada fila, los signos de la actualización siguen a los de las activaciones salvo por un factor de signo común determinado por el gradiente de salida.
5b165635: La potencia de diez del intervalo final se aplica a ambos extremos. El original solo la escribe en el segundo fragmento matemático. Se preservaron ambos fragmentos y se aclaró su alcance en la prosa.
f6247999: Si el comprobador señala «return», es un falso positivo. El original usa el verbo «returns» para el valor que devuelve una función. El código también aplica el límite de $2.5$ a las medias finitas que lo superan y devuelve ese valor cuando la media no es finita.
f9c50bae, 668c78db, f5699c24: La igualdad del primer paso de Adam con la actualización por signo supone que se omite el término de estabilización del denominador. El original deja implícito ese supuesto.
7ed835f9, 536ba6fc, 33500d1b: El orden $O(1/n)$ corresponde a los pesos efectivos tras aplicar el multiplicador. La regla en prosa dice que se multiplican los logits de salida. En código, el factor se aplica a la contribución de la matriz de pesos antes de sumar el sesgo de salida.
27fd3c74: Falso positivo del glosario. «La tasa ajustada» retoma por elipsis la tasa de aprendizaje óptima representada por $\eta^\star(n)$ en la primera frase. El referente es inequívoco dentro del bloque.
c9a3266a: Se conserva la desigualdad protegida del original. Con ReLU, algunas activaciones pueden ser cero. Para la suma coherente basta con que los términos no nulos tengan el mismo signo.
f71d1e81: Falso positivo del glosario. «Sus valores iniciales» traduce el sentido de «initialization» en este contexto, donde el original se refiere a los valores de los pesos de los que parte el entrenamiento.
64f9204f: «135K» se expresa como «135 000» y «141M» como «141 millones». Cualquier aviso numérico por estas equivalencias sería un falso positivo.
0ac8c2e6: La diapositiva da un aumento de la pérdida con SP de 0.09 a 0.15 nats, mientras que 27fd3c74 da un límite inferior de 0.10. Cada bloque conserva la cifra de su original.
c317d270: El original llama «divisor» a $1/m$. La operación omitida es la multiplicación por ese factor, equivalente a dividir por $m$.
11fd7a6d: En $m = 16$, $m$ es el multiplicador de anchura. En el factor protegido $0.2\sqrt{\max(m,n)}$, el original vuelve a usar $m$ como dimensión de la matriz. Se conserva la notación.
67a49071: El aviso de reordenamiento es un falso positivo en la revisión textual. Los seis fragmentos matemáticos aparecen en la misma secuencia que en el original, con las mismas marcas de énfasis.
- 1835b8eb y 06963a03. Se conserva la decisión sobre «fan-out». En estas filas, el valor descrito es la dimensión de salida de la matriz, que corresponde al número de conexiones salientes por unidad de entrada.
- eb55f245. La tabla da la forma de la matriz de salida como $n \times d_{\text{out}}$. La convención de vectores columna usada en 7ed835f9 y 536ba6fc da la forma transpuesta. Conviene cotejar la orientación en el original antes de modificar la fórmula protegida.
- 5a39ad1e. La garantía de estabilidad del original es más fuerte que el argumento que ofrece la diapositiva. El cálculo compara el tamaño del paso con la magnitud inicial de los pesos. La estabilidad durante todo el entrenamiento requeriría una justificación adicional.
