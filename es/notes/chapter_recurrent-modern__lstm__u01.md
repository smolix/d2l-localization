# Notes on chapter_recurrent-modern/lstm.md#u01 (codex gpt-6.2-astra (low))

- 9be19792: «las llaves del armario del pasillo» conserva la concordancia con el sujeto plural y los 30 caracteres contados desde la primera letra de «llaves» hasta el final de «pasillo».
- 627e119b, ad235184: La coincidencia con «build (compiled software release)» sería un falso positivo. En ambos bloques, «build» es un verbo que describe la construcción de una arquitectura.
- 627e119b, 3c9e608e: La coincidencia con «recall» como métrica de clasificación sería un falso positivo. «Delayed recall» nombra una tarea de memoria y «Recall from» pide recordar una explicación anterior.
- 71d5728c, a4717ead: El radio espectral determina la tasa exponencial de las potencias de la matriz recurrente. El producto de matrices jacobianas incluye también las derivadas de la activación y puede contraerse aunque el radio espectral de la matriz recurrente supere uno. La diapositiva sitúa el crecimiento de los modos dominantes en la aproximación lineal.
- d2da23ff: La conservación indefinida y el borrado en un solo paso describen los límites indicados. Una fracción de retención estrictamente entre cero y uno conserva parte del valor en cada paso y lo atenúa al aplicar el factor.
- ad235184, f0a5121d, dba65260, 3702a3c0, 625da204, 4d172920, 05d8fa3b, fded6141, 50056636, fb0eeaa3, 9987a487: En estos bloques, «cell» designa la memoria recurrente. La entrada «cell (notebook)» daría una coincidencia por otra acepción, aunque ambas se traduzcan como «celda». En ad235184, «view» designa una representación transformada del estado y la entrada «view (tensor sharing storage)» también daría un falso positivo.
- 4d172920: «Sin apenas atenuarse» precisa «unattenuated». Un factor próximo a uno produce poca atenuación por paso y un factor igual a uno la elimina.
- 3bb174bc: Los porcentajes se expresan como cotas superiores, de acuerdo con 4eb7b466. El factor de la activación puede atenuar más la perturbación.
- fded6141: Con $o_t = 0.2$ la puerta está casi cerrada y deja pasar una salida distinta de cero. El valor $c_t = 0.71$ procede del ejemplo de 3702a3c0, que también fija el valor anterior y el contenido candidato.
- 50056636: El rótulo español identifica la magnitud que se acota, la salida de la celda. El valor almacenado puede superar uno.
- ed1edc1f, 2ef06a9a: Los títulos españoles hablan de 4 preactivaciones porque la proyección conjunta corresponde a tres puertas y un nodo candidato.
- 4ca59599, f933c041, f933c041-2: La implementación mostrada calcula un producto para la entrada del paso y otro para el estado anterior. Cada producto reúne las cuatro proyecciones para el lote. El texto de implementación explicita también la suma del sesgo antes de dividir el resultado.
- adcf8cc0, 0b6a34a6: La coincidencia con «kernel (convolutional kernel)» sería un falso positivo. «Kernels fusionados» designa aquí rutinas de cómputo de la biblioteca.
- 7a6217cd: El título inglés atribuye el acoplamiento al reinicio y la actualización. En las ecuaciones de la diapositiva, la puerta de reinicio filtra el estado anterior al calcular el candidato y la puerta de actualización determina los pesos complementarios de retención y entrada.
- 1c126ac6: Los recuentos corresponden a los pesos de entrada y recurrentes con anchura de entrada igual a la del estado. Excluyen los sesgos.
- 06da2577 y 4d172920. Un factor de retención cercano a uno atenúa poco el gradiente en cada paso. Los productos de esos factores pueden tender a cero a lo largo de una secuencia suficientemente larga.
- ebb04294. La cota de la GRU se conserva por interpolación convexa a partir de un estado inicial dentro del conjunto indicado, como el estado inicial nulo.
