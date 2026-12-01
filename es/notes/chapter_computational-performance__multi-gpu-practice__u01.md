# Notes on chapter_computational-performance/multi-gpu-practice.md#u01 (codex gpt-6.2-astra (low))

- b84b4541: Falso positivo numérico. El comprobador extrae «2» de «2.2G», que equivale a «2200 millones». La traducción conserva la cantidad exacta.
- 104e3863: Falso positivo del glosario. «Traces» es el verbo «trace» en el sentido de registrar operaciones. Se aplica la decisión vinculante «registrar», mientras que «traza» corresponde al sustantivo matemático.
- 8854fcb2, 8854fcb2-2: Falso positivo numérico. «Un paso» conserva el valor de «1-step» con la grafía natural en español.
- 3f4081f7: El original parece comparar una actualización con estadísticas. Las dos diferencias se refieren a actualizaciones de parámetros obtenidas con estadísticas distintas, como muestra la comprobación.
- beb7c03b: El código mide el tiempo real por paso y registra por separado los tiempos de los kernels. Esos tiempos pueden solaparse y su suma no tiene por qué coincidir con el tiempo real.
- d9fba47b: El original presenta $c\alpha$ como la latencia que se paga decenas de veces. En el modelo, $\alpha$ es la latencia por llamada y $c\alpha$ es la latencia acumulada.
- 155555e4: El original dice «sharding indices with `P()`», pero `P()` replica los índices. La traducción expresa el comportamiento que causa el error.
- 877cda21: «Con reemplazo» se refiere al conjunto de los procesos. Cada permutación individual sigue seleccionando ejemplos sin repetición.
- 71f82d96-2: La respuesta de JAX repite la llamada de PyTorch `backward()`. Se conserva el identificador del original. En JAX, el argumento se refiere al orden en que se calculan los gradientes durante la pasada hacia atrás.
- 3f4081f7, 2ee742e6. La diapositiva de PyTorch da una diferencia de aproximadamente el 6 % respecto a la magnitud de la actualización. Conviene verificar la métrica y el denominador en el código si se revisa el original.
- fast-transformer.md, etapa 2a de JAX. El título inglés atribuye 1.45× a los productos matriciales y el título español lo atribuye al paso completo. Los materiales suministrados incluyen ambos títulos. Hace falta la medición de esa etapa para resolver la discrepancia.
