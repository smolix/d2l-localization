# Notes on chapter_multilayer-perceptrons/numerical-stability-and-init.md#u02 (codex gpt-6.2-astra (medium))

- a3dd97c5: El factor que contiene la derivada al cuadrado se dedujo para la pasada hacia atrás. Se precisa cuándo se puede aplicar también a las activaciones: ambas pasadas tienen el mismo factor en las capas ReLU de igual anchura con preactivaciones simétricas que se analizaron en el texto.
- 4e3099cf: «Stays there» se refiere al conjunto de puntos fijos de la permutación. Los parámetros pueden cambiar durante el descenso de gradiente y seguir siendo idénticos entre unidades.
- baee39dd: En el último apartado, el factor de la regla basada en el número de entradas depende del cociente entre la anchura final y la inicial. La independencia de la profundidad requiere fijar esas dos anchuras o acotar su cociente en ambos sentidos. La pregunta inglesa deja implícita esa condición.
- cdd4e784: Se corrigió el rótulo. Una configuración de unidades idénticas es un punto fijo de la permutación. El SGD puede cambiar los pesos en cada paso y conservar la igualdad entre unidades.
- b0dab5ba: Los sesgos distintos ya distinguen a las unidades y pueden producir activaciones distintas. La pregunta se precisa para que se refiera a los gradientes de los pesos de entrada en el paso 1, que son los que calcula la respuesta.
- 9e4a8204: La igualdad con 1/19.8 es aproximada. Se conserva el signo de igualdad de la fórmula protegida.
- 3e6d2b8c: El cálculo demuestra que los pesos de entrada reciben gradientes nulos en el primer paso. Los pesos de salida pueden recibir gradientes distintos en ese mismo paso si las activaciones difieren. Se ajustó la conclusión al alcance del cálculo.
- 334271e3: El factor $1$ para $\tanh$ corresponde a la aproximación lineal cerca del origen. La precisión concuerda con el ejercicio sobre redes con tangente hiperbólica.
- 9e2c6d60: El aviso sobre «norm» en el borrador se debía a la corrección de «preserves norm». Una matriz constante de rango uno anula las direcciones ortogonales al vector de unos. La celda corregida usa «norma» y explicita esa falta de conservación. La varianza de los pesos constantes es cero y la fórmula protegida da la media de sus cuadrados.
a3dd97c5: La varianza de He duplica la de Xavier cuando coinciden las anchuras de entrada y de salida.
5864a9b8: En una unidad con sesgo, la identidad de ReLU se aplica a toda la preactivación. El cambio de escala incluye el sesgo, como en el ejercicio 4e3099cf.
0979bfea: La respuesta 5ea0a7f4 asigna probabilidad de un medio a cada semieje abierto. Se explicita la condición sobre la probabilidad en cero que requiere ese cálculo.
07434fe5: Los factores numéricos describen la evolución de la media de los cuadrados. La fila de la sigmoide corresponde al gradiente durante la pasada hacia atrás.
