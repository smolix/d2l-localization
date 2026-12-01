<!--en:837bd13b-->
# Atención

<!--en:86a1bc05-->
Los modelos recurrentes del :numref:`chap_rnn` leen una secuencia token por token y comprimen todo lo leído en un estado oculto (en inglés, hidden state) de tamaño fijo. Si una predicción cerca del final de un documento largo depende de un detalle del primer párrafo, la red recurrente tiene que haber guardado ese detalle en su estado oculto mucho antes de saber que lo necesitaría. En vez de comprimir todo el historial en un solo vector, ¿puede una red conservar una representación en cada posición y recuperar solo lo que necesita para la predicción actual?

<!--en:07ae40d2-->
La *atención* hace precisamente eso. En cada búsqueda se compara un vector de *consulta* (en inglés, query), que representa lo que se busca en la posición actual, con el vector de *clave* (en inglés, key) de cada posición candidata. Cada comparación da una puntuación. La función softmax convierte esas puntuaciones en pesos no negativos que suman uno. La capa devuelve la media ponderada de los vectores de *valor* (en inglés, value) almacenados en esas posiciones. Como la media ponderada es una función suave, podemos entrenar de extremo a extremo, mediante descenso de gradiente, las proyecciones que producen las consultas, las claves y los valores. Al ejecutar varias búsquedas de este tipo en paralelo, obtenemos la *atención multicabeza* (en inglés, multi-head attention). La atención se introdujo en la traducción automática neuronal para que el decodificador pudiera consultar directamente cada palabra del texto de origen :cite:`Bahdanau.Cho.Bengio.2014`. En el Transformer, la atención pasó a ser la única operación que combina información de distintas posiciones :cite:`Vaswani.Shazeer.Parmar.ea.2017`.

<!--en:ffdd19f3-->
Sustituir la recurrencia por una búsqueda entre todos los pares de posiciones plantea tres retos nuevos:

<!--en:1cf1e970-->
1. **Insensibilidad al orden:** Una suma ponderada es invariante ante permutaciones de sus entradas, por lo que hay que incorporar explícitamente la información posicional.

<!--en:b0f30b52-->
2. **Crecimiento cuadrático:** Puntuar todos los pares entre los $n$ tokens requiere $O(n^2)$ operaciones y memoria del mismo orden. Esto motiva el desarrollo de kernels exactos que tienen en cuenta el costo de las transferencias de datos y de aproximaciones de costo subcuadrático.

<!--en:4e253e03-->
3. **Interpretación mecanicista:** Los pesos de atención indican *dónde* lee una cabeza de atención (en inglés, attention head), pero no *qué* función calcula a través de las capas.

<!--en:4bce203b-->
En las tres primeras secciones construimos la capa. Empezamos con la búsqueda diferenciable por pares clave-valor (:numref:`sec_queries-keys-values`), seguimos con la puntuación por producto escalar escalado (en inglés, scaled dot product) y el enmascaramiento booleano (:numref:`sec_attention-scoring-functions`) y llegamos a la autoatención multicabeza (:numref:`sec_multihead-attention`). En la :numref:`sec_positional-information` vemos cómo incorporar el orden de la secuencia mediante codificaciones posicionales absolutas, embeddings posicionales rotatorios (RoPE) y sesgos relativos a la distancia (ALiBi). Las dos secciones siguientes abordan el costo computacional. En la :numref:`sec_attention-at-scale` derivamos los kernels por bloques de FlashAttention, que calculan en línea la función softmax sin materializar la matriz de puntuaciones de $n \times n$. En la :numref:`sec_windowed-linear-attention` examinamos las variantes de atención con ventana deslizante y de atención lineal. En la :numref:`sec_what-attention-computes` analizamos los circuitos de atención que surgen durante el entrenamiento. El análisis se centra en el flujo residual (en inglés, residual stream), las descomposiciones QK/OV y las cabezas de inducción en circuitos de dos capas. Por último, en la :numref:`sec_attention-further-reading` repasamos extensiones y trabajos de investigación originales.

<!--en:41cabfbb-->
Para pasar directamente al :numref:`chap_transformers`, basta con leer las primeras cuatro secciones y, al comienzo de la :numref:`sec_what-attention-computes`, la formulación de la atención mediante el flujo residual. Las secciones sobre el costo computacional se pueden leer junto con la :numref:`sec_kv-cache` y el :numref:`chap_modern_rnn`.

<!--en:bb504911-->
Mecanismos de atención: recuperación diferenciable por contenido<br>**consultas, claves y valores · producto escalar escalado · atención multicabeza y de consultas agrupadas (GQA) · RoPE y ALiBi · FlashAttention · atención lineal · circuitos**

<!--en:359d614e-->
::: {.slide title="Del cuello de botella del estado de tamaño fijo a la búsqueda directa"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:451a4c71-->
- **El cuello de botella de la recurrencia:** Un modelo recurrente de anchura $d = 768$ (la de GPT-2 small) que lee $n = 1{,}024$ tokens comprime los $1{,}024 \times 768 \approx 786{,}000$ números del historial en $768$ números de punto flotante. El gradiente recorre una cadena de $O(n)$ pasos.

<!--en:4aaa32a2-->
- **Recuperación por contenido:** Conservar una representación en cada posición y recuperar el contexto pertinente cuando se necesite.

<!--en:68e80f47-->
- **Búsqueda suave diferenciable:** Sustituir la búsqueda discontinua de coincidencias en una base de datos por una media de los valores almacenados, ponderada mediante la función softmax. Así se puede entrenar el mecanismo de extremo a extremo por retropropagación.

<!--en:91807bca-->
::: {.slide title="La operación básica: consultas, claves y valores"}

<!--en:053f73b8-->
[Mecanismo básico]{.kicker}

<!--en:8abcaa58-->
- **Tres funciones distintas:** En cada búsqueda se compara una **consulta** $\mathbf{q} \in \mathbb{R}^d$ (lo que busca la posición actual) con $m$ **claves** $\mathbf{k}_i \in \mathbb{R}^d$ (lo que ofrece cada posición candidata).

<!--en:79df554e-->
- **Combinación convexa de valores:** La función softmax transforma las puntuaciones de compatibilidad $a(\mathbf{q}, \mathbf{k}_i)$ en pesos no negativos $\alpha_i$ que suman $1$:
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$$

<!--en:92664e51-->
- **Cabezas en paralelo:** Una búsqueda constituye una **cabeza** de atención. Con $H$ cabezas en paralelo, un token puede recuperar varios argumentos a la vez.

<!--en:058f7782-->
![La búsqueda suave puntúa la compatibilidad entre la consulta y cada clave y devuelve una combinación convexa de los valores.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:04721d10-->
::: {.slide title="Tres retos de la búsqueda entre todos los pares de posiciones"}

<!--en:a83731ae-->
[Compromisos de diseño]{.kicker}

<!--en:1763c6c1-->
- **1. Insensibilidad al orden:** Una suma ponderada $\sum_i \alpha_i \mathbf{v}_i$ es invariante ante permutaciones, por lo que ignora el orden de las palabras. Para incorporar ese orden se necesitan tablas de posiciones absolutas, **RoPE** o **ALiBi** (**§{sec_positional-information}**).

<!--en:d74f2d0e-->
- **2. Costo cuadrático:** Puntuar todos los pares entre los $n$ tokens requiere $\Theta(n^2 d)$ operaciones de punto flotante. La implementación directa usa memoria de orden $O(n^2)$ ($64\text{ GiB}$ para $n=128\text{K}$). Este costo motiva el uso de **FlashAttention** (**§{sec_attention-at-scale}**), ventanas deslizantes y **atención lineal** (**§{sec_windowed-linear-attention}**).

<!--en:022fa63b-->
- **3. Dificultad para interpretar el mecanismo:** Los pesos de atención indican *dónde* lee una cabeza. Por sí solos, no revelan *qué* función calcula la cabeza a lo largo del flujo residual mediante los **circuitos QK/OV** (**§{sec_what-attention-computes}**).

<!--en:0ff6467b-->
::: {.slide title="Arquitectura y recorrido del capítulo §{num:chap_attention}"}

<!--en:99e0030a-->
[Recorrido del capítulo]{.kicker}

<!--en:c19c3523-->
- **Parte 1: construcción de la capa (§§{sec_queries-keys-values}–§{num:sec_multihead-attention}):** Búsqueda suave por pares clave-valor, pooling por atención mediante regresión por núcleos de Nadaraya-Watson, puntuación por producto escalar con factor de escala $1/\sqrt{d}$, álgebra de máscaras booleanas, atención multicabeza y atención de consultas agrupadas.

<!--en:6adc4d8f-->
- **Parte 2: orden de la secuencia (§{sec_positional-information}):** Equivarianza a permutaciones, rotaciones sinusoidales, **RoPE**, **ALiBi** y ampliación del contexto sin reentrenamiento.

<!--en:7bce3df4-->
- **Partes 3 y 4: escala y circuitos (§§{sec_attention-at-scale}–§{num:sec_what-attention-computes}):** Función softmax en línea por bloques (**FlashAttention**), ventanas deslizantes, recurrencias de atención lineal y **cabezas de inducción** en circuitos de dos capas.

<!--en:72b72fbb-->
::: {.slide title="Benchmarks del capítulo y guía de estudio"}

<!--en:05adf916-->
[Hilo conductor]{.kicker}

<!--en:5bb5449d-->
En cada sección se comprueban las afirmaciones con un benchmark ejecutable y se obtiene un recuento exacto de las operaciones de punto flotante y los bytes para una cabeza de atención de GPT-2 small tomada como referencia ($d = 768, H = 12, d_h = 64$):

<!--en:d79273b6-->
| Sección | Benchmark ejecutable o modelo | Resultado cuantitativo principal |

<!--en:ba5609c8-->
| **§{sec_queries-keys-values}–§{num:sec_attention-scoring-functions}** | Regresión por núcleos de Nadaraya-Watson en 1D y tarea de permutación de `ToyAligner` | El ancho de banda $\sigma$ y el factor $1/\sqrt{d}$ regulan la temperatura efectiva de la función softmax y ayudan a evitar que la saturación reduzca los gradientes |

<!--en:2e74e22e-->
| **§{sec_multihead-attention}** | *«Alice gave Bob the book»* y tarea gaussiana de **copiar ambos valores** | Con una cabeza, el error cuadrático medio relativo es $\ge 1/2$. Con dos cabezas, baja a $\sim 10^{-7}$ con los mismos $4d^2$ parámetros |

<!--en:d443cbff-->
| **§{sec_positional-information}** | `TinyCharLM` con bytes de WikiText-103 ($n = 128$ $\to$ $512$) | RoPE alcanza la menor perplejidad dentro del intervalo de entrenamiento ($7.3$). La interpolación de los pares de rotación lenta reduce la perplejidad al ampliar el contexto a $4\times$ la longitud de entrenamiento |

<!--en:446d11f9-->
| **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** | Función softmax en línea por bloques y kernels fusionados de Flash/FlexAttention hasta $n = 32\text{K}$ | La función softmax en línea reduce el uso de memoria de $O(n^2)$ a $O(n)$. Con una ventana de tamaño $w = 128$, la aceleración es $> 30\times$ |

<!--en:e6b7ec00-->
| **§{sec_what-attention-computes}** | `TinyCharLM` con patrones aleatorios que se repiten con período variable | Dos bloques aprenden la inducción en contexto ($\sim 90\%$ de exactitud). Con un solo bloque, la exactitud se estanca en $\sim 10\%$ |

<!--en:fd9600fe-->
**Ruta rápida al capítulo §{num:chap_transformers} (Transformers):** Leer **§{sec_queries-keys-values}–§{num:sec_positional-information}** y la formulación de la atención mediante el flujo residual al inicio de **§{sec_what-attention-computes}**. Estudiar **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** junto con la caché KV y las RNN modernas.
