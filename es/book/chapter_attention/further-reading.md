<!--en:7902ddfd-->
# Lecturas complementarias

<!--en:7ca3a29b-->
En las secciones anteriores desarrollamos un diseño representativo para cada componente de la capa. Estudiamos la búsqueda mediante la función softmax (:numref:`sec_queries-keys-values`), la puntuación por producto escalar escalado y el enmascaramiento (:numref:`sec_attention-scoring-functions`), la autoatención multicabeza y su variante de consultas agrupadas (:numref:`sec_multihead-attention`) y las codificaciones posicionales (:numref:`sec_positional-information`). También vimos el cálculo en línea de la función softmax por bloques (:numref:`sec_attention-at-scale`), la atención con ventana deslizante y la atención lineal (:numref:`sec_windowed-linear-attention`) y los circuitos mecanicistas (:numref:`sec_what-attention-computes`). En esta sección repasamos variantes estrechamente relacionadas, mejoras en la arquitectura de los modelos modernos de pesos abiertos (open-weights models) y los trabajos de investigación originales.

<!--en:f9243964-->
## La búsqueda y su normalización

<!--en:eacf96f0-->
### La atención como memoria asociativa

<!--en:7ac2ec98-->
:citet:`Ramsauer.Schafl.Lehner.ea.2021` relacionan la atención softmax con las memorias asociativas clásicas al demostrar que un paso de atención softmax equivale a una sola actualización de una *red de Hopfield moderna* continua. Los patrones que almacena la red son las filas de claves y valores. La temperatura inversa es $1/\sigma^2$ en la regresión por núcleos (kernel regression) y $1/\sqrt{d}$ en la atención por producto escalar. Si la temperatura inversa es alta, los puntos fijos corresponden a patrones almacenados individuales. Si es baja, corresponden a medias metaestables de varios patrones. En codificadores preentrenados como BERT, los autores observan que en las primeras capas predomina el régimen que promedia muchos patrones. En las capas más profundas predomina el régimen de recuperación selectiva. Los anchos de banda adaptativos de las funciones núcleo :cite:`Silverman86` corresponden a temperaturas de softmax que dependen de la consulta o de la cabeza de atención (attention head).

<!--en:43012c03-->
### Alineación monótona

<!--en:f1a68df5-->
Un año antes de que :citet:`Bahdanau.Cho.Bengio.2014` introdujeran la alineación sin restricciones basada en el contenido para la traducción automática, :citet:`Graves.2013` propuso un mecanismo de atención diferenciable y *monótono* basado en la posición para generar escritura a mano. El mecanismo parametriza una mezcla de ventanas gaussianas cuyas posiciones medias avanzan de forma monótona con cada trazo. Este sesgo inductivo se adecua al habla y a la escritura a mano (:cite:`rabiner1993fundamentals`), pero resulta demasiado restrictivo cuando se invierte el orden de las palabras en una traducción (:numref:`subsec_learned-alignment`).

<!--en:eeca9527-->
### Pesos que no necesitan sumar uno

<!--en:2a2284eb-->
Como los pesos de cada fila de la función softmax deben sumar uno, una consulta sin claves relevantes suele concentrar su masa de probabilidad en el token inicial. Ese token es el *sumidero de atención* (attention sink) que vimos en la :numref:`subsec_cross-attention-alignment` y la :numref:`sec_what-attention-computes` (véase también la :numref:`subsec_kv-cache-sinks`). :citet:`Sun.Chen.Kolter.ea.2024` relacionan los sumideros de atención con activaciones atípicas de enorme magnitud en el flujo residual que actúan como términos de sesgo implícitos. Por su parte, :citet:`Barbero.Arroyo.Gu.ea.2025` sostienen que, en los Transformers profundos de contexto largo, los sumideros evitan el colapso de las representaciones al ofrecer a las cabezas una posición a la que pueden prestar atención sin modificar la representación.

<!--en:ce9a76df-->
Varios diseños recientes flexibilizan la restricción de que los pesos sumen uno. Así, las cabezas pueden permanecer inactivas sin que ningún token de entrada actúe como sumidero:

<!--en:09c2859d-->
* La **atención sigmoide** :cite:`Ramapuram.Danieli.Dhekane.ea.2025` reemplaza el cálculo de la función softmax en cada fila por la aplicación, elemento a elemento, de una sigmoide logística desplazada en $-\log n$. Así, los pesos iniciales quedan cerca de $1/(n + 1)$.

<!--en:749a28e7-->
* La **atención con puerta** :cite:`Qiu.Wang.Zheng.ea.2025`, que se usa en Qwen3-Next :cite:`Qwen.Team.2025`, multiplica la salida de la función softmax de cada cabeza por una puerta sigmoide dependiente de la entrada.

<!--en:20df9920-->
* Los **logits de sumidero entrenables**, que se usan en `gpt-oss` :cite:`OpenAI.2025`, añaden al denominador de la función softmax la contribución de una clave virtual con una puntuación entrenable y sin vector de valor asociado.

<!--en:8a6f1e90-->
* La **atención diferencial** :cite:`Ye.Dong.Xia.ea.2025` calcula en cada cabeza la diferencia entre dos distribuciones softmax para cancelar el peso de fondo que ambas asignan a las claves irrelevantes.

<!--en:c599fa90-->
## Autoatención y cabezas

<!--en:56792267-->
### Orígenes y redundancia de las cabezas

<!--en:98988fa9-->
La autoatención surgió de las recurrencias con *intraatención* (intra-attention) :cite:`Cheng.Dong.Lapata.2016`, de la atención descomponible sin recurrencia para la inferencia en lenguaje natural :cite:`Parikh.Tackstrom.Das.ea.2016` y de los embeddings que representan cada oración mediante varias filas, con penalizaciones para fomentar la diversidad entre ellas :cite:`Lin.Feng.Santos.ea.2017`. Más tarde, :citet:`Vaswani.Shazeer.Parmar.ea.2017` unificaron estas líneas de trabajo en la autoatención multicabeza con proyecciones del Transformer.

<!--en:c8e64bf8-->
Se necesitan varias cabezas para superar el cuello de botella que supone una sola mezcla (:numref:`subsec_one-mixture-bottleneck`). En la evaluación de los modelos entrenados, sin embargo, suele haber una redundancia considerable entre las cabezas. :citet:`Michel.Levy.Neubig.2019` y :citet:`Voita.Talbot.Moiseev.ea.2019` mostraron que, después del entrenamiento, se puede podar una gran proporción de las cabezas de BERT y de los modelos de traducción automática neuronal (neural machine translation, NMT) con una pérdida mínima de rendimiento. Tras la poda queda un núcleo de cabezas especializadas en la posición, la sintaxis y las palabras poco frecuentes. Las arquitecturas modernas incorporan la atención de consultas agrupadas antes del entrenamiento para hacer un uso eficiente de los parámetros y de la caché (véanse la :numref:`subsec_kv-head-sharing` y la :numref:`sec_kv-cache-reduction`).

<!--en:d5ac1b26-->
## Posiciones

<!--en:1d6cd3d9-->
### Posiciones relativas aprendidas

<!--en:b7c78f35-->
Antes de RoPE, una forma de incorporar los desplazamientos relativos consistía en usar un embedding de clave entrenable para cada desplazamiento :cite:`shaw2018self`. Music Transformer usaba logits relativos cuyos índices se desplazaban por filas :cite:`huang2018music`, y T5 usaba un sesgo escalar por cada intervalo de distancias en una escala logarítmica :cite:`raffel2020exploring`. ALiBi sustituyó los sesgos aprendidos por intervalo por penalizaciones lineales de pendiente fija. Con rotaciones de coordenadas sin parámetros, RoPE consiguió que, en lo que respecta a la posición, la puntuación dependiera exclusivamente del desplazamiento relativo.

<!--en:fe39c899-->
### RoPE en modelos entrenados

<!--en:ac7d606f-->
En los modelos de pesos abiertos, la base $b$ de las frecuencias de RoPE ha aumentado progresivamente para admitir contextos más largos. Pasó de $b = 10^4$ en Llama 2 a $5 \times 10^5$ en Llama 2 Long :cite:`Xiong.Liu.Molybog.ea.2024` y Llama 3 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`, y a $10^6$ en las capas globales de Gemma 3 :cite:`Gemma.Team.2025`. Al aumentar $b$, más pares de coordenadas pasan al régimen de oscilación lenta, en el que la longitud de onda supera la longitud de la ventana de entrenamiento (:numref:`subsec_pos-context-extension`). :citet:`Barbero.Vitvitskyi.Perivolaropoulos.ea.2025` muestran que los modelos entrenados usan los pares de RoPE de alta frecuencia en las cabezas posicionales, como las cabezas del token anterior. Los pares de baja frecuencia funcionan como canales semánticos casi invariantes respecto a la posición. Esta observación motivó *p-RoPE*, que fija en cero las frecuencias más bajas para evitar que los canales semánticos sufran una deriva a distancias extremas. Para ampliar el contexto de un modelo ya entrenado más allá de lo que ofrece YaRN :cite:`Peng.Quesnelle.Fan.ea.2024`, *LongRoPE* :cite:`Ding.Zhang.Zhang.ea.2024` busca factores de escala para cada dimensión mediante un algoritmo evolutivo. Así amplía las ventanas de contexto hasta 2 millones de tokens.

<!--en:7bbb09f7-->
### Generalización a otras longitudes y aprovechamiento de contextos largos

<!--en:ad37b40d-->
:citet:`Chi.Fan.Rudnicky.ea.2023` analizan el campo receptivo efectivo de ALiBi y confirman el resultado de la :numref:`subsec_pos-experiment`. En ese experimento, la perplejidad se mantuvo estable al extrapolar porque el modelo usaba ventanas locales que limitaban el alcance de la recuperación. En los modelos causales sin codificaciones posicionales (NoPE, :cite:`Haviv.Ram.Press.ea.2022`), :citet:`Wang.Ji.Wu.ea.2024` muestran que la entropía de la atención aumenta con la longitud de la secuencia. El escalado por temperatura en cada cabeza puede contrarrestar ese aumento. Las capas globales NoPE de Llama 4 usan este mecanismo durante la inferencia :cite:`Meta.2025`. Por último, una perplejidad agregada baja en documentos largos no garantiza que el modelo recupere información con eficacia en toda la ventana. :citet:`Liu.Lin.Hewitt.ea.2024` documentan el fenómeno de la *«pérdida de información en el centro»* (lost in the middle). La exactitud disminuye considerablemente cuando los datos relevantes aparecen en el centro de un contexto largo en vez de cerca del principio o del final[\ (véase la :numref:`sec_lm_long_context`)]{.content-visible when-profile="staging"}.

<!--en:a4651e26-->
## Costo

<!--en:b1ef82f1-->
### Primeras aproximaciones de complejidad lineal

<!--en:8871cfcf-->
Antes de FlashAttention, numerosas arquitecturas aproximaban la matriz de atención de $n \times n$. *Performer* :cite:`Choromanski.Likhosherstov.Dohan.ea.2021` usaba características aleatorias positivas y ortogonales para aproximar la función núcleo exponencial. *Linformer* :cite:`Wang.Li.Khabsa.ea.2020` aplicaba proyecciones de rango bajo a lo largo del eje de la secuencia. *Reformer* :cite:`Kitaev.Kaiser.Levskaya.2020` usaba funciones hash sensibles a la proximidad (locality-sensitive hashing). *Longformer* :cite:`beltagy2020longformer` y *Sparse Transformer* :cite:`child2019generating` combinaban ventanas locales con tokens seleccionados a intervalos regulares o con tokens globales. :citet:`Tay.Dehghani.Bahri.ea.2020` ofrecen una revisión de estos métodos.

<!--en:d25e4a5d-->
### Ventanas y dispersidad adaptada al contenido en modelos publicados

<!--en:b8f5bee0-->
Mistral 7B :cite:`Jiang.Sablayrolles.Mensch.ea.2023` aplicaba ventanas deslizantes en todas las capas, aunque más adelante se prescindió de ellas :cite:`Mistral.AI.2023`. Las arquitecturas posteriores intercalan capas globales a intervalos regulares entre las capas con ventanas locales. La proporción de capas locales a globales es de 1:1 en Gemma 2 :cite:`Gemma.Team.2024`, de 5:1 en Gemma 3 ($w = 1{,}024$, :cite:`Gemma.Team.2025`) y de 1:1 con $w = 128$ en `gpt-oss` :cite:`OpenAI.2025`. Llama 4 combina capas de atención local por bloques con capas globales NoPE :cite:`Meta.2025`.

<!--en:baf89503-->
Además de las ventanas posicionales fijas, han surgido métodos de *atención dispersa basada en el contenido* diseñados para aprovechar el hardware durante el entrenamiento y la decodificación con contextos largos[\ (:numref:`sec_lm_sparse_attention`)]{.content-visible when-profile="staging"}. Entre ellos se encuentran *Native Sparse Attention* (NSA, :cite:`Yuan.Gao.Dai.ea.2025`), *Mixture of Block Attention* (MoBA, :cite:`Lu.Jiang.Liu.ea.2025`) y *DeepSeek Sparse Attention* :cite:`Liu.Mei.Lin.ea.2025`.

<!--en:97c18b6a-->
### FlashAttention-2, FlashAttention-3 y FlexAttention

<!--en:ab2274d2-->
A partir de FlashAttention :cite:`Dao.Fu.Ermon.ea.2022`, *FlashAttention-2* :cite:`Dao.2024` paraleliza el cálculo a lo largo del eje de la secuencia de consultas y aplaza la normalización hasta el final del bucle sobre las claves. En las GPU Hopper, *FlashAttention-3* :cite:`Shah.Bikshandi.Zhang.ea.2024` solapa las operaciones asíncronas de multiplicación de matrices en los Tensor Core con el cálculo de las exponenciales de la función softmax en warps especializados. Además, admite FP8 mediante rotaciones ortogonales incoherentes que aplica de antemano. *FlexAttention* :cite:`Dong.Feng.Guessous.ea.2025` compila clausuras arbitrarias que modifican las puntuaciones y máscaras por bloques para generar kernels fusionados de Triton. Por su parte, los kernels de decodificación paralela con caché KV
[(:numref:`sec_lm_decode_kernels`)]{.content-visible when-profile="staging"} dividen el eje de las claves y combinan los estados parciales $(m_B, s_B, \mathbf{o}_B)$ mediante el cálculo en línea de la función softmax.

<!--en:9352878e-->
### Recurrencias con compuertas y modelos híbridos

<!--en:aa39988b-->
Las variantes modernas de la atención lineal abordan las limitaciones de la capacidad de memoria con dos mejoras que estudiamos en el :numref:`chap_modern_rnn`. Estas son (1) las puertas de olvido dependientes de los datos (*Gated Linear Attention*, :cite:`Yang.Wang.Shen.ea.2024`, :numref:`sec_matrix-state`) y (2) las actualizaciones delta que corrigen errores (*DeltaNet*, :cite:`Schlag.Irie.Schmidhuber.2021,Yang.Wang.Zhang.ea.2024`, y *Gated DeltaNet*, :cite:`Yang.Kautz.Hatamizadeh.2024`, :numref:`sec_deltanet`). Las arquitecturas que se usan en producción combinan estas capas recurrentes con capas de atención softmax completa a intervalos regulares (por lo general, entre 1 de cada 4 y 1 de cada 8 capas) para conservar la capacidad de recuperación asociativa exacta :cite:`Qwen.Team.2025,Kimi.Team.2025b,MiniMax.2025` (:numref:`sec_hybrids`).

<!--en:8aefd574-->
## Circuitos en modelos de gran tamaño

<!--en:8e9f08c5-->
### Sustitución de activaciones, superposición y explicación

<!--en:cc29e811-->
La *sustitución de activaciones* (activation patching) amplía el análisis que permiten la ablación por puesta a cero y la ablación por sustitución con la media (:numref:`subsec_head-ablation`). En una ejecución perturbada, se reemplazan ciertas activaciones por las correspondientes de una ejecución sin perturbar para aislar las vías causales :cite:`Meng.Bau.Andonian.ea.2022,Wang.Variengien.Conmy.ea.2023`. Este proceso se puede automatizar con ACDC :cite:`Conmy.MavorParker.Lynch.ea.2023` o mediante una aproximación de primer orden llamada *sustitución por atribución* (attribution patching) :cite:`Nanda.2023,Kramar.Lieberum.Shah.ea.2024,Zhang.Nanda.2024,Heimersheim.Nanda.2024`. Cuando hay más características que dimensiones en el flujo residual (*superposición*, :cite:`Elhage.Hume.Olsson.ea.2022`), los *autocodificadores dispersos* y los grafos de atribución separan las características monosemánticas que se combinan en las direcciones polisemánticas
[(:numref:`sec_lm_interpretability`)]{.content-visible when-profile="staging"} :cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024,Ameisen.Lindsey.Pearce.ea.2025`. Estas herramientas de intervención también resuelven el debate clásico entre :citet:`Jain.Wallace.2019` y :citet:`Wiegreffe.Pinter.2019` sobre si los pesos de atención ofrecen explicaciones fieles.

<!--en:04fc81e2-->
### El aprendizaje en contexto como algoritmo

<!--en:6777c59d-->
La copia mediante cabezas de inducción :cite:`Olsson.Elhage.Nanda.ea.2022` es un ejemplo de aprendizaje en contexto. Los Transformers entrenados con familias de problemas de regresión en contexto también pueden ejecutar el descenso de gradiente, aplicar la regresión ridge y resolver problemas de mínimos cuadrados directamente en la pasada hacia adelante :cite:`Garg.Tsipras.Liang.ea.2022,Oswald.Niklasson.Randazzo.ea.2023,Akyurek.Schuurmans.Andreas.ea.2023`. Aún se debate hasta qué punto el preentrenamiento con textos de carácter general induce un descenso de gradiente implícito :cite:`Shen.Mishra.Khashabi.2024`.

<!--en:60b0333c-->
## Recursos recomendados

<!--en:e8dd6d7a-->
* **Introducciones visuales:** 3Blue1Brown, [*Attention in Transformers,
  Step-by-Step*](https://www.3blue1brown.com/lessons/attention) (2024); Jay Alammar, [*The Illustrated
  Transformer*](https://jalammar.github.io/illustrated-transformer/) (2018); Peter Bloem, [*Transformers from
  Scratch*](https://peterbloem.nl/blog/transformers) (2019); Lilian Weng, [*The Transformer Family Version
  2.0*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) (2023).

<!--en:429e8694-->
* **Monografías sobre fundamentos y circuitos:** Elhage et al., [*A Mathematical
  Framework for Transformer
  Circuits*](https://transformer-circuits.pub/2021/framework/index.html) (2021); Olsson et al., [*In-Context Learning and Induction
  Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (2022); Weiss, Goldberg y Yahav, [*Thinking Like
  Transformers*](https://arxiv.org/abs/2106.06981) (2021), junto con el recurso complementario de Sasha Rush, [*Transformer
  Puzzles*](https://github.com/srush/Transformer-Puzzles).

<!--en:8beae255-->
[Discusiones](https://d2l.discourse.group/t/36852)
