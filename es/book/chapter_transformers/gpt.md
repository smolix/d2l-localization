<!--en:e6e75e3c-->
# Modelos de lenguaje de solo decodificador (GPT)

<!--en:944e72b3-->
Un solo `TransformerBlock` (véase la :numref:`sec_transformer-block`) transforma una secuencia de representaciones de tokens de dimensión $d$ en otra secuencia de la misma forma $(B, T, d)$. Para convertir una pila de bloques Transformer causales en un **Generative Pre-trained Transformer (GPT)** autorregresivo :cite:`Radford.Narasimhan.Salimans.ea.2018,Radford.Wu.Child.ea.2019,brown2020language`, colocamos $L$ bloques entre dos capas, una en cada extremo (véase la :numref:`fig_gpt-stack`):

<!--en:262e4135-->
1. **Embedding de entrada:** Una tabla de embeddings de tokens $\mathbf{E} \in \mathbb{R}^{V \times d}$ asigna a cada identificador discreto de token $x_1, \dots, x_T \in \{0, \dots, V-1\}$ un vector en $\mathbb{R}^d$. Si el mecanismo de atención prescinde de los embeddings posicionales rotatorios, a esos vectores se les pueden sumar embeddings posicionales absolutos aprendidos $\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$.

<!--en:d5a9b5f5-->
2. **Normalización final y cabezal del modelo de lenguaje:** Tras las $L$ capas causales `TransformerBlock`, una capa de normalización final estabiliza el flujo residual (en inglés, residual stream) $\mathbf{H}^{(L)}$. Un cabezal lineal proyecta la representación de cada posición $t$ para obtener los logits del siguiente token $\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$. La proyección de salida **comparte** sus pesos con la tabla de embeddings de entrada $\mathbf{E}$ :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`.

<!--en:81ff1f71-->
## De los bloques a un modelo de lenguaje

<!--en:fd61d568-->
![Un GPT de abajo arriba. La tabla $\mathbf{E}$ convierte los identificadores de tokens en vectores del flujo residual. Las $L$ capas causales `TransformerBlock` leen del flujo y escriben en él. Una normalización final y la tabla transpuesta $\mathbf{E}^\top$ transforman el vector de cada posición en logits para todo el vocabulario. La configuración moderna de la figura usa RoPE para rotar las consultas y las claves dentro de cada capa de atención. GPT-2, en cambio, suma vectores de posición aprendidos una sola vez, en la base de la pila.](../img/mdl-transformers-gpt-stack.svg)

<!--en:b237ddab-->
Dentro de cada bloque, `CausalAttention` fusiona las proyecciones de consultas, claves y valores. Admite la **atención de consultas agrupadas** (en inglés, grouped-query attention) cuando `num_kv_heads` $\le$ `num_heads` (véase la :numref:`sec_multihead-attention`) y permite rotar las consultas y las claves mediante **RoPE** (`rope=True`, véase la :numref:`sec_positional-information`). Además, aplica la máscara causal para que la posición $t$ solo atienda a las posiciones $s \le t$:

<!--en:e7d6e73a-->
La clase `GPT` apila `num_blks` módulos `TransformerBlock` configurables. Los valores predeterminados son `norm='rms'`, `act='swiglu'`, `pos='rope'` y `pre_norm=True`. También admite la configuración de GPT-2 (`norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`). La proyección de salida comparte sus pesos con la tabla de embeddings de tokens `token_emb`:

<!--en:84d78175-->
Según el esquema de inicialización de GPT-2 :cite:`Radford.Wu.Child.ea.2019` y el análisis de la :numref:`subsec_signal-propagation`, `init_weights` extrae de $\mathcal{N}(0, 0.02^2)$ los pesos de las capas lineales y de los embeddings. En cada bloque, los pesos de las dos proyecciones de salida residual (`attention.W_o` y `ffn.W_2`) se multiplican por $1 / \sqrt{2L}$:

<!--en:fb50dd93-->
## Entrenamiento de un GPT byte a byte con WikiText-103

<!--en:9cc86c11-->
Para que los experimentos de entrenamiento desde cero sean autónomos y evitar que el tokenizador condicione los resultados, entrenamos el modelo directamente con los bytes UTF-8 sin procesar ($V = 256$) de **WikiText-103** :cite:`Merity.Xiong.Bradbury.ea.2016`. Usamos minilotes (en inglés, mini-batches) de $B = 64$ ventanas de $T = 128$ bytes cada una ($8{,}192$ tokens por paso):

<!--en:814b7e8f-->
También definimos un constructor auxiliar `gpt(...)` que crea un `GPT` recién inicializado y listo para el entrenamiento:

<!--en:866ed5c7-->
`gpt` traslada el modelo a la GPU, lo compila con `torch.compile` y permite que los productos matriciales en fp32 usen los Tensor Core en tf32.

<!--en:5817e1c3-->
`gpt` genera nuevos pesos aleatorios para cada modelo a partir de `d2l.get_key()`.

<!--en:733fa8be-->
### La función objetivo autorregresiva

<!--en:95a106fa-->
Dadas una ventana de entrada $\mathbf{x} = (x_1, \dots, x_T)$ y una ventana desplazada de valores objetivo $\mathbf{y} = (x_2, \dots, x_{T+1})$, la máscara causal garantiza que los logits de salida de la fila $t$, $\mathbf{z}_t \in \mathbb{R}^V$, dependan solo de $(x_1, \dots, x_t)$. Durante el entrenamiento minimizamos la pérdida de entropía cruzada promediada sobre las $T$ posiciones, que se evalúan en paralelo:

<!--en:c6c365dc-->
Tras la inicialización, antes de empezar a aprender, el modelo asigna a todos los bytes probabilidades casi iguales, cercanas a $1/V$. Por tanto, la pérdida de entropía cruzada inicial es cercana a $\ln V = \ln 256 \approx 5.55$ nats por byte. Primero examinamos el par de ventanas `(X[0], Y[0])`, con la ventana de valores objetivo desplazada un byte respecto a la de entrada, junto con una máscara causal triangular inferior de $5 \times 5$:

<!--en:9498ccb7-->
Al evaluar el `GPT` de 6 bloques recién inicializado ($\approx 4.79\textrm{M}$ parámetros) en un minilote de validación, confirmamos que, antes del entrenamiento, la entropía cruzada es cercana a $\ln 256 \approx 5.55$ nats por byte:

<!--en:ce741cf0-->
### Receta de entrenamiento (`LMOptimizer`)

<!--en:e2373fd9-->
En el preentrenamiento moderno de modelos de lenguaje de gran tamaño (en inglés, large language models, LLM) se usa **AdamW** (véase la :numref:`sec_adam`) con los parámetros de momentum habituales $\beta_1 = 0.9, \beta_2 = 0.999$ de forma predeterminada, o con $\beta_2 = 0.95$ en entrenamientos con lotes grandes. Se aplica un **decaimiento selectivo de pesos** (en inglés, selective weight decay) con $\lambda = 0.1$ solo a las matrices 2D de proyección lineal. Quedan exentos los embeddings, los sesgos y los factores de escala 1D de la normalización. Completan la receta el **calentamiento lineal seguido de un decaimiento cosenoidal de la tasa de aprendizaje** (véase la :numref:`sec_scheduler`) y el **recorte de gradientes por norma global** ($\|\nabla \mathcal{L}\|_2 \le 1.0$):

<!--en:eaaa29d2-->
Al entrenar el `GPT` byte a byte de 6 bloques ($d = 256, H = 8, L = 6$, $\approx 4.8\textrm{M}$ parámetros) durante 1000 pasos ($\approx 8.2\textrm{M}$ bytes), la entropía cruzada de validación cae muy por debajo de la entropía empírica de unigramas ($3.17$ nats por byte) y de la de bigramas ($2.45$ nats por byte) del texto de Wikipedia en inglés:

<!--en:43e6d2c9-->
Como referencia, calculamos las entropías empíricas de unigramas y bigramas de bytes directamente a partir de los primeros $10\textrm{M}$ bytes del corpus de entrenamiento. Así comprobamos hasta qué punto el Transformer de 6 bloques va más allá de lo que captan las estadísticas locales de caracteres:

<!--en:37066329-->
## Comparaciones controladas

<!--en:4f14bb99-->
### Dispersión entre ejecuciones y función de activación de la FFN (`SwiGLU` frente a `GELU`)

<!--en:f68c6a84-->
Para distinguir las mejoras atribuibles a la arquitectura de la variación debida a la semilla aleatoria, entrenamos con tres semillas independientes el modelo predeterminado, que usa `SwiGLU`. También entrenamos con tres semillas un modelo con `GELU` y el mismo número de parámetros (`act='gelu'`):

<!--en:34a102dc-->
Al cambiar la semilla aleatoria, la pérdida de validación varía solo $\sim 0.01$ nats por byte entre ejecuciones. En cambio, con el mismo número de parámetros y el mismo presupuesto de operaciones de punto flotante, `SwiGLU` reduce sistemáticamente la pérdida respecto a `GELU` en $\sim 0.06$ nats por byte.

<!--en:1f5e6636-->
Con `train_lm` también podemos evaluar la ubicación de la normalización, la otra decisión de diseño de la :numref:`sec_transformer-block`. En la :numref:`subsec_signal-propagation` vimos que la normalización posterior no planteaba problemas en la inicialización con la escala de pesos $0.02$ que usa `init_weights`. Las representaciones de los tokens se mantienen separadas y los gradientes de las proyecciones de consultas no se desvanecen. Queda por ver si el modelo con normalización posterior también se *entrena* igual de bien. Entrenamos tres veces el mismo modelo con bloques con normalización posterior (`pre_norm=False`), una vez con 500 pasos de calentamiento, otra con los 100 pasos de la ejecución principal y otra sin calentamiento. En los tres casos usamos la misma tasa de aprendizaje máxima que en la ejecución principal:

<!--en:538ce59d-->
La respuesta depende del calentamiento. Con los 100 pasos de calentamiento que llevan al modelo con normalización previa a una pérdida de unos $1.34$ nats por byte, el modelo con normalización posterior termina en $3.17$, igual que en la ejecución sin calentamiento. Esta cifra es la entropía de unigramas que calculamos antes. Por tanto, estos dos modelos solo aprendieron con qué frecuencia aparece cada byte. Las primeras actualizaciones son demasiado grandes. Cuando la tasa de aprendizaje alcanza su máximo en pocos pasos, las salidas de las subcapas de atención y de la FFN superan con creces en magnitud al flujo residual normalizado al que se suman. Tras las normalizaciones, todos los tokens quedan representados por vectores casi idénticos. Con el mismo vector en cada posición, solo se pueden predecir las frecuencias de los bytes. Los gradientes que podrían volver a separar las representaciones de los tokens disminuyen junto con la dispersión de los tokens (véase la :numref:`subsec_signal-propagation`). Por eso el entrenamiento no se recupera.

<!--en:eae6523d-->
Con 500 pasos de calentamiento, la magnitud de las salidas de las subcapas se mantiene por debajo de la del flujo residual. El modelo con normalización posterior alcanza una pérdida de unos $1.38$ nats por byte, algo mayor que la del modelo con normalización previa. Por tanto, el calentamiento que basta para la normalización previa resulta insuficiente para la posterior. No podemos precisar un umbral porque la transición es gradual. Con duraciones intermedias del calentamiento, en algunas ejecuciones el modelo aprende y en otras colapsa. Así lo observaron :citet:`xiong2020layer` en el Transformer original. El modelo con normalización posterior necesita un calentamiento largo, mientras que el modelo con normalización previa se entrena sin calentamiento y converge más rápido.

<!--en:64302a93-->
### Comparación con un modelo recurrente de referencia con un número similar de parámetros

<!--en:b3e05a88-->
¿Cómo se compara el `GPT` de 6 bloques con el modelo de lenguaje recurrente (`d2l.RNNLM`, véase la :numref:`sec_rnn-scratch`) si ambos tienen **un número similar de parámetros** ($d_{\textrm{rnn}} = 1920$, $\approx 4.7\textrm{M}$ parámetros) y se entrenan durante el mismo número de pasos? Hacemos un barrido de valores de la tasa de aprendizaje de la RNN en $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ y comparamos la pérdida de validación en función de la posición dentro de la ventana $t \in \{0, \dots, 127\}$ (`loss_by_position`):

<!--en:ce65c29b-->
Ahora entrenamos `RNNLM` con dos semillas por cada tasa de aprendizaje máxima candidata del conjunto $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$. Comparamos la mejor ejecución del modelo recurrente con `GPT` en las posiciones $t \in \{0, 1, 4, 16, 64, 127\}$ de la ventana:

<!--en:ff339a19-->
En la posición $t = 0$, con un solo byte de contexto, `GPT` y `RNNLM` tienen casi la misma pérdida. A medida que se alarga el prefijo ($t \to 127$), la pérdida de validación del Transformer disminuye más rápido que la de la RNN. La autoatención puede acceder a cualquier byte anterior en $O(1)$ saltos, mientras que la RNN debe comprimir el historial a lo largo de $t$ pasos recurrentes consecutivos.

<!--en:dd17b6a9-->
## Muestreo a partir del modelo

<!--en:0adf0f45-->
La generación autorregresiva (`GPT.generate`) añade un token en cada paso. El modelo procesa el prefijo actual y divide los logits $\mathbf{z}_t$ de la última posición por una **temperatura de softmax** $\tau > 0$. Si se aplica el filtro, conserva solo los **$k$ logits más altos** y fija los demás en $-\infty$ :cite:`Fan.Lewis.Dauphin.2018`. A continuación, extrae el siguiente token de la distribución $\textrm{softmax}(\mathbf{z}_t / \tau)$ (la decodificación voraz, en inglés, greedy decoding, corresponde al límite $\tau \to 0$ y se obtiene con `top_k=1`):

<!--en:1411ac05-->
Generamos por muestreo continuaciones de 120 bytes a partir de `'The history of the '` con tres configuraciones de `(temperature, top_k)`. Así vemos que reducir la temperatura y conservar solo los $k$ candidatos más probables mejora la coherencia local a costa de la diversidad:

<!--en:55654c67-->
## Carga de GPT-2 preentrenado (`124M`)

<!--en:f0f02b4c-->
Como la clase `GPT` admite `norm='layer'`, `act='gelu'`, `pos='learned'` y `bias=True`, podemos crear una instancia de la arquitectura **GPT-2 Small** de OpenAI, con 124 millones de parámetros ($V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$). Podemos cargar directamente los pesos oficiales del archivo `model.safetensors` y el tokenizador BPE que opera sobre bytes (`gpt2_tokenizer`):

<!--en:7b9fd19b-->
:Correspondencia entre las claves del checkpoint `safetensors` de GPT-2 de OpenAI y los atributos del módulo `GPT` (las matrices de pesos de `Conv1D` tienen forma `(in, out)`).

<!--en:c5fb60ea-->
| Tensor del checkpoint | Atributo de `GPT` | Nota |

<!--en:1ca501b3-->
| `wte.weight` | `token_emb` | Pesos compartidos con el cabezal de salida (`V x d`) |

<!--en:eb6ceffb-->
| `wpe.weight` | `pos_emb` | 1024 vectores de posición aprendidos |

<!--en:313df5ab-->
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | Capas LayerNorm previas a la atención y a la FFN, respectivamente |

<!--en:e3970ec6-->
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | Proyección QKV fusionada (`Conv1D`) |

<!--en:69291e63-->
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | Proyección de salida (`Conv1D`) |

<!--en:003065c0-->
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | MLP de dos capas con activación GELU (`Conv1D`) |

<!--en:98bf1e30-->
| `ln_f` | `norm` | LayerNorm final antes del cabezal de salida |

<!--en:4824c297-->
`nn.Linear` almacena las matrices de pesos con la forma `(out, in)`, por lo que `load_gpt2` transpone cada matriz de pesos de `Conv1D`.

<!--en:8859f6c7-->
La matriz de pesos de `nnx.Linear` tiene la forma `(in, out)`, la misma que en `Conv1D`. Por tanto, `load_gpt2` copia los pesos tal como están.

<!--en:b438f4fa-->
Para verificar el checkpoint cargado, calculamos la entropía cruzada del modelo en el primer párrafo de *The Time Machine* ($\approx 3.9$ nats por token, lo que equivale a una perplejidad de $\approx 49$) y generamos continuaciones:

<!--en:1c822607-->
Una vez verificados los pesos preentrenados, podemos pasar un prompt a `gpt2.generate` y usar la decodificación voraz (`top_k=1`) para obtener una continuación determinista:

<!--en:b394b9f9-->
Si usamos el muestreo estocástico entre los $k$ tokens más probables (`temperature=0.8, top_k=50`) para generar 40 tokens de subpalabra, obtenemos una continuación fluida y variada:

<!--en:02e337a2-->
## La configuración moderna

<!--en:2b297386-->
Al comparar la configuración de 2019 que usa `load_gpt2()` con la configuración predeterminada de `GPT`, vemos cuatro mejoras fundamentales de los modelos de lenguaje modernos de solo decodificador y de pesos abiertos (véase la :numref:`tab_modern-recipe`):

<!--en:1a5e47de-->
1. **Normalización:** Se usa `RMSNorm` sin sesgos como normalización previa (véase la :numref:`subsec_rmsnorm`) en lugar de `LayerNorm`. A menudo se combina con **QK-Norm** en cada cabeza de atención (véase la :numref:`subsec_qk-norm`) o con la normalización de las salidas de las subcapas (OLMo 2, Gemma 3).

<!--en:db5a8885-->
2. **Posiciones:** Cada capa de atención usa **embeddings posicionales rotatorios (RoPE)** (véase la :numref:`sec_positional-information`) en lugar de la tabla fija `wpe` de embeddings posicionales aprendidos.

<!--en:14c0d153-->
3. **Red prealimentada:** Se usa una red con compuerta **`SwiGLU`** (o `GeGLU`) y sin sesgos en lugar de un MLP de dos capas con `GELU`.

<!--en:13a78e81-->
4. **Caché de inferencia y aumento de la capacidad:** Para reducir la caché KV se recurre a la **atención de consultas agrupadas (GQA)**, la **atención con ventana deslizante** o la **compresión latente de bajo rango (MLA)** (véase la :numref:`sec_kv-cache`). Las capas de **mezcla de expertos (MoE)** (véase la :numref:`sec_moe`) permiten aumentar el número total de parámetros sin aumentar el número de operaciones de punto flotante por token.

<!--en:6e007488-->
:Arquitecturas de siete familias de modelos de pesos abiertos según sus informes técnicos de 2023 a 2025. Atención y caché (véase la :numref:`sec_kv-cache-reduction`). Normalización (véase la :numref:`sec_transformer-block`). Posiciones (véase la :numref:`sec_positional-information`). Mezcla de expertos (véase la :numref:`sec_moe`).

<!--en:ccbb7ecb-->
| Modelo | Atención y caché | Normalización | Posiciones | FFN | Denso o MoE |

<!--en:bd862735-->
| Mistral 7B (2023) :cite:`Jiang.Sablayrolles.Mensch.ea.2023` | GQA $32{:}8$ con ventana deslizante de 4096 | RMSNorm (normalización previa) | RoPE, base $10^4$ | SwiGLU | Denso |

<!--en:da1f1d7c-->
| Llama 3 (2024) | GQA $32{:}8$ (8B), $64{:}8$ (70B), $128{:}8$ (405B) | RMSNorm (normalización previa) | RoPE, base $5 \times 10^5$ | SwiGLU | Denso |

<!--en:dcc4d5fa-->
| Qwen3 (2025) :cite:`Yang.Li.Yang.ea.2025` | GQA $64{:}8$ en el modelo denso (32B), $64{:}4$ en el MoE (235B-A22B) | RMSNorm (normalización previa) y QK-Norm | RoPE de base $10^6$ con YaRN | SwiGLU | Denso y MoE (128 expertos, 8 activos) |

<!--en:b5734b4e-->
| OLMo 2/3 (2024/25) :cite:`OLMo.2025,OLMo3.2025` | MHA (7B), GQA (32B). En OLMo 3, ventana de 4096 en 3 de cada 4 capas | RMSNorm en las salidas de las subcapas y QK-Norm | RoPE | SwiGLU | Denso |

<!--en:b51c73e1-->
| DeepSeek-V3 (2024) :cite:`Liu.Feng.Xue.ea.2024` | MLA comprime las claves y los valores en un vector latente de dimensión 512 | RMSNorm (normalización previa) | RoPE desacoplado (clave compartida de dimensión 64) | SwiGLU | MoE (256 expertos + 1 compartido, 8 activos) |

<!--en:d498fb36-->
| Gemma 3 (2025) :cite:`Gemma.Team.2025` | GQA, proporción de capas de atención local a global de $5{:}1$, ventana de 1024 tokens | RMSNorm (normalización previa y posterior) y QK-Norm | RoPE con base $10^6$ para la atención global y $10^4$ para la local | GeGLU | Denso |

<!--en:d9ddcc60-->
| gpt-oss (2025) :cite:`OpenAI.2025` | GQA $64{:}8$, ventana de 128 tokens en capas alternas, sumideros de atención aprendidos | RMSNorm (normalización previa) | RoPE con YaRN | SwiGLU con recorte de activaciones | MoE con 128 o 32 expertos, 4 activos |

<!--en:30ac03ff-->
## Resumen

<!--en:db030636-->
En un **GPT de solo decodificador**, las $L$ capas causales `TransformerBlock` reciben la salida de una tabla de embeddings de tokens $\mathbf{E} \in \mathbb{R}^{V \times d}$. Tras la última capa se aplica una normalización final y luego la proyección de salida $\mathbf{E}^\top$, que comparte los pesos con la tabla. Así se calculan los logits del siguiente token en las $T$ posiciones de la secuencia en una sola pasada hacia adelante en paralelo (véase la :eqref:`eq_gpt-loss`). Entrenamos con **AdamW** (con decaimiento de pesos solo en las matrices 2D), calentamiento lineal, decaimiento cosenoidal y recorte de gradientes (`LMOptimizer`). En los primeros 1000 pasos, la pérdida del `GPT` byte a byte de 4.8 millones de parámetros cae muy por debajo de la entropía de bigramas del texto en inglés. En comparaciones controladas con el mismo número de parámetros y el mismo presupuesto de cómputo, `SwiGLU` reduce la pérdida respecto a `GELU` en unos $0.06$ nats por byte, frente a una variación entre semillas de $0.01$ nats. La ventaja de `GPT` sobre el modelo de referencia `RNNLM`, con un número similar de parámetros, crece a medida que avanza la posición $t$ en la ventana de contexto. Los LLM modernos de pesos abiertos (véase la :numref:`tab_modern-recipe`) comparten esta configuración de normalización previa con `RMSNorm`, `RoPE` y `SwiGLU` o `GeGLU`. Las principales diferencias radican en cómo comprimen la caché KV (véase la :numref:`sec_kv-cache`) y en si sustituyen la red prealimentada densa (FFN) por una mezcla de expertos (véase la :numref:`sec_moe`).

<!--en:2294243a-->
## Ejercicios

<!--en:57d0fb9f-->
1. **Ablación de la receta de entrenamiento (`LMOptimizer`).** `LMOptimizer` combina cuatro componentes: decaimiento selectivo de pesos ($\lambda = 0.1$ solo en las matrices de pesos 2D), calentamiento lineal (100 pasos), decaimiento cosenoidal y recorte de gradientes por norma global ($\|\nabla \mathcal{L}\|_2 \le 1.0$). Entrene el `GPT` byte a byte de 6 bloques durante 1000 pasos con un solo cambio en cada ejecución: (a) aplique el decaimiento de pesos a *todos* los parámetros, incluidos los embeddings y las ganancias de RMSNorm, (b) elimine el calentamiento (`warmup=0`), (c) mantenga constante la tasa de aprendizaje (`lr=2e-3` durante todo el entrenamiento) y (d) elimine el recorte de gradientes. ¿Cuál de estos cambios aumenta más la pérdida de validación?
   :exlabel:`ex_gpt-recipe`

<!--en:15ac0867-->
2. **Verificación de la correspondencia entre los tensores del checkpoint y los del modelo GPT-2.** El archivo `model.safetensors` de GPT-2 contiene 148 tensores de pesos y sesgos, además de 12 búferes de máscara causal `h.i.attn.bias` heredados de la implementación original. Escriba una breve comprobación de que `d2l.num_params(gpt2)` coincide con el número total de elementos de los 148 tensores de parámetros del archivo ($124{,}439{,}808$). Explique, a partir de la disposición de los pesos de las capas lineales en su framework, si es necesario transponer `c_attn.weight` al cargarlo.
   :exlabel:`ex_gpt-checkpoint-mismatches`

<!--en:99c816e7-->
3. **Modelo de referencia sin capas y con tabla de embeddings compartida entre la entrada y la salida ($L = 0$).** Considere `GPT` con `num_blks=0`. El modelo representa el token de entrada $x_t$ mediante el embedding $\mathbf{e}_{x_t}$, lo normaliza con `RMSNorm` y multiplica el vector resultante por $\mathbf{E}^\top$ para obtener los logits $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$.
   1. ¿Qué clase de modelo estadístico de lenguaje, según el orden de los $n$-gramas, puede representar un modelo de 0 bloques?
   2. Al compartir los pesos entre la tabla de embeddings de entrada y la proyección de salida ($\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$), ¿por qué la matriz simétrica $\mathbf{E}\mathbf{E}^\top$ alcanza el máximo de cada fila en el elemento diagonal correspondiente a $x_{t+1} = x_t$ si todas las filas de $\mathbf{E}$ tienen la misma norma? ¿Cómo rompe esta simetría un modelo sin pesos compartidos o uno con 1 bloque?
   :exlabel:`ex_gpt-tied-head`

<!--en:eafdc1b3-->
4. **Comparación de bits por byte entre tokenizadores (GPT byte a byte frente a GPT-2 con BPE).** Un modelo byte a byte expresa la entropía cruzada en nats por byte, mientras que GPT-2 la expresa en nats por token de subpalabra.
   1. Considere cualquier pasaje de $N_B$ bytes UTF-8 que `enc.encode` divida en $N_T$ tokens de subpalabra. Demuestre que, para un modelo de subpalabras con log-verosimilitud negativa media por token $\mathcal{L}_{\textrm{tok}}$ (en nats por token), el valor exacto en **bits por byte (bpb)** es $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$.
   2. Evalúe en bits por byte tanto el modelo byte a byte `model`, de 4.8 millones de parámetros, como el modelo preentrenado `gpt2`, de 124 millones de parámetros. Use los primeros 10 000 bytes del conjunto de validación de WikiText-103.
   :exlabel:`ex_gpt-bits-per-byte`

<!--en:25995c8e-->
5. **Muestreo de núcleo (top-$p$).** Amplíe `GPT.generate` con un argumento opcional `top_p` ($0 < p < 1$) :cite:`Holtzman.Buys.Du.ea.2020`. Al usarlo, la función debe ordenar de mayor a menor las probabilidades ajustadas por temperatura y enmascarar los tokens que queden fuera del prefijo más corto cuya probabilidad acumulada supere $p$. Compare las continuaciones que genera `gpt2` a partir del prompt `"Alan Turing theorized that computers would"` con `top_p=0.9, temperature=0.8` y con `temperature=1.2` sin filtrado.

<!--en:637cae41-->
6. **Estabilidad de la tasa de aprendizaje con QK-Norm.** Entrene el `GPT` byte a byte de 6 bloques con cada una de las tasas de aprendizaje máximas $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$. Compare `CausalAttention` estándar con una variante que aplica `RMSNorm(d_h)` a `q` y `k` dentro de `CausalAttention.qkv` (véase la :numref:`subsec_qk-norm`). ¿Cómo cambia con QK-Norm la tasa de aprendizaje máxima que permite un entrenamiento estable?
   :exlabel:`ex_gpt-qk-norm-sensitivity`

<!--en:02c69a8b-->
[Discusiones](https://d2l.discourse.group/t/36775)

<!--en:a300e618-->
Modelos de lenguaje de solo decodificador (GPT)<br>**pila de bloques causales y embeddings con pesos compartidos · preentrenamiento byte a byte · SwiGLU y modelos de referencia con RNN · muestreo · carga de GPT-2 · configuración moderna**

<!--en:d95e6fda-->
::: {.slide title="T tareas de predicción por ventana de longitud T"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:c814502d-->
- Un modelo de lenguaje autorregresivo aplica la regla de la cadena a la probabilidad de la secuencia. En la expresión $P(x_{1:T+1}) = \prod_{t=1}^T P(x_{t+1} \mid x_{1:t})$, el producto da la probabilidad de la continuación dado el primer token.

<!--en:8899f996-->
- **Teacher forcing en paralelo:** En lugar de ejecutar $T$ pasadas hacia adelante por separado para los prefijos de longitudes $1, \dots, T$, un **GPT de solo decodificador** evalúa las $T$ predicciones correspondientes en **una sola pasada hacia adelante en paralelo** con una máscara causal.

<!--en:74e8b455-->
::: {.slide title="Arquitectura de GPT: embeddings, pila de bloques causales y cabezal con pesos compartidos"}

<!--en:c12b0ef7-->
[Vista general de la arquitectura]{.kicker}

<!--en:aa875cfc-->
- **Embedding de entrada ($\mathbf{E} \in \mathbb{R}^{V \times d}$):** Transforma los identificadores discretos de los tokens $x_1, \dots, x_T$ en un tensor inicial del flujo residual en $\mathbb{R}^{B \times T \times d}$.

<!--en:2505e568-->
- **Pila de bloques Transformer causales ($L$ bloques):** Cada `TransformerBlock` aplica al flujo residual autoatención causal y una FFN por posición.

<!--en:29167e93-->
- **Normalización final y cabezal de salida con pesos compartidos ($\mathbf{E}^\top$):** El cabezal proyecta los vectores normalizados del flujo residual para obtener los logits del vocabulario $\mathbf{Z} = \mathrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$. Al reutilizar $\mathbf{E}$, se ahorran $V d$ parámetros ($38.6\text{M}$ en GPT-2 Small).

<!--en:f6e0f154-->
::: {.slide title="Autoatención causal fusionada con RoPE y GQA"}

<!--en:d731f9ec-->
[Atención causal]{.kicker}

<!--en:50e1ad04-->
- **Proyección QKV fusionada:** Multiplica $\mathbf{X}$ por una sola matriz $\mathbf{W}_{qkv} \in \mathbb{R}^{d \times (d + 2 H_{\text{kv}} d_h)}$ y divide el resultado en $H$ cabezas de consulta y $H_{\text{kv}} \le H$ cabezas de claves y valores.

<!--en:87cd8898-->
- **RoPE y máscara causal (`is_causal=True`):** RoPE rota las consultas y las claves según los ángulos de sus posiciones. Para las posiciones $s > t$, la máscara fija las puntuaciones en $-\infty$, de modo que $\partial \mathbf{z}_t / \partial \mathbf{x}_s = \mathbf{0}$.

<!--en:05975dd2-->
::: {.slide title="Información posicional: tablas aprendidas frente a RoPE"}

<!--en:caa96def-->
[Codificaciones posicionales]{.kicker}

<!--en:55e78ab5-->
- **`pos='learned'` (GPT-2, 2019):** Suma la fila $\mathbf{p}_t \in \mathbb{R}^d$ de `pos_emb` ($T_{\max} \times d$) una sola vez, a la entrada de la pila. La longitud máxima es $T_{\max} = 1{,}024$.

<!--en:c7ff61d5-->
- **`pos='rope'` (opción predeterminada / Llama / Qwen):** Rota $(\mathbf{q}_t, \mathbf{k}_s)$ en *cada* capa de atención con las tablas precalculadas por `d2l.rope_tables(T, head_width)`. Así se obtienen puntuaciones que dependen de la posición relativa en secuencias de $32\text{K}$ a $1\text{M}$ tokens.

<!--en:832273c2-->
::: {.slide title="La pasada hacia adelante completa de GPT en diez líneas" only="pytorch"}

<!--en:cb6399b9-->
[Implementación de la pasada hacia adelante]{.kicker}

<!--en:3194b30b-->
Con los identificadores de tokens `X` de forma `(batch, T)`, `GPT.forward` devuelve los logits del siguiente token para todas las posiciones a la vez en un tensor de forma `(batch, T, V)`:

<!--en:d104e599-->
Al compartir los pesos de la proyección de salida con `self.token_emb.weight`, el gradiente de los embeddings de los tokens poco frecuentes recibe contribuciones tanto de sus apariciones en el prefijo de entrada como de sus logits en el denominador de la función softmax.

<!--en:98568517-->
::: {.slide title="La pasada hacia adelante completa de GPT en diez líneas" only="jax"}

<!--en:cb6399b9-2-->
[Implementación de la pasada hacia adelante]{.kicker}

<!--en:4f084454-->
Con los identificadores de tokens `X` de forma `(batch, T)`, `GPT.__call__` devuelve los logits del siguiente token para todas las posiciones a la vez en un tensor de forma `(batch, T, V)`:

<!--en:4b3ce629-->
Al compartir los pesos de la proyección de salida mediante `self.token_emb.attend`, el gradiente de los embeddings de los tokens poco frecuentes recibe contribuciones tanto de sus apariciones en el prefijo de entrada como de sus logits en el denominador de la función softmax.

<!--en:1dd498d7-->
::: {.slide title="Inicialización de pesos escalada según la profundidad (1/√(2L))"}

<!--en:1580e77b-->
[Inicialización]{.kicker}

<!--en:ddce39a5-->
- `init_weights` extrae de $\mathcal{N}(0, 0.02^2)$ los pesos de los embeddings y de las proyecciones y multiplica las dos matrices de proyección de salida residual (`W_o`, `W_2`) por $1/\sqrt{2L}$.

<!--en:54bfb32a-->
- Con $2L$ subcapas que suman sus salidas al flujo residual en la arquitectura con normalización previa, este ajuste mantiene la varianza inicial del flujo cerca de la de los embeddings desde el bloque 1 en adelante.

<!--en:63091fa0-->
::: {.slide title="Función objetivo autorregresiva de entropía cruzada"}

<!--en:f6f8a32f-->
[Objetivo de entrenamiento]{.kicker}

<!--en:b5d924cb-->
Dada la ventana de entrada $\mathbf{x} = (x_1, \dots, x_T)$ con sus valores objetivo desplazados $\mathbf{y} = (x_2, \dots, x_{T+1})$, durante el entrenamiento se minimiza la media de la log-verosimilitud negativa en las $B \times T$ posiciones:

<!--en:d40cd8f4-->
::: {.slide title="Modelado del lenguaje byte a byte en WikiText-103"}

<!--en:327a54bd-->
[Corpus y comprobación de la inicialización]{.kicker}

<!--en:5174a181-->
Se entrena un `GPT` byte a byte de 6 bloques ($V = 256, d = 256, H = 8, L = 6, T = 128$, $4.79\text{M}$ parámetros) con $270\text{M}$ bytes UTF-8 sin procesar de **WikiText-103**:

<!--en:279360d5-->
**Comprobación básica antes del entrenamiento:** En el paso $0$, los logits aleatorios dan lugar a una distribución casi uniforme, con probabilidad cercana a $1/256$ para cada byte. Por tanto, la pérdida inicial ($5.5\text{--}5.7\text{ nats/byte}$) se aproxima a $\ln 256 \approx 5.55\text{ nats/byte}$.

<!--en:6116d67d-->
::: {.slide title="El optimizador moderno de preentrenamiento (LMOptimizer)"}

<!--en:821003f6-->
[Receta de optimización]{.kicker}

<!--en:63fe4672-->
- `LMOptimizer` combina AdamW ($\eta_{\max} = 2 \times 10^{-3}$), calentamiento lineal seguido de decaimiento cosenoidal de la tasa de aprendizaje y recorte de gradientes por norma global ($\le 1.0$):
  $$\eta_t = \eta_{\max} \cdot \frac{1}{2}\Bigl(1 + \cos\bigl(\pi \tfrac{t - t_w}{S - t_w}\bigr)\Bigr)$$

<!--en:f55885ee-->
- **Decaimiento selectivo de pesos ($\lambda = 0.1$ solo en matrices 2D):** Se excluyen los embeddings (`*emb*`), los vectores de ganancia 1D de `RMSNorm` y los sesgos.

<!--en:f9117ee3-->
::: {.slide title="Curva de entrenamiento y entropías empíricas de referencia"}

<!--en:cba18bb6-->
[Resultados del entrenamiento]{.kicker}

<!--en:995f03af-->
- **Convergencia rápida:** En $1{,}000$ pasos ($8.2\text{M}$ bytes, el $\sim 3\%$ del corpus), la entropía cruzada de validación baja de $\approx 5.6$ a **$1.34\text{ nats/byte}$** ($\approx 1.93\text{ bits/byte}$).

<!--en:40c26715-->
- **Valores de referencia basados en recuentos sobre los mismos bytes:**
  - Predicción uniforme ($\ln 256$): **$5.55\text{ nats/byte}$**
  - Entropía de las frecuencias empíricas de unigramas: **$3.17\text{ nats/byte}$**
  - Entropía de las transiciones empíricas de bigramas: **$2.45\text{ nats/byte}$**

<!--en:fc6f082c-->
::: {.slide title="Curva de entrenamiento y entropías empíricas de referencia (cont.)"}

<!--en:cba18bb6-2-->
[Resultados del entrenamiento]{.kicker}

<!--en:c9c6f0e7-->
Los valores de referencia se obtienen al contar los unigramas y bigramas en los primeros $10\text{M}$ bytes de entrenamiento:

<!--en:02569252-->
::: {.slide title="Ablación controlada: variación entre semillas frente a mejora con SwiGLU"}

<!--en:29a2cbee-->
[Rigor experimental]{.kicker}

<!--en:7f34a42f-->
Para distinguir las mejoras debidas a la arquitectura de la variación debida a la inicialización aleatoria, se entrena con tres semillas independientes el modelo configurado con `act='swiglu'`. Se repite el experimento con tres semillas para `act='gelu'`, con el mismo número de parámetros:

<!--en:3accbf68-->
- **Alta repetibilidad entre ejecuciones:** Con tres semillas aleatorias, la pérdida de validación varía en **menos de $0.01\text{ nats/byte}$**.

<!--en:9c1c50a4-->
- **Ventaja estadísticamente clara de `SwiGLU`:** Con el mismo número de parámetros ($4.79\text{M}$) y el mismo tiempo por paso, `SwiGLU` reduce la pérdida respecto a `GELU` en **$\sim 0.06\text{ nats/byte}$** ($> 5\times$ la variación entre semillas).

<!--en:314fd56a-->
- **Variante con normalización posterior:** Con bloques `pre_norm=False`, tanto con los mismos 100 pasos de calentamiento como sin calentamiento, la pérdida final coincide con la entropía de unigramas (**$3.17\text{ nats/byte}$**). Las salidas de las subcapas superan en magnitud al flujo residual normalizado. Todos los tokens terminan con el mismo vector y el entrenamiento no se recupera. Con 500 pasos de calentamiento, la pérdida con normalización posterior baja hasta unos $1.38$, algo por encima de la pérdida con normalización previa ($1.34$).

<!--en:cab31162-->
::: {.slide title="Comparación con un modelo recurrente con un número similar de parámetros"}

<!--en:05a118e8-->
[Transformer frente a RNNLM]{.kicker}

<!--en:d5a89296-->
Se entrena un `d2l.RNNLM` con un número similar de parámetros ($d_{\text{rnn}} = 1{,}920$, $4.74\text{M}$ parámetros) con tres tasas de aprendizaje. Se examina la pérdida de validación según la posición en la ventana $t \in \{0, 1, 4, 16, 64, 127\}$:

<!--en:2416d618-->
**Por qué aumenta la diferencia al avanzar la posición $t$ en la ventana:** En $t = 0$ (1 byte de contexto), la pérdida de ambos modelos ronda los $2.5\text{ nats}$ (la referencia empírica de bigramas es $2.45$). En las posiciones $t = 16 \dots 127$, la pérdida de la RNN se estabiliza en unos $1.4\text{ nats}$ porque la red debe comprimir el contexto previo a lo largo de $t$ pasos sucesivos con $\tanh$. En cambio, `GPT` atiende directamente a cualquier byte anterior en $O(1)$ saltos y alcanza una pérdida de unos $1.3\text{ nats}$.

<!--en:690e79ce-->
::: {.slide title="Decodificación autorregresiva: temperatura y selección de los k candidatos más probables"}

<!--en:80006646-->
[Procedimiento de muestreo]{.kicker}

<!--en:4a09287d-->
- En cada paso de decodificación, `GPT.generate` divide los logits $\mathbf{z}_t \in \mathbb{R}^V$ por la **temperatura $\tau > 0$** y conserva solo los **$k$ candidatos más probables**:
  $$p_v = \frac{\exp(z_{t,v} / \tau)}{\sum_{u \in \mathcal{V}_k} \exp(z_{t,u} / \tau)}$$

<!--en:c56ebfd4-->
::: {.slide title="Decodificación autorregresiva: temperatura y selección de los k candidatos más probables (cont.)"}

<!--en:80006646-2-->
[Procedimiento de muestreo]{.kicker}

<!--en:6e268d0e-->
Con $\tau = 0.7, k = 8$, la masa de probabilidad se concentra en secuencias que forman palabras reconocibles en inglés. Con $\tau = 2.0$, la distribución se aplana y el texto tiende a perder sentido:

<!--en:64c4534e-->
::: {.slide title="Carga de GPT-2 Small preentrenado de OpenAI (124 millones de parámetros)"}

<!--en:532c94b7-->
[Carga del checkpoint]{.kicker}

<!--en:96082955-->
- Con la configuración de GPT-2 de 2019 (`norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`), `d2l.GPT` reproduce exactamente la arquitectura de **GPT-2 Small**:

<!--en:a2d4aab0-->
::: {.slide title="Riesgo de omitir la transposición de los pesos de Conv1D en PyTorch" only="pytorch"}

<!--en:704e16fe-->
[Posible error en la disposición de los pesos]{.kicker}

<!--en:3c51e097-->
El código original de GPT-2 de OpenAI en TensorFlow usaba capas `Conv1D` que almacenan las matrices de pesos con la forma `(in_features, out_features)`. En cambio, `nn.Linear` de PyTorch las almacena con la forma `(out_features, in_features)`:

<!--en:99cc9585-->
**Riesgo de error silencioso:** La matriz de pesos de `c_proj` es cuadrada, con forma `(768, 768)`, así que supera todas las comprobaciones de forma aunque se omita `.T`. Solo una comprobación de la perplejidad con texto real revela que la matriz se cargó con una disposición incorrecta.

<!--en:4b5b80fb-->
::: {.slide title="Conv1D y nnx.Linear en JAX: la misma disposición de los pesos" only="jax"}

<!--en:704e16fe-2-->
[Posible error en la disposición de los pesos]{.kicker}

<!--en:0f5cbe6e-->
El código original de GPT-2 de OpenAI en TensorFlow usaba capas `Conv1D` que almacenan las matrices de pesos con la forma `(in_features, out_features)`. Esta es también la disposición de los pesos en `nnx.Linear` de Flax:

<!--en:bc0819c5-->
**Riesgo de error silencioso:** Confundir las disposiciones de pesos lineales `(in, out)` y `(out, in)` intercambia los ejes de matrices cuadradas como la de `c_proj`, de forma `(768, 768)`, sin provocar un error de forma. Comprobar siempre los checkpoints cargados mediante la perplejidad en datos reservados para la evaluación.

<!--en:6ee29397-->
::: {.slide title="Verificación de la carga de GPT-2 Small con perplejidad y texto generado"}

<!--en:23e12e5c-->
[Verificación del checkpoint]{.kicker}

<!--en:ed3b2023-->
Al evaluar el modelo cargado `gpt2` de `124.4M` parámetros en *The Time Machine*, se obtiene una entropía cruzada por token de $3.89\text{ nats}$ (perplejidad de $e^{3.89} \approx 49$, frente a $50{,}257$ con una predicción uniforme). El modelo genera continuaciones coherentes tanto con decodificación voraz como con muestreo:

<!--en:520559a1-->
::: {.slide title="Continuaciones de GPT-2 Small con decodificación voraz y con muestreo"}

<!--en:23e12e5c-2-->
[Verificación del checkpoint]{.kicker}

<!--en:0a8c9a1a-->
::: {.slide title="La configuración moderna de los LLM de pesos abiertos"}

<!--en:3ec0f888-->
[Comparación de modelos de vanguardia]{.kicker}

<!--en:7901b569-->
- Las principales familias de modelos de solo decodificador y de pesos abiertos (2023-2025) comparten la arquitectura base de `GPT` (`RMSNorm`, `RoPE` y `SwiGLU` o una variante como GeGLU).

<!--en:2320b78c-->
- **Dos diferencias entre los modelos de vanguardia:**
  1. **Compresión de la caché KV (§{sec_kv-cache}):** GQA ($32{:}8$ o $64{:}8$), capas de atención local y global en proporción $5{:}1$ (Gemma 3) o MLA con compresión latente de bajo rango (DeepSeek-V3).
  2. **Dispersidad de la FFN (§{sec_moe}):** Red prealimentada densa con `SwiGLU` frente a una mezcla de expertos de grano fino (MoE, $128$-$256$ expertos).

<!--en:fa3aece6-->
::: {.slide title="Repaso de conceptos: parámetros, perplejidad y simetría"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:4ef5ca81-->
Comprobar lo aprendido con tres cálculos concretos:

<!--en:63d671b9-->
1. **Tamaño de GPT-2 Medium:** GPT-2 Medium tiene $L = 24$ bloques de anchura $d = 1024$, un vocabulario de $V = 50{,}257$ tokens, $T_{\max} = 1024$ posiciones con embeddings aprendidos y un cabezal con pesos compartidos. Estimar el número total de parámetros.

<!--en:eaf8bb5f-->
2. **Perplejidad como factor de ramificación efectivo:** El GPT byte a byte alcanza una pérdida de $1.35\text{ nats/byte}$ y GPT-2 Small obtiene $3.89\text{ nats/token}$ en *The Time Machine*. ¿A cuántas opciones equiprobables corresponde cada pérdida?

<!--en:845adf55-->
3. **Problema de la vinculación de pesos en un modelo sin capas:** Si `num_blks=0` y todas las filas de $\mathbf{E}$ tienen norma unitaria, ¿qué token $x_{t+1}$ recibe siempre el logit máximo en $\mathbf{z}_t = \mathbf{e}_{x_t}\mathbf{E}^\top$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:41a969fa-->
1. **$\approx 355\text{M}$ parámetros:** $24 \times 12(1024)^2 \approx 302.0\text{M}$ en los bloques $+ 50{,}257 \times 1024 \approx 51.5\text{M}$ en `token_emb` $+ 1.0\text{M}$ en `pos_emb`.

<!--en:6f4822f9-->
2. **$e^{1.35} \approx 3.9$ bytes** de los $256$ posibles para el modelo byte a byte y **$e^{3.89} \approx 49$ tokens de subpalabra** de los $50{,}257$ posibles para GPT-2.

<!--en:c7bc7e4a-->
3. **$x_{t+1} = x_t$ (se repite el token actual):** En cada fila de la matriz de Gram simétrica $\mathbf{E}\mathbf{E}^\top$, el producto escalar $\mathbf{e}_i^\top \mathbf{e}_j$ alcanza su máximo en la diagonal, donde $j = i$. La atención y las FFN rompen esta simetría.

<!--en:8312f4f3-->
::: {.slide title="Resumen: construcción y entrenamiento de un GPT de solo decodificador"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:a933f8f2-->
- **Pila de bloques causales y cabezal con pesos compartidos:** Con la matriz fusionada $\mathbf{W}_{qkv}$, RoPE, una máscara triangular inferior y la matriz compartida $\mathbf{E} \in \mathbb{R}^{V \times d}$, se entrena el modelo en una sola pasada con las $T$ predicciones correspondientes a los prefijos.

<!--en:5bf8b1b5-->
- **Inicialización con `1/√(2L)` y `LMOptimizer`:** Con AdamW, decaimiento de pesos solo en matrices 2D y calentamiento seguido de decaimiento cosenoidal de la tasa de aprendizaje, la pérdida de validación baja a $1.34\text{ nats/byte}$ en $1{,}000$ pasos.

<!--en:9c33501a-->
- **Comparaciones controladas y carga de GPT-2:** `SwiGLU` reduce la pérdida respecto a `GELU` en $0.06\text{ nats}$. El modelo carga directamente los pesos oficiales de GPT-2 (`124M`).
