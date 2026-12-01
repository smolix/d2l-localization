<!--en:5a3beed9-->
# Aumento de escala

<!--en:408dded7-->
Las redes neuronales se desarrollan a pequeña escala y se despliegan a gran escala. En un preentrenamiento con varios miles de millones de parámetros, el costo de una búsqueda en cuadrícula de tasas de aprendizaje es prohibitivo. Por eso se ajustan los hiperparámetros en un **modelo sustituto** (en inglés, proxy model) pequeño de la misma familia de arquitecturas y luego se transfieren al modelo de la escala objetivo.

<!--en:4a3d2cb3-->
Los frameworks de aprendizaje profundo usan por defecto la **parametrización estándar** (en inglés, standard parametrization, SP). Con esta parametrización, los pesos de cada capa se inicializan con varianza $1/\text{fan-in}$ y todas las capas comparten una única tasa de aprendizaje global $\eta$. La tasa de aprendizaje óptima *no se transfiere entre modelos de distinta anchura*. Al aumentar la anchura $n$ de las capas, un solo paso de Adam modifica las preactivaciones de las capas ocultas en $O(\eta n)$. Esto ocurre porque los $n$ términos de cada componente del producto matriz-vector $\Delta\mathbf{W}\,\mathbf{h}$ se suman con el mismo signo. El signo de cada actualización de peso sigue, salvo por un signo común a toda la fila, el de la activación de entrada correspondiente en $\mathbf{h}$. Por tanto, la tasa de aprendizaje óptima disminuye a medida que se ensancha el modelo.

<!--en:c36434dd-->
La **parametrización de actualización máxima** (en inglés, maximal update parametrization, $\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`) elimina esta deriva. Para ello, ajusta la tasa de aprendizaje y el multiplicador de salida de cada capa según cómo varíen el número de entradas por unidad (en inglés, fan-in) y el número de salidas por unidad (en inglés, fan-out). Así, los cambios en las características de cada capa oculta son de orden $\Theta(1)$ cuando la anchura $n \to \infty$. En esta sección medimos la deriva de la tasa de aprendizaje con SP en una familia de MLP que abarca un intervalo de anchuras de $64\times$ (de $n = 128$ a $8{,}192$). Deducimos la regla de escala del primer paso, implementamos $\mu\text{P}$ y verificamos la implementación con una **comprobación de coordenadas** (en inglés, coordinate check) de un solo paso :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024`. Mostramos cómo transferir la tasa de aprendizaje entre anchuras sin reajuste. Por último, extendemos las reglas a los Transformers, a los optimizadores basados en la norma espectral y al aumento de la profundidad.

<!--en:bcccc463-->
## Tasa de aprendizaje y anchura con la parametrización estándar

<!--en:af4af4fc-->
### Familia de modelos de distintas anchuras y deriva de la tasa de aprendizaje

<!--en:7589d0a5-->
Consideremos un MLP con tres capas ocultas y activación ReLU en Fashion-MNIST. La anchura $n$ de las capas ocultas toma valores en $\{128, 512, 2048, 8192\}$ (de $1.35 \times 10^5$ a $1.41 \times 10^8$ parámetros). Veamos cómo varían las dimensiones de cada matriz de pesos con $n$:

<!--en:1835b8eb-->
* **Capa de entrada (`fc_in`, $784 \to n$):** El número de entradas por unidad es fijo ($784$) y el número de salidas por unidad crece con $n$.

<!--en:f8c39e60-->
* **Capas ocultas (`fc_h1`, `fc_h2`, $n \to n$):** Tanto el número de entradas por unidad como el de salidas por unidad crecen con $n$.

<!--en:3875366a-->
* **Capa de salida (`fc_out`, $n \to 10$):** El número de entradas por unidad crece con $n$ y el número de salidas por unidad es fijo ($10$).

<!--en:c63cee1e-->
Con la parametrización estándar (SP), inicializamos los pesos de cada matriz a partir de $\mathcal{N}(0, 1/\text{fan-in})$ y los sesgos en cero. Todos los parámetros comparten una única tasa de aprendizaje de Adam $\eta$. Primero aplanamos y normalizamos las $60{,}000$ imágenes de entrenamiento de Fashion-MNIST y las cargamos en el acelerador:

<!--en:7e2c9b92-->
A continuación definimos `MLP(width)` con la arquitectura $784 \to n \to n \to n \to 10$. Inicializamos los pesos de las capas con desviación estándar $\text{fan-in}^{-1/2}$ y usamos una única tasa de aprendizaje de Adam para todos los parámetros:

<!--en:f6247999-->
Para medir cómo varía la tasa de aprendizaje óptima con la anchura $n$, usamos `train_mlp`. Esta función entrena el modelo `arch(width)` durante $400$ pasos de Adam ($b = 512$) y devuelve la pérdida media de los últimos $50$ pasos (con un límite superior de $2.5$ para las ejecuciones que divergen):

<!--en:e97b1233-->
Con las funciones auxiliares `sweep`, `print_optimum` y `plot_sweep`, evaluamos `train_mlp` en una cuadrícula de anchuras, tasas de aprendizaje y semillas. Mediante un ajuste lineal en escala doblemente logarítmica, estimamos la pendiente de la tasa de aprendizaje óptima $\eta^\star(n)$ en función de $n$. También trazamos las curvas de pérdida promediada entre semillas:

<!--en:cf023828-->
Ejecutamos ahora `sweep` sobre `MLP` con las anchuras $n \in \{128, 512, 2048, 8192\}$ y las $10$ tasas de aprendizaje $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ equiespaciadas en escala logarítmica. Usamos las mismas dos semillas para todas las combinaciones:

<!--en:5b165635-->
Con la parametrización estándar, las curvas de pérdida en forma de U se desplazan progresivamente hacia la izquierda a medida que aumenta la anchura. La tasa de aprendizaje óptima cae entre $16$ y $32\times$. Pasa de $\sim 3.9 \times 10^{-3}$ para la anchura $128$ a un valor de $\sim 1$ a $2 \times 10^{-4}$ para la anchura $8{,}192$ (la potencia de diez se aplica a ambos extremos del intervalo). La pendiente en escala doblemente logarítmica va de $-0.7$ a $-0.8$. Si aplicamos la tasa óptima de la anchura $128$ al modelo de anchura $8{,}192$, la pérdida sube hasta la parte alta de la rama derecha e inestable de su curva. Así se pierde toda la ventaja de multiplicar el número de parámetros $1{,}000\times$.

<!--en:73940d49-->
### Descenso de la tasa de aprendizaje óptima en el primer paso de Adam

<!--en:97b482bf-->
Para ver por qué $\eta^\star$ debe disminuir al aumentar la anchura $n$, consideremos una capa oculta con una matriz cuadrada de pesos $\mathbf{W} \in \mathbb{R}^{n \times n}$ que transforma el vector de activaciones $\mathbf{h} \in \mathbb{R}^n$ en $\mathbf{z} = \mathbf{W}\mathbf{h}$. Como en la inicialización $W_{ij} \sim \mathcal{N}(0, 1/n)$ es independiente de $\mathbf{h}$, cada coordenada $z_i$ tiene una varianza $\Theta(1)$ independiente de $n$.

<!--en:f9c50bae-->
Para un solo ejemplo, si el gradiente que se retropropaga hasta la salida de la capa es $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$, el gradiente respecto a los pesos es el producto exterior $\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$. En el paso $1$, la actualización de Adam con corrección de sesgo es $\Delta\mathbf{W} = -\eta\,\operatorname{sign}(\mathbf{G}) = -\eta\,\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$. Para el mismo vector de activaciones $\mathbf{h}$, el cambio resultante en la preactivación $z_i$ es

<!--en:9c11ca1e-->
donde $\overline{|h|} = \frac{1}{n}\sum_{j=1}^n |h_j| = \Theta(1)$. Como $\Delta W_{ij}$ está correlacionado con $h_j$, los $n$ términos se suman con el mismo signo. La suma coherente es de orden $O(n)$. En la inicialización, los términos de signo aleatorio se cancelan en parte y su suma es de orden $O(\sqrt{n})$. Para que el cambio en la característica $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ conserve su escala al variar la anchura $n$, la tasa de aprendizaje de una matriz de pesos de una capa oculta con $n$ entradas por unidad debe seguir la regla **$\eta \propto 1/n$**. Esto corresponde a una pendiente de $-1$ en escala doblemente logarítmica. La pendiente empírica de $-0.7$ a $-0.8$ del MLP completo refleja un compromiso entre las matrices ocultas de $n \times n$, la capa de entrada con un número fijo de entradas por unidad y los sesgos.

<!--en:4f96f93f-->
## Parametrización de actualización máxima ($\mu\text{P}$)

<!--en:566a00a4-->
### Reglas de escala de $\mu\text{P}$

<!--en:3045c227-->
Al aumentar la anchura, el número de entradas por unidad no varía de la misma forma en todas las capas. En lugar de imponer una tasa de aprendizaje global, la **parametrización de actualización máxima** ($\mu\text{P}$, :citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`) ajusta la escala de cada capa respecto a una **anchura base** $n_{\text{base}}$ mediante el **multiplicador de anchura** $m = n / n_{\text{base}}$ (véase la :numref:`tab_mup-rules`):

<!--en:eeb982ac-->
1. **Pesos de entrada y parámetros unidimensionales de sesgo y normalización (número fijo de entradas por unidad):** Conservamos la varianza inicial $1/\text{fan-in}$ y la tasa de aprendizaje $\eta$.

<!--en:e7f61de5-->
2. **Matrices ocultas (número de entradas y número de salidas por unidad $\propto n$):** Conservamos la varianza inicial $1/\text{fan-in} = 1/n$ y ajustamos la tasa de aprendizaje de Adam a **$\eta / m$**. Así, $(\eta / m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ para cualquier anchura.

<!--en:7ed835f9-->
3. **Matriz de salida (número de entradas por unidad $\propto n$, número fijo de salidas por unidad):** Tanto $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ como $\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ contribuyen a los logits con una suma de $n$ términos correlacionados. Por tanto, los elementos efectivos de $\mathbf{W}_{\text{out}}$ deben tener magnitud $O(1/n)$ en lugar de $O(1/\sqrt{n})$. Fijamos en $1/n_{\text{base}}$ la varianza inicial de los pesos antes del cambio de escala. Multiplicamos los logits por **$1/m$** en la pasada hacia adelante y mantenemos la tasa de aprendizaje de Adam en $\eta$. Así, tanto los pesos efectivos de salida como sus actualizaciones son de orden $O(1/n)$. Los cambios en los logits son de orden $\Theta(1)$ para cualquier anchura.

<!--en:d90f09c6-->
:Reglas de la parametrización de actualización máxima ($\mu\text{P}$) para Adam con respecto a la anchura base $n_{\textrm{base}}$, con multiplicador de anchura $m = n/n_{\textrm{base}}$.

<!--en:6387d4da-->
| Grupo de parámetros | Varianza inicial | Tasa de aprendizaje de Adam | Multiplicador en la pasada hacia adelante |

<!--en:7b26e829-->
| Pesos de entrada y todos los sesgos | $1/\textrm{fan-in}$ ($0$ para los sesgos) | $\eta$ | $1$ |

<!--en:61e6392f-->
| Matrices ocultas ($n \times n$) | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |

<!--en:eb55f245-->
| Matriz de salida ($n \times d_{\text{out}}$) | $1/n_{\textrm{base}}$ | $\eta$ | $1/m$ |

<!--en:47f4466b-->
*(Con `base_width=8192`, `MuMLP` coincide con `MLP` en la anchura máxima $n = 8{,}192$. Así podemos comparar los resultados directamente con los del barrido de valores anterior con SP. En producción, se fija `base_width` en la anchura del modelo sustituto pequeño y se usa $m > 1$ para alcanzar la anchura del modelo objetivo).*

<!--en:f9ef91fe-->
### Comprobación de coordenadas y transferencia de la tasa de aprendizaje

<!--en:a1745e33-->
Para verificar una implementación de $\mu\text{P}$ antes de iniciar un barrido de valores, usamos la **comprobación de coordenadas** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024`. Damos un solo paso de Adam para cada anchura $n \in \{128, 256, \ldots, 8192\}$ y medimos la media del valor absoluto de las activaciones $\overline{|h_\ell|}$ de cada capa con `activations` y `coord_check`:

<!--en:e4399e60-->
Ejecutamos `coord_check` en el `MLP` con parametrización estándar para las siete anchuras $n \in \{128, 256, \ldots, 8192\}$. En todos los casos usamos la tasa de aprendizaje óptima para la anchura $128$, `lr_128`. Las activaciones se disparan al aumentar la anchura:

<!--en:f73ce608-->
Repetimos la misma comprobación de un paso con `coord_check` en `MuMLP`, esta vez con la tasa de aprendizaje de la anchura base, `lr_base`. Así confirmamos que, con $\mu\text{P}$, la magnitud de las activaciones de las tres capas ocultas y la de los logits de salida se mantienen constantes al variar la anchura:

<!--en:c4ffb6a5-->
Con SP (`MLP`), las activaciones de la capa $2$, las de la capa $3$ y los logits de salida muestran un crecimiento cercano a $O(n)$, $O(n^2)$ y $O(n^3)$, respectivamente, en las redes más anchas. Tras un solo paso, la magnitud de los logits aumenta aproximadamente $1{,}000\times$ al pasar de la anchura $128$ a la anchura $8{,}192$. Con $\mu\text{P}$ (`MuMLP`), la escala de las activaciones de cada capa y la de los logits se mantienen constantes en las siete anchuras.

<!--en:331675f0-->
Al repetir el barrido de valores de la tasa de aprendizaje con ejecuciones de $400$ pasos y $\mu\text{P}$, confirmamos que las tasas óptimas prácticamente coinciden en todo el intervalo de anchuras ($64\times$ entre sus extremos):

<!--en:31e73122-->
Por último, comparamos la pérdida de entrenamiento que se obtiene con la anchura $8{,}192$ de dos maneras. En un caso transferimos la tasa de aprendizaje ajustada en el modelo sustituto estrecho de anchura $128$. En el otro, la ajustamos directamente para la anchura $8{,}192$. Hacemos la comparación tanto con SP como con $\mu\text{P}$:

<!--en:27fd3c74-->
Con $\mu\text{P}$, la pendiente de $\eta^\star(n)$ en escala doblemente logarítmica pasa de $-0.7$ o un valor más negativo con SP a un valor cercano a cero. En todo el intervalo de anchuras, de $64\times$, el óptimo se desplaza como máximo un paso en la cuadrícula de tasas de aprendizaje. Al transferir la tasa ajustada para la anchura $128$ directamente al modelo de anchura $8{,}192$, la pérdida aumenta $\le 0.003$ nats respecto al óptimo. La variación entre semillas es mucho mayor. Con SP, el aumento de la pérdida por la transferencia es de $0.10\text{--}0.15$ nats.

<!--en:e827a369-->
## Extensiones a los Transformers y a los optimizadores espectrales

<!--en:69e119cb-->
### Reglas de $\mu\text{P}$ para un Transformer

<!--en:268db817-->
Para aplicar $\mu\text{P}$ a un Transformer como `TinyLM` (véase la :numref:`subsec_tinylm`), con dimensión del modelo $d$ y multiplicador de anchura $m = d / d_{\text{base}}$, usamos la misma clasificación según el número de entradas y de salidas por unidad. Añadimos una regla para los logits de atención (véase la :numref:`tab_mup-transformer`). Durante el entrenamiento, los vectores de consulta y de clave que aprende el modelo se alinean. Por eso, su producto escalar $\mathbf{q}^\top\mathbf{k}$ en una cabeza de dimensión $d_k \propto d$ crece como $O(d_k)$. Multiplicamos, por tanto, los logits de atención por $1/d_k$. Esto introduce un factor adicional de $1/\sqrt{m}$ respecto al factor estándar $1/\sqrt{d_k}$ :cite:`Yang.Hu.Babuschkin.ea.2022`.

<!--en:dce81039-->
:Reglas de la parametrización de actualización máxima ($\mu\text{P}$) para un Transformer con Adam ($m = d/d_{\textrm{base}}$).

<!--en:5544c29e-->
| Componente | Motivo de la regla de escala | Regla de $\mu\text{P}$ |

<!--en:b2ca103d-->
| Embeddings, sesgos 1D, ganancias y desplazamientos de LayerNorm | Número fijo de entradas por unidad (consulta en una tabla u operación elemento a elemento) | Tasa de aprendizaje $\eta$ |

<!--en:b7eead8a-->
| Matrices internas de cada bloque (`qkv`, `proj`, `mlp1`, `mlp2`) | Números de entradas y de salidas por unidad, ambos $\propto d$ | Tasa de aprendizaje $\eta/m$, varianza inicial $1/\text{fan-in}$ |

<!--en:bacec1e1-->
| Capa de salida `head` | Número de entradas por unidad $\propto d$, tamaño fijo del vocabulario $V$ | Varianza inicial $1/d_{\text{base}}$, logits $\times 1/m$, tasa de aprendizaje $\eta$ |

<!--en:9233479a-->
| Puntuaciones de atención por producto escalar | Producto interno de vectores alineados de dimensión $d_k$ | Multiplicación de las puntuaciones por $1/d_k$ (factor adicional de $1/\sqrt{m}$) |

<!--en:0594f77c-->
| Ramas residuales si también aumenta la profundidad $L$ | Suma de las salidas de las $L$ ramas en el flujo residual | Multiplicación de la salida de cada rama por $L_{\text{base}}/L$ (véase la :numref:`subsec_scaling-depth`) |

<!--en:4f055d08-->
### La condición de escalado espectral y Muon

<!--en:b6a05429-->
Como muestran :citet:`Yang.Simon.Bernstein.2023`, todas las reglas de $\mu\text{P}$ se pueden unificar mediante un único principio basado en la norma de operador. Consideremos una capa que lleva la entrada $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$, con $\|\mathbf{h}\|_2 = \Theta(\sqrt{d_{\text{in}}})$, a la salida $\mathbf{z} \in \mathbb{R}^{d_{\text{out}}}$, con $\|\mathbf{z}\|_2 = \Theta(\sqrt{d_{\text{out}}})$. Para mantener en $\Theta(1)$ la magnitud de cada componente de las activaciones y de sus actualizaciones, tanto la matriz de pesos $\mathbf{W}$ como su actualización $\Delta\mathbf{W}$ deben tener una norma espectral del siguiente orden

<!--en:fa248568-->
Para una matriz cuadrada de $n \times n$ de una capa oculta, la :eqref:`eq_spectral_condition` exige que $\|\Delta\mathbf{W}\|_2 = \Theta(1)$. Con Adam, una actualización de rango $1$ basada en los signos cumple $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n)$, por lo que se requiere $\eta \propto 1/n$. Con Muon (véase la :numref:`sec_muon`), la actualización ortogonalizada $\mathrm{NS}_5(\cdot)$ tiene norma espectral unitaria por construcción. Si se multiplica por $\sqrt{d_{\text{out}}/d_{\text{in}}}$ :cite:`Bernstein.2025`, la tasa de aprendizaje se transfiere directamente entre anchuras sin la corrección $1/m$. En cambio, con el factor $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ de la :numref:`sec_muon`, ajustado para igualar la media cuadrática de los elementos de la actualización a la de AdamW, la actualización tiene norma espectral $\Theta(\eta\sqrt{n})$. Por tanto, la tasa de aprendizaje debe variar como $\eta \propto 1/\sqrt{n}$ (véase el ejercicio :exref:`ex_scaling-spectral`).

<!--en:868a1b58-->
### Profundidad, decaimiento de pesos y tamaño finito

<!--en:9e0d2250-->
Hasta aquí solo hemos variado la anchura. En la práctica, al ampliar un modelo también se añaden capas. Con AdamW, además, el decaimiento de pesos (en inglés, weight decay) debe ajustarse a los cambios en la tasa de aprendizaje. Tanto la profundidad como el decaimiento de pesos necesitan su propia regla.

<!--en:dba6e1cd-->
Consideremos primero la profundidad. En una red con $L$ bloques residuales, el flujo residual es la suma de las salidas de $L$ ramas. Si la contribución de cada rama es de orden $\Theta(1)$, la suma crece con $L$. También crece el efecto de un paso del optimizador, ya que cada bloque modifica la salida. La solución sigue el mismo principio que el multiplicador de los logits. Multiplicamos la salida de cada rama residual por $(L_{\text{base}}/L)^{\alpha}$. Se han propuesto dos exponentes. Con $\alpha = 1/2$, las salidas de las ramas se suman como términos aleatorios independientes. En la inicialización son independientes :cite:`Bordelon.Noci.Li.ea.2024,Yang.Yu.Zhu.ea.2024`. Con $\alpha = 1$, se suman como términos alineados. Esa alineación aparece cuando el entrenamiento correlaciona las salidas. Por el mismo razonamiento elegimos el factor $1/n$ para la capa de salida y descartamos $1/\sqrt{n}$. :citet:`Dey.Zhang.Noci.ea.2025` observaron que, en los Transformers, solo con $\alpha = 1$ todos los bloques siguen aprendiendo características a medida que crece $L$. En ese caso, la tasa de aprendizaje se transfiere entre profundidades igual que entre anchuras.

<!--en:b1564ca7-->
Consideremos ahora el decaimiento de pesos. Con AdamW, la escala temporal del decaimiento $\tau = 1/(\eta\lambda)$ determina con qué rapidez se acerca la norma de los pesos a su valor de equilibrio (véase la :numref:`sec_adam`). Si dividimos la tasa de aprendizaje de una capa por $m$ y mantenemos fijo $\lambda$, la escala temporal $\tau$ de esa capa se multiplica por $m$. Por tanto, la regularización del modelo ancho difiere de la del modelo pequeño en el que ajustamos los hiperparámetros. Una opción coherente consiste en mantener constante $\tau$. Para ello, multiplicamos $\lambda$ por $m$ en cada capa donde dividimos $\eta$ por $m$ :cite:`Wang.Aitchison.2025`.

<!--en:05fb4210-->
Por último, todas estas reglas son exactas solo en el límite de tamaño infinito. Para las anchuras que se usan en la práctica, la tasa de aprendizaje óptima aún varía ligeramente. En nuestro barrido de valores se desplazó un intervalo de la cuadrícula. Por tanto, conviene hacer un barrido de valores en la anchura objetivo, dentro de un intervalo estrecho centrado en la tasa de aprendizaje transferida.

<!--en:30ac03ff-->
## Resumen

<!--en:21fa2891-->
Con la parametrización estándar (SP), un solo paso de Adam modifica en $\Theta(\eta n)$ la salida de una capa oculta con $n$ entradas por unidad. Por eso, la tasa de aprendizaje óptima $\eta^\star(n)$ disminuye al aumentar la anchura de la red. La **parametrización de actualización máxima ($\mu\text{P}$)** multiplica las tasas de aprendizaje de las matrices de las capas ocultas por $1/m$ (donde $m = n/n_{\text{base}}$). Fija la varianza inicial de la capa de salida en $1/n_{\text{base}}$ y multiplica los logits por $1/m$. En los Transformers, multiplica las puntuaciones de atención por $1/d_k$. Así se obtienen actualizaciones de las características de orden $\Theta(1)$ y se transfiere la tasa de aprendizaje entre anchuras sin reajuste. Con una **comprobación de coordenadas** verificamos que, tras un paso del optimizador, la magnitud de las activaciones de cada capa se mantiene estable en una progresión geométrica de anchuras. Para transferir los hiperparámetros cuando también aumenta la profundidad, multiplicamos la salida de cada rama residual por $L_{\text{base}}/L$. Al variar las tasas de aprendizaje de las capas, mantenemos constante la escala temporal del decaimiento de pesos de AdamW $\tau = 1/(\eta\lambda)$. Así obtenemos una referencia asintótica para centrar barridos de valores en intervalos estrechos al tamaño objetivo.

<!--en:2294243a-->
## Ejercicios

<!--en:eb385a8a-->
1. [code] **Diagnóstico de errores en las reglas de $\mu\text{P}$ mediante la comprobación de coordenadas.** Fije `base_width=128` en `MuMLP` y use `coord_check` con la tasa `lr_128`. Pruebe por separado tres errores deliberados: (a) omita el factor $1/m$ de los logits, (b) omita el ajuste de la tasa de aprendizaje de las matrices ocultas a $\eta/m$ y (c) fije esa tasa en $\eta/m^2$. Indique qué errores detecta `coord_check` de inmediato. Explique por qué, para detectar una reducción excesiva de las actualizaciones ($\eta/m^2$), hace falta un barrido de valores en el que se mida la pérdida tras varios pasos de entrenamiento.
   :exlabel:`ex_scaling-breaking-mup`

<!--en:2edbcc08-->
1. [code] **Efecto de la anchura base de referencia.** Repita el barrido de valores de la tasa de aprendizaje con $\mu\text{P}$ y `base_width=128` para las anchuras $\{128, 512, 2048, 8192\}$. Compruebe que la pendiente de $\eta^\star(n)$ en escala doblemente logarítmica sigue cerca de cero. Determine cuál de los dos factores constantes explica la diferencia de pérdida para la anchura $8{,}192$ (el cociente entre la tasa de aprendizaje de la capa de entrada y la de las matrices ocultas o la escala inicial de los logits).
   :exlabel:`ex_scaling-base`

<!--en:539b6328-->
1. **Condición sobre la norma espectral para distintas capas y optimizadores.** ● Use la :eqref:`eq_spectral_condition` para comprobar que, con las reglas de $\mu\text{P}$ de la :numref:`tab_mup-rules`, las actualizaciones de las capas de entrada, ocultas y de salida tienen norma espectral $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ cuando el paso de Adam produce una actualización de rango $1$. Deduzca cómo debe variar $\eta$ con la anchura al aplicar Muon (véase la :numref:`sec_muon`) a las cuatro matrices de un bloque de `TinyLM`.
   :exlabel:`ex_scaling-spectral`

<!--en:8547f990-->
1. [code] **Implementación de $\mu\text{P}$ y de la comprobación de coordenadas en `TinyLM`.** ● Aplique las reglas de la :numref:`tab_mup-transformer` a `d2l.TinyLM` para `d_model` $\in \{64, 128, 256, 512, 1024\}$ (`num_heads=2`, `base_width=64`). Use una comprobación de coordenadas de un paso con $\eta = 3 \times 10^{-3}$ para verificar que las magnitudes de las salidas de todas las subcapas y de los logits se mantienen constantes al variar la anchura.
   :exlabel:`ex_scaling-tinylm`

<!--en:599e7d9e-->
[Discusiones](https://d2l.discourse.group/t/36766)

<!--en:0d4ec1de-->
Parametrización en función de la anchura y reglas de escala de μP<br>**deriva de la tasa óptima con la parametrización estándar · suma coherente en el primer paso de Adam · parametrización de actualización máxima (μP) · comprobación de coordenadas · escalado espectral**

<!--en:a9b4c0e7-->
::: {.slide title="Por qué las tasas de aprendizaje de los modelos sustitutos fallan al ensanchar las redes"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:0ec76e5d-->
- **Descenso de la tasa óptima con la parametrización estándar (SP):** Al transferir la tasa de aprendizaje de Adam ajustada en un modelo sustituto estrecho ($n = 128$, $\eta^\star \approx 3.9 \times 10^{-3}$) a una red $64\times$ más ancha ($n = 8{,}192$), se pierde toda la ventaja del aumento de $1{,}000\times$ en el número de parámetros. La pérdida es de $\approx 0.34$ con la tasa transferida y de $\approx 0.23$ con la tasa reajustada. La diferencia se debe a que $\eta^\star$ se redujo por un factor de $16\times$.

<!--en:cb5655ed-->
- **Parametrización de actualización máxima ($\mu\text{P}$, Yang et al., 2022):** Ajusta las tasas de aprendizaje de las capas y los multiplicadores de salida en función de $m = n/n_{\text{base}}$. Así, $\eta^\star$ se transfiere entre anchuras sin reajuste.

<!--en:a92db96d-->
::: {.slide title="Crecimiento del número de entradas y salidas por unidad al ensanchar la red"}

<!--en:66082fdf-->
[Clasificación de las capas]{.kicker}

<!--en:5fa92e00-->
En el MLP con ReLU y 3 capas ocultas ($784 \to n \to n \to n \to 10$), la anchura toma los valores $n \in \{128, 512, 2048, 8192\}$. Las cuatro capas lineales se agrupan en tres clases según cómo cambian sus dimensiones:

<!--en:06963a03-->
- **1. Capa de entrada (`fc_in`, $784 \to n$):** El número de entradas por unidad es fijo ($784$). Solo el número de salidas por unidad crece con $n$.

<!--en:c0cdd7e7-->
- **2. Capas ocultas (`fc_h1`, `fc_h2`, $n \to n$):** **Tanto el número de entradas por unidad como el número de salidas por unidad crecen con $n$**.

<!--en:ca2b2b6e-->
- **3. Capa de salida (`fc_out`, $n \to 10$):** **El número de entradas por unidad crece con $n$**. El número de salidas por unidad es fijo ($10$).

<!--en:9e3df0b0-->
- **Parametrización estándar (SP):** Cada matriz de pesos se inicializa a partir de $\mathcal{N}(0, 1/\text{fan-in})$ y cada sesgo se inicializa en $0$. Todas las capas comparten una única tasa de aprendizaje global de Adam $\eta$.

<!--en:98d8af54-->
::: {.slide title="Con SP, la tasa de aprendizaje óptima cae 16-32×"}

<!--en:fac34e8c-->
[Medición del descenso de la tasa óptima con SP]{.kicker}

<!--en:efdd57f4-->
- Barrido de valores con Adam para $10$ tasas de aprendizaje equiespaciadas en escala logarítmica $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ durante $400$ pasos ($b = 512$, $2$ semillas) con anchuras $n \in \{128, 512, 2048, 8192\}$:
  - Cuando la anchura $n$ aumenta $64\times$ ($128 \to 8{,}192$), las curvas de pérdida en forma de U se desplazan progresivamente hacia la izquierda.
  - La tasa de aprendizaje óptima disminuye **$16\text{--}32\times$**, con una pendiente de **$-0.7$ a $-0.8$** en escala doblemente logarítmica.
  - En la curva del modelo de anchura $8{,}192$, la tasa óptima para la anchura $128$ cae en la parte alta de la rama derecha, donde el entrenamiento es inestable.

<!--en:78770f42-->
::: {.slide title="Por qué la preactivación inicial es de orden Θ(1) y su cambio en el paso 1 de Adam es de orden Θ(ηn)"}

<!--en:dee534f1-->
[Sumas coherentes e incoherentes]{.kicker}

<!--en:405a434c-->
- **En la inicialización (signos aleatorios incoherentes $\to \Theta(1)$):** $W_{ij} \sim \mathcal{N}(0, 1/n)$ es independiente de $h_j = \Theta(1)$. Por tanto, en la suma $z_i = \sum_{j=1}^n W_{ij}h_j$ se suman las varianzas de los términos y se obtiene $\operatorname{Var}(z_i) = \Theta(1)$.

<!--en:668c78db-->
- **Tras 1 paso de Adam (signos alineados $\to \Theta(\eta n)$):** Con la actualización $\Delta\mathbf{W} = -\eta\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$, los signos de cada fila se alinean con los de $\mathbf{h}$ salvo por un signo común:
  $$(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\,\operatorname{sign}(\delta_i)\sum_{j=1}^n |h_j| = -\eta\,\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$$

<!--en:abc1acbb-->
::: {.slide title="Ley del número de entradas por unidad: un paso de Adam cambia las salidas en Θ(ηn)"}

<!--en:f63f6636-->
[Magnitud del cambio según la anchura]{.kicker}

<!--en:c9a3266a-->
Como los $n$ términos $|h_j| > 0$ se suman con el mismo signo, un solo paso de Adam produce un cambio de magnitud $\Theta(\eta n)$ en la preactivación de una unidad oculta, cuya escala inicial es $\Theta(1)$:

<!--en:d1d6637e-->
| Anchura de la capa oculta $n$ | Número de entradas por unidad en `fc_h1`, `fc_h2` y `fc_out` | Cambio en las características en el primer paso, $\eta n$, con $\eta = 2^{-8} \approx 0.0039$ | Régimen con tasa fija $\eta = 0.0039$ |

<!--en:6babbe25-->
| **$n = 128$** | $128$ | $0.50\times$ la escala de las activaciones | Refinamiento estable de las características |

<!--en:7dde032b-->
| **$n = 512$** | $512$ | $2.00\times$ la escala de las activaciones | Paso moderadamente grande |

<!--en:7433560c-->
| **$n = 2{,}048$** | $2{,}048$ | $8.00\times$ la escala de las activaciones | Paso que rebasa la escala de la representación inicial |

<!--en:652c441d-->
| **$n = 8{,}192$** | $8{,}192$ | **$32.0\times$ la escala de las activaciones** | **Crecimiento catastrófico de las activaciones de la capa** |

<!--en:c70c90f7-->
**Por qué las tasas de aprendizaje de las capas ocultas deben variar como $1/n$:** Para que $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ se mantenga al variar la anchura, la tasa de aprendizaje de Adam de cada matriz oculta con $n$ entradas por unidad debe cumplir **$\eta_{\text{hidden}} \propto 1/n$** (pendiente $-1$ en escala doblemente logarítmica).

<!--en:8fd9dce5-->
::: {.slide title="Reglas de la parametrización de actualización máxima (μP) para Adam"}

<!--en:9d201f65-->
[Tres reglas según el tipo de capa]{.kicker}

<!--en:07670065-->
- Con anchura base $n_{\text{base}}$ y multiplicador de anchura $m = n / n_{\text{base}}$, $\mu\text{P}$ (Yang et al., 2022) mantiene las activaciones y las actualizaciones de cada capa en $\Theta(1)$ cuando $m \to \infty$:
  - **1. Pesos de entrada y sesgos 1D:** Varianza inicial $1/\text{fan-in}$, tasa de aprendizaje de Adam $\eta$
  - **2. Matrices ocultas ($n \times n$):** Varianza inicial $1/n$, tasa de aprendizaje de Adam ajustada a **$\eta / m$**
  - **3. Capa de salida ($n \to d_{\text{out}}$):** Varianza inicial **$1/n_{\text{base}}$**, tasa de aprendizaje de Adam $\eta$, multiplicador **$1/m$** en la pasada hacia adelante

<!--en:d8939ca9-->
::: {.slide title="Por qué la capa de salida debe promediar (1/n) y qué papel cumple la anchura base"}

<!--en:4d5ce1ee-->
[Escala de la salida y anchura de referencia]{.kicker}

<!--en:536ba6fc-->
- **1. Efecto de la actualización de los pesos de salida $\frac{1}{m}\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$:** Se suman $n$ términos del mismo signo. Dividir los logits por $m = n/n_{\text{base}}$ mantiene su cambio en $\Theta(1)$ con tasa de aprendizaje $\eta$.

<!--en:1dcaade6-->
- **2. Efecto de la actualización de las características de entrada $\frac{1}{m}\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$:** Por la alineación de $\Delta\mathbf{h}$, se suman $n$ términos de magnitud $|\frac{1}{m}W_{\text{out},ij}|$. Si se fija en $1/n_{\text{base}}$ la varianza inicial antes del cambio de escala, los pesos efectivos son de orden $O(1/n)$. Así, la suma se mantiene en $\Theta(1)$.

<!--en:48fe6108-->
- **Anchura base $n_{\text{base}}$:** Cuando $n = n_{\text{base}}$ ($m = 1$), $\mu\text{P}$ coincide exactamente con la parametrización estándar (SP).

<!--en:b975586f-->
::: {.slide title="Implementación de μP en 15 líneas de código"}

<!--en:7387d4d7-->
[Subclase del modelo con parametrización estándar]{.kicker}

<!--en:33500d1b-->
- Con `base_width=8192` ($m = 1$ cuando $n = 8{,}192$), `MuMLP` es idéntico a `MLP` en la red más ancha. Así, ambos barridos de valores comparten la misma referencia en $n = 8{,}192$:
  - **Regla 3 (`__init__`):** Multiplicar los pesos de `fc_out` (inicializados con desviación estándar $1/\sqrt{n}$) por $\sqrt{m} = \sqrt{n / n_{\text{base}}}$ para obtener una varianza de $\frac{1}{n} \cdot \frac{n}{n_{\text{base}}} = \frac{1}{n_{\text{base}}}$.
  - **Regla 3 (`forward`):** Dividir las características que entran en `fc_out` por $m$.
  - **Regla 2 (`configure_adam`):** Fijar la tasa de aprendizaje de las matrices ocultas en `lr / self.m`.

<!--en:0cab36e2-->
::: {.slide title="Comprobación de coordenadas tras un paso: los logits crecen como O(n³) con SP"}

<!--en:52ccdc68-->
[Verificación de las reglas de escala antes del entrenamiento]{.kicker}

<!--en:18cd5ae7-->
- En la **comprobación de coordenadas** (Yang et al., 2022), se da **1 paso de Adam** con un único minilote para cada anchura $n \in \{128, 256, \ldots, 8192\}$ y se representa la media del valor absoluto de las activaciones $\overline{|h_\ell|}$ de cada capa.

<!--en:d06cb3c5-->
- **Con la parametrización estándar (`MLP`):**
  - **Capa 1 (`fc_in`, $784$ entradas por unidad):** La curva se mantiene plana para todas las anchuras ($\Theta(1)$).
  - **Capa 2 (`fc_h1`, $n$ entradas por unidad):** La magnitud de las activaciones crece linealmente con la anchura como **$O(n)$** (pendiente $+1$).
  - **Capa 3 (`fc_h2`):** Su propia actualización de orden $O(n)$ amplifica el crecimiento de las activaciones que recibe de la capa 2. El resultado crece como **$O(n^2)$** (pendiente $+2$).
  - **Logits de salida (`fc_out`):** Su magnitud se multiplica por un factor de aproximadamente $1{,}000\times$ entre la menor y la mayor anchura. En las redes más anchas, el crecimiento se aproxima a **$O(n^3)$** (pendiente $+3$).

<!--en:9bd53b1e-->
::: {.slide title="Con μP, la comprobación de coordenadas da una curva plana en cada capa"}

<!--en:286aad5d-->
[Actualizaciones de características invariantes respecto a la anchura]{.kicker}

<!--en:9e229c1a-->
- Al repetir la misma comprobación de coordenadas de 1 paso con `MuMLP` para $n \in \{128, 256, \ldots, 8192\}$, se obtienen **cuatro curvas completamente planas** ($\Theta(1)$ en cada capa y para cada anchura).

<!--en:f71d1e81-->
- **Asimetría del diagnóstico:**
  - Las curvas ascendentes **revelan** de inmediato un error en la implementación de $\mu\text{P}$ (p. ej., si se omite el factor $1/m$ de los logits o la tasa de aprendizaje $\eta/m$ de las matrices ocultas).
  - Las curvas planas descartan las actualizaciones *explosivas* ($\gg \Theta(1)$), pero una tasa de aprendizaje demasiado pequeña (como $\eta/m^2$) también produce curvas planas tras 1 paso porque los pesos apenas se apartan de sus valores iniciales.

<!--en:3ebfccd2-->
::: {.slide title="Transferencia sin reajuste de la tasa de aprendizaje entre anchuras con μP"}

<!--en:bafccee3-->
[Óptimos alineados en un intervalo de anchuras de 64×]{.kicker}

<!--en:64f9204f-->
- Repetición del barrido de valores de la tasa de aprendizaje con $400$ pasos por ejecución para $n \in \{128, 512, 2048, 8192\}$ con $\mu\text{P}$:
  - Los mínimos de las curvas en U **se alinean en la vertical** en todo el intervalo de anchuras de $64\times$ (de 135 000 a 141 millones de parámetros).
  - La pendiente de $\eta^\star(n)$ en escala doblemente logarítmica pasa de aproximadamente $-0.7$ con SP a un valor **cercano a cero**, con una magnitud de aproximadamente $0.2$ como máximo. Para cada anchura, el óptimo queda en $2.4 \times 10^{-4}$ o como máximo a un paso de ese valor en la cuadrícula.
  - Con exactamente la misma tasa de aprendizaje, las redes más anchas alcanzan una pérdida de entrenamiento estrictamente menor.

<!--en:857d3391-->
::: {.slide title="Comparación del aumento de la pérdida por la transferencia con SP y μP"}

<!--en:a5e071c9-->
[Costo de la transferencia del modelo sustituto al modelo objetivo]{.kicker}

<!--en:0ac8c2e6-->
- ¿Cuánto aumenta la pérdida con una anchura de $8{,}192$ si se transfiere la tasa de aprendizaje del modelo sustituto, con $1{,}000\times$ menos parámetros y una anchura de $128$, en vez de reajustarla para la anchura de $8{,}192$?
  - **Con SP:** La pérdida aumenta **$0.09\text{--}0.15$ nats** ($\approx 0.34$ frente a $\approx 0.23$). El resultado no mejora el del propio modelo sustituto de anchura $128$.
  - **Con $\mu\text{P}$:** La pérdida aumenta **$\le 0.003$ nats** ($\approx 0.23$ en ambos casos). Este aumento es indistinguible de la variación entre semillas.

<!--en:5a39ad1e-->
- Además, con $\mu\text{P}$, las curvas de pérdida de los modelos sustitutos más estrechos empiezan a subir antes a la derecha de $\eta^\star$. Allí, el tamaño de paso $\eta/m$ alcanza la magnitud inicial de los pesos $1/\sqrt{n}$ cuando $\eta = \sqrt{n}/n_{\text{base}}$. Por tanto, una tasa estable en el modelo sustituto estrecho también será estable en el modelo objetivo más ancho.

<!--en:73610737-->
::: {.slide title="Extensión de μP a los Transformers: la regla de atención 1/d_k"}

<!--en:0ad718a6-->
[Parametrización del Transformer]{.kicker}

<!--en:b0391a2b-->
- **Embeddings y parámetros 1D de normalización y sesgo (número de entradas por unidad $= 1$):** Inicialización estándar y tasa de aprendizaje de AdamW $\eta$ sin reducir.

<!--en:3d100eed-->
- **Matrices internas 2D (`qkv`, `proj`, `mlp`):** Varianza inicial $1/\text{fan-in}$ y tasa de aprendizaje de AdamW **$\eta / m$** ($m = d/d_{\text{base}}$).

<!--en:ad107758-->
- **Cabezal de salida `head` ($d \to V$):** Varianza inicial $1/d_{\text{base}}$, logits **$\times 1/m$** en la pasada hacia adelante y tasa de aprendizaje $\eta$.

<!--en:182b8649-->
- **Puntuaciones de atención ($\mathbf{q}^\top\mathbf{k}$ en dimensión $d_k \propto d$):** Multiplicar por **$1/d_k$** en lugar de $1/\sqrt{d_k}$, ya que con las actualizaciones alineadas $\Delta\mathbf{q}, \Delta\mathbf{k}$ los $d_k$ productos se suman de forma coherente ($\Theta(d_k)$).

<!--en:95cd604b-->
::: {.slide title="Condición espectral: ||ΔW||₂ = Θ(√(d_out/d_in))"}

<!--en:578f5191-->
[Unificación mediante la norma de operador]{.kicker}

<!--en:7fa0410b-->
- **Condición espectral universal (Yang, Simon y Bernstein, 2023):** Para que las activaciones $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ y $\mathbf{z} = \mathbf{W}\mathbf{h} \in \mathbb{R}^{d_{\text{out}}}$ se mantengan en $\Theta(1)$ por elemento, se requiere que
  $$\|\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right), \quad \|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right)$$

<!--en:f5699c24-->
- **La actualización del paso 1 de Adam es un producto exterior de rango 1 entre vectores de signos:** La norma $\|\Delta\mathbf{W}\|_2 = \eta\|\mathbf{s}\|_2\|\mathbf{t}\|_2 = \Theta(\eta\sqrt{d_{\text{out}}d_{\text{in}}})$ es del orden requerido, $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$, si y solo si **$\eta \propto 1/d_{\text{in}}$**.

<!--en:ee382d10-->
::: {.slide title="Escala de la tasa de aprendizaje según la anchura (Muon frente a AdamW)"}

<!--en:3afb9cbc-->
[Comparación de las normas espectrales de las actualizaciones]{.kicker}

<!--en:7832438a-->
- Para una matriz oculta de $n \times n$, la condición $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{n/n}) = \Theta(1)$ determina cómo varía la tasa $\eta$ con la anchura $n$:
  - **AdamW:** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n) \implies$ **$\eta \propto 1/n$** ($\eta/m$).
  - **Muon ($0.2\sqrt{n}\,\mathrm{NS}_5$):** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta\sqrt{n}) \implies$ **$\eta \propto 1/\sqrt{n}$** ($\eta/\sqrt{m}$).
  - **Muon con escalado espectral ($\sqrt{d_{\text{out}}/d_{\text{in}}}\,\mathrm{NS}_5$):** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta) \implies$ **$\eta = \Theta(1)$** (la tasa se transfiere sin el factor $1/m$).

<!--en:72d1c9ec-->
::: {.slide title="Repaso de conceptos: sumas coherentes, comprobación de coordenadas y μP"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:98667bb9-->
Tres problemas para repasar la parametrización en función de la anchura:

<!--en:c12733f2-->
1. **Duplicación de la anchura con SP:** Se duplica la anchura $n$ de las capas ocultas del MLP y se mantiene fija la tasa de aprendizaje $\eta$ de Adam. ¿Por qué factor se multiplica el cambio que produce el primer paso de Adam en la salida de (a) la matriz de entrada `fc_in` ($784 \to n$), (b) la matriz de la capa oculta `fc_h1` ($n \to n$) y (c) la matriz de salida `fc_out` ($n \to 10$)?

<!--en:a870f9d8-->
2. **Interpretación de una comprobación de coordenadas que revela un error:** Se implementa $\mu\text{P}$ con $m = n/n_{\text{base}} \ge 1$. Se fija en $\eta/m$ la tasa de aprendizaje de las matrices de las capas ocultas, pero se omite la división de los logits de salida por $m$. ¿Qué forma tendrán las 4 curvas de la comprobación de coordenadas tras 1 paso?

<!--en:557b98b6-->
**Respuestas:**

<!--en:b57ef8f1-->
1. El paso 1 cambia la salida de una capa en $\Theta(\eta \cdot \text{fan-in})$. Al duplicar la anchura, (a) `fc_in` mantiene fijo el número de entradas por unidad en $784$ $\to$ **$1\times$ (el cambio es el mismo)**. En cambio, (b) `fc_h1` y (c) `fc_out` tienen $n$ entradas por unidad $\to$ **$2\times$ (el cambio se duplica)**.

<!--en:c317d270-->
2. Las curvas de las capas 1, 2 y 3 (`h1`, `h2`, `h3`) serán **completamente planas ($\Theta(1)$)**. La **curva de los logits de salida crecerá linealmente con la anchura como $O(n)$ (pendiente $+1$)** porque $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ suma $n$ términos del mismo signo y se omite la multiplicación por $1/m$.

<!--en:aed1d2bd-->
::: {.slide title="Repaso de conceptos: tasas de aprendizaje de las capas ocultas en función de la anchura"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:11fd7a6d-->
3. **Reducción de las tasas de aprendizaje al pasar de $n = 128$ a $n = 2{,}048$ ($m = 16$):** Si la anchura aumenta $16\times$, ¿por qué factor se divide la tasa de aprendizaje de las matrices ocultas cuando se usa (a) Adam con $\mu\text{P}$, (b) Muon con el factor $0.2\sqrt{\max(m,n)}$ o (c) Muon con el factor $\sqrt{d_{\text{out}}/d_{\text{in}}}$?

<!--en:23db34b8-->
**Respuesta:**

<!--en:67a49071-->
3. Con una anchura $16\times$ mayor ($m = 16$), la tasa de aprendizaje se divide (a) por **$m = 16\times$** con Adam y $\mu\text{P}$, (b) por **$\sqrt{m} = 4\times$** con Muon ajustado a la escala de AdamW y (c) por **$1\times$ (sin cambio)** con Muon y el factor de escala basado en la norma de operador.

<!--en:74d2891e-->
::: {.slide title="Resumen: parametrización en función de la anchura y reglas de escala de μP"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:eaf9cd77-->
| Concepto o regla | Mecanismo matemático | Escalado en función de la anchura $n$ ($m = n/n_{\text{base}}$) | Aplicación práctica |

<!--en:5f7b6c9b-->
| **Deriva de la tasa óptima con SP** | $(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$ | La suma coherente de $n$ términos del mismo signo crece como $\Theta(\eta n)$ | La tasa óptima $\eta^\star(n)$ disminuye $16\text{--}32\times$ al aumentar la anchura ($n=128 \to 8{,}192$) |

<!--en:8e8b183f-->
| **Regla de $\mu\text{P}$ para las capas ocultas** | Varianza inicial $1/n$, tasa de aprendizaje de Adam $\eta / m$ | $(\eta/m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ | Compensa el crecimiento $O(n)$ de la suma sobre las entradas de cada unidad en las matrices internas de $n \times n$ |

<!--en:91432ff5-->
| **Regla de $\mu\text{P}$ para la capa de salida** | Varianza inicial $1/n_{\text{base}}$, logits $\times 1/m$ en la pasada hacia adelante, tasa de aprendizaje $\eta$ | Los pesos efectivos y sus actualizaciones son de orden $O(1/n)$ | Mantiene tanto $\Delta\mathbf{W}_{\text{out}}\mathbf{h}$ como $\mathbf{W}_{\text{out}}\Delta\mathbf{h}$ en $\Theta(1)$ |

<!--en:e70900c8-->
| **Comprobación de coordenadas tras 1 paso** | Representar $\overline{|h_\ell|}$ en función de $n \in \{128, \ldots, 8192\}$ tras 1 paso | Con SP, las curvas se disparan como $O(n), O(n^2), O(n^3)$. Con $\mu\text{P}$ son planas | Detecta en segundos, antes del entrenamiento, la omisión de factores de $\mu\text{P}$ que hacen crecer las curvas |

<!--en:40a09169-->
| **Condición espectral** | $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ | Unifica las reglas de Adam ($\eta \propto 1/n$) y Muon ($\eta \propto 1/\sqrt{n}$ o $1$) | Permite transferir hiperparámetros desde modelos sustitutos pequeños sin reajustarlos en el modelo objetivo |
