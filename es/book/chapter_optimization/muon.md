<!--en:ec4f9b5c-->
# Muon

<!--en:2de61e91-->
Los optimizadores que examinamos hasta aquí (SGD, el método de momentum y AdamW) tratan los parámetros de una red neuronal como un vector aplanado sin estructura. Incluso AdamW mantiene dos medias escalares $(m_{t,ij}, v_{t,ij})$ de forma independiente para cada elemento $W_{ij}$ de una matriz de pesos $\mathbf{W}$. Si permutáramos arbitrariamente los elementos de $\mathbf{W}$, cada elemento recibiría con AdamW la misma secuencia de actualizaciones.

<!--en:5e701ddc-->
Sin embargo, más del $80\%$ de los parámetros de un Transformer se encuentran en las matrices de proyección bidimensionales $\mathbf{W} \in \mathbb{R}^{m \times n}$ de sus capas ocultas. Estas matrices actúan como operadores lineales que transforman las activaciones $\mathbf{x} \in \mathbb{R}^n$ de una capa en $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$. ¿Cuál es la dirección de máximo descenso (en inglés, steepest descent) para una matriz de pesos *vista como operador lineal*?

<!--en:fa3eee24-->
Como destacan :citet:`Bernstein.Newhouse.2024`, el máximo descenso se define respecto a la norma que elegimos para acotar el paso de actualización. Si medimos el paso con la norma euclidiana ($\ell_2$), obtenemos la dirección del SGD, la opuesta al gradiente. Si lo medimos con la norma $\ell_\infty$, que acota cada coordenada por separado, obtenemos el descenso por el signo del gradiente (en inglés, sign descent), el límite de Adam sin memoria. Una actualización $\Delta\mathbf{W}$ puede cambiar la salida de la capa. El máximo del cociente $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$ mide ese cambio por unidad de norma de la entrada y es la **norma espectral** $\|\Delta\mathbf{W}\|_2$. Si acotamos el paso con esta norma, sustituimos cada valor singular no nulo de la matriz del gradiente por $1$. Así obtenemos el **gradiente ortogonalizado** $\mathbf{U}\mathbf{V}^\top$. El máximo descenso va en la dirección opuesta.

<!--en:7de100ae-->
Calcular en cada paso una descomposición en valores singulares exacta (en inglés, singular value decomposition, SVD) resulta demasiado lento en las GPU. Con cinco aplicaciones de un polinomio matricial impar (la **iteración de Newton–Schulz**) podemos aproximar $\mathbf{U}\mathbf{V}^\top$ usando solo multiplicaciones de matrices. Así obtenemos **Muon** (*Momentum Orthogonalized by Newton–Schulz*, :citet:`Jordan.Jin.Boza.ea.2024`) al aplicar la ortogonalización a los búferes de momentum de Nesterov de las matrices 2D de pesos de las capas ocultas. AdamW se encarga de los embeddings, los parámetros 1D y el cabezal de salida. En esta sección deducimos el paso de máximo descenso para las bolas definidas por las normas euclidiana, $\ell_\infty$ y espectral. Luego analizamos el polinomio de quinto grado ajustado de la iteración de Newton–Schulz. Por último, implementamos desde cero el optimizador híbrido Muon+AdamW y comparamos su rendimiento con el de AdamW en `TinyLM`.

<!--en:d6c2575c-->
## Normas y máximo descenso

<!--en:0db74f83-->
### Máximo descenso en una bola definida por una norma

<!--en:abd395cc-->
Consideremos el desarrollo de Taylor de primer orden $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$, con gradiente $\mathbf{g} = \nabla f(\mathbf{x})$. Para obtener el paso de máximo descenso de radio $\eta > 0$ según la norma $\|\cdot\|$, resolvemos el problema

<!--en:a2e52008-->
La geometría de cada norma da lugar a direcciones de actualización fundamentalmente distintas :cite:`Bernstein.Newhouse.2024` (véanse la :numref:`fig_opt_norm_balls` y la :numref:`tab_muon_norms`).

<!--en:ec32b180-->
1. **Bola euclidiana ($\|\mathbf{d}\|_2 \le \eta$):** Por la desigualdad de Cauchy-Schwarz, el minimizador apunta en la dirección del gradiente negativo, $\mathbf{d}^\star = -\eta\,\mathbf{g}/\|\mathbf{g}\|_2$. Un paso en esta dirección, la de SGD, reduce la función objetivo linealizada en $\eta\|\mathbf{g}\|_2$.

<!--en:f5ff7920-->
2. **Caja por coordenadas ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$):** Al minimizar $\sum_i g_i d_i$ con la restricción $|d_i| \le \eta$, el paso $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$ lleva a un extremo cada coordenada cuya componente del gradiente es distinta de cero. La función objetivo linealizada disminuye en el producto del radio por la norma dual $\ell_1$ del gradiente, es decir, en $\eta\|\mathbf{g}\|_1$. Este es el descenso por el signo, el límite de Adam sin memoria ($\beta_1 = \beta_2 = 0$) que vimos en la :numref:`sec_adam`.

<!--en:857bbe50-->
### Matrices y norma espectral

<!--en:979843e1-->
Consideremos una matriz de pesos $\mathbf{W} \in \mathbb{R}^{m \times n}$ de una capa oculta que aplica la transformación $\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$. Si introducimos una perturbación $\Delta\mathbf{W}$, el cambio en la salida satisface $\|\Delta\mathbf{W}\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2 \|\mathbf{x}\|_2$, donde $\|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$ es la **norma espectral** (norma de operador, véase la :numref:`subsec_lin-alg-eigenvalues`). Escribamos la matriz del gradiente $\mathbf{G} \in \mathbb{R}^{m \times n}$ mediante su descomposición reducida en valores singulares (véase la :numref:`sec_mdl-svd-low-rank`)

<!--en:f0bd4b85-->
donde $\mathbf{U} \in \mathbb{R}^{m \times r}$ y $\mathbf{V} \in \mathbb{R}^{n \times r}$ tienen columnas ortonormales y $\sigma_1 \ge \cdots \ge \sigma_r > 0$. La norma de Frobenius $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ es la norma euclidiana de la matriz aplanada. Cuando los valores singulares son de magnitud comparable, la norma de Frobenius puede superar la norma espectral $\sigma_1$ en un factor de hasta $\sqrt{\min(m, n)}$.

<!--en:976b8dc3-->
Al resolver la :eqref:`eq_muon-ball` con la restricción $\|\Delta\mathbf{W}\|_2 \le \eta$ sobre la norma espectral, obtenemos un paso en la dirección opuesta al **gradiente ortogonalizado**:

<!--en:67bdc3a1-->
El gradiente ortogonalizado se obtiene al sustituir cada valor singular no nulo de $\mathbf{G}$ por $1$. La demostración es inmediata. Para cualquier matriz $\mathbf{A}$ con $\|\mathbf{A}\|_2 \le 1$, la invariancia de la traza ante permutaciones cíclicas de los factores da

<!--en:a8bc9ce4-->
ya que $\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\|_2 \le \|\mathbf{A}\|_2 \le 1$ implica $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})_{ii}| \le 1$ (ejercicio :exref:`ex_muon-diagonal-entry`). Si tomamos $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$, obtenemos $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}_r$. Al escalar al radio del paso, se alcanza el mínimo $-\eta\sum_i \sigma_i = -\eta\|\mathbf{G}\|_*$, donde la **norma nuclear** es la norma dual de la espectral.

<!--en:85910aca-->
![Direcciones de máximo descenso para tres bolas definidas por normas. En la bola euclidiana $\ell_2$, el paso va en dirección opuesta al gradiente. En la caja por coordenadas $\ell_\infty$, se aplica el descenso por el signo. En la bola de la norma espectral $\|\cdot\|_2$, el paso va en dirección opuesta al gradiente ortogonalizado $\mathbf{U}\mathbf{V}^{\top}$, cuyos valores singulares no nulos son iguales a $1$.](../img/mdl-opt-norm-balls.svg)

<!--en:25b7a7e1-->
Adam tiende a igualar las magnitudes de la actualización de los *elementos individuales de la matriz*. Aun así, la actualización puede reducirse a una dirección de rango $1$. Por ejemplo, $\operatorname{sign}\!\begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$ tiene valores singulares $2$ y $0$. En cambio, el paso de máximo descenso espectral $-\eta\mathbf{U}\mathbf{V}^\top$ tiene el mismo tamaño de paso $\eta$ en cada dirección singular activa $(\mathbf{u}_i, \mathbf{v}_i)$ del gradiente. La :numref:`fig_opt_muon_spectrum` muestra el efecto sobre el espectro. Un gradiente en el que predominan unas pocas direcciones se transforma en una actualización que da el mismo peso a todas las direcciones activas.

<!--en:289952b7-->
![Valores singulares de la matriz del gradiente $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ expresados como fracción del mayor, $\sigma_i/\sigma_1$ (izquierda), y valores singulares de la matriz ortogonalizada $\mathbf{U}\mathbf{V}^\top$ (derecha). La ortogonalización conserva los vectores singulares y sustituye cada valor singular distinto de cero por $1$. Así, la actualización avanza una distancia $\eta$ en cada dirección singular activa.](../img/mdl-opt-muon-spectrum.svg)

<!--en:16789a4c-->
:Máximo descenso según tres normas.

<!--en:6558932e-->
| Bola que acota la actualización | Dirección de máximo descenso | Disminución de la función objetivo linealizada (norma dual) | Grupo de parámetros adecuado |

<!--en:db71bc3b-->
| Bola euclidiana ($\|\mathbf{d}\|_2 \leq \eta$) | $-\eta\, \mathbf{g} / \|\mathbf{g}\|_2$ | $\eta\, \|\mathbf{g}\|_2$ | Vector sin estructura (SGD) |

<!--en:82087f1e-->
| Caja por coordenadas ($\|\mathbf{d}\|_\infty \leq \eta$) | $-\eta\, \mathrm{sign}(\mathbf{g})$ | $\eta\, \|\mathbf{g}\|_1$ | Coordenadas heterogéneas / embeddings (AdamW) |

<!--en:312654d2-->
| Bola de la norma espectral ($\|\Delta \mathbf{W}\|_2 \leq \eta$) | $-\eta\, \mathbf{U}\mathbf{V}^\top$ | $\eta \|\mathbf{G}\|_* = \eta \sum_i \sigma_i$ | Matrices densas de pesos 2D de las capas ocultas (Muon) |

<!--en:8733ed8a-->
### Relación con los precondicionadores matriciales (Shampoo) y partición de los parámetros

<!--en:1a572e43-->
El gradiente ortogonalizado $\mathbf{U}\mathbf{V}^\top$ también se obtiene en el límite sin memoria del precondicionamiento matricial con factores de Kronecker. **Shampoo** :cite:`Gupta.Koren.Singer.2018` acumula dos matrices de Gram, la izquierda $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ y la derecha $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$. Con ellas calcula el gradiente precondicionado $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$. Apliquemos la fórmula a un solo gradiente $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ y restrinjamos las potencias negativas a los subespacios asociados a los valores singulares no nulos. Entonces los valores singulares se cancelan exactamente:

<!--en:e600834e-->
Muon ortogonaliza el contenido de un búfer de momentum convencional que estima el primer momento. Así obtiene un precondicionamiento con la matriz completa y utiliza un solo búfer de momentum por matriz. Esto evita almacenar e invertir $\mathbf{L}_t$ y $\mathbf{R}_t$ (véase la :numref:`subsec_mdl-preconditioning-ladder`).

<!--en:7e131a93-->
La geometría de la norma espectral se aplica específicamente a las transformaciones lineales densas entre espacios de activación. Por eso aplicamos Muon **solo a las matrices de pesos 2D de las capas ocultas** (los pesos de atención `qkv` y `proj` y los del MLP). Con AdamW optimizamos las tablas de embeddings (en las que consultar una fila equivale a seleccionarla con un vector one-hot), los sesgos 1D, los factores de escala de LayerNorm y el cabezal de salida que produce los logits del vocabulario :cite:`Jordan.Jin.Boza.ea.2024`.

<!--en:adae62e2-->
## Ortogonalización mediante Newton–Schulz

<!--en:4fd247fa-->
Calcular $\mathbf{U}\mathbf{V}^\top$ mediante una SVD explícita resulta demasiado lento durante el entrenamiento. Como alternativa, observemos que cualquier **polinomio matricial impar** actúa por separado sobre cada valor singular de $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ y conserva sus vectores singulares:

<!--en:2c498b6f-->
ya que $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$. Para una matriz no nula, la normalización inicial $\mathbf{X} \leftarrow \mathbf{X} / \|\mathbf{X}\|_F$ garantiza que todos los valores singulares queden en $[0, 1]$. Si aplicamos repetidamente un polinomio escalar impar $p(x)$ que acerca los valores de $(0, 1]$ a $1$ (**iteración de Newton–Schulz**, véase la :numref:`subsec_mdl-orthogonalized-updates`), podemos ortogonalizar $\mathbf{X}$ con multiplicaciones de matrices que se ejecutan con rapidez.

<!--en:2a0774f7-->
El polinomio cúbico clásico $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$ tiene una pendiente pequeña en el origen, $p'(0) = 1.5$. Por eso, los valores singulares pequeños crecen demasiado despacio durante los $5$ pasos. En su lugar, :citet:`Jordan.Jin.Boza.ea.2024` usan un polinomio de quinto grado ajustado cuya pendiente inicial es mucho mayor, $p'(0) = 3.4445$:

<!--en:328dcff1-->
Como muestra la :numref:`fig_opt_ns_maps`, al aplicar cinco veces el polinomio de la :eqref:`eq_muon-quintic`, todos los valores singulares normalizados de $[0.01, 1]$ quedan en la estrecha banda $[0.68, 1.13]$. También se alcanza un valor de al menos aproximadamente $0.68$ para los valores singulares normalizados superiores a $0.0015$. A costa de la convergencia asintótica exacta a $1$, se amplifican en solo $5$ pasos las direcciones asociadas a valores singulares pequeños.

<!--en:1afde417-->
![Efecto de los polinomios de Newton–Schulz sobre los valores singulares. A la izquierda se compara una sola aplicación del polinomio cúbico clásico con una del polinomio de quinto grado ajustado de la :eqref:`eq_muon-quintic`. A la derecha se muestran cinco iteraciones sucesivas en $[10^{-3}, 1]$, junto con la variante Polar Express, que usa varios polinomios :cite:`Amsel.Persson.Musco.ea.2026`.](../img/mdl-opt-ns-maps.svg)

<!--en:252a0f4f-->
Para una matriz de $m \times n$ ($m \le n$) y un tamaño del lote de $B$ tokens, cinco iteraciones de Newton–Schulz cuestan $5(4m^2n + 2m^3)$ operaciones de punto flotante, frente a las $6mnB$ que requieren en total las pasadas hacia adelante y hacia atrás. El costo adicional es de $\sim 5m/B$ ($<1\%$ con los tamaños de lote de producción, $B \sim 5 \times 10^5$, y $\sim 12\%$ en `TinyLM` con $B = 4{,}096$). Al aplicar `newton_schulz` a una matriz gaussiana de $96 \times 64$, vemos cómo se estrecha el espectro de valores singulares. Queda en $[0.68, 1.20]$ tras $k = 3$ iteraciones y en $[0.68, 1.13]$ tras $k = 5$:

<!--en:10a6c2b9-->
Al trabajar con gradientes de redes reales, dos detalles favorecen a Muon. Primero, Muon ortogonaliza el gradiente anticipado de Nesterov $\mathbf{G}_t + \beta\mathbf{M}_t$. Así incorpora gradientes anteriores con un horizonte efectivo de $\sim 1/(1-\beta) = 20$ pasos cuando $\beta = 0.95$ y evita depender del gradiente ruidoso de un solo lote. Segundo, los valores singulares inferiores a cerca del $0.15\%$ de la norma de Frobenius quedan en el régimen de amplificación aproximadamente lineal. Con un factor máximo de $3.4445^5 \approx 485$, los más pequeños quedan por debajo de $0.68$ y lejos del valor unitario $1$. Así se atenúan las direcciones de ruido puro en el extremo inferior del espectro.

<!--en:c8b784e4-->
## Muon desde cero

<!--en:64a6cdef-->
### Actualización y ajuste de la media cuadrática

<!--en:59724c9e-->
Dada una matriz de pesos $\mathbf{W}$ de $m \times n$ en una capa oculta, con gradiente $\mathbf{G}_t$, Muon actualiza el búfer de momentum $\mathbf{M}_t$ ($\beta = 0.95$). Luego aplica cinco iteraciones de Newton–Schulz $\mathrm{NS}_5$ al gradiente anticipado de Nesterov $\mathbf{G}_t + \beta\mathbf{M}_t$ y combina el resultado con el decaimiento desacoplado de pesos (en inglés, decoupled weight decay) :cite:`Liu.Su.Yao.ea.2025`:

<!--en:f833cb5b-->
¿Por qué multiplicar por $0.2\sqrt{\max(m, n)}$? La matriz semiortogonal $\mathbf{U}\mathbf{V}^\top$ de $m \times n$ tiene $\min(m, n)$ valores singulares iguales a uno y norma de Frobenius $\sqrt{\min(m, n)}$. La media cuadrática de sus elementos (en inglés, root mean square, RMS) es $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$. Al multiplicar por $0.2\sqrt{\max(m, n)}$, obtenemos una actualización cuyos elementos tienen una media cuadrática de $0.2\,\eta$, cualesquiera que sean las dimensiones de la matriz. Este valor coincide con la media cuadrática empírica de los elementos del paso de AdamW, $\sim 0.2\,\eta$, que medimos en la :numref:`sec_adam`. Así, ambos optimizadores pueden compartir la tasa de aprendizaje $\eta$ y el decaimiento de pesos $\lambda$ :cite:`Liu.Su.Yao.ea.2025`.

<!--en:ce156b91-->
Escribimos una implementación de Muon para ver cada uno de sus pasos. El framework también incluye una. ¿Qué relación guardan sus opciones de configuración con el factor $0.2\sqrt{\max(m, n)}$ de la :eqref:`eq_muon-update`? Para averiguarlo, partimos de pesos iguales a cero y damos un solo paso con un gradiente gaussiano de $96 \times 64$. Lo hacemos una vez con nuestra implementación y otra con la de la biblioteca, y comparamos las dos actualizaciones:

<!--en:4e9314eb-->
Las dos actualizaciones coinciden con un margen de alrededor del uno por ciento. En ambas, la media cuadrática de los elementos es de unos $0.18\,\eta$. Este valor es algo inferior al nominal de $0.2\,\eta$ porque, tras cinco iteraciones de Newton–Schulz, los valores singulares quedan repartidos entre $0.68$ y $1.13$ en vez de coincidir todos en $1$. En los experimentos que siguen usamos nuestra implementación.

<!--en:2aed377b-->
`torch.optim.Muon` solo admite parámetros 2D. Por eso, los sesgos, los parámetros de normalización y los embeddings siguen necesitando un segundo optimizador. La opción `adjust_lr_fn='match_rms_adamw'` aplica el factor $0.2\sqrt{\max(m, n)}$. La opción predeterminada, `'original'`, multiplica por $\sqrt{\max(1, m/n)}$. El decaimiento de pesos predeterminado es $0.1$. La biblioteca ejecuta Newton–Schulz en bfloat16, lo que explica la diferencia de alrededor de un uno por ciento entre las dos actualizaciones.

<!--en:b096c4d0-->
`optax.contrib.muon` recibe la constante del factor mediante el argumento `consistent_rms`. Con el valor $0.2$ se obtiene el factor $0.2\sqrt{\max(m, n)}$. Si se omite el argumento, la actualización se multiplica por $\sqrt{\max(1, \text{fan-out}/\text{fan-in})}$. La función aplica Muon a los parámetros 2D y Adam a todos los demás, por lo que podemos pasarle el modelo completo.

<!--en:4daae54f-->
### Grupos de parámetros y optimizador híbrido

<!--en:97795973-->
En `TinyLM`, asignamos a Muon las $8$ matrices internas de los bloques (`qkv`, `proj`, `mlp1` y `mlp2` en cada uno de los $2$ bloques) y a AdamW los $22$ tensores restantes (embeddings, vectores de LayerNorm, sesgos y cabezal de salida). Así, Muon optimiza $393{,}216$ de los $470{,}784$ parámetros ($84\%$). Como Muon solo almacena un búfer de momentum por parámetro, frente a los dos momentos que almacena AdamW, el optimizador híbrido reduce en un $42\%$ la memoria total que ocupa el estado del optimizador.

<!--en:058ac43a-->
A continuación, combinamos `Muon` (con decaimiento desacoplado de pesos en las matrices 2D de las capas ocultas) y `AdamW` (sin decaimiento de pesos en los parámetros restantes) en un solo optimizador híbrido mediante `muon_adamw`:

<!--en:c87b66e2-->
### Comparación con AdamW

<!--en:192729aa-->
Comparamos el híbrido Muon+AdamW con AdamW estándar para las tasas de aprendizaje $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$, con $\lambda = 0.1$ en las matrices de las capas ocultas. En cada ejecución partimos de los mismos pesos iniciales, entrenamos durante $2{,}000$ pasos y medimos la pérdida de validación cada $250$ pasos. Primero usamos `adamw` como referencia y ejecutamos el barrido de valores mediante `run_lm`:

<!--en:fda4616d-->
A continuación, repetimos el barrido de valores con el híbrido `muon_adamw`. Usamos exactamente la misma cuadrícula de tasas de aprendizaje `lrs` y la misma semilla inicial `seed`:

<!--en:bd9a3371-->
Para comparar los optimizadores, elegimos para cada uno la tasa de aprendizaje que da la menor pérdida de validación (`best_adamw` y `best_muon`). Trazamos las curvas suavizadas de pérdida de entrenamiento y las curvas de pérdida de validación. La tabla indica el paso en que la pérdida de validación cae por debajo de $1.6$ nats y el intervalo de tasas de aprendizaje utilizables:

<!--en:08ca519c-->
En `TinyLM`, Muon+AdamW obtiene una ventaja de $>0.1$ nats en la pérdida de validación en el paso $500$. La pérdida cae por debajo del umbral de $1.6$ nats al menos una evaluación ($250$ pasos) antes que con AdamW. El híbrido amplía el intervalo de tasas de aprendizaje utilizables hasta $\eta = 3 \times 10^{-2}$. Con esa tasa, la pérdida final de AdamW queda muy por encima de $2$ nats. Al normalizar elemento a elemento los gradientes iniciales de rango $1$, la actualización puede tener una norma espectral de hasta $\sqrt{\min(m, n)}$ veces la de una actualización ortogonalizada con la misma media cuadrática de los elementos.

<!--en:425d6803-->
A mayor escala, la ventaja es menor y está menos documentada. Con un decaimiento completo de la tasa de aprendizaje, :citet:`Wen.Hall.Ma.ea.2025` observan que el factor de reducción del número de pasos respecto a un AdamW ajustado minuciosamente disminuye al crecer el modelo. Pasa de unos $1.4\times$ con $0.1\text{B}$ parámetros a unos $1.1\times$ con $1.2\text{B}$. En sus propios experimentos a distintas escalas, :citet:`Liu.Su.Yao.ea.2025` obtienen aproximadamente el doble de eficiencia computacional que con AdamW. Kimi K2, con un billón de parámetros, se entrenó con Muon y recorte de los logits de atención :cite:`Kimi.Team.2025`, pero no hay ninguna ejecución de AdamW de ese tamaño que permita comparar ambos métodos. El ahorro de memoria para el estado del optimizador, de casi la mitad, no depende de la escala.

<!--en:30ac03ff-->
## Resumen

<!--en:79bec545-->
El máximo descenso se define respecto a la bola definida por la norma que acota la actualización. La bola euclidiana $\ell_2$ da la dirección del SGD y la caja por coordenadas $\ell_\infty$ da la del descenso por el signo del gradiente, que Adam suaviza. La bola de la norma espectral $\|\Delta\mathbf{W}\|_2 \le \eta$ da el paso $-\eta\mathbf{U}\mathbf{V}^\top$, en la dirección opuesta al gradiente ortogonalizado. Ese paso recorre la misma distancia en cada dirección singular activa del operador matricial. **Muon** aproxima $\mathbf{U}\mathbf{V}^\top$ a partir del búfer de momentum de Nesterov de cada matriz 2D de pesos de las capas ocultas. Para ello, aplica cinco iteraciones del polinomio de quinto grado ajustado de Newton–Schulz de la :eqref:`eq_muon-quintic`. Multiplica la actualización por $0.2\sqrt{\max(m, n)}$ para igualar la media cuadrática de los elementos del paso a la de AdamW. Aplica decaimiento desacoplado de pesos y reserva los embeddings, los vectores 1D y el cabezal de salida para AdamW. En `TinyLM`, este híbrido Muon+AdamW acelera la convergencia inicial y se mantiene estable con una tasa de aprendizaje de $3\times$ la que admite AdamW. También reduce en un $42\%$ la memoria que ocupa el estado del optimizador.

<!--en:2294243a-->
## Ejercicios

<!--en:9a685631-->
1. **Cota de los elementos diagonales y unicidad del paso espectral.** Sean $\mathbf{U} \in \mathbb{R}^{m \times r}$ y $\mathbf{V} \in \mathbb{R}^{n \times r}$ dos matrices con columnas ortonormales. Demuestre que $\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\|_2 \le \|\mathbf{A}\|_2$ y que $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii}| \le \|\mathbf{A}\|_2$. Determine cuándo es único el minimizador $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ de la :eqref:`eq_muon-spectral-step`.
   :exlabel:`ex_muon-diagonal-entry`

<!--en:c75f5092-->
1. [code] **Media cuadrática empírica de los elementos de la actualización y espectro de valores singulares.** Añada código a `Muon` para registrar, durante el entrenamiento de `TinyLM`, la media cuadrática de los elementos de $\Delta\mathbf{W} / \eta$ a lo largo de $2{,}000$ pasos. Compare el espectro de valores singulares del gradiente de un solo minilote $\mathbf{G}_t$ con el del búfer de momentum $\mathbf{M}_t$ en el paso $0$ y en el paso $500$.
   :exlabel:`ex_muon-step-size`

<!--en:6560717a-->
1. [code] **Número de iteraciones de Newton–Schulz y grado del polinomio.** Compare los resultados que se obtienen con `num_iters` $\in \{1, 3, 5, 10\}$ al usar el polinomio de quinto grado ajustado de la :eqref:`eq_muon-quintic` con los que se obtienen tras $5$ iteraciones del polinomio cúbico clásico $p(x) = 1.5x - 0.5x^3$. Haga la comparación en `TinyLM` e indique la pérdida de validación y el tiempo real transcurrido por paso.
   :exlabel:`ex_muon-iterations`

<!--en:b648b5d9-->
1. [code] **Por qué se mantiene AdamW para los embeddings.**
   :exlabel:`ex_muon-embeddings`
    1. Suponga que una matriz del gradiente $\mathbf{M}$ de $m \times n$ tiene solo $r \le n$ filas no nulas. Estas filas son linealmente independientes y corresponden a $r$ tokens distintos de un minilote. Demuestre que cada fila activa de $\mathbf{U}\mathbf{V}^\top$ tiene norma $\ell_2$ igual a uno, tanto si el token correspondiente aparece una vez como si aparece $500$ veces.
    1. Mueva `token_emb` al grupo de parámetros de Muon en `TinyLM` y compruebe empíricamente que la perplejidad de validación aumenta respecto al caso en que `token_emb` se mantiene en el grupo de AdamW.

<!--en:cd9d3531-->
[Discusiones](https://d2l.discourse.group/t/36764)

<!--en:c6c95b7f-->
Precondicionamiento matricial y Muon<br>**máximo descenso en bolas definidas por normas · norma espectral y UVᵀ · polinomio de quinto grado de Newton–Schulz · ajuste de la media cuadrática · híbrido Muon+AdamW**

<!--en:d7fc58d1-->
::: {.slide title="Matrices de pesos como operadores lineales"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:b53781d0-->
- **Insensibilidad a las permutaciones de los métodos por elementos:** SGD, el método de momentum y AdamW tratan $\mathbf{W} \in \mathbb{R}^{m \times n}$ como $mn$ coordenadas independientes. Si se permutan los elementos de $\mathbf{W}$, cada elemento recibe con AdamW la misma secuencia de actualizaciones.

<!--en:f52b4369-->
- **Geometría de los operadores ($83.5\%$ de los parámetros de `TinyLM`):** Las matrices 2D de pesos de las capas ocultas transforman las activaciones según $\mathbf{x} \in \mathbb{R}^n \mapsto \mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$.

<!--en:29776c00-->
- **Pregunta central:** ¿Cuál es la dirección de máximo descenso si se acota el cambio en la activación $\Delta\mathbf{y} = \Delta\mathbf{W}\,\mathbf{x}$?

<!--en:861bf260-->
::: {.slide title="El máximo descenso depende de la bola definida por la norma"}

<!--en:847a5857-->
[Geometría del máximo descenso]{.kicker}

<!--en:06b9879f-->
A partir del desarrollo de Taylor de primer orden $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle\mathbf{g}, \mathbf{d}\rangle$, el paso de máximo descenso de radio $\eta > 0$ según la norma $\|\cdot\|$ se obtiene al resolver (Bernstein y Newhouse, 2024):

<!--en:d499e476-->
- **1. Bola euclidiana ($\|\mathbf{d}\|_2 \le \eta$):** El mínimo se alcanza con un paso en la dirección opuesta al gradiente, $\mathbf{d}^\star = -\eta\,\frac{\mathbf{g}}{\|\mathbf{g}\|_2}$ (la dirección del **SGD**).

<!--en:0f68f2a3-->
- **2. Caja por coordenadas ($\|\mathbf{d}\|_\infty = \max_i |d_i| \le \eta$):** Con el paso $\mathbf{d}^\star = -\eta\,\operatorname{sign}(\mathbf{g})$, cada coordenada cuya componente del gradiente es distinta de cero alcanza uno de sus extremos (**descenso por el signo**, que **Adam** suaviza).

<!--en:8fd1ec29-->
::: {.slide title="Medición de los pasos matriciales con la norma espectral"}

<!--en:1197854b-->
[Geometría de los operadores matriciales]{.kicker}

<!--en:c145343f-->
- **La norma espectral acota el cambio en la activación:**
  $$\|\Delta\mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta\mathbf{W}\|_2\,\|\mathbf{x}\|_2, \quad \|\Delta\mathbf{W}\|_2 = \sigma_1(\Delta\mathbf{W})$$

<!--en:e77f880f-->
- **Normas espectral y de Frobenius a partir de la SVD:** Para $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$, la norma espectral $\|\mathbf{G}\|_2 = \sigma_1$ mide el máximo estiramiento en una dirección. En una actualización ortogonalizada de rango $r=128$, la norma de Frobenius $\|\mathbf{G}\|_F = \sqrt{\sum_i \sigma_i^2}$ supera esa medida por un factor de $\sqrt{128} \approx 11.3\times$.

<!--en:51faf65e-->
::: {.slide title="El paso de máximo descenso con norma espectral es proporcional a −UVᵀ"}

<!--en:f1b01b59-->
[El gradiente ortogonalizado]{.kicker}

<!--en:44525c27-->
- **Paso de máximo descenso con norma espectral:** Se sustituye cada valor singular no nulo del gradiente por $1$. El paso va en la dirección opuesta a la del gradiente ortogonalizado y se escala por el radio de la bola.
  $$\Delta\mathbf{W}^\star = \operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\; \langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$$

<!--en:669a550c-->
- **Demostración por dualidad mediante la traza:** Si $\|\mathbf{A}\|_2 \le 1$, se cumple $\langle\mathbf{G}, \mathbf{A}\rangle = \sum_{i=1}^r \sigma_i (\mathbf{U}^\top\mathbf{A}\mathbf{V})_{ii} \ge -\sum_{i=1}^r \sigma_i = -\|\mathbf{G}\|_*$. La igualdad se alcanza con $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$.

<!--en:88cb1f6d-->
::: {.slide title="Por qué el descenso por el signo del gradiente puede dar una actualización de rango 1"}

<!--en:3135b2f3-->
[Igualación por elementos frente a igualación espectral]{.kicker}

<!--en:3c1b954f-->
- Considerar $\mathbf{G} = \begin{bmatrix}3 & 1\\ 1 & 1\end{bmatrix}$ ($\sigma_1 \approx 3.41, \sigma_2 \approx 0.59$):
  - **Bola euclidiana ($-\mathbf{G}/\|\mathbf{G}\|_F$):** Con valores singulares $(0.99, 0.17)$, el paso en la segunda dirección es mucho menor.
  - **Caja por coordenadas ($-\operatorname{sign}(\mathbf{G}) = -\mathbf{1}\mathbf{1}^\top$):** Con valores singulares $(2.00, 0.00)$, **el rango se reduce a 1**.
  - **Bola de la norma espectral ($-\mathbf{U}\mathbf{V}^\top = -\mathbf{I}_2$):** Con valores singulares **$(1.00, 1.00)$**, se da un paso completo en cada dirección singular.

<!--en:a79a30f8-->
::: {.slide title="Geometrías de tres normas y relación con Shampoo"}

<!--en:18db82cd-->
[Descripción unificada de los precondicionadores]{.kicker}

<!--en:22e5bdca-->
| Restricción sobre la norma de la actualización | Dirección de máximo descenso | Disminución de la función objetivo linealizada | Grupo de parámetros adecuado |

<!--en:4e1b7052-->
| **Bola euclidiana ($\|\mathbf{d}\|_2 \le \eta$)** | $-\eta\,\mathbf{g}/\|\mathbf{g}\|_2$ | $\eta\,\|\mathbf{g}\|_2$ | Vector sin estructura (SGD) |

<!--en:ce778d11-->
| **Caja por coordenadas ($\|\mathbf{d}\|_\infty \le \eta$)** | $-\eta\,\operatorname{sign}(\mathbf{g})$ | $\eta\,\|\mathbf{g}\|_1$ | Embeddings, parámetros 1D de normalización y de sesgo, cabezal de salida (AdamW) |

<!--en:5f8f20a8-->
| **Bola de la norma espectral ($\|\Delta\mathbf{W}\|_2 \le \eta$)** | $-\eta\,\mathbf{U}\mathbf{V}^\top$ | $\eta\,\|\mathbf{G}\|_* = \eta\sum_i \sigma_i$ | Matrices densas de proyección 2D de las capas ocultas (Muon) |

<!--en:dab4bb0b-->
- **La ortogonalización de Muon equivale a Shampoo sin memoria:** **Shampoo** (Gupta et al., 2018) acumula las matrices de Gram izquierda y derecha $\mathbf{L}_t = \sum_{s \le t}\mathbf{G}_s\mathbf{G}_s^\top$ y $\mathbf{R}_t = \sum_{s \le t}\mathbf{G}_s^\top\mathbf{G}_s$ para precondicionar el gradiente mediante $\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$. Para una sola matriz $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, las potencias negativas actúan en los subespacios asociados a los valores singulares no nulos y se obtiene
  $$(\mathbf{G}\mathbf{G}^\top)^{-1/4}\,\mathbf{G}\,(\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top$$

<!--en:0dd6c57f-->
::: {.slide title="Ortogonalización sin SVD mediante polinomios matriciales impares"}

<!--en:90ef9d24-->
[Iteración de Newton–Schulz]{.kicker}

<!--en:d65255f4-->
- **Los polinomios matriciales impares conservan los vectores singulares:** Para $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ y $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$, se cumple
  $$p(\mathbf{X}) = (a\mathbf{I} + b\mathbf{A} + c\mathbf{A}^2)\mathbf{X} = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$$

<!--en:3cc3ded6-->
- **Dos pasos en la GPU:**
  1. Normalizar el gradiente mediante $\mathbf{X}_0 = \mathbf{G} / (\|\mathbf{G}\|_F + \epsilon)$ para que $\sigma_i \in [0, 1]$.
  2. Aplicar $\mathbf{X}_{k+1} = p(\mathbf{X}_k)$ durante $5$ iteraciones con multiplicaciones rápidas de matrices. Se busca que $p^{(5)}(\sigma_i) \approx 1$ para los valores singulares no nulos.

<!--en:4e979f50-->
::: {.slide title="Polinomio de quinto grado de Newton–Schulz ajustado por Jordan et al."}

<!--en:e4128d7a-->
[Rapidez en 5 pasos a costa de la convergencia asintótica exacta]{.kicker}

<!--en:0a704b16-->
- Al iterar el polinomio cúbico clásico $p(x) = 1.5x - 0.5x^3$, los valores singulares normalizados positivos convergen asintóticamente a $1$. La pendiente en el origen es pequeña ($p'(0) = 1.5$, de modo que $1.5^5 \approx 7.6$). Por eso, los valores singulares pequeños crecen demasiado despacio durante las $5$ iteraciones.

<!--en:1aa93dc7-->
- **Polinomio de quinto grado ajustado de Muon** (Jordan et al., 2024). Su pendiente inicial es $p'(0) = 3.4445$ (factor local de amplificación de $3.4445^5 \approx 485\times$ tras cinco iteraciones).
  $$p(x) = 3.4445\,x - 4.7750\,x^3 + 2.0315\,x^5$$

<!--en:8b9c617b-->
- Tras $5$ iteraciones, los valores singulares inicialmente en $[0.0015, 1]$ se comprimen hacia la banda de referencia **$[0.68, 1.13]$**.

<!--en:5438a9aa-->
::: {.slide title="Implementación de Newton–Schulz y costo en operaciones de punto flotante"}

<!--en:ea34d214-->
[Ortogonalización rápida en GPU]{.kicker}

<!--en:bf01a058-->
- **Transposición de matrices con más filas que columnas ($m > n$):** Cuando $m > n$, se toma la transpuesta $\mathbf{X} \leftarrow \mathbf{M}^\top$ para que la matriz de Gram $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ tenga las dimensiones más pequeñas posibles, $\min(m,n) \times \min(m,n)$.

<!--en:1b2e0861-->
- **Costo adicional insignificante en operaciones de punto flotante a gran escala:**
  - Para una matriz de $m \times n$ ($m \le n$) y un tamaño del lote de $B$ tokens, los $5$ pasos de Newton–Schulz requieren $5(4m^2 n + 2m^3)$ operaciones de punto flotante, frente a las $6mnB$ que suman la pasada hacia adelante y la pasada hacia atrás.
  - El costo adicional relativo es de $\sim \frac{5m}{B}$. Es **$<1\%$** con tamaños de lote de producción ($B \sim 5 \times 10^5$ tokens) y de $\sim 12\%$ en `TinyLM` ($m = 128, B = 4{,}096$).

<!--en:40019407-->
::: {.slide title="Compresión del espectro de valores singulares con Newton–Schulz"}

<!--en:3aff906a-->
[Aplanamiento del espectro]{.kicker}

<!--en:8abffa1c-->
- Al aplicar `newton_schulz` a una matriz gaussiana $\mathbf{G}$ de $96 \times 64$, cuyos valores singulares normalizados abarcan el intervalo $[0.02, 0.22]$, el espectro se comprime rápidamente:
  - **$k = 1$:** La amplificación alcanza $3.44\times$.
  - **$k = 3$:** Todo el espectro queda en $[0.68, 1.20]$.
  - **$k = 5$:** El espectro se aplana y queda en $[0.68, 1.13]$.

<!--en:549e8cc9-->
- **Atenuación integrada del ruido:** Todo valor singular del extremo inferior del espectro que esté por debajo del $0.15\%$ de $\|\mathbf{G}\|_F$ ($0.68 / 3.4445^5 \approx 0.0014$) se mantiene pequeño sin llegar a $1$.

<!--en:5b4296f8-->
::: {.slide title="Actualización completa de Muon y ajuste de la media cuadrática de los elementos"}

<!--en:e14d8b60-->
[La misma tasa de aprendizaje que AdamW]{.kicker}

<!--en:e129c287-->
- **Actualización de Muon ($\beta = 0.95$, Liu et al., 2025):**
  $$\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\;\mathrm{NS}_5(\mathbf{G}_t + \beta\mathbf{M}_t)$$

<!--en:408df713-->
- **¿Por qué promediar antes de $\mathrm{NS}_5$?** El promedio, con un horizonte efectivo de $20$ pasos, permite identificar las direcciones singulares persistentes antes de la ortogonalización no lineal.

<!--en:8b31d973-->
- **¿Por qué multiplicar por $0.2\sqrt{\max(m, n)}$?** Como $\text{RMS}(\mathbf{U}\mathbf{V}^\top) = 1/\sqrt{\max(m,n)}$, este factor fija en **$0.2\,\eta$** la media cuadrática de los elementos del paso, igual que en AdamW. Así, ambos optimizadores pueden usar la misma tasa de aprendizaje $\eta$ y el mismo decaimiento de pesos $\lambda$.

<!--en:757b8914-->
::: {.slide title="Implementación de Muon desde cero"}

<!--en:a4fbb6b9-->
[Implementación en código]{.kicker}

<!--en:57287f91-->
`Muon` guarda **un solo búfer de momentum (`buf`) por parámetro**. Por parámetro, su estado ocupa la mitad de la memoria que el de AdamW:

<!--en:184a948b-->
::: {.slide title="Agrupación de parámetros en el híbrido Muon + AdamW"}

<!--en:493c4f4c-->
[Arquitectura híbrida]{.kicker}

<!--en:8fcdee72-->
- La geometría de la norma espectral se aplica específicamente a las transformaciones lineales densas entre vectores de activación continuos:
  - **Parámetros para Muon ($8$ tensores, $393{,}216$ parámetros, $83.5\%$):** Todas las matrices 2D internas de ambos bloques Transformer (`qkv`, `proj`, `mlp1` y `mlp2` en cada bloque), con decaimiento desacoplado de pesos $\lambda = 0.1$.
  - **Parámetros para AdamW ($22$ tensores, $77{,}568$ parámetros, $16.5\%$):** Las tablas de consulta de embeddings de tokens y de embeddings posicionales, los sesgos 1D, los factores de escala de LayerNorm y el cabezal de salida `head`, que produce los logits del vocabulario ($\lambda = 0$).

<!--en:2183e6e8-->
- **Reducción del 42 % en la memoria del estado del optimizador:** Se guarda 1 búfer por parámetro para el $83.5\%$ de los parámetros y 2 para el $16.5\%$ restante. La media es de $0.835(1) + 0.165(2) = 1.165$ búferes por parámetro frente a $2.0$ con AdamW (el $58\%$ de la memoria que ocupa el estado de AdamW).

<!--en:b3f612d1-->
::: {.slide title="Comparación de Muon + AdamW con AdamW en TinyLM"}

<!--en:6a8b4076-->
[Evolución de la pérdida de entrenamiento y de validación]{.kicker}

<!--en:6b52c6b0-->
- Se evalúan `AdamW` y el híbrido `Muon + AdamW` con el mismo barrido de valores de la tasa de aprendizaje $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}, 10^{-1}\}$ ($\lambda = 0.1$ en las matrices de las capas ocultas, $2{,}000$ pasos a partir de los mismos pesos iniciales):
  - **Avance inicial rápido:** En el paso $500$, la pérdida de validación de Muon+AdamW es **$>0.10$ nats** menor que la de AdamW (aprox. $1.7$-$1.75$ frente a $1.88$ nats).
  - **Cruce más temprano del umbral:** La pérdida de validación del híbrido cae por debajo de $1.60$ nats al menos **$250$ pasos antes** que la de AdamW.

<!--en:dc723930-->
::: {.slide title="Estabilidad a tasas altas: Muon+AdamW admite una tasa de aprendizaje 3× mayor"}

<!--en:ad21732d-->
[Intervalo de tasas de aprendizaje utilizables]{.kicker}

<!--en:9d986920-->
- **Barrido de valores de la tasa de aprendizaje con AdamW:**
  - Con $\eta = 0.03$ ($3\times$ el límite superior de su intervalo de tasas de aprendizaje utilizables, $\eta = 0.01$), la pérdida de validación de AdamW se estanca por encima de $2.4$ nats. Las actualizaciones iniciales que se calculan por el signo del gradiente tienen rango 1. Su norma espectral es $\sqrt{\min(m,n)} \approx 11\times$ la de una actualización ortogonalizada con la misma media cuadrática de los elementos.

<!--en:921a2dde-->
- **Barrido de valores con el híbrido Muon + AdamW:**
  - Al acotar la norma espectral de cada actualización de las matrices de las capas ocultas, el híbrido permite entrenar con $\eta = 0.03$ (pérdida de validación de aprox. $1.67$). El límite superior del intervalo de tasas de aprendizaje utilizables sube a $3\times$ el de AdamW.

<!--en:8b35c6c5-->
::: {.slide title="Muon en preentrenamientos prolongados y uso de QK-Clip"}

<!--en:e52359b6-->
[Precauciones en preentrenamientos prolongados]{.kicker}

<!--en:5cd76a59-->
- **Al crecer el modelo, disminuye el factor de reducción del número de pasos: de ≈1.4× con 100 millones de parámetros a ≈1.1× con 1200 millones (Wen et al., 2025).** Kimi K2 (1 billón de parámetros, 2025) se entrenó con Muon. No hay un entrenamiento con AdamW a esa escala que permita comparar los resultados. En entrenamientos prolongados se necesitan dos medidas de protección:

<!--en:43e4deb9-->
- **1. El decaimiento desacoplado de pesos ($\lambda > 0$) es imprescindible:** Como $\mathrm{NS}_5$ lleva los valores singulares activos a $\sim 1$ en cada paso, las normas de los pesos $\|\mathbf{W}\|_F$ pueden crecer sin límite si no se aplica el factor de contracción $(1-\eta\lambda)$.

<!--en:8e631e30-->
- **2. QK-Clip bilineal:** Los logits de atención $\mathbf{q}^\top\mathbf{k} = \mathbf{x}^\top\mathbf{W}_Q^\top\mathbf{W}_K\mathbf{x}$ dependen del producto de dos matrices. Cambiar la escala de $\mathbf{W}_Q, \mathbf{W}_K$ cuando el logit máximo supera $100$ evita que la función softmax se sature.

<!--en:3ef29bd6-->
::: {.slide title="Repaso de conceptos: norma espectral, polinomio de quinto grado y escala de la media cuadrática"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8e74b271-->
Calcular un resultado numérico para cada pregunta sobre el diseño de Muon:

<!--en:3b5d9f15-->
1. **Ajuste de la media cuadrática de los elementos:** Para la primera matriz del MLP de `TinyLM`, $\mathbf{W} \in \mathbb{R}^{512 \times 128}$, ¿cuáles son la norma de Frobenius y la media cuadrática de los elementos de la matriz semiortogonal exacta $\mathbf{U}\mathbf{V}^\top \in \mathbb{R}^{512 \times 128}$? ¿Qué valor alcanza esa media cuadrática al aplicar el factor $0.2\sqrt{\max(512, 128)}$?

<!--en:aab193ca-->
2. **Por qué se mantiene AdamW para los embeddings:** Supóngase que en un minilote el token $A$ aparece $500$ veces y el token $B$ una sola vez. La matriz de gradientes de los embeddings $\mathbf{G}$ tiene dos filas no nulas. Supóngase que son ortogonales, $\mathbf{g}_A \perp \mathbf{g}_B$, y que $\|\mathbf{g}_A\|_2 = 500\,\|\mathbf{g}_B\|_2$. ¿Cómo transforma esas dos filas la ortogonalización exacta $\mathbf{U}\mathbf{V}^\top$? ¿Qué hace AdamW en ese caso?

<!--en:80584480-->
3. **Alcance de Newton–Schulz en 3 y 5 pasos:** A partir de la pendiente inicial del polinomio de quinto grado $p'(0) = 3.4445$, ¿qué cota inferior se obtiene para el valor singular normalizado $\sigma / \|\mathbf{G}\|_F$ necesario para alcanzar $0.68$ en $3$ iteraciones? ¿Y en $5$ iteraciones?

<!--en:de3e4419-->
::: {.slide title="Repaso de conceptos: norma espectral, polinomio de quinto grado y escala de la media cuadrática (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:d475a1b7-->
1. La matriz $\mathbf{U}\mathbf{V}^\top$ tiene $\min(512, 128) = 128$ valores singulares iguales a uno, por lo que $\|\mathbf{U}\mathbf{V}^\top\|_F = \sqrt{128}$. Como tiene $512 \times 128 = 65{,}536$ elementos, su media cuadrática es $\sqrt{\frac{128}{512 \times 128}} = \frac{1}{\sqrt{512}} \approx 0.0442$. Al multiplicar la matriz por $0.2\sqrt{512} \approx 4.525$, la media cuadrática de sus elementos es exactamente **$0.2$**.

<!--en:c5cbd933-->
2. Las dos filas activas de $\mathbf{U}\mathbf{V}^\top$ tienen norma $\ell_2$ igual a uno. Así se acoplan las direcciones de los tokens poco frecuentes del vocabulario con las de los frecuentes. AdamW, en cambio, normaliza cada elemento de cada fila por separado con la raíz de su propia media móvil exponencial de los gradientes al cuadrado, $\sqrt{\hat{v}_{t,ij}}$.

<!--en:b66c8e38-->
3. En tres pasos, los valores pequeños se amplifican como máximo por un factor de $3.4445^3 \approx 40.9$, de modo que se requiere $\sigma/\|\mathbf{G}\|_F \ge 0.68/40.9 \approx$ **$1.66\%$**. En cinco pasos, el factor máximo es $3.4445^5 \approx 485$, lo que da un límite inferior de **$0.14\%$**.

<!--en:cdd0014a-->
::: {.slide title="Resumen: bolas definidas por normas, Newton–Schulz y Muon"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:6e132752-->
| Concepto o componente | Fórmula matemática | Cálculo y memoria | Función en el aprendizaje profundo |

<!--en:cfebe371-->
| **Máximo descenso espectral** | $\operatorname*{argmin}_{\|\Delta\mathbf{W}\|_2 \le \eta}\langle\mathbf{G}, \Delta\mathbf{W}\rangle = -\eta\,\mathbf{U}\mathbf{V}^\top$ | Sustituye cada valor singular no nulo de $\mathbf{G}$ por $1$. La función objetivo linealizada disminuye en $\eta\|\mathbf{G}\|_*$ | Acota el cambio relativo máximo de la activación según $\|\Delta\mathbf{W}\mathbf{x}\|_2 / \|\mathbf{x}\|_2 \le \eta$ |

<!--en:d6207780-->
| **Polinomio de quinto grado de Newton–Schulz** | $p(\mathbf{X}) = 3.4445\mathbf{X} - 4.7750\mathbf{A}\mathbf{X} + 2.0315\mathbf{A}^2\mathbf{X}$ | Tras $5$ iteraciones con multiplicaciones de matrices, los valores singulares normalizados que cumplen $\sigma/\|\mathbf{G}\|_F \ge 0.15\%$ quedan aproximadamente en $[0.68, 1.13]$ | Aproxima $\mathbf{U}\mathbf{V}^\top$ en las GPU con un costo adicional de $\sim 5m/B < 1\%$ en operaciones de punto flotante para lotes de producción |

<!--en:6394cbe8-->
| **Actualización de Muon y factor de escala** | $\mathbf{W}_{t+1} = (1-\eta\lambda)\mathbf{W}_t - 0.2\eta\sqrt{\max(m,n)}\,\mathrm{NS}_5(\mathbf{G}_t+\beta\mathbf{M}_t)$ | $1$ búfer de momentum por matriz ($\beta = 0.95$). Media cuadrática de los elementos del paso $\approx 0.2\eta$ | Usa los mismos valores de $\eta$ y $\lambda$ que AdamW y reduce en un $42\%$ la memoria del estado del optimizador |

<!--en:9496eb5e-->
| **Híbrido Muon + AdamW** | Muon para las matrices 2D de las capas ocultas ($84\%$ de los parámetros). AdamW para los embeddings, el cabezal de salida y los parámetros 1D ($16\%$) | Límite superior de la tasa de aprendizaje estable igual a $3\times$ el de AdamW en `TinyLM`. Reducción del número de pasos por un factor de $\approx 1.4\times$ con 100 millones de parámetros y de $\approx 1.1\times$ con 1200 millones | Se combina con decaimiento desacoplado de pesos $\lambda > 0$ (y con QK-Clip a escalas extremas) |
