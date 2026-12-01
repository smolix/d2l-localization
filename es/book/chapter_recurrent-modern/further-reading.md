<!--en:7902ddfd-->
# Lecturas complementarias

<!--en:73a3f808-->
A lo largo de este capítulo construimos las capas recurrentes que los modelos modernos de contexto largo combinan con la atención. Rastreámos sus orígenes hasta la LSTM y medimos en qué punto se agota la capacidad de un estado de tamaño fijo. La mayoría de estos trabajos se publicaron hace menos de cinco años y solo una parte perdurará. Aquí repasamos extensiones y preguntas abiertas que quedaron fuera del capítulo y reunimos implementaciones de referencia y tutoriales.

<!--en:612fedb7-->
## Combinación de recurrencia y atención

<!--en:1ef2b51a-->
### Modelos híbridos en la práctica

<!--en:aa35300a-->
Los ejercicios de la :numref:`sec_hybrids` planteaban cuánta atención necesita un modelo híbrido y en qué posiciones de la pila de capas conviene situarla. Una tercera pregunta es si la atención de ventana deslizante (en inglés, sliding-window attention) puede sustituir a la atención global. En su comparación de modelos de 8000 millones de parámetros cada uno, :citet:`Waleffe.Byeon.Riach.ea.2024` combinan 24 capas Mamba-2 con 4 capas de atención (aproximadamente el 8 % de todas las capas si se incluyen los MLP). Colocan una capa Mamba-2 en la primera posición para prescindir de los embeddings posicionales y distribuyen las capas de atención a intervalos regulares. Con esa proporción, el híbrido igualó o superó a un Transformer en los doce benchmarks estándar, mientras que los modelos Mamba puros quedaron rezagados en MMLU con cinco ejemplos y en la búsqueda en una guía telefónica.

<!--en:4989e43e-->
La combinación exacta varía entre los modelos en producción. Qwen3-Next :cite:`Qwen.Team.2025` y Kimi Linear :cite:`Kimi.Team.2025b` intercalan capas de atención con capas recurrentes que usan la regla delta (:numref:`sec_deltanet`). En ambos modelos, una de cada cuatro capas es de atención. Jamba :cite:`Lieber.Lenz.Bata.ea.2024,Jamba.Team.2024` utiliza una capa de atención de cada ocho y Nemotron-H :cite:`NVIDIA.2025` conserva capas Mamba-2. Griffin :cite:`De.Smith.Fernando.ea.2024` prescinde por completo de la atención global e intercala una capa de atención de ventana deslizante por cada dos capas de recurrencia diagonal con puertas (:numref:`sec_windowed-linear-attention`). Como la ventana solo abarca los últimos $w$ tokens, la búsqueda exacta pierde eficacia en cuanto el contexto supera la anchura de la ventana.

<!--en:7c7b05c9-->
### Destilación a partir de Transformers

<!--en:0d2fecc1-->
Una alternativa al preentrenamiento desde cero de un modelo recurrente o híbrido consiste en convertir un Transformer preentrenado. Para ello, se inicializan las capas con estado matricial a partir de las proyecciones de atención del Transformer (:numref:`sec_matrix-state`) y se aplica la destilación. :citet:`Wang.Paliotta.May.ea.2024` conservan un subconjunto de las capas de atención para formar un híbrido. Por su parte, :citet:`Bick.Li.Xing.ea.2024` alinean progresivamente los mapas de atención, los estados ocultos y las salidas finales. Usan entre 3000 y 5000 millones de tokens, menos del 1 % del presupuesto original de preentrenamiento.

<!--en:c931a33c-->
### Entre un estado de tamaño fijo y una caché completa

<!--en:b73440ae-->
Dos diseños ofrecen soluciones intermedias entre un estado de tamaño fijo y una caché KV completa. Based :cite:`Arora.Eyuboglu.Zhang.ea.2024` combina una aproximación de Taylor de segundo orden a $\exp(\mathbf{q}^\top\mathbf{k})$ con atención exacta de ventana deslizante. Así, el tamaño del estado se puede ajustar directamente según la capacidad de recuperar información que se necesite. La atención loglineal :cite:`Guo.Yang.Goel.ea.2025` mantiene un estado matricial por cada bloque diádico del historial. Al retroceder en el historial, la longitud se duplica de un bloque al siguiente. Por tanto, el consumo de memoria crece como $O(\log T)$. Este método se aplica directamente a Mamba-2 y Gated DeltaNet.

<!--en:7cbafdb7-->
## Escritura en una memoria matricial

<!--en:94200efd-->
### Capacidad expresiva de los modelos con estado de tamaño fijo

<!--en:2546ce6c-->
Algunas tareas secuenciales quedan fuera del alcance de las recurrencias lineales diagonales o invariantes en el tiempo, sea cual sea el tamaño del estado. Pensemos en seguir la posición de una pelota oculta bajo uno de cinco vasos mientras estos intercambian posiciones. La tarea equivale a componer permutaciones en el grupo simétrico $S_5$. :citet:`Merrill.Petty.Sabharwal.2024` demuestran que los modelos de espacio de estados (en inglés, state space models, SSM) con transiciones diagonales o fijas (entre ellos S4 y Mamba), al igual que los Transformers, solo calculan funciones de la clase $\mathsf{TC}^0$, la de los circuitos de umbral de profundidad constante. La composición de permutaciones de cinco o más elementos es un problema completo para $\mathsf{NC}^1$ (circuitos de profundidad logarítmica). Por tanto, queda fuera de $\mathsf{TC}^0$ salvo que $\mathsf{TC}^0 = \mathsf{NC}^1$. (Con tres o cuatro vasos, el grupo simétrico es resoluble y el problema pertenece a $\mathsf{TC}^0$).

<!--en:f8e23517-->
La transición de la regla delta, $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$, depende de la entrada y no es diagonal. Por ello, la barrera de $\mathsf{TC}^0$ deja abierta la posibilidad de que la regla delta resuelva esta tarea. Sin embargo, :citet:`Grazzi.Siems.Franke.ea.2025` demuestran que, con precisión finita, ninguna recurrencia lineal cuyos valores propios de la transición estén confinados al intervalo $[0, 1]$ puede calcular la paridad de secuencias de longitud arbitraria ni, por tanto, seguir los intercambios en esas secuencias. La versión estándar de `GatedDeltaNet` obtiene $\beta_t \in (0, 1)$ de una sigmoide y queda sujeta a esta restricción. Si se admite $\beta_t \in (0, 2)$, la transición puede tener valores propios negativos. En el caso límite $\beta_t = 2$, con la clave $(\mathbf{e}_i - \mathbf{e}_j)/\sqrt{2}$, la matriz $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ representa una reflexión que intercambia las coordenadas $i$ y $j$. En la :numref:`subsec_dn-state-tracking` entrenamos esta variante en la tarea de paridad.

<!--en:3f6b1545-->
### Reglas delta generalizadas, puertas exponenciales y memorias basadas en redes neuronales

<!--en:c04474bb-->
- **Reglas delta generalizadas.** RWKV-7 :cite:`Peng.Zhang.Goldstein.ea.2025` desacopla las operaciones de la proyección de rango uno de la regla delta. Aplica una tasa de decaimiento propia a cada coordenada, borra en la dirección de un vector de clave y escribe en la de otro. Así se obtiene una transición asimétrica capaz de reconocer cualquier lenguaje regular. DeltaProduct :cite:`Siems.Carstensen.Zela.ea.2025` compone varias reflexiones $\prod_i (\mathbf{I} - \beta_i\mathbf{k}_i\mathbf{k}_i^\top)$ por token. Así, un solo paso puede representar permutaciones de mayor rango.

<!--en:bb0b5dc5-->
- **Puertas exponenciales.** Una puerta de entrada sigmoide limita a $1$ el peso de escritura de cada token. La mLSTM de xLSTM :cite:`Beck.Poppel.Spanring.ea.2024,Beck.Poppel.Lippe.ea.2025` combina puertas de entrada exponenciales con un estado que actualiza el factor de normalización en cada paso y aplica la estabilización en línea mediante el máximo en escala logarítmica de la :numref:`sec_attention-at-scale`.

<!--en:2ccd6ad0-->
- **Memorias basadas en redes neuronales.** TTT :cite:`Sun.Li.Dalal.ea.2024` y Titans :cite:`Behrouz.Zhong.Mirrokni.2025` generalizan la interpretación de la :numref:`sec_deltanet` en términos de pasos de gradiente en línea. Sustituyen la matriz $\mathbf{S}_t$ por una capa lineal o un MLP pequeño y actualizan sus pesos con un paso de gradiente por token (con momentum y decaimiento de pesos en Titans). Sigue abierta la pregunta de si los pesos rápidos (en inglés, fast weights) de una red no lineal permiten recuperar más asociaciones por byte de estado que una matriz con el mismo número de parámetros.

<!--en:4a2e0640-->
## Modelos de espacio de estados y convoluciones largas

<!--en:39f0ce63-->
### Memoria mediante proyección polinómica

<!--en:7f7109f7-->
En la :numref:`sec_ssm` inicializamos las tasas de decaimiento de S4D con $\lambda_n = -n$. Esta elección proviene de HiPPO :cite:`Gu.Dao.Ermon.ea.2020`, que conserva los coeficientes de la mejor aproximación de grado $(N-1)$ al historial de la entrada en una base de polinomios ortogonales. El historial comprende los valores $x(s)$ para $s \le t$. Estos coeficientes satisfacen una ecuación diferencial ordinaria lineal (en inglés, ordinary differential equation, ODE) cuya matriz de HiPPO $\mathbf{A}$ es fija y triangular inferior. S4 :cite:`Gu.Goel.Re.2022` hizo que el sistema fuera invariante en el tiempo. Esta formulación corresponde a polinomios de Legendre sobre un historial con una transformación exponencial del eje temporal :cite:`Gu.Johnson.Timalsina.ea.2023`. Además, S4 descompuso $\mathbf{A}$ en la suma de una matriz normal y una corrección de rango bajo para evaluar con rapidez el núcleo (en inglés, kernel). S4D :cite:`Gu.Gupta.Goel.Re.2022` mostró que basta con conservar los elementos de la diagonal (los valores propios complejos o la diagonal real $-1, \ldots, -N$) para alcanzar casi el mismo rendimiento con un procedimiento mucho más sencillo. S5 :cite:`Smith.Warrington.Linderman.2023` sustituyó los SSM escalares, uno por canal, por un único SSM diagonal con múltiples entradas y salidas, que se evalúa mediante un barrido paralelo (:numref:`subsec_parallel-scans`). La tesis de Gu :cite:`Gu.2023` sintetiza esta línea de investigación.

<!--en:b85a1f39-->
### Sucesores de Mamba, recurrencias lineales directas y convoluciones largas

<!--en:663c5fb6-->
- **Mamba-2 y Mamba-3.** En Mamba-2 :cite:`Dao.Gu.2024`, todas las componentes de cada cabeza comparten un mismo factor escalar de decaimiento. Así se puede entrenar el modelo mediante productos de matrices dentro de cada segmento, como en la :numref:`sec_matrix-state`. Mamba-3 :cite:`Lahoti.Li.Chen.ea.2026` introduce la discretización trapezoidal, estados complejos para el seguimiento de rotaciones y actualizaciones con múltiples entradas que aumentan la intensidad aritmética durante la decodificación autorregresiva.

<!--en:41f26e23-->
- **Unidad recurrente lineal (LRU).** :citet:`Orvieto.Smith.Gu.ea.2023` parametrizan directamente una recurrencia diagonal discreta con valores propios complejos en el interior del disco unitario y un factor de normalización de la entrada $\sqrt{1 - |\lambda|^2}$. La LRU iguala el rendimiento de los SSM en tiempo continuo en Long Range Arena e inspiró la RG-LRU de valores reales que emplea Griffin.

<!--en:f884f3ad-->
- **Convoluciones largas.** H3 :cite:`Fu.Dao.Saab.ea.2023` encadenó un SSM de desplazamiento con otro asociativo y multiplicativo. Hyena :cite:`Poli.Massaroli.Nguyen.ea.2023` sustituyó por completo el núcleo del SSM por un filtro de parametrización implícita que abarca toda la secuencia. El filtro se evalúa en tiempo $O(T \log T)$ mediante la transformada rápida de Fourier (en inglés, fast Fourier transform, FFT). En general, las convoluciones largas carecen de un estado recurrente compacto que permita decodificar en tiempo $O(1)$. Por eso, en los modelos de lenguaje han predominado los SSM recurrentes, mientras que en genómica las convoluciones largas siguen siendo habituales.

<!--en:0a293908-->
## Más allá del lenguaje

<!--en:93ad1fb9-->
Fuera del modelado del lenguaje, Vision Mamba :cite:`Zhu.Liao.Zhang.ea.2024` y VMamba :cite:`Liu.Tian.Zhao.ea.2024` procesan parches de imagen mediante barridos bidireccionales. SaShiMi :cite:`Goel.Gu.Donahue.ea.2022` apila capas S4 a varias escalas para modelar directamente las formas de onda de audio sin procesar. Para modelar contextos genómicos de un millón de nucleótidos, HyenaDNA :cite:`Nguyen.Poli.Faizi.ea.2023` utiliza convoluciones largas y Caduceus :cite:`Schiff.Kao.Gokaslan.ea.2024` emplea capas Mamba bidireccionales equivariantes respecto a la operación de complemento inverso.

<!--en:30616fcb-->
## Implementaciones de referencia y tutoriales

<!--en:471ed40c-->
- **Implementaciones:** [The Annotated S4](https://srush.github.io/annotated-s4/) (Rush y Karamcheti, 2022) desarrolla S4 por completo, línea por línea. El repositorio [state-spaces/mamba](https://github.com/state-spaces/mamba) (Gu y Dao) incluye la implementación de referencia de Mamba y la implementación `ssd_minimal` de Mamba-2. Por su parte, [mamba-minimal](https://github.com/johnma2006/mamba-minimal) implementa Mamba en PyTorch en un solo archivo (:numref:`sec_mamba`). El repositorio [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) ofrece kernels de Triton para GLA, DeltaNet y Gated DeltaNet (véanse la :numref:`sec_matrix-state` y la :numref:`sec_deltanet`). El tutorial [Gated DeltaNet for Linear Attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet) (Raschka, 2025) explica cómo implementar desde cero modelos híbridos con Gated DeltaNet. El repositorio [zoology](https://github.com/HazyResearch/zoology) reúne las pruebas sintéticas de recuperación asociativa que usamos en la :numref:`sec_matrix-state` y la :numref:`sec_hybrids`.

<!--en:46cc938d-->
- **Textos expositivos y revisiones:** Entre estas lecturas se encuentran [On the Tradeoffs of SSMs and Transformers](https://goombalab.github.io/blog/2025/tradeoffs/) y [State Space Duality (Mamba-2), partes I a IV](https://goombalab.github.io/blog/2024/mamba2-part1-model/) (Gu y Dao, de 2024 a 2025). También se pueden consultar [A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state) (Grootendorst, 2024) y [DeltaNet Explained, partes I a III](https://sustcsonglin.github.io/blog/2024/deltanet-1/) (Yang, 2024). El artículo [Test-Time Regression](https://arxiv.org/abs/2501.12352) (Wang, Shi y Fox, 2025) presenta la interpretación unificada de la memoria en términos de regresión que vimos al final de la :numref:`sec_deltanet`.

<!--en:3ed01eb7-->
[Discusiones](https://d2l.discourse.group/t/36786)
