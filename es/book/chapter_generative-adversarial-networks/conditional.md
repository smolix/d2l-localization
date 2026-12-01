<!--en:ed404131-->
# Generación condicional

<!--en:e739237a-->
Los generadores de la :numref:`sec_basic_gan` y la :numref:`sec_dcgan` son *incondicionales*: extraen muestras aleatorias de la distribución marginal de los datos $p(x)$ sin ninguna forma de especificar una clase deseada, un prompt de texto o una imagen de entrada. Poco después del artículo original sobre las GAN, :citet:`Mirza.Osindero.2014` introdujeron las *GAN condicionales* (cGAN) al proporcionar una variable de condicionamiento $c$ tanto al generador $G(z, c)$ como al discriminador $D(x, c)$.

<!--en:2b358c20-->
En esta sección abordamos tres preguntas:

<!--en:1b4716f0-->
1. ¿Qué objetivo optimiza la formulación condicional y qué estima su crítico óptimo?

<!--en:2485cd2c-->
2. ¿Cómo debe incorporarse la variable de condicionamiento $c$ en las arquitecturas del generador y del discriminador?

<!--en:6a67092f-->
3. ¿Cómo evaluamos por separado un generador condicional en cuanto a la alineación con la condición, la fidelidad de las muestras y la diversidad intraclase?

<!--en:b3c7601a-->
Ilustramos estos conceptos entrenando y evaluando un generador condicionado por clase en las 10 clases de CIFAR-10.

<!--en:0ce06c5c-->
## El objetivo condicional

<!--en:4f64c329-->
### El crítico condicional óptimo

<!--en:54935a72-->
Consideremos pares dato-condición $(x, c) \sim p(x, c)$ extraídos de la distribución conjunta de los datos, donde $c$ puede ser una etiqueta de clase discreta, un embedding de texto o una imagen. Para igualar la distribución marginal de la condición $p(c)$, muestreamos $c \sim p(c)$ a partir de los datos reales y generamos $x' = G(z, c) \sim q(\cdot \mid c)$, lo que induce la distribución conjunta generada $q(x, c) = p(c)\,q(x \mid c)$. El objetivo condicional de pérdida logarítmica aplica la formulación clásica de pérdida logarítmica binaria (:numref:`sec_basic_gan`) a los pares $(x, c)$:

<!--en:20a56e03-->
Como la optimización puntual sobre $D(x, c)$ es idéntica a la derivación incondicional en el espacio producto $\mathcal{X} \times \mathcal{C}$, el crítico condicional óptimo es el logaritmo de la razón de las densidades conjuntas, en el cual la distribución marginal compartida $p(c)$ se cancela:

<!--en:f356be1b-->
Así, para cada condición $c$, el crítico óptimo calcula el logaritmo de la razón de densidades entre las distribuciones condicionales $p(\cdot \mid c)$ y $q(\cdot \mid c)$. Al sustituir $D^\star(x, c)$ en la :eqref:`eq_gan_cond_V`, obtenemos la divergencia condicional de Jensen-Shannon esperada:

<!--en:c0b2e78e-->
Esta expresión alcanza su mínimo global $-2\log 2$ si y solo si $q(\cdot \mid c) = p(\cdot \mid c)$ para toda condición $c$ con $p(c) > 0$.

<!--en:6c81ef3a-->
### Igualación condicional frente a marginal

<!--en:79313072-->
Igualar cada rebanada condicional $q(\cdot \mid c) = p(\cdot \mid c)$ es estrictamente más exigente que igualar la distribución marginal de imágenes $q(x) = p(x)$. Por ejemplo, supongamos que un generador entrenado en CIFAR-10 produce imágenes realistas, pero desplaza cíclicamente todas las etiquetas de clase ($q(\cdot \mid c) = p(\cdot \mid c + 1)$). Como las 10 clases tienen la misma probabilidad a priori $p(c) = 1/10$, su distribución marginal de imágenes $q(x)$ coincide exactamente con $p(x)$ y alcanza la divergencia incondicional mínima $\mathrm{JS}(p(x), q(x)) = 0$. En el objetivo condicional de la :eqref:`eq_gan_cond_value`, sin embargo, cada rebanada se compara con una clase incorrecta ($\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$), lo que produce una divergencia condicional casi máxima (ejercicio :exref:`ex_conditional-verify-decomposition-eqref-eq`).

<!--en:8e6a9bfe-->
Por otro lado, observemos que cada condición $c$ se pondera por su frecuencia a priori $p(c)$ en la :eqref:`eq_gan_cond_value`: una condición poco frecuente con probabilidad $p(c) = \epsilon$ aporta como máximo $2\epsilon \log 2$ al objetivo, por lo que los conjuntos de datos desequilibrados suelen requerir un muestreo equilibrado por clases para evitar que el generador ignore las clases minoritarias.

<!--en:e71cd5ff-->
## Arquitecturas de condicionamiento

<!--en:b4a755be-->
### Tres mecanismos de condicionamiento

<!--en:1489fc3c-->
La :numref:`fig_gan_conditioning` ilustra las tres formas principales de introducir una condición $c$ en un generador o un discriminador:

<!--en:2cac0d6b-->
1. La *concatenación* :cite:`Mirza.Osindero.2014` transforma $c$ en un vector de embedding $e_c$ y lo concatena con el vector latente $z$ (o lo extiende mediante broadcasting y lo concatena con mapas de características espaciales).

<!--en:f9729191-->
2. La *modulación de características* escala y desplaza cada canal de un mapa de características intermedio $h$ mediante funciones aprendidas de $c$: $a(c) \odot h + b(c)$. Cuando $h$ se normaliza previamente, esto corresponde a la *normalización por lotes condicional* :cite:`De-Vries.Strub.Mary.ea.2017,Brock.Donahue.Simonyan.2019` (o AdaIN / FiLM), lo que inyecta la condición en cada resolución del generador.

<!--en:6a3fc184-->
3. El *cabezal discriminador de proyección* :cite:`Miyato.Koyama.2018` calcula el producto interno entre un embedding de clase $e_c$ y el vector de características $\phi(x)$ obtenido tras el pooling del discriminador, y suma una puntuación incondicional $\psi_0(x)$.

<!--en:bd62b65d-->
![Tres mecanismos de condicionamiento para GAN. Izquierda: la concatenación añade un embedding $e_c$ a la entrada o al mapa de características. Centro: la modulación de características aplica una escala y un desplazamiento por canal dependientes de la condición, $a(c) \odot h + b(c)$. Derecha: el cabezal discriminador de proyección calcula $e_c^\top \phi(x) + \psi_0(x)$.](../img/mdl-gan-conditioning.svg)

<!--en:fb0a902f-->
A continuación implementamos `Modulate` con tablas de embeddings de escala y desplazamiento por clase inicializadas en $a(c) = 1$ y $b(c) = 0$ (la aplicación identidad), y comprobamos que un paso de gradiente sobre la clase 3 actualiza únicamente la fila 3 de las tablas de embeddings.

<!--en:2a668a57-->
Antes de ejecutar la capa, podemos predecir dos cosas. En la inicialización, la salida debe ser igual a la entrada, sea cual sea la clase. Además, un paso de gradiente en un lote que solicite únicamente la clase 3 (gato, en el orden de CIFAR-10 que usamos más adelante) debe modificar la fila 3 de cada tabla y ninguna otra, porque una consulta en la tabla de embeddings solo transmite gradiente a las filas leídas. La comprobación da uno de estos pasos hacia el valor objetivo de prueba $2h + 1$.

<!--en:d4edd026-->
### Derivación del cabezal de proyección mediante la regla de Bayes

<!--en:d143b536-->
Al aplicar la regla de Bayes $p(x \mid c) = p(c \mid x)p(x)/p(c)$ al numerador y al denominador de la :eqref:`eq_gan_cond_dstar` (con la distribución a priori compartida $p(c)$), el crítico condicional óptimo se descompone en dos términos:

<!--en:aaed50b8-->
El primer término mide la *alineación de clase* (el logaritmo de la razón entre las distribuciones a posteriori de clase real y generada en $x$), mientras que el segundo mide el *realismo incondicional de la muestra*. Si modelamos ambas distribuciones a posteriori de clase como clasificadores softmax sobre una representación de características compartida $\phi(x)$, es decir, $p(c \mid x) \propto \exp(u_c^\top \phi(x))$ y $q(c \mid x) \propto \exp(w_c^\top \phi(x))$, el logaritmo de su razón es $(u_c - w_c)^\top \phi(x)$ más una diferencia de log-particiones independiente de $c$. Al absorber esa diferencia de log-particiones y $\log(p(x)/q(x))$ en un único cabezal escalar $\psi_0(x)$ y fijar $e_c = u_c - w_c$, se obtiene el *discriminador de proyección* de :citet:`Miyato.Koyama.2018` (ejercicio :exref:`ex_conditional-projection-derivation-modeled-both`; compárese con la GAN con clasificador auxiliar del ejercicio :exref:`ex_conditional-auxiliary-classifier-bias`):

<!--en:c8f97d50-->
## Generación condicionada por clase en CIFAR-10

<!--en:5170f39f-->
Entrenamos ahora un generador condicionado por clase con las 50 000 imágenes de entrenamiento etiquetadas de $32 \times 32$ de CIFAR-10 (5000 por clase, cargadas mediante `d2l.load_cifar10_arrays`).

<!--en:51e47f10-->
### Generador condicional y crítico de proyección

<!--en:07c14769-->
Ampliamos `d2l.Generator` y `d2l.Discriminator` (:numref:`sec_dcgan`) a una resolución de $32 \times 32$:

<!--en:f811f55b-->
- `CondGenerator` pasa un embedding de clase de dimensión 64 y varianza unitaria, extendido mediante broadcasting a $4 \times 4 \times 64$, a la entrada `extra` del generador (en el ejercicio :exref:`ex_conditional-modulated-generator` se compara esta concatenación en la entrada con capas `Modulate` en cada bloque).

<!--en:6221a3fa-->
- `ProjectionCritic` suma espacialmente el mapa de características de $4 \times 4$ dado por `self.phi(x)` para obtener $\phi(x)$ y evalúa $e_c^\top \phi(x) + \psi_0(\phi(x))$ (:eqref:`eq_gan_cond_projection`), e inicializa $e_c = 0$ para que el crítico parta como un discriminador incondicional.

<!--en:6a749dc1-->
El inicializador predeterminado de `nnx.Embed` extrae elementos con una desviación estándar igual a uno dividido entre la raíz cuadrada de la anchura del embedding (un octavo aquí), por lo que el código solicita explícitamente varianza unitaria.

<!--en:a72af257-->
`ProjectionCritic` implementa la :eqref:`eq_gan_cond_projection`. El método `phi` de la clase base devuelve el mapa de características de $4 \times 4$ tras la convolución de mezcla; al sumarlo sobre las posiciones espaciales se obtiene $\phi(x)$. Un cabezal lineal sobre $\phi(x)$ produce $\psi_0(x)$ y sustituye al cabezal base, que lee el mapa aplanado, mientras que una tabla almacena un embedding $e_c$ por clase. La tabla comienza en cero, de modo que el crítico parte como un crítico incondicional y aprende el término de etiqueta a partir de los datos.

<!--en:9d02a473-->
### Entrenamiento con pares de la misma clase

<!--en:5d6ec6c9-->
Entrenamos con `d2l.train_r3gan` (:numref:`sec_dcgan`) durante 15 000 pasos con un tamaño del lote de 128 y un peso de penalización del gradiente $\gamma = 0.5$. En cada minilote, las imágenes generadas se condicionan a las mismas etiquetas de clase $y$ del minilote real, de modo que la pérdida relativista por pares $\log \sigma(D(x, c) - D(x', c))$ siempre compara una imagen real con una generada de la *misma* clase $c$. Como las comparaciones se realizan exclusivamente dentro de cada clase, $D(x, c)$ es invariante ante desplazamientos por una constante aditiva independiente $\zeta_c$ por clase (ejercicio :exref:`ex_conditional-critic-classifier`); la exactitud registrada de ordenación por pares $\hat P(D(x, c) > D(x', c))$ en 512 pares de prueba reservados es invariante ante estos desplazamientos por clase.

<!--en:d32ff5a8-->
Promediamos los registros de los últimos 5000 pasos y, para la exactitud por pares, también los de los primeros 2000.

<!--en:27fd4e53-->
Al representar las trayectorias completas de `loss_D`, `loss_G` y la exactitud fuera de muestra `accuracy` a lo largo de los 15 000 pasos, se observa la rapidez con la que el crítico de proyección y el generador condicional se estabilizan en un juego estacionario:

<!--en:4d181d02-->
Tras un transitorio inicial, la pérdida por pares del crítico se estabiliza cerca de $0.52$ (por debajo de $\log 2 \approx 0.69$) y la exactitud de ordenación por pares de la misma clase fuera de muestra se sitúa en torno a $0.80$.

<!--en:99eed541-->
### Muestras condicionadas por clase

<!--en:04f38785-->
A continuación generamos 9 muestras para cada una de las 10 clases de CIFAR-10 a partir de `ema_G`.

<!--en:48639466-->
Cada panel de $3 \times 3$ refleja las características visuales de la clase solicitada (p. ej., cielos azules y agua para aviones y barcos, follaje verde para ranas y ciervos, fondos de carretera para automóviles y camiones), a la vez que varía la pose y el color en las 9 realizaciones latentes.

<!--en:cb526ed2-->
## Evaluación de un generador condicional

<!--en:64c5d380-->
Un generador condicional puede fallar en tres ejes distintos:

<!--en:7056caee-->
1. *Clase incorrecta* (baja alineación con la condición),

<!--en:d2f76664-->
2. *Imágenes poco realistas* (baja fidelidad de las muestras) o

<!--en:f6058389-->
3. *Falta de diversidad intraclase* (omisión de modos dentro de cada clase).

<!--en:78fb2bb0-->
Como se resume en la :numref:`tab_gan_cond_failures`, ninguna métrica por sí sola captura los tres modos de fallo. Por ello, combinamos un *clasificador árbitro* (que mide la alineación de clase) con distancias marginales de características (FD y $\mathrm{MMD}^2$) y con precisión y exhaustividad $K$-NN *por clase*.

<!--en:facee8cb-->
:Sensibilidad de las métricas de evaluación ante los modos de fallo de la generación condicional.

<!--en:d36f18a9-->
| modo de fallo | alineación de clase | FD marginal, $\mathrm{MMD}^2$ | precisión por clase | exhaustividad por clase |

<!--en:230c9e5b-->
| clase incorrecta | lo detecta | ciega | lo detecta | lo detecta |

<!--en:1c44a041-->
| baja fidelidad de imagen | parcial | lo detecta | lo detecta | parcial |

<!--en:a8524791-->
| baja diversidad intraclase | ciega (puede premiarla) | lo detecta | ciega (puede premiarla) | lo detecta |

<!--en:bab203cd-->
### Clasificador árbitro y alineación de clase

<!--en:1eb61772-->
Entrenamos el clasificador de CIFAR-10 de 3 bloques `d2l.FeatureCNN` (:numref:`sec_dcgan`) durante 15 épocas como árbitro independiente (con una exactitud de prueba de $\sim 78\%$) y utilizamos tanto sus predicciones de clase como su penúltima capa de características de 128 dimensiones.

<!--en:917af285-->
Generamos 500 imágenes por clase con `ema_G` y comparamos la exactitud de clasificación del árbitro en las imágenes generadas (*alineación*) frente a su exactitud en las imágenes reales de prueba de cada clase.

<!--en:20f4dc22-->
Tabular `align` junto con la exactitud del árbitro `cls_acc` en imágenes reales de prueba para cada una de las 10 clases muestra hasta qué punto `ema_G` respeta la etiqueta de clase solicitada:

<!--en:7c9f67de-->
La alineación media de clase en las 10 clases es de $0.72\text{--}0.74$, apenas $4\text{--}6$ puntos porcentuales por debajo de la exactitud del árbitro en las imágenes reales de prueba de CIFAR-10 ($0.78$).

<!--en:3ae56a00-->
### Fidelidad y diversidad intraclase

<!--en:d855dd35-->
A continuación, dividimos las 1000 imágenes de prueba por clase en un conjunto de referencia de 500 imágenes (`f_real`) y un conjunto de cota inferior real de 500 imágenes (`f_real2`), y calculamos la FD marginal y $\mathrm{MMD}^2$ (`d2l.fid_score`, `d2l.kid_score`), así como la precisión y la exhaustividad $K$-NN por clase (`d2l.precision_recall` con $K = 3$).

<!--en:985d3d63-->
Comparamos ahora la distancia marginal de características (`d2l.fid_score`) y la MMD al cuadrado (`d2l.kid_score`) respecto al conjunto de referencia `f_real` para la cota inferior real de prueba `f_real2` y para ambas realizaciones aleatorias generadas (`f_gen`, `f_gen2`), y comprobamos la fracción de valores de píxel sin recortar `out_of_range`:

<!--en:08ac7b78-->
En FD, el conjunto generado se sitúa entre diez y doce veces más lejos de la referencia que la cota inferior real, y la segunda realización aleatoria desplaza la FD en menos de una décima, de modo que la distancia se debe al generador y no a la realización. En $\mathrm{MMD}^2$, la cota inferior queda en cero dentro de su nivel de ruido y el conjunto generado está en torno a 0.11. Aproximadamente uno de cada cien valores sin recortar cae fuera de $[-1, 1]$ antes del recorte, por lo que el recorte altera pocos píxeles y oculta muy poco.

<!--en:fc910fb2-->
Las distancias resumen toda diferencia en un solo número. La precisión y la exhaustividad por clase separan dos tipos de diferencia: imágenes generadas que no se parecen a ninguna imagen real de su clase e imágenes reales que no se parecen a ninguna generada. Alrededor de cada vector de características se traza una bola que alcanza a su tercer vecino más cercano dentro de su propio conjunto (:numref:`subsec_gan_precision_recall`). La *precisión* es la fracción de imágenes generadas de la clase $c$ que caen dentro de alguna bola real de la clase $c$, y la *exhaustividad* es la fracción de imágenes reales de la clase $c$ que caen dentro de alguna bola generada. La celda calcula ambas para cada clase respecto a la referencia, imprime sus medias entre clases y la peor clase, y termina con la varianza de características intraclase, es decir, la varianza de las características dentro de cada clase promediada sobre características y clases.

<!--en:7d35c04e-->
La precisión por clase es de hecho *mayor* para las imágenes generadas ($0.90$) que para la cota inferior real ($0.85$), lo que indica que las características generadas se sitúan claramente en el interior de los clústeres reales de cada clase. En cambio, la exhaustividad por clase es considerablemente menor ($0.58$ frente a $0.83$, acompañada de una varianza de características intraclase aproximadamente un 20 % menor), lo que muestra que el generador se concentra cerca de los modos de cada clase en lugar de cubrir toda su diversidad.

<!--en:5d356e2d-->
### Una referencia de prototipos de centroide

<!--en:7f22bbd9-->
Para ver por qué una alta alineación y una alta precisión pueden ocultar una falta de diversidad, construimos una *referencia de prototipos* al seleccionar las 100 imágenes de la cota inferior real por clase cuyas características están más cerca del centroide de su clase, y las comparamos con 100 imágenes aleatorias de la cota inferior real y 100 imágenes generadas por clase.

<!--en:230c5340-->
Tal como predice la :numref:`tab_gan_cond_failures`, los prototipos más cercanos al centroide logran una alineación casi perfecta (alrededor de $0.9$, superior a la de las imágenes reales aleatorias) y una precisión muy alta (alrededor de $0.97$), pero sufren una exhaustividad gravemente degradada (por debajo de $0.4$ frente a aproximadamente $0.85$) y una peor FD (alrededor de $3$ frente a $0.43$) porque su covarianza de características se contrae artificialmente. El *truco de truncamiento* (en inglés, truncation trick) de BigGAN sacrifica deliberadamente exhaustividad a cambio de mayor precisión y alineación al truncar la distribución latente $z$ hacia cero (ejercicio :exref:`ex_conditional-biggan-s-truncation-trick`).

<!--en:30ac03ff-->
## Resumen

<!--en:52809c78-->
Condicionar tanto el generador $G(z, c)$ como el crítico $D(x, c)$ en $c \sim p(c)$ produce el crítico óptimo por rebanadas $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ y minimiza la divergencia condicional esperada $\mathbb{E}_{c \sim p(c)}[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$. Al aplicar la regla de Bayes, $D^\star(x, c)$ se descompone en un término de alineación de clase $\log(p(c \mid x)/q(c \mid x))$ y un término de realismo incondicional $\log(p(x)/q(x))$, lo que motiva el cabezal discriminador de proyección $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$ :cite:`Miyato.Koyama.2018`. Evaluar un generador condicional requiere separar la alineación con la condición (mediante un clasificador árbitro independiente), la fidelidad de las muestras (precisión por clase) y la diversidad intraclase (exhaustividad por clase y distancias de características). Sin una métrica de exhaustividad, un generador que solo emite prototipos canónicos de clase puede lograr una alta alineación del clasificador y una alta precisión mientras colapsa la diversidad intraclase.

<!--en:2294243a-->
## Ejercicios

<!--en:db791930-->
1. [code] **Dos rebanadas gaussianas con densidades conocidas.** Sea $c \in \{1, 2\}$ equiprobable con $p(\cdot \mid 1) = \mathcal{N}(-2, 1)$ y $p(\cdot \mid 2) = \mathcal{N}(2, 1)$, y suponga que $q(\cdot \mid 1) = \mathcal{N}(0, 1)$ mientras que $q(\cdot \mid 2) = \mathcal{N}(2, 1)$.
    1. Calcule el valor teórico de la :eqref:`eq_gan_cond_value` mediante cuadratura numérica 1D.
    1. Entrene un pequeño crítico MLP sobre $(x, \text{one\_hot}(c))$ para maximizar la :eqref:`eq_gan_cond_V`, verifique que su función objetivo al converger coincide con (a) y represente $D(x, c)$ frente al logaritmo de la razón de densidades exacto de la :eqref:`eq_gan_cond_dstar` para ambas rebanadas.
    1. Suponga ahora que el generador intercambia las dos clases: $q(\cdot \mid 1) = \mathcal{N}(2, 1)$ y $q(\cdot \mid 2) = \mathcal{N}(-2, 1)$. Calcule tanto el valor condicional de la :eqref:`eq_gan_cond_value` como el valor marginal incondicional (ignorando $c$), y verifíquelo mediante entrenamiento.
   :exlabel:`ex_conditional-verify-decomposition-eqref-eq`

<!--en:7d7c767b-->
1. **Capacidad expresiva del cabezal discriminador de proyección.** La deducción de la :eqref:`eq_gan_cond_projection` supuso un mapa de características compartido $\phi(x)$ tanto para $p(c \mid x)$ como para $q(c \mid x)$.
    1. Si $p(c \mid x) \propto \exp(u_c^\top \phi_p(x))$ y $q(c \mid x) \propto \exp(w_c^\top \phi_q(x))$ utilizan mapas de características distintos, demuestre que el crítico óptimo resultante sigue teniendo la forma de proyección de la :eqref:`eq_gan_cond_projection` sobre el vector de características concatenado $(\phi_p(x), \phi_q(x))$.
    1. Para $K$ clases discretas, demuestre que *cualquier* función $D(x, c)$ se puede escribir en la forma $e_c^\top \phi(x) + \psi_0(x)$ siempre que $\dim(\phi(x)) \geq K$.
   :exlabel:`ex_conditional-projection-derivation-modeled-both`

<!--en:ef429280-->
1. [short-code] **Uso del crítico de proyección como clasificador.** El crítico de proyección entrenado `net_D` asigna diez puntuaciones $S_{ic} = D(x_i, c)$ a cada imagen $x_i$.
    1. Utilice la :eqref:`eq_gan_cond_bayes` para expresar $D^\star(x, c) - D^\star(x, c')$ en función de $p(c \mid x)$ y $q(c \mid x)$. ¿Por qué difiere $\arg\max_c D^\star(x, c)$ del clasificador de Bayes $\arg\max_c p(c \mid x)$?
    1. Dado que el emparejamiento dentro de la misma clase deja un desplazamiento arbitrario por clase $\zeta_c$ en $D(x, c)$, estime $\hat\zeta_c$ como la puntuación media del crítico en las imágenes generadas de la clase $c$, y compare la exactitud de clasificación en `test_X` de $\arg\max_c S_{ic}$ sin corregir frente a la versión corregida $\arg\max_c (S_{ic} - \hat\zeta_c)$.
    1. ¿Por qué debe acercarse la exactitud del crítico corregido al azar ($1/10$) cuando $q(\cdot \mid c) \to p(\cdot \mid c)$?
   :exlabel:`ex_conditional-critic-classifier`

<!--en:26eefb5b-->
1. [code] **Generador modulado frente a concatenación en la entrada.** ● Construya un generador condicional en el que la información de clase entre mediante una capa `Modulate` después de cada bloque de convolución en lugar de concatenarla en la entrada.
    1. En la inicialización ($a(c) = 1, b(c) = 0$), la salida del generador modulado es independiente de $c$. Rastree cómo surgen gradientes no nulos respecto a $a(c)$ y $b(c)$ en el primer paso del generador a partir del crítico de proyección.
    1. Entrene tanto el generador modulado como `CondGenerator` durante 4000 pasos con dos semillas cada uno, y compare su alineación media de clase y su exhaustividad por clase.
   :exlabel:`ex_conditional-modulated-generator`

<!--en:a6b90c4f-->
1. [code] **El truco de truncamiento y el compromiso entre precisión y exhaustividad.** El truco de truncamiento :cite:`Brock.Donahue.Simonyan.2019` muestrea cada coordenada latente a partir de una distribución normal estándar truncada a $[-\tau, \tau]$.
    1. Para un vector latente de 100 dimensiones y $\tau \in \{0.5, 1, 2\}$, calcule la norma al cuadrado esperada $\mathbb{E}[\|z\|^2]$ con muestreo truncado y compárela con $\mathbb{E}[\|z\|^2] = 100$ durante el entrenamiento.
    1. Evalúe `ema_G` con muestreo truncado para $\tau \in \{0.5, 1, 2, \infty\}$ e indique la alineación de clase, la precisión y la exhaustividad por clase, y la FD respecto a `f_real`. Verifique que reducir $\tau$ sacrifica exhaustividad a cambio de mayor alineación y precisión, y desplaza el generador hacia el régimen de prototipos de centroide.

   *Adaptado de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), problema 15.6.*
   :exlabel:`ex_conditional-biggan-s-truncation-trick`

<!--en:42930edb-->
1. **Sesgo de la GAN con clasificador auxiliar (AC-GAN).** ● Una AC-GAN :cite:`Odena.Olah.Shlens.2017` entrena un clasificador auxiliar $C(c \mid x)$ y añade la entropía cruzada $-\mathbb{E}_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ a la pérdida del generador.
    1. Demuestre que esta pérdida auxiliar del generador es igual a

       $$\mathbb{E}_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D_{\textrm{KL}}\big(q(\cdot \mid x) \,\|\, C(\cdot \mid x)\big)\Big].$$

    1. Cuando $C(c \mid x) = p(c \mid x)$ y las clases se solapan ($H(p(\cdot \mid x)) > 0$), explique por qué minimizar este término induce al generador a evitar las regiones de solapamiento de la distribución de datos, lo que reduce la diversidad intraclase en comparación con el discriminador de proyección (:eqref:`eq_gan_cond_bayes`).
   :exlabel:`ex_conditional-auxiliary-classifier-bias`

<!--en:042792e0-->
[Discusiones](https://d2l.discourse.group/t/36813)

<!--en:909a12ea-->
Generación condicional y discriminadores de proyección<br>**juego minimax condicional · divergencia JS por rebanadas · modulación de características · cabezal de proyección de Miyato-Koyama · evaluación de alineación frente a diversidad**

<!--en:fb5c23a8-->
::: {.slide title="Por qué las GAN incondicionales no obedecen peticiones de clase"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:bfaa8ce0-->
Los generadores incondicionales extraen muestras aleatorias de la distribución marginal de imágenes $p(x)$ sin mecanismo alguno para solicitar una clase concreta $c$ (p. ej., *«pájaro»* o *«barco»*), una descripción textual o una imagen de origen:

<!--en:6bf88dcc-->
- **Igualación marginal $\neq$ alineación condicional:** Un generador de CIFAR-10 de 10 clases que produce imágenes realistas pero desplaza cada etiqueta cíclicamente: $q(x \mid c) = p(x \mid c + 1 \bmod 10)$.

<!--en:3611b1b4-->
- Como las $10$ clases tienen la misma distribución a priori $p(c) = \frac{1}{10}$, su distribución marginal $q(x) = \sum_c p(c)q(x \mid c) = p(x)$ coincide **perfectamente** con los datos ($\mathrm{JS}(p(x), q(x)) = 0$), aunque cada petición de clase devuelva el objeto equivocado.

<!--en:2cd9bbb1-->
- **Solución (Mirza y Osindero, 2014):** Proporcionar la condición $c$ **tanto** al generador $G(z, c)$ como al discriminador $D(x, c)$.

<!--en:bd9fbf4b-->
::: {.slide title="El juego minimax condicional sobre pares (x, c)"}

<!--en:9d5e7bff-->
[Formulación y crítico óptimo]{.kicker}

<!--en:5bccc0d5-->
- **Pares conjuntos reales frente a generados:** Comparar pares reales $(x, c) \sim p(x, c)$ con pares generados donde $c \sim p(c)$ se extrae de la distribución marginal real y $x' = G(z, c) \sim q(\cdot \mid c)$.

<!--en:403e39c7-->
- **Cancelación de la distribución a priori compartida $p(c)$:** La optimización puntual en $\mathcal{X} \times \mathcal{C}$ cancela $p(c)$ en el numerador y en el denominador, y recupera el logaritmo exacto de la razón de densidades por rebanadas.

<!--en:2e5f5ca0-->
::: {.slide title="Divergencia JS condicional esperada y clases poco frecuentes"}

<!--en:78372514-->
[Valor poblacional y desequilibrio de clases]{.kicker}

<!--en:f6117c1e-->
- **Juego independiente por rebanada de condición $c$:** Alcanza el mínimo global $-2\log 2$ si y solo si $q(\cdot \mid c) = p(\cdot \mid c)$ para todo $c$ con $p(c) > 0$ (lo que detecta de inmediato los desplazamientos cíclicos de etiquetas).

<!--en:31399d60-->
- **Riesgo de las clases poco frecuentes:** Como la rebanada $c$ se pondera por $p(c)$, una clase poco frecuente con $p(c) = 10^{-3}$ aporta como máximo $0.0014$ nats; esto motiva el muestreo de minilotes equilibrado por clases.

<!--en:85134e03-->
::: {.slide title="Tres mecanismos arquitectónicos de condicionamiento"}

<!--en:cbef823d-->
[Condicionamiento del generador y del crítico]{.kicker}

<!--en:7a360cf7-->
1. **Concatenación (Mirza y Osindero, 2014):** Transformar $c \mapsto e_c$ y concatenarlo con el vector latente $z$, o extenderlo mediante broadcasting sobre mapas de características espaciales (p. ej., $4 \times 4 \times d_e$).

<!--en:102e4b8e-->
2. **Modulación de características (normalización por lotes condicional / AdaIN / FiLM):** Aplicar una escala y un desplazamiento por canal dependientes de la condición, $a(c) \odot h + b(c)$, tras las convoluciones en todo el generador.

<!--en:d6aed7b0-->
3. **Cabezal discriminador de proyección (Miyato y Koyama, 2018):** Calcular el producto interno $e_c^\top \phi(x) + \psi_0(x)$ entre un embedding de clase $e_c$ y el vector de características $\phi(x)$ tras el pooling del crítico.

<!--en:f3f7d2da-->
::: {.slide title="Capa de modulación de características por canal"}

<!--en:c3a5cd44-->
[Inicialización identidad y gradientes dispersos]{.kicker}

<!--en:9f6973f1-->
`Modulate` almacena tablas de embeddings de escala $a(c)$ y desplazamiento $b(c)$ por clase inicializadas como la transformación identidad $a(c) = \mathbf{1}, b(c) = \mathbf{0}$. Como una consulta de embeddings solo retropropaga gradientes a las filas leídas en el minilote, un paso sobre la clase $3$ actualiza únicamente la fila $3$:

<!--en:d2f8e103-->
::: {.slide title="Derivación del cabezal de proyección mediante la regla de Bayes"}

<!--en:ce3837d9-->
[Descomposición de Miyato y Koyama]{.kicker}

<!--en:9f4a3cb5-->
- **Descomposición aditiva:** La regla de Bayes separa el logaritmo de la razón condicional en **alineación de clase** $\log(p(c \mid x)/q(c \mid x))$ más **realismo incondicional** $\log(p(x)/q(x))$.

<!--en:4ea7dc66-->
- **Cabezal de producto interno (Miyato y Koyama, 2018):** Modelar $p(c \mid x)$ y $q(c \mid x)$ como clasificadores softmax sobre las características del crítico $\phi(x)$ hace que el logaritmo de su razón sea lineal en $\phi(x)$ con embedding de clase $e_c = u_c - w_c$.

<!--en:0d6fb44b-->
::: {.slide title="Discriminador de proyección frente a clasificador auxiliar"}

<!--en:18c987fe-->
[¿Por qué no forzar una baja entropía de clase?]{.kicker}

<!--en:a9c3c324-->
- **Sesgo de reducción de entropía de AC-GAN (Odena et al., 2017):** Minimizar $H(q(\cdot \mid x'))$ penaliza al generador cuando sitúa muestras donde las clases reales se solapan ($H(p(\cdot \mid x)) > 0$) y colapsa la diversidad intraclase hacia prototipos canónicos exagerados.

<!--en:1e6c7fcd-->
- **Crítico de proyección insesgado:** Estima $\log(p(c \mid x)/q(c \mid x))$, que se anula en $q(\cdot \mid c) = p(\cdot \mid c)$ sin forzar a cero la entropía condicional.

<!--en:3c373d43-->
::: {.slide title="Implementación de CondGenerator y ProjectionCritic"}

<!--en:2dc21d1a-->
[Red troncal de 32×32 para CIFAR-10]{.kicker}

<!--en:79229161-->
::: {.slide title="Implementación de CondGenerator y ProjectionCritic (cont.)"}

<!--en:2dc21d1a-2-->
[Red troncal de 32×32 para CIFAR-10]{.kicker}

<!--en:0ddda4d5-->
Comprobación de formas: el generador lleva vectores latentes de dimensión 100 y etiquetas a imágenes RGB de $32 \times 32$, y el crítico devuelve una puntuación por imagen:

<!--en:085ecbfa-->
::: {.slide title="Emparejamiento relativista de la misma clase en CIFAR-10"}

<!--en:0dd06fbe-->
[Protocolo de entrenamiento e invariancia ante desplazamientos]{.kicker}

<!--en:bc23c4d9-->
Se entrenan `CondGenerator` y `ProjectionCritic` con $50{,}000$ imágenes de CIFAR-10 ($32 \times 32$) durante $15{,}000$ pasos mediante `train_r3gan` (tamaño del lote $128$, $\gamma = 0.5$), emparejando cada imagen real con una imagen generada de la **misma clase $c$**:

<!--en:2d66ed17-->
- **Pérdida por pares de la misma clase:** $-\mathbb{E}_{c}[\log \sigma(D(x, c) - D(x', c))]$ se estabiliza cerca de $0.52$ (por debajo de $\log 2 \approx 0.69$), mientras que la exactitud de ordenación de la misma clase fuera de muestra se sitúa en torno a $0.80$.

<!--en:a8e9e47a-->
- **Invariancia ante desplazamientos por clase:** Como las comparaciones se hacen solo dentro de cada clase $c$, desplazar $D(x, c) \mapsto D(x, c) + \zeta_c$ mediante una constante arbitraria $\zeta_c$ dependiente de la clase no altera la pérdida por pares.

<!--en:8ac61b3d-->
::: {.slide title="Muestras de CIFAR-10 condicionadas por clase"}

<!--en:251414b2-->
[Visualización de las 10 clases solicitadas]{.kicker}

<!--en:f92e0b4b-->
Generación de $9$ realizaciones latentes aleatorias para cada una de las $10$ clases solicitadas de CIFAR-10 con el generador EMA `ema_G`:

<!--en:e5968fe0-->
::: {.slide title="Tres ejes ortogonales de fallo en la evaluación"}

<!--en:f7ca5205-->
[Taxonomía de la evaluación]{.kicker}

<!--en:fa42de42-->
- **Eje 1: Clase incorrecta ($q(\cdot \mid c) = p(\cdot \mid c')$):** Un **clasificador árbitro** independiente lo detecta de inmediato, mientras que la FD marginal y $\mathrm{MMD}^2$ son completamente ciegas si la mezcla marginal coincide.

<!--en:b32225f8-->
- **Eje 2: Baja fidelidad de las muestras (desenfoque/artefactos):** Detectada por la **FD marginal** y la **precisión $K$-NN por clase**.

<!--en:8e3ffc59-->
- **Eje 3: Baja diversidad intraclase (colapso a prototipos):** La exactitud del árbitro y la precisión en realidad *recompensan* los prototipos canónicos; se necesita la **exhaustividad $K$-NN por clase** para detectar la omisión de modos dentro de la clase $c$.

<!--en:69c92dd6-->
::: {.slide title="Medición de la alineación de clase con una CNN árbitro" layout="tall-output"}

<!--en:5c465d26-->
[Eje 1: alineación con la condición]{.kicker}

<!--en:fcb77a4b-->
Se entrena el clasificador de CIFAR-10 de 3 bloques `FeatureCNN` (con volteos horizontales y desplazamientos de 4 píxeles) durante $15$ épocas como árbitro independiente ($78\%$ de exactitud de prueba) y se evalúa su exactitud en $500$ imágenes generadas por clase:

<!--en:a484acf4-->
- **Cercano a las fotografías reales:** La alineación media de clase en las $10$ clases es de **$0.72\text{--}0.74$**, apenas $4\text{--}6$ puntos porcentuales por debajo de la exactitud del árbitro en imágenes reales de prueba de CIFAR-10 ($0.78$).

<!--en:1c353cef-->
- Tanto en imágenes reales como generadas, *cat* ($0.51\text{--}0.58$) resulta la clase más difícil y *automobile/ship/truck* ($\ge 0.79$) las más fáciles.

<!--en:c71b18e0-->
::: {.slide title="Distancias marginales de características frente a la cota inferior real"}

<!--en:c9b0e3eb-->
[Eje 2: ajuste de la distribución marginal]{.kicker}

<!--en:9614ffd7-->
Al dividir las $10{,}000$ imágenes de prueba de CIFAR-10 en un conjunto de referencia de $5{,}000$ imágenes (`f_real`, $500$ por clase) y una cota inferior real de $5{,}000$ imágenes (`f_real2`, $500$ por clase), se evalúan las $5{,}000$ imágenes generadas en el espacio de características de 128 dimensiones del árbitro:

<!--en:1742ec37-->
- El conjunto generado obtiene $\mathrm{FD} \approx 1.6\text{--}2.0$ ($10\text{--}12\times$ la cota inferior real con muestra finita de $\approx 0.15$) y $\mathrm{MMD}^2 \approx 0.11$; una segunda realización aleatoria latente desplaza la FD en $< 0.1$. Menos del $1\%$ de las salidas sin recortar del generador cae fuera de $[-1, 1]$ antes del recorte.

<!--en:4d55e56d-->
::: {.slide title="Precisión y exhaustividad por clase en CIFAR-10"}

<!--en:b25ff3f4-->
[Eje 3: cobertura intraclase]{.kicker}

<!--en:c2033cd1-->
Calcular la precisión y la exhaustividad 3-NN **por separado dentro de cada clase $c$** frente a las $500$ imágenes reales de referencia de la clase $c$ separa el realismo de las muestras de la diversidad intraclase:

<!--en:934b30f2-->
- **Mayor precisión que la cota inferior real ($0.90$ frente a $0.85$):** Las características generadas se sitúan en el núcleo de alta densidad de cada clúster real de clase.

<!--en:c4c4d1ad-->
- **Menor exhaustividad ($0.58$ frente a $0.83$) y varianza intraclase un $20\%$ menor:** Aproximadamente el $42\%$ de las imágenes reales de prueba no tiene ningún vecino generado dentro de su bola 3-NN, lo que muestra que el generador se concentra cerca de los modos canónicos de clase en lugar de cubrir toda su diversidad.

<!--en:7edc716d-->
::: {.slide title="La trampa de los prototipos: la alineación premia el colapso"}

<!--en:5c23d9ff-->
[Referencia de prototipos de centroide]{.kicker}

<!--en:43892040-->
Para demostrar que una alta alineación del clasificador y una alta precisión pueden ocultar un colapso de diversidad, se construye una **referencia de prototipos** al seleccionar las $100$ imágenes de la cota inferior real por clase más cercanas al centroide de características de su clase:

<!--en:11111af9-->
**La paradoja de los prototipos:** Seleccionar solo las $100$ imágenes reales más canónicas por clase eleva la **alineación de clase** hasta $\approx 0.9$ (por encima de las imágenes reales aleatorias, con $\approx 0.8$) y la **precisión** hasta $\approx 0.97$, mientras reduce la **exhaustividad** de $\approx 0.85 \to \approx 0.37$ y multiplica por siete la **FD** ($0.43 \to \approx 3$). El *truco de truncamiento* de BigGAN aprovecha deliberadamente este compromiso al truncar $z \in [-\tau, \tau]$.

<!--en:ad79f5b3-->
::: {.slide title="Repaso de conceptos: críticos condicionales y métricas"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:3d0bf752-->
Comprobar la comprensión de las arquitecturas y la evaluación de las GAN condicionales:

<!--en:31ef847f-->
1. **Comparación de puntuaciones del crítico entre clases:** Tras entrenar una RpGAN con emparejamiento dentro de la misma clase en CIFAR-10, un crítico de proyección obtiene una puntuación media de $+4.2$ en gatos reales y de $-1.5$ en camiones reales. ¿Significa esto que el crítico considera los gatos más realistas que los camiones?

<!--en:4d23db7f-->
2. **Efecto del truncamiento latente ($\tau \downarrow$):** El truco de truncamiento de BigGAN muestrea cada coordenada latente de una normal estándar truncada a $[-\tau, \tau]$. Cuando $\tau$ disminuye desde $\infty$ hacia $0.5$, ¿en qué dirección cambian la alineación de clase, la precisión por clase, la exhaustividad por clase y la FD?

<!--en:557b98b6-->
**Respuestas:**

<!--en:bb8aa35a-->
1. **No.** Como el emparejamiento dentro de la misma clase solo evalúa diferencias $D(x, c) - D(x', c)$ dentro de la misma clase $c$, sumar un desplazamiento arbitrario por clase $\zeta_c$ deja la función objetivo inalterada. Las puntuaciones entre clases distintas no comparten escala.

<!--en:60d05002-->
2. Truncar $z$ atrae las muestras generadas hacia el centroide de alta densidad de cada clase, imitando la **referencia de prototipos más cercanos al centroide**: **la alineación de clase y la precisión aumentan**, mientras que **la exhaustividad por clase cae** y **la FD empeora (aumenta)**.

<!--en:11d1870d-->
::: {.slide title="Repaso de conceptos: críticos condicionales y métricas (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:48824d90-->
3. **Uso del crítico como clasificador a posteriori:** ¿Por qué un crítico condicional óptimo corregido por desplazamiento $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ debe caer a una exactitud de clasificación al azar ($1/10$) cuando el generador converge ($q(\cdot \mid c) \to p(\cdot \mid c)$)?

<!--en:23db34b8-->
**Respuesta:**

<!--en:4e490368-->
3. Por la regla de Bayes, $D^\star(x, c) - D^\star(x, c')$ $= \log \frac{p(c \mid x)}{p(c' \mid x)} - \log \frac{q(c \mid x)}{q(c' \mid x)}$. Cuando $q(\cdot \mid c) \to p(\cdot \mid c)$, la distribución a posteriori generada coincide con la verdadera y $D^\star(x, c) \to 0$ para toda clase $c$.

<!--en:1c6494ff-->
::: {.slide title="Resumen: GAN condicionales y evaluación"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:5f6d474b-->
| Componente / Métrica | Forma matemática | Invariante clave o punto ciego | Función práctica en GAN condicionales |

<!--en:ee7b7bc0-->
| **Juego condicional de pérdida logarítmica** | $\max_D V = \mathbb{E}_c[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$ | Crítico óptimo $D^\star(x, c) = \log \frac{p(x \mid c)}{q(x \mid c)}$ | Ajusta cada rebanada condicional $q(\cdot \mid c) = p(\cdot \mid c)$ |

<!--en:3c33657f-->
| **Capa de modulación de características** | $\mathrm{Modulate}(h, c) = a(c) \odot h + b(c)$ | Inic. $a = \mathbf{1}, b = \mathbf{0}$ (identidad); gradientes dispersos por fila | Inyecta clase/descripción/paso temporal en cada bloque del generador |

<!--en:807e8f79-->
| **Cabezal de proyección del crítico** | $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$, $\;e_c = u_c - w_c$ | Deducido de $\log\frac{p(c \mid x)}{q(c \mid x)} + \log\frac{p(x)}{q(x)}$ | Crítico condicional insesgado (evita el sesgo de entropía de AC-GAN) |

<!--en:f0a4cc2e-->
| **Emparejamiento RpGAN de la misma clase** | $-\mathbb{E}_c[\log\sigma(D(x, c) - D(x', c))]$ | Invariante ante desplazamientos por clase $D(x, c) + \zeta_c$ | Supervisar la exactitud por pares intraclase de prueba $\hat{P}(D(x,c) > D(x',c))$ |

<!--en:de48a264-->
| **Alineación del árbitro y precisión** | $\hat{P}(\text{referee}(G(z, c)) = c)$ y cobertura de bolas reales 3-NN | Ciegas al colapso intraclase (premian prototipos) | Miden el respeto a la clase y el realismo por muestra |

<!--en:8f74ecf3-->
| **Exhaustividad 3-NN por clase y FD** | Fracción del conjunto de prueba real de clase $c$ en bolas generadas | Sensibles al tamaño $n$ del conjunto de muestras | Detectan la omisión de modos intraclase y el colapso a prototipos |
