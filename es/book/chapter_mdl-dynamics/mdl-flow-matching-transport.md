<!--en:472a0b2c-->
# Flow matching y transporte óptimo

<!--en:45ee1652-->
Los muestreadores de la sección anterior invocan el score una vez por paso:
mil veces en la cadena inversa y unas cuantas decenas en sus avances
deterministas. Necesitan tantos pasos porque las trayectorias del ruido a los
datos se curvan, y un solucionador solo puede seguir una trayectoria curva en
tramos cortos. Nadie diseñó esas trayectorias; vinieron impuestas por el
proceso de adición de ruido. ¿Podríamos elegir nosotros mismos la trayectoria
del ruido a los datos y escoger una que permita al solucionador dar pasos
largos?

<!--en:d3cf585e-->
Imaginemos dos puntos de datos en $-2$ y $+2$, y una nube de ruido gaussiano
que debe terminar sobre ellos. Si cada partícula se moviera en línea recta a
velocidad constante hacia su propio punto, un solo paso de Euler de longitud
uno la llevaría allí con exactitud. Sin embargo, un campo de velocidades es
una única función de la posición y del tiempo. Las partículas que se dirigen a
puntos distintos pasan por el mismo lugar, y el campo allí solo puede apuntar
en una dirección.

<!--en:666805ff-->
El flow matching :cite:`Lipman.Chen.BenHamu.ea.2022` y el rectified flow
:cite:`Liu.Gong.Liu.2022` sí eligen la trayectoria: la prescriben de antemano
y aprenden únicamente la velocidad que desplaza la masa a lo largo de ella.
Qué trayectorias resultan más económicas es una pregunta mucho más antigua: el
problema del *transporte óptimo*. Gaspard Monge lo planteó en 1781 al
preguntarse cómo trasladar un montón de tierra a un hoyo, y bajo la distancia
al cuadrado el movimiento más económico resulta ser justo el que acabamos de
desear: cada partícula en línea recta a velocidad constante
:cite:`McCann.1997,Benamou.Brenier.2000`.

<!--en:dbeef422-->
Una sola regresión entrena la velocidad de cualquier trayectoria construida a
partir de piezas sencillas, ya que esa velocidad es un promedio sobre las
partículas y el método de mínimos cuadrados aprende promedios
(:numref:`sec_mdl-flow-matching`). Aun con piezas rectas, el flujo resulta
curvo. Reemparejar el ruido con los datos lo endereza
(:numref:`sec_mdl-rectified-flow`), y el transporte óptimo indica hacia qué
apunta ese reemparejamiento (:numref:`sec_mdl-ot-connection`). Dos partes
pueden quedar para una segunda lectura: las conversiones entre score, ruido y
velocidad que siguen a la definición de la trayectoria gaussiana en la
:numref:`sec_mdl-score-velocity-dictionary`, y la comparación de solucionadores
de la :numref:`sec_mdl-sampling-learned-dynamics`.

<!--en:bbd7cd40-->
::: {.callout-important title="Un solo reloj"}

<!--en:ea79e332-->
El tiempo transcurre igual que en la sección anterior, desde los datos en
$t = 0$ hasta el ruido, ahora en $t = 1$. Esto vale tanto para los scores como
para las velocidades: el entrenamiento añade ruido a los datos hacia adelante
en el tiempo, y todo muestreador integra desde $t = 1$ hasta $t = 0$.

<!--en:6040110b-->
Los artículos sobre flow matching citados en esta sección, así como su código,
hacen correr el tiempo en sentido inverso, del ruido en $0$ a los datos en $1$
(:numref:`fig_mdl-dyn-time-conventions`). Para comparar una fórmula con las
suyas, basta con poner $1 - t$ en lugar de su $t$, leer su ruido
$\mathbf{x}_0$ como nuestro $\boldsymbol{\epsilon}$ y sus datos
$\mathbf{x}_1$ como nuestros $\mathbf{x}_0$, e invertir el signo de todas las
velocidades.

<!--en:dda09edd-->
![Un solo reloj y el reloj de los artículos. Este libro (arriba) sitúa los datos en $t = 0$ y el ruido en $t = 1$, añade ruido a los datos hacia adelante en el tiempo y muestrea integrando un score o una velocidad de $1$ a $0$. Los artículos de flow matching (abajo) sitúan el ruido en $0$ y los datos en $1$, y muestrean hacia adelante. Las densidades en los extremos son las mismas; la sustitución $t \mapsto 1 - t$ convierte un reloj en el otro e invierte el signo de todas las velocidades.](../img/mdl-dyn-time-conventions.svg)

<!--en:8ded8d2d-->
Los datos son $\mathbf{x}_0 \sim p_0$, y $p_t$ es una trayectoria de
densidades desde $p_0$ hasta el ruido
$p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$. Una muestra del extremo del ruido
recibe dos nombres: $\boldsymbol{\epsilon}$ cuando se trata de ruido
gaussiano, como en la sección anterior, y $\mathbf{x}_1$ en los enunciados
sobre emparejamientos, que valen para cualesquiera dos leyes en los extremos.

<!--en:88d3a2a1-->
## Flow matching

<!--en:151e5647-->
### Trayectorias de distribuciones de probabilidad y campos de velocidades

<!--en:3446f349-->
La difusión obtenía su trayectoria de un proceso de adición de ruido y luego
debía aprender el score para ejecutarlo hacia atrás. Aquí elegimos nosotros la
trayectoria. Una **trayectoria de distribuciones de probabilidad** es una
familia de densidades $(p_t)_{t \in [0, 1]}$ donde $p_0$ corresponde a los
datos y $p_1$ al ruido. Un campo de velocidades $\mathbf{u}_t$ *realiza* la
trayectoria si el par satisface la ecuación de continuidad de la
:numref:`sec_mdl-continuity-equation`, que expresa que una densidad desplazada
por un campo de velocidades varía según el flujo neto entrante de masa,

<!--en:3c8c5ff5-->
Entonces, para un campo lipschitziano, integrar
$\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x})$ desde una muestra de $p_1$ en
$t = 1$ hasta $t = 0$ produce una muestra de $p_t$ en cada instante y una
muestra de los datos en $t = 0$. Observemos el sentido: el campo apunta en la
dirección de la adición de ruido, de los datos hacia el ruido, y el
muestreador avanza en sentido contrario. Si una red
$\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ aproxima $\mathbf{u}_t$, la
generación consiste en resolver una ODE a partir del ruido. Un modelo así es
un flujo normalizante continuo
(:numref:`sec_mdl-continuous-normalizing-flows`) ejecutado hacia atrás en el
tiempo: su aplicación de flujo de $t = 1$ a $t = 0$ es el generador. El flow
matching lo entrena sin resolver la ODE ni una sola vez. La función objetivo
natural es la **pérdida de flow matching**

<!--en:0aaf1a93-->
Se trata del error cuadrático medio de la red frente a la velocidad verdadera,
promediado en el tiempo y sobre la nube. Tal como está no sirve de nada,
porque la regresión toma como objetivo un campo que no podemos evaluar:
$\mathbf{u}_t$ depende de toda la distribución de datos.

<!--en:2b033149-->
Construimos, por tanto, la trayectoria a partir de piezas que sí podemos
escribir. Sea $\mathbf{z}$ una variable de condicionamiento, extraída de una
ley $q$, que representa un punto de datos o bien un par formado por un punto
de ruido y un punto de datos. Para cada valor de $\mathbf{z}$, elegimos un
pequeño cúmulo móvil $p_t(\mathbf{x} \mid \mathbf{z})$ que se sitúa sobre el
punto de datos en $t = 0$ y termina en el ruido en $t = 1$: repartido por todo
el ruido si $\mathbf{z}$ es un punto de datos, o concentrado en su propio
punto de ruido si $\mathbf{z}$ es un par. Cada cúmulo lleva asociada una
velocidad $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ que conocemos en forma
cerrada. La trayectoria es la mezcla de los cúmulos,
$p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}$,
y escribimos $\mathbf{x}_t$ para una partícula de esa mezcla: extraemos
$\mathbf{z}$ de $q$ y luego un punto de su cúmulo en el instante $t$. ¿Qué
velocidad mueve la mezcla? Todo lo que sigue en esta sección descansa en la
respuesta.

<!--en:6a93b6e6-->
**Proposición (la velocidad marginal es una media a posteriori).** *Supongamos
que para cada $\mathbf{z}$ la densidad $p_t(\cdot \mid \mathbf{z})$ es
positiva y continuamente diferenciable en $(\mathbf{x}, t)$, que satisface la
ecuación de continuidad
$\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right)$
con una velocidad continuamente diferenciable y que las integrales siguientes
se pueden derivar bajo el signo integral. Definimos en $\{p_t > 0\}$ la*
**velocidad marginal**

<!--en:61b78b70-->
*Entonces $(p_t, \mathbf{u}_t)$ satisface la ecuación de continuidad.*

<!--en:8201c7b6-->
La velocidad de la nube en $\mathbf{x}$ es el promedio de las velocidades de
los cúmulos que podrían haber colocado una partícula en $\mathbf{x}$,
ponderado cada uno según la probabilidad de haberlo hecho.

<!--en:dd59372e-->
**Demostración.** Derivamos la mezcla bajo el signo integral, sustituimos la
ecuación de continuidad condicional y sacamos la divergencia fuera de la
integral:

<!--en:3d01c677-->
En el último paso multiplicamos y dividimos por $p_t(\mathbf{x})$ y
reconocemos la :eqref:`eq_mdl-marginal-velocity`. $\blacksquare$

<!--en:56b07787-->
Donde solo pasa un cúmulo, la velocidad marginal coincide con la velocidad de
ese cúmulo. Donde pasan varios, es su promedio, y ese promediado es lo que
curvará el flujo.

<!--en:f1bbddbd-->
### El teorema de flow matching condicional

<!--en:2e0b99fc-->
El objetivo de la :eqref:`eq_mdl-fm-loss` es la media a posteriori
(:eqref:`eq_mdl-marginal-velocity`) de una cantidad que podemos calcular para
cada muestra. Por el lema de regresión
(:numref:`sec_mdl-denoising-score-matching`), ajustar por mínimos cuadrados
frente a un objetivo por muestra estima su media condicional. Podemos, por
tanto, hacer la regresión sobre la cantidad por muestra, que es precisamente
lo que hace la pérdida de **flow matching condicional** (CFM):

<!--en:63905023-->
Solo necesita una muestra de $(t, \mathbf{z}, \mathbf{x})$ y la velocidad
condicional en forma cerrada.

<!--en:49e2a7bf-->
**Teorema (el CFM entrena el campo marginal).** *Sea $\mathbf{u}_t$ la
velocidad marginal (:eqref:`eq_mdl-marginal-velocity`) y supongamos que
$\mathbb{E}\|\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\|^2 < \infty$. Entonces*

<!--en:7d3f7fea-->
*donde $C$ es independiente de $\boldsymbol{\theta}$. En particular, ambas
funciones objetivo tienen los mismos gradientes y los mismos minimizadores*
:cite:`Lipman.Chen.BenHamu.ea.2022,Tong.Fatras.Malkin.ea.2023`.

<!--en:9d114d28-->
**Demostración.** Aplicamos el lema de regresión con $X = (\mathbf{x}, t)$,
donde $\mathbf{x} \sim p_t(\cdot \mid \mathbf{z})$, e
$Y = \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$, que es de cuadrado integrable
por hipótesis. La ley de $X$ viene dada por $t \sim \mathcal{U}[0,1]$ y
$\mathbf{x} \sim p_t$, y la media condicional de $Y$ dado $X$ es la velocidad
marginal, según su definición (:eqref:`eq_mdl-marginal-velocity`). El lema
descompone $\mathcal{L}_{\mathrm{CFM}}$ en
$\mathbb{E}\| \mathbf{u}_{\boldsymbol{\theta}}(X) - \mathbf{u}_t(\mathbf{x}) \|^2 = \mathcal{L}_{\mathrm{FM}}$
y $C = \mathbb{E}\| Y - \mathbf{u}_t(\mathbf{x}) \|^2$, que no depende de
$\boldsymbol{\theta}$. $\blacksquare$

<!--en:b944b624-->
La demostración ocupa una sola línea porque el lema hace todo el trabajo, y el
teorema no exige ninguna hipótesis sobre la trayectoria más allá de un
objetivo de cuadrado integrable. Solo afirma que la regresión tiene el
minimizador correcto; que ese minimizador lleve $p_1$ a $p_0$ al integrarlo
desde $t = 1$ hasta $t = 0$ es lo que garantiza la proposición anterior. La
constante $C$ es la varianza condicional del objetivo. Mide cuánto discrepan
las velocidades por muestra que pasan por un mismo punto, de modo que la
pérdida CFM de un campo perfecto vale $C$, no cero. Llamamos a $C$ el *suelo*
(en inglés, floor) de la pérdida. El denoising score matching tiene la misma
estructura, con el score del núcleo de adición de ruido como cantidad por
muestra y el score marginal como su media a posteriori.

<!--en:ab65d449-->
En esta pérdida no interviene ningún solucionador y no se integra ninguna
trayectoria durante el entrenamiento. El modelo de la
:numref:`sec_mdl-neural-odes`, entrenado a través de diez pasos de Euler,
alcanzaba sus objetivos con diez pasos y los fallaba cuando se integraba con
mayor finura: había ajustado un programa de diez pasos. Lo que ajusta esta
regresión es un campo, y el número de pasos se elige después.

<!--en:fdbff87d-->
### Score, ruido y velocidad

<!--en:e34501f4-->
La proposición de la velocidad marginal exige cúmulos con velocidades
conocidas, y hasta ahora no hemos nombrado ninguno. La primera familia ya la
tenemos. Las trayectorias gaussianas de la sección anterior son trayectorias
de distribuciones de probabilidad de este tipo, y en ellas la velocidad no es
un objeto nuevo. Supongamos que se ha entrenado una red para predecir el
ruido, como ocurre en los modelos de difusión. ¿Hace falta una segunda
ejecución de entrenamiento para obtener una velocidad? No. El score, el ruido,
el punto limpio y la velocidad son funciones afines de una misma media a
posteriori, de modo que una red que ha aprendido el ruido ha aprendido los
otros tres.

<!--en:bfb0f5b5-->
Condicionemos en un punto de datos, $\mathbf{z} = \mathbf{x}_0$, y tomemos la
trayectoria

<!--en:ab90d30d-->
con coeficientes suaves $(\alpha_t, \sigma_t)$, $(\alpha_0, \sigma_0) = (1, 0)$
y $(\alpha_1, \sigma_1) = (0, 1)$. El cúmulo alrededor de
$\alpha_t \mathbf{x}_0$ tiene anchura $\sigma_t$: en $t = 0$ es el punto de
datos y en $t = 1$ es el ruido. Se trata del núcleo de adición de ruido de la
sección anterior, con el extremo del ruido situado en $t = 1$.

<!--en:0e8b071d-->
Empecemos por el caso más sencillo: datos gaussianos
$x_0 \sim \mathcal{N}(0, s_0^2)$ en una dimensión sobre la trayectoria coseno
$\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$. La
marginal es $\mathcal{N}(0, s_t^2)$ con
$s_t^2 = \alpha_t^2 s_0^2 + \sigma_t^2$, el score es $-x/s_t^2$ y la velocidad
es $u_t(x) = (\dot{s}_t/s_t)\, x$: una nube gaussiana solo se estira o se
contrae (ejercicio :exref:`ex_mdl-flow-matching-transport-kinetic-energy`).
Con $s_0 = 2$ en $t = \tfrac12$ obtenemos $s_t^2 = 2.5$, y una partícula en
$x$ tiene velocidad $-0.94\, x$. El campo apunta hacia adentro porque la
adición de ruido contrae esta nube, de anchura $2$ en $t = 0$ a anchura $1$ en
$t = 1$. El muestreador avanza en sentido contrario y vuelve a estirarla hasta
una anchura de $2$. Con $s_0 = 1$, cada $p_t$ es la gaussiana estándar y la
nube nunca se mueve: $u \equiv 0$.

<!--en:794b3b72-->
**Proposición (identidad score-velocidad).** *Para la trayectoria gaussiana
(:eqref:`eq_mdl-gaussian-path`), en cualquier $t$ con $\alpha_t, \sigma_t > 0$ y
sobre $\{p_t > 0\}$, la velocidad marginal es una función afín del score
marginal:*

<!--en:0c7fccc5-->
La velocidad es un múltiplo de la posición más un múltiplo del score, y la
programación por sí sola fija ambos múltiplos. Los datos intervienen solo a
través del score. El paréntesis que multiplica al score equivale a
$\sigma_t^2\, \frac{d}{dt} \log(\sigma_t/\alpha_t)$, que es positivo siempre
que la relación entre ruido y señal sea creciente, como ocurre en todas las
trayectorias que empleamos. Entonces podemos despejar el score de la
identidad, de modo que cada campo determina al otro.

<!--en:280ae437-->
**Demostración.** Mostramos que ambos miembros son afines en una misma media a
posteriori,
$\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$.
Al derivar la trayectoria obtenemos la velocidad condicional
$\dot{\mathbf{x}}_t = \dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \boldsymbol{\epsilon}$,
con $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$.
Al tomar la media a posteriori como en la :eqref:`eq_mdl-marginal-velocity`,

<!--en:060c3062-->
El score marginal es la media a posteriori de los scores de los núcleos, lo
que constituye la fórmula de Tweedie de la sección anterior. El núcleo
$\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ tiene score
$(\alpha_t \mathbf{x}_0 - \mathbf{x})/\sigma_t^2$, de modo que

<!--en:3e784aba-->
Al sustituir este $\hat{\mathbf{x}}_0$ en la velocidad y agrupar los términos
en $\mathbf{x}$ y $\nabla \log p_t$ se obtiene la
:eqref:`eq_mdl-score-velocity`. $\blacksquare$

<!--en:a3a0f932-->
Conviene escribir explícitamente dos casos particulares. En una trayectoria
con preservación de varianza, $\alpha_t^2 + \sigma_t^2 = 1$, por lo que
$\sigma_t \dot{\sigma}_t = -\alpha_t \dot{\alpha}_t$ y el coeficiente del score
se reduce a $\dot{\alpha}_t/\alpha_t$:
$\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$.
Para la SDE con preservación de varianza de la sección anterior,
$\alpha_t = \exp\big(-\tfrac12 \int_0^t \beta(s)\, ds\big)$, de modo que
$\dot{\alpha}_t/\alpha_t = -\tfrac12 \beta(t)$ y la velocidad es
$-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$. Esta
es la velocidad de flujo de probabilidad
$\mathbf{f} - \tfrac12 g^2 \nabla \log p_t$
(:numref:`sec_mdl-continuity-equation`) con
$\mathbf{f} = -\tfrac12 \beta\, \mathbf{x}$ y $g^2 = \beta$. En esta
trayectoria, la velocidad del flow matching y la ecuación diferencial ordinaria
de flujo de probabilidad son el mismo campo sobre el mismo reloj. La
trayectoria coseno del ejemplo gaussiano también preserva la varianza, de modo
que podemos comprobar la fórmula en ella: $\nabla \log p_t = -x/s_t^2$ da
$\frac{\dot\alpha_t}{\alpha_t}(1 - 1/s_t^2)\, x = \alpha_t \dot{\alpha}_t (s_0^2 - 1)\, x / s_t^2$,
precisamente la tasa de estiramiento $\dot{s}_t/s_t$ hallada antes.

<!--en:e8848e47-->
En la trayectoria recta $\alpha_t = 1 - t$, $\sigma_t = t$, que emplea el
resto de la sección, la identidad adopta la forma
$\mathbf{u}_t(\mathbf{x}) = -\big(\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})\big)/(1 - t)$.

<!--en:20278f14-->
La misma media a posteriori subyace a los objetivos con los que se entrenan
las redes en la práctica (:numref:`tab_mdl-score-noise-velocity`).

<!--en:12301ce5-->
:Objetivos de la red en una trayectoria gaussiana. Cada fila indica la cantidad que predice la red, la media a posteriori que estima y su conversión a partir del score. El nombre predicción $\mathbf{v}$ proviene de la bibliografía; en la trayectoria coseno su objetivo $\alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ es $2/\pi$ veces el objetivo de velocidad.

<!--en:ebe37e77-->
| La red predice | Media a posteriori | A partir del score $\mathbf{s} = \nabla \log p_t$ |

<!--en:bfe51d11-->
| score $\mathbf{s}_{\boldsymbol{\theta}}$ | $\nabla \log p_t(\mathbf{x})$ | $\mathbf{s}$ |

<!--en:e69a4837-->
| ruido $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t = \mathbf{x}]$ | $-\sigma_t\, \mathbf{s}$ |

<!--en:d7f1b1bc-->
| punto limpio $\hat{\mathbf{x}}_0$ | $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma_t^2\, \mathbf{s})/\alpha_t$ |

<!--en:12bf8309-->
| velocidad $\mathbf{u}_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t = \mathbf{x}]$ | la identidad (:eqref:`eq_mdl-score-velocity`) |

<!--en:eabd397e-->
| predicción $\mathbf{v}$ $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $-\tfrac{\sigma_t}{\alpha_t}\, \mathbf{x} - \sigma_t\, \tfrac{\alpha_t^2 + \sigma_t^2}{\alpha_t}\, \mathbf{s}$ |

<!--en:213e5aa6-->
Cada fila es una función afín, dependiente de $t$, de la misma media a
posteriori, de modo que una red entrenada sobre cualquiera de ellas define
todas las demás. Qué fila resulta más fácil de aprender es una cuestión
aparte, relacionada con la varianza de los objetivos de entrenamiento en los
dos extremos de la trayectoria (ejercicio
:exref:`ex_mdl-flow-matching-transport-target-conditioning`). Por tanto, un
predictor de ruido es también un campo de velocidades: los muestreadores de
esta sección se le aplican tras la conversión de la
:numref:`tab_mdl-score-noise-velocity`.

<!--en:5fa852f0-->
### Ejemplo: dos puntos en una dimensión

<!--en:ad7ffbae-->
Antes de elegir entre trayectorias, desarrollamos un caso hasta el final. Para
el conjunto de datos de dos puntos del comienzo, todos los objetos vistos
hasta aquí admiten una forma cerrada, y esa forma cerrada muestra el fallo que
la :numref:`sec_mdl-rectified-flow` corrige. Los datos son $x_0 = \pm a$ con
probabilidad $\tfrac12$ cada uno, con $a = 2$: los dos modos de la mezcla
recurrente del capítulo una vez eliminada su anchura. El ruido es
$\epsilon \sim \mathcal{N}(0, 1)$, extraído de forma independiente de $x_0$.
Tomamos la trayectoria gaussiana con $\alpha_t = 1 - t$ y $\sigma_t = t$, que
une cada punto de datos con su punto de ruido mediante una línea recta a
velocidad constante: $x_t = (1 - t)\, x_0 + t\, \epsilon$, con velocidad
$\dot{x}_t = \epsilon - x_0$.

<!--en:a7bf46bd-->
Tomemos el punto de datos como variable de condicionamiento,
$\mathbf{z} = x_0$. Dado $x_0$, la posición $x_t$ sigue la distribución
$\mathcal{N}((1 - t)\, x_0, t^2)$, una densidad positiva para $t > 0$, por lo
que se aplica la proposición de la velocidad marginal. Al eliminar
$\epsilon = (x - (1 - t)\, x_0)/t$, expresamos la velocidad en función de la
posición actual: $u_t(x \mid x_0) = (x - x_0)/t$. Recorrida hacia atrás en el
tiempo, la partícula se dirige a su punto de datos a la velocidad exacta para
llegar en $t = 0$.

<!--en:45fa611d-->
Para promediar esta velocidad necesitamos la distribución a posteriori de $x_0$
en un punto $x$. La razón de probabilidades a posteriori de $+a$ frente a $-a$
en $x$ es el cociente de las dos densidades gaussianas. En el exponente se
cancelan los términos $x^2$ y $(1 - t)^2 a^2$ y solo sobrevive el término
cruzado, por lo que la razón vale $\exp\big(2 (1 - t)\, a x / t^2\big)$ y la
media a posteriori es
$\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big((1 - t)\, a x / t^2\big)$. La
velocidad marginal es, por tanto,

<!--en:5107564b-->
Recorrida hacia atrás en el tiempo, la nube en $x$ se dirige al promedio de
los dos objetivos, ponderados según cuán plausible resulta cada uno desde $x$,
a la velocidad necesaria para llegar a tiempo. En $(t, x) = (0.5, 0.5)$ la
velocidad es $-2.86$; en $(0.7, -1)$ es $0.97$. De la
:eqref:`eq_mdl-two-point-velocity` se leen tres propiedades, y la
:numref:`fig_mdl-dyn-two-point-flow` representa las dos primeras.

<!--en:185924fb-->
* **En $t = 1$ el campo es $u_1(x) = x$.** La muestra de ruido no aporta
  información alguna sobre su objetivo, por lo que la media a posteriori es la
  media de los datos, $0$. Un paso de Euler de $t = 1$ a $t = 0$,
  $x \mapsto x - u_1(x)$, envía *todas* las muestras a $0$. Esto vale para
  cualesquiera datos bajo emparejamiento independiente:
  $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$,
  de modo que un paso del campo exacto cae en la media de los datos.

<!--en:c34cdaf6-->
* **El origen primero atrae y después repele.** Al disminuir $t$, el
  muestreador avanza en contra de $u_t$, por lo que una pendiente positiva en
  el origen atrae las partículas hacia él y una pendiente negativa las aleja.
  La pendiente es $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$: vale
  $+0.56$ en $t = 0.9$, se anula en $t^* = 2\sqrt{2} - 2 \approx 0.83$ (la raíz
  de $(1 - t)\, a^2 = t^2$), vale $-0.31$ en $t = 0.8$ y $-14$ en $t = 0.5$.
  Las partículas cercanas a $0$ derivan hacia $0$ hasta que $t$ desciende a
  $t^*$ y solo parten hacia un modo más adelante, por lo que el flujo elige el
  modo tarde. Lejos del origen, la función $\tanh$ se satura y
  $u_t \approx (x \mp a)/t$, es decir, la propia velocidad condicional.

<!--en:a517602b-->
* **El suelo se acumula cerca del ruido.** El objetivo $\epsilon - x_0$ tiene
  media de los cuadrados $a^2 + 1 = 5$. De ese total,
  $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2 \approx 2.0$
  corresponde al suelo, con
  $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$,
  y los $3.0$ restantes son la media de los cuadrados de la velocidad
  marginal. Casi todo $C$ proviene de $t > 0.5$, donde los dos cúmulos se
  solapan y una posición no indica hacia qué punto se dirige su partícula. Por
  debajo de $t = 0.4$ sí lo indica, y allí solo se acumula aproximadamente una
  milésima del suelo, aunque la velocidad condicional $(x - x_0)/t$ crezca sin
  cota (ejercicio :exref:`ex_mdl-flow-matching-transport-late-decisions`).

<!--en:36cab35f-->
![Dos puntos de datos en $\pm 2$ y ruido gaussiano estándar con emparejamiento independiente; el muestreo discurre desde el ruido en $t=1$ (derecha) hasta los datos en $t=0$ (izquierda). (a) Trayectorias del flujo marginal exacto sobre las bandas de una desviación estándar de los dos cúmulos condicionales: hasta que $t$ desciende a $t^*=0.83$ todas las trayectorias se mueven hacia $0$, y las que parten cerca de $0$ se dirigen hacia un modo solo por debajo de $t\approx 0.6$. (b) La velocidad $u_t(x)$ es $x$ en $t=1$, su pendiente en el origen se vuelve negativa y pronunciada conforme disminuye $t$, y lejos del origen tiende a $(x\mp 2)/t$.](../img/mdl-dyn-two-point-flow.svg)

<!--en:5ca1050f-->
La celda calcula la pendiente en el origen mediante una diferencia finita en
los tres instantes de la segunda propiedad. A continuación pone a prueba la
primera propiedad y explora qué efecto tendría usar más pasos. Integra el
campo exacto desde $t = 1$ hasta $t = 0$ con $1$, $2$, $4$ y $8$ pasos de
Euler iguales, partiendo de toda la ley del ruido, e imprime qué fracción de
la masa cae a menos de $0.1$ de un punto de datos junto con la media de $|x|$
al final. La ley del ruido se representa como una cuadrícula fina de puntos de
partida ponderados por la densidad gaussiana, de modo que nada en la salida es
aleatorio.

<!--en:58c770fb-->
Las pendientes coinciden con las de la fórmula. Tras un paso de Euler, ninguna
masa queda cerca de un punto de datos y la media de $|x|$ es $0$: todas las
muestras se concentran en la media de los datos. Así, el deseo del comienzo
fracasa en su primera prueba. Cada trayectoria condicional es recta, pero el
flujo marginal es curvo, y ese único paso largo que esperábamos dar colapsa
todas las muestras sobre la media.

<!--en:dce1163b-->
Aumentar el número de pasos repara el problema con rapidez. Con dos pasos, algo
más de un tercio de la masa llega a un punto de datos; con cuatro, toda salvo
alrededor de un uno por ciento; y con ocho, prácticamente toda. Bastan tan
pocos porque el último paso de cualquier cuadrícula aterriza en la media a
posteriori $a \tanh(\cdot)$, que vale $\pm a$ allí donde los pasos previos han
alejado suficientemente la partícula del origen (ejercicio
:exref:`ex_mdl-flow-matching-transport-late-decisions`). Pero precisamente
queríamos ahorrar pasos. Cómo emparejar el ruido con los datos para que el
flujo resulte recto y baste un solo paso es el tema de la
:numref:`sec_mdl-rectified-flow`.

<!--en:ff5472b8-->
## Rectified flow

<!--en:f7239a13-->
### Trayectorias rectas y sus cruces

<!--en:952d2453-->
El ejemplo de los dos puntos utilizó trayectorias condicionales rectas. En $d$
dimensiones, la misma construcción empareja una muestra de datos $\mathbf{x}_0$
con una muestra de ruido $\boldsymbol{\epsilon}$, extraídas de forma
independiente, y las une mediante una recta recorrida a velocidad constante:

<!--en:da05c4ed-->
La velocidad condicional no depende de $t$, y la pérdida CFM de la
:eqref:`eq_mdl-cfm-loss` se convierte en la función objetivo de **rectified
flow** :cite:`Liu.Gong.Liu.2022,Lipman.Chen.BenHamu.ea.2022`

<!--en:b2c0e0bd-->
El entrenamiento extrae datos y ruido, interpola entre ambos y ajusta una
regresión sobre su diferencia. Ese es todo el algoritmo. Su nombre mira hacia
adelante: *rectified* («rectificado») significa enderezado, y recto es
precisamente como queda el flujo una vez reparado el emparejamiento. El flujo de
pares independientes, como acabamos de ver, no lo es.

<!--en:48140606-->
Queda un punto técnico por resolver. Con ruido gaussiano podríamos condicionar
solo en $\mathbf{x}_0$, como en el ejemplo de los dos puntos, y se aplicaría la
proposición de la velocidad marginal. Condicionar en el par es lo que permite
cambiar el emparejamiento más adelante, pero dado el par, un punto que se
desliza a lo largo de una recta no tiene densidad, de modo que la proposición no
se aplica tal como está enunciada. Su conclusión sigue siendo válida mediante el
mismo cálculo aplicado a la esperanza $\mathbb{E}\,\varphi(\mathbf{x}_t)$ de una
función de prueba suave $\varphi$ (ejercicio
:exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:1d8565b0-->
¿Por qué se curva el flujo? Dos segmentos que se cruzan en $(\mathbf{x}, t)$
aportan dos direcciones distintas a la media a posteriori de la
:eqref:`eq_mdl-marginal-velocity` (véase la :numref:`fig_mdl-dyn-fm-paths`). Una
función tiene un único valor en cada punto, así que el campo las promedia. Una
ODE cuyo campo es lipschitziano en $\mathbf{x}$ tiene exactamente una
trayectoria por cada punto (:numref:`sec_mdl-ode-existence-uniqueness`), por lo
que dos trayectorias del flujo aprendido nunca pueden encontrarse. Donde los
segmentos se cruzan, las trayectorias, en lugar de encontrarse, se desvían una
de otra.

<!--en:5b6d87aa-->
![Tres pares de datos y ruido en una dimensión unidos por segmentos rectos (líneas discontinuas), dos de los cuales se cruzan (×). Donde los segmentos se cruzan, la velocidad marginal promedia sus direcciones, de modo que las trayectorias de su flujo (líneas continuas), recorridas desde el ruido en $t = 1$ hasta los datos en $t = 0$, se curvan y nunca se encuentran. Cada trayectoria termina en un punto de datos distinto al de su propio segmento, y las trayectorias llegan en el mismo orden en que partieron.](../img/mdl-dyn-fm-paths.svg)

<!--en:2ec1e4c0-->
El objetivo es un campo cuyas trayectorias sean rectas recorridas a velocidad
constante. Un campo así es constante a lo largo de cada trayectoria, por lo que
un solo paso de Euler de cualquier longitud resulta exacto. El emparejamiento
independiente está lejos de este límite. La pérdida se minimiza con el campo
adecuado y los tramos son tan rectos como pueden serlo, así que lo único que
queda por cambiar es qué punto de ruido se une con qué punto de datos.

<!--en:2cca61cc-->
### Ejemplo: dos lunas

<!--en:d38f3796-->
Los dos puntos tenían una fórmula, y esa fórmula indicaba que un solo paso
falla. ¿Cuántos pasos necesita una red entrenada con datos que carecen de
fórmula? Tomamos el conjunto de dos lunas, dos medias lunas entrelazadas en el
plano, entrenamos una red pequeña con ellas y contamos. Para contar necesitamos
una puntuación para las muestras, y usamos la **distancia de energía al
cuadrado** :cite:`Szekely.Rizzo.2013` entre distribuciones $P$ y $Q$ con primeros
momentos finitos,

<!--en:dbff5550-->
donde $X, X' \sim P$ y $Y, Y' \sim Q$ son independientes. Compara la distancia
media entre un punto de $P$ y un punto de $Q$ con las distancias medias dentro
de cada distribución. Székely y Rizzo llaman a esta expresión misma distancia de
energía; aquí la llamamos al cuadrado porque su raíz cuadrada es la métrica. Se
trata de una MMD al cuadrado (:numref:`sec_mdl-ipm-mmd`), y es cero solo si
$P = Q$. La estimamos a partir de dos muestras mediante el estadístico U
insesgado, y toda puntuación que se cita a continuación corresponde a esta
distancia al cuadrado.

<!--en:c925cdd1-->
La celda construye los datos, estandarizados a media cero y varianza unitaria
por coordenada, una muestra reservada de $2{,}048$ puntos y un único array de
ruido `z_eval` que reutilizan todas las comparaciones posteriores. Luego evalúa
dos referencias frente a la muestra reservada: una muestra nueva de los datos y
una masa puntual en la media de los datos, que es lo que produce un solo paso de
Euler del campo exacto.

<!--en:b3a1d975-->
Dos muestras de la misma distribución obtienen una puntuación a unas pocas
milésimas de cero, que es la resolución de la métrica con este tamaño de
muestra. La masa puntual obtiene alrededor de $0.9$.

<!--en:31aa1892-->
El modelo es una pequeña red con activación tanh que toma $(\mathbf{x}, t)$ y
devuelve una velocidad; `field` la evalúa. La función `train_rf` recibe un
muestreador de pares, de modo que podamos cambiar el emparejamiento más
adelante. Devuelve la red junto con su pérdida promediada sobre los últimos
$500$ lotes (ya que los lotes individuales presentan dispersión) y sobre las dos
coordenadas, de modo que el valor impreso es $\mathcal{L}_{\mathrm{RF}}/2$.

<!--en:4f1cdea5-->
La primera ejecución empareja ruido y datos de forma independiente. Por el
teorema de CFM, su pérdida no puede llegar a cero, y el valor en el que se
detiene mide cuánto se cruzan los segmentos. El suelo $C$ es la varianza
condicional de $\boldsymbol{\epsilon} - \mathbf{x}_0$ dado $\mathbf{x}_t$,
promediada sobre $t$. ¿Podemos conocerlo antes de entrenar? Para un conjunto de
datos finito sí, sin necesidad de ninguna red. Dado $\mathbf{x}_t$, la
distribución a posteriori de $\mathbf{x}_0$ asigna a cada punto de entrenamiento
$\mathbf{x}_0'$ un peso proporcional a
$\exp\big(-\|\mathbf{x}_t - (1 - t)\, \mathbf{x}_0'\|^2 / 2t^2\big)$. El valor
objetivo es
$\boldsymbol{\epsilon} - \mathbf{x}_0 = (\mathbf{x}_t - \mathbf{x}_0)/t$, por lo
que su varianza condicional es la varianza a posteriori de $\mathbf{x}_0$
dividida entre $t^2$. La función `pairing_floor` promedia esta cantidad sobre
$4{,}000$ realizaciones aleatorias de
$(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ y la divide entre dos, porque
`train_rf` informa la pérdida por coordenada.

<!--en:710c0a25-->
Ese suelo es de aproximadamente $1.37$ por coordenada, y la estimación varía en
el segundo decimal de una realización aleatoria a otra. Una red perfecta se
detendría ahí. La red de este ejemplo tiene dos capas ocultas de $256$ unidades
y dispone de $10{,}000$ pasos de $2{,}048$ pares cada uno para acercarse a ese
valor.

<!--en:ec4da3ff-->
La pérdida se estabiliza en torno a $1.4$ por coordenada, a unas pocas
centésimas del suelo. Por tanto, una pérdida de $1.4$ no indica un mal ajuste.
Casi toda ella proviene del desacuerdo entre segmentos que se cruzan, algo que
ninguna red puede eliminar. Por el teorema de CFM, solo el exceso por encima del
suelo corresponde al error del campo.

<!--en:e7dbdad2-->
Sin embargo, esas pocas centésimas no son tan pequeñas como parecen. El valor
objetivo tiene una media de los cuadrados de $2$ por coordenada (una unidad del
ruido y otra de los datos estandarizados), de la cual $1.37$ corresponde al
suelo. Así pues, el propio campo tiene una media de los cuadrados de solo
alrededor de $0.6$, y su error representa un pequeño porcentaje de esa cantidad.
Volveremos a encontrar este error en las muestras.

<!--en:3a8c6386-->
El muestreo integra
$\dot{\mathbf{x}} = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ desde
$t = 1$ hasta $0$ con el método de Euler (:numref:`sec_mdl-euler-runge-kutta`):
$K$ pasos de longitud $1/K$, cada uno de los cuales resta
$\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$ en
$t = 1, 1 - 1/K, \ldots, 1/K$. La función `euler_path` devuelve toda la
trayectoria, de forma `(steps + 1, n, 2)`; su última fila es la muestra.

<!--en:424e78e0-->
Un solo paso del campo exacto produciría la masa puntual que obtuvo una
puntuación de $0.9$. Para el campo entrenado, la celda integra el array de ruido
`z_eval` con $K = 1, 2, 4, \ldots, 64$ pasos y representa la distancia de energía
al cuadrado respecto a los datos reservados en ejes logarítmicos. La estimación
es insesgada, por lo que en la resolución de la métrica puede volverse negativa;
la gráfica la recorta en $10^{-3}$.

<!--en:619894fe-->
Un paso obtiene una puntuación de $0.7$ a $0.75$, del mismo orden que la masa
puntual en la media ($0.9$): la red ha aprendido, de manera imperfecta, el
colapso que produce el campo exacto en $t = 1$. Dos pasos obtienen de $0.16$ a
$0.19$, cuatro de $0.03$ a $0.04$, ocho alrededor de $0.01$ o menos, y a partir
de dieciséis pasos la puntuación se mantiene a unas pocas milésimas de cero. El
descenso corresponde al error de discretización de Euler. Lo que queda es el
error del campo entrenado, y es tan pequeño como lo que la métrica puede
resolver con $2{,}048$ puntos. Más pasos ayudan, como debe ocurrir con un campo
ajustado sin solucionador; en cambio, el campo entrenado a través de diez pasos
de Euler en la :numref:`sec_mdl-neural-odes` empeoró al refinar los pasos.

<!--en:8ca61300-->
Una puntuación es un solo número, y conviene ver qué resume. La siguiente celda
representa las muestras obtenidas con $1$, $2$, $8$ y $32$ pasos, y junto a
ellas los datos reservados.

<!--en:4ad3186c-->
Un paso produce una nube informe alrededor de la media y dos pasos una franja
inclinada. Ocho pasos despliegan la nube en dos medias lunas, aunque con muchos
puntos todavía dispersos entre ellas. Treinta y dos pasos limpian la mayoría de
esos puntos y dibujan dos lunas separadas, como los datos del último panel. Sin
embargo, al compararlas con los datos reales, se ven un poco más gruesas y con
algunos puntos sueltos en los huecos. Añadir más pasos no los elimina, de modo
que estos defectos pertenecen al campo y no al solucionador: así se ven esas
pocas centésimas que separan la pérdida de su suelo.

<!--en:17b2f67b-->
La puntuación apenas registra estos defectos. Como compara distancias medias
entre puntos, informa dónde se concentra la masa mucho antes de reflejar qué tan
nítidos son los bordes, y una puntuación en la resolución de la métrica no
garantiza muestras tan nítidas como los datos. Lo que sí eliminan más pasos es
el error del solucionador y, según la puntuación, eso exige entre dieciséis y
treinta y dos evaluaciones de la red por muestra. Este es el costo de la
curvatura que el emparejamiento independiente introduce en el flujo.

<!--en:e53c3e6a-->
### Reflow

<!--en:a61f04d2-->
El emparejamiento independiente es lo que curva el flujo, y el modelo entrenado
proporciona uno mejor. Se integra su ODE a partir de ruido nuevo y se empareja
cada punto de ruido $\boldsymbol{\epsilon}$ con el extremo
$\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ al que llega. Las trayectorias de un
mismo flujo nunca se cruzan, por lo que estos pares se cruzan mucho menos que
los pares independientes. Reentrenar la misma arquitectura con los nuevos pares
se denomina **reflow** :cite:`Liu.Gong.Liu.2022`.

<!--en:69c5947e-->
¿Causa algún perjuicio el reemparejamiento? Podría estropear las distribuciones
en los extremos o emparejar puntos más alejados entre sí que antes. No hace
ninguna de las dos cosas. La distancia a la que un emparejamiento desplaza sus
puntos se mide por su *costo de transporte*
$\mathbb{E}\, c(\mathbf{x}_1 - \mathbf{x}_0)$, la media sobre los pares de una
función convexa $c$ del desplazamiento, como su longitud al cuadrado. En el
enunciado, las mayúsculas denotan trayectorias aleatorias: $\mathbf{X}_t$ es el
segmento recto de un par y $\mathbf{Z}_t$ es la trayectoria del flujo que parte
del mismo punto de ruido.

<!--en:22dfd93f-->
**Proposición (el reflow conserva las marginales y reduce el costo de transporte).**
*Sea $(\mathbf{X}_0, \mathbf{X}_1)$ un par formado por un punto de datos y un
punto de ruido con segundos momentos finitos, sea
$\mathbf{X}_t = (1 - t) \mathbf{X}_0 + t \mathbf{X}_1$, sea $\mathbf{u}_t$ la
velocidad marginal de esta trayectoria recta y sea $\mathbf{Z}_t$ la solución de
$\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ hacia atrás en el tiempo desde
el extremo de ruido, $\mathbf{Z}_1 = \mathbf{X}_1$. Supongamos que
$\mathbf{X}_t$ tiene una densidad positiva para todo $t > 0$ y que
$\mathbf{u}_t$ es continuamente diferenciable y lipschitziana en $\mathbf{x}$
con una constante independiente de $t$, de modo que este flujo existe. Entonces:
(i) $\mathbf{Z}_t$ tiene la misma distribución que $\mathbf{X}_t$ para todo $t$,
en particular $\mathbf{Z}_0 \sim p_0$; (ii) para toda función convexa $c$,*

<!--en:f59a3811-->
**Demostración.** (i) La distribución de $\mathbf{X}_t$ satisface la ecuación de
continuidad con $\mathbf{u}_t$, por la proposición de la velocidad marginal con
$\mathbf{z} = (\mathbf{X}_0, \mathbf{X}_1)$ en la forma débil que abarca masas
puntuales (ejercicio
:exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`). La distribución de
$\mathbf{Z}_t$ también la satisface, porque $\mathbf{Z}_t$ se mueve con el campo
$\mathbf{u}_t$. Ambas coinciden con $p_1$ en $t = 1$, y dos soluciones de la
ecuación de continuidad con un campo de este tipo que coinciden en un instante
coinciden en todo instante. Esta unicidad es el único paso que no demostramos
por completo: la :numref:`sec_mdl-probability-flow-ode` dio el argumento para
densidades suaves y positivas, donde a lo largo de cada trayectoria ambas
log-densidades cambian a tasa $-\nabla \cdot \mathbf{u}_t$, y la usamos aquí sin
rehacerla en la forma débil. (ii) Escribimos el desplazamiento como una integral
temporal y aplicamos dos veces la desigualdad de Jensen:

<!--en:50702307-->
La primera desigualdad es la desigualdad de Jensen para el promedio temporal. La
igualdad utiliza (i) para sustituir $\mathbf{Z}_t$ por $\mathbf{X}_t$ y luego la
definición de la velocidad marginal. La última desigualdad es la desigualdad de
Jensen condicional. $\blacksquare$

<!--en:9f16d6fb-->
Con $c = \|\cdot\|^2$, el último paso pierde exactamente la varianza
condicional, por lo que el costo disminuye al menos en el suelo del
emparejamiento anterior:
$\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$.
El suelo $C$, un estorbo durante el entrenamiento, es el ahorro que garantiza
una ronda de reflow. Donde no se cruzan segmentos, el suelo es cero y el
reemparejamiento no tiene nada que ganar.

<!--en:716e7bdf-->
Las hipótesis son más fuertes de lo que permiten los ejemplos. Para los dos
puntos, y para cualquier conjunto de entrenamiento finito emparejado de forma
independiente con ruido gaussiano, el campo marginal es lipschitziano en
$[\delta, 1]$ para cada $\delta > 0$, pero no hasta $t = 0$: la pendiente $-14$
del campo de dos puntos en $t = 0.5$ crece sin cota cuando $t \to 0$. La
demostración cubre entonces el flujo solo hasta el instante $\delta$: da (i)
para $t \ge \delta$, y (ii) en la forma
$\mathbb{E}\, c\big((\mathbf{Z}_1 - \mathbf{Z}_\delta)/(1 - \delta)\big) \le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0)$.
No demostramos el límite $\delta \to 0$ y, en este sentido, los ejemplos que
siguen van más allá de la proposición.

<!--en:6c3d8e88-->
Para los dos puntos la conclusión se puede verificar directamente. Un flujo en
una dimensión conserva el orden, de modo que una ronda empareja cada punto de
ruido $\epsilon$ con $a \operatorname{sign}(\epsilon)$ (ejercicio
:exref:`ex_mdl-flow-matching-transport-reflow-two-points`). Este emparejamiento
cuesta $a^2 - 2a\sqrt{2/\pi} + 1 = 1.81$ frente a $a^2 + 1 = 5$ para el
independiente, y sus segmentos nunca se cruzan, por lo que la segunda ronda
tiene $C = 0$ y un solo paso de Euler integra su campo de manera exacta.

<!--en:4ab5f51f-->
Para las dos lunas, la celda extrae $8{,}192$ puntos nuevos de ruido, integra el
modelo entrenado durante $32$ pasos para obtener sus extremos y entrena una
nueva red con `train_rf` sobre estos pares fijos.

<!--en:d387454c-->
La pérdida de reflow se estabiliza por debajo de una milésima, mientras que la
primera pérdida se detuvo en $1.4$, de modo que los nuevos segmentos casi nunca
se cruzan. Un campo sin cruces es casi constante a lo largo de sus trayectorias,
por lo que unos pocos pasos de Euler deberían bastar. La siguiente celda
muestrea ambos modelos con $1$, $2$ y $32$ pasos a partir del mismo array de
ruido.

<!--en:c1449198-->
También imprime la longitud cuadrática media de los pares antiguos y nuevos, el
costo que acota la proposición. Los pares antiguos cuestan $4$: tanto el ruido
como los datos estandarizados tienen varianza unitaria en cada una de las dos
coordenadas y, para extracciones independientes, las varianzas se suman. El
suelo del emparejamiento independiente, sumado sobre las dos coordenadas, es el
doble del valor impreso arriba, alrededor de $2.75$. Para el flujo marginal exacto, la proposición garantiza por tanto nuevos pares con un
costo de a lo sumo alrededor de $1.25$.

<!--en:c7d30a77-->
Un solo paso de Euler del modelo obtenido con reflow logra la misma puntuación
que treinta y dos pasos del original: una o dos milésimas como máximo, la
resolución de la métrica, frente a alrededor de $0.7$ con un solo paso del
modelo original. No podría haberlo hecho mejor. La red entrenada con reflow se
ajustó para reproducir los extremos de $32$ pasos del modelo original, por lo
que hereda su error junto con sus muestras.

<!--en:5d8cf2cf-->
La longitud cuadrática media de los pares cae de $4$ a alrededor de $0.3$, muy
por debajo del $1.25$ que garantiza la cota. La holgura proviene del primer paso
de la demostración: la desigualdad de Jensen para el promedio temporal está
lejos de ser ajustada en las trayectorias curvas del primer flujo.

<!--en:af54696b-->
También se puede medir la rectitud mediante la distancia media de cada
trayectoria de $32$ pasos a la cuerda que une sus dos extremos.

<!--en:56fef9d5-->
Las trayectorias originales se desvían alrededor de un cuarto de unidad de sus
cuerdas. Parten hacia la media, donde las dejaba un solo paso de Euler, y solo
después giran hacia las lunas. Las obtenidas con reflow permanecen a menos de
media centésima de las suyas, unas cincuenta veces más cerca, por lo que basta
un solo paso. El reflow endereza un flujo, pero no lo vuelve óptimo. En más de
una dimensión, un flujo puede ser recto y carecer de cruces y, aun así,
desplazar la masa más lejos de lo necesario.

<!--en:6380f076-->
## Transporte óptimo y rectitud

<!--en:c7e4097a-->
### Acoplamientos y distancia de Wasserstein

<!--en:edf38578-->
Reflow redujo el costo de transporte. ¿Hasta dónde puede bajar? ¿Es recto el
flujo del emparejamiento más económico? Retomamos el vocabulario de la
:numref:`sec_mdl-optimal-transport`. Un **acoplamiento** (en inglés, coupling)
$\pi$ de $p_0$ y $p_1$ es una ley conjunta de pares con esas marginales, es
decir, un plan que indica cuánta masa viaja desde cada punto de origen hasta
cada punto de destino. La **distancia de Wasserstein de orden 2** es el costo
del plan más económico bajo la distancia al cuadrado,

<!--en:cd8383e7-->
donde $\Pi(p_0, p_1)$ es el conjunto de acoplamientos. Así, $W_2^2$ es el menor
desplazamiento cuadrático medio que transforma una ley en la otra.

<!--en:8dd3b85e-->
¿Cómo es el plan más económico? Cuando una de las dos leyes tiene densidad y
ambas poseen segundos momentos finitos, el plan es único y no divide la masa: es
una aplicación definida sobre la ley que tiene densidad. En nuestro caso esa ley
es el ruido $p_1$, y la aplicación del ruido a los datos es el gradiente de una
función convexa, la *aplicación de Brenier*. Este es el teorema de Brenier
:cite:`Brenier.1991`, que citamos sin demostración. Los datos no necesitan tener
densidad: los dos puntos no la tienen, y tampoco la tiene un conjunto de
entrenamiento finito como nuestros $8{,}192$ puntos de las dos lunas. En una
recta el teorema resulta fácil de imaginar. La derivada de una función convexa
de una variable nunca decrece, por lo que la aplicación óptima conserva el orden
de los puntos.

<!--en:0b33fa13-->
El caso más sencillo es una gaussiana en una dimensión, con datos
$\mathcal{N}(m, s^2)$, $s > 0$, y ruido $\mathcal{N}(0, 1)$. El emparejamiento
ordenado lleva cada cuantil al mismo cuantil, $x_0 = m + s\epsilon$, y cuesta
$\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$. El emparejamiento
independiente cuesta $\mathbb{E}(\epsilon - x_0)^2 = m^2 + 1 + s^2$. En una
dimensión, el emparejamiento ordenado es óptimo para todo costo convexo: si dos
pares se cruzan, intercambiar sus destinos no aumenta el costo (ejercicio
:exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d de la
:numref:`sec_mdl-test-functions-transport`). Por tanto,

<!--en:bd729f9e-->
La distancia separa el costo de desplazar la media del costo de estirar la
anchura. Entre $\mathcal{N}(0, 4)$ y $\mathcal{N}(0, 1)$ vale $1$, frente a $5$
para pares independientes (paneles (a) y (b) de la
:numref:`fig_mdl-dyn-couplings-energy`): el emparejamiento independiente gasta
cuatro quintas partes de su costo en hacer que unas masas se crucen con otras.

<!--en:f0bc16ce-->
Esto explica dónde terminan las trayectorias de la
:numref:`fig_mdl-dyn-fm-paths`. En una dimensión las trayectorias de un flujo no
pueden cruzarse, de modo que un flujo conserva el orden, y el emparejamiento que
conserva el orden es el óptimo. En una recta, una sola ronda de reflow alcanza
por tanto el transporte óptimo (ejercicio
:exref:`ex_mdl-flow-matching-transport-reflow-two-points`).

<!--en:12016509-->
En dos dimensiones, evitar los cruces no basta. Giremos una nube gaussiana
estándar un cuarto de vuelta alrededor del origen en tiempo unitario, con el
campo que asigna al punto $(\xi_1, \xi_2)$ la velocidad
$\tfrac{\pi}{2}\, (-\xi_2, \xi_1)$. Ningún par de trayectorias se cruza y la
nube termina donde empezó, por lo que $W_2^2(p_0, p_1) = 0$. Sin embargo, todas
las partículas se mueven, con rapidez $\tfrac{\pi}{2}\|\mathbf{x}\|$. Es un
carrusel: todo el mundo se desplaza, pero el conjunto no va a ninguna parte
(panel (c) de la :numref:`fig_mdl-dyn-couplings-energy`).

<!--en:8580af6b-->
Enderezar los arcos no resuelve el problema. Emparejemos cada $\mathbf{x}_0$ con
su giro de un cuarto de vuelta $\mathbf{R}\mathbf{x}_0$ y unámoslos mediante un
segmento. Los segmentos $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$
nunca se cruzan, porque esa matriz es invertible para todo $t$, y cada uno se
recorre a velocidad constante. Así, $C = 0$ y el reflow deja el emparejamiento
intacto, pero su costo es
$\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ frente a
$W_2^2 = 0$. En una recta, los cruces son la única forma de desperdiciar
movimiento. En el plano, un emparejamiento puede ser recto, no tener cruces y
aun así no ser óptimo. El teorema de Brenier indica qué le falta a este. Una
aplicación óptima es el gradiente de una función convexa, y un cuarto de vuelta
no es el gradiente de ninguna función: la derivada de un gradiente es una matriz
simétrica, y $\mathbf{R}$ no es simétrica.

<!--en:a1f4e0bf-->
![Tres formas de mover una gaussiana. (a) Emparejamiento independiente de datos $\mathcal{N}(0,4)$ en $t=0$ con ruido $\mathcal{N}(0,1)$ en $t=1$, trazado para diez niveles de cuantil equiespaciados ($0.05, 0.15, \ldots, 0.95$): los segmentos se cruzan y el desplazamiento cuadrático medio es $5$. (b) El emparejamiento ordenado $x_0=2\epsilon$ nunca se cruza y cuesta $1$, la distancia de Wasserstein al cuadrado. (c) Una nube gaussiana estándar en el plano, girada un cuarto de vuelta. Los arcos de la rotación (líneas discontinuas) tienen energía cinética $\pi^2/2$. Las cuerdas que emparejan cada punto con su giro de un cuarto de vuelta (flechas) son rectas, nunca se cruzan y cuestan $4$. La nube termina donde empezó, de modo que $W_2^2=0$: en dos dimensiones un emparejamiento recto y sin cruces no tiene por qué ser óptimo.](../img/mdl-dyn-couplings-energy.svg)

<!--en:888ad0c6-->
Un emparejamiento solo registra dónde termina cada partícula. ¿Cómo debería
penalizarse el movimiento intermedio? Consideremos una partícula que viaja de
$\mathbf{x}_1$ a $\mathbf{x}_0$ en tiempo unitario a lo largo de cierta
trayectoria $\mathbf{x}_t$. Por la desigualdad de Jensen para el promedio
temporal,

<!--en:3655d4a6-->
con igualdad solo si la velocidad es constante. La integral de la rapidez al
cuadrado alcanza su mínimo en la línea recta recorrida a velocidad constante, y
penaliza cada desvío y cada cambio de ritmo. Su media sobre las partículas es la
**energía cinética** de un flujo,
$\int_0^1 \mathbb{E}\|\mathbf{u}_t(\mathbf{x}_t)\|^2\, dt$. El carrusel tiene
energía cinética $(\pi/2)^2\, \mathbb{E}\|\mathbf{x}\|^2 = \pi^2/2 \approx 4.9$,
toda ella desperdiciada.

<!--en:84d234af-->
La energía cinética también ordena los flujos con los mismos extremos. Tomemos
tres flujos entre datos $\mathcal{N}(0, 4)$ y ruido $\mathcal{N}(0, 1)$: el
flujo recto del emparejamiento ordenado, el flujo marginal de segmentos rectos
bajo el emparejamiento independiente y la trayectoria coseno de la
:numref:`sec_mdl-score-velocity-dictionary`. ¿Cuál es el más económico? ¿Y
supera un flujo formado por segmentos rectos a uno que no lo está? Los tres
tienen marginales gaussianas $\mathcal{N}(0, s_t^2)$, por lo que su velocidad
es $(\dot{s}_t/s_t)\, x$ y la energía cinética es $\int_0^1 \dot{s}_t^2\, dt$
(ejercicio :exref:`ex_mdl-flow-matching-transport-kinetic-energy`). La celda
comprueba primero los dos costos de emparejamiento, $5$ y $1$, al ordenar
muestras.

<!--en:05e0cd24-->
El flujo recto ordenado es el más económico, y su energía cinética es
$W_2^2 = 1$. La sorpresa está en el orden de los otros dos. Los segmentos rectos
del emparejamiento independiente producen un flujo marginal que cuesta $1.86$,
más que el $1.23$ de la trayectoria coseno. Su varianza $s_t^2 = 4(1 - t)^2 + t^2$
primero disminuye, al bajar $t$ de $1$ a $0.8$, y luego aumenta, de modo que sus
partículas se mueven hacia adentro y vuelven a salir. Unos segmentos
condicionales rectos bajo el emparejamiento equivocado no producen un flujo
recto.

<!--en:1fe155e5-->
### El teorema de Benamou-Brenier

<!--en:2ad9cd9e-->
El más económico de los tres flujos costó exactamente $W_2^2$, el costo del
emparejamiento más económico. Esto no es una casualidad propia de las
gaussianas. El flujo de menor costo entre dos leyes siempre cuesta lo mismo que
el emparejamiento más económico, y es el flujo que lleva cada par de ese
emparejamiento a lo largo de su segmento a velocidad constante. Este es el hecho
más profundo de la sección. Conecta el problema estático de la
:eqref:`eq_mdl-w2`, que empareja extremos, con los objetos que entrena el flow
matching, que son flujos.

<!--en:2fc42dfc-->
**Teorema (Benamou-Brenier).** *Supongamos que $p_0$ y $p_1$ tienen segundos
momentos finitos y que una de ellas, aquí el ruido $p_1$, tiene densidad.
Llamemos admisible a un par $(p_t, \mathbf{u}_t)$ si $\mathbf{u}_t$ es
continuamente diferenciable y lipschitziana en $\mathbf{x}$ con una constante
independiente de $t$, y el par satisface la ecuación de continuidad con los
extremos $p_0$ y $p_1$. (i) Todo par admisible tiene una energía cinética al
menos igual a $W_2^2(p_0, p_1)$. (ii) Unamos los pares de un acoplamiento óptimo
mediante segmentos rectos. Si la velocidad marginal de esta trayectoria es
admisible, su energía cinética es $W_2^2(p_0, p_1)$, de modo que, con el mínimo
tomado sobre los pares admisibles,* :cite:`Benamou.Brenier.2000`

<!--en:8a28541d-->
La condición de (ii) se cumple, por ejemplo, cuando la aplicación de Brenier es
un difeomorfismo suave cuya derivada y cuya derivada inversa están acotadas. Sin
ella la igualdad sigue siendo válida, con el mínimo tomado sobre soluciones
débiles de la ecuación de continuidad con velocidad de cuadrado integrable. No
demostramos esta forma general, aunque nuestros ejemplos la necesitan: el campo
óptimo para los dos puntos tiene pendiente $1/t$ y no es admisible.

<!--en:aa1b2b0f-->
**Demostración.** Acotamos la energía cinética mínima por $W_2^2$ tanto
inferiormente como superiormente. El paso II establece la cota inferior (i) y el
paso III da (ii).

<!--en:e6608e07-->
I. *Todo flujo define un acoplamiento.* Sea $\mathbf{Z}_t$ la solución de
$\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ integrada hacia atrás en el
tiempo desde $\mathbf{Z}_1 \sim p_1$. Por la unicidad utilizada en la
proposición de reflow, $\mathbf{Z}_t \sim p_t$ para todo $t$, de modo que
$(\mathbf{Z}_0, \mathbf{Z}_1)$ es un acoplamiento de $p_0$ y $p_1$.

<!--en:9d3d2c87-->
II. *Cota inferior.* El costo de este acoplamiento es al menos $W_2^2$, y la
desigualdad de Jensen para el promedio temporal lo acota por la energía
cinética:

<!--en:95e42b41-->
III. *Cota superior.* Tomemos un acoplamiento óptimo $\pi^\star$ y su
interpolación recta $\mathbf{X}_t = (1 - t)\mathbf{X}_0 + t\mathbf{X}_1$, con
velocidad marginal
$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$.
Por la proposición de la velocidad marginal en su forma débil, este par
satisface la ecuación de continuidad con los extremos correctos, y por la
desigualdad de Jensen condicional su energía cinética es

<!--en:f57ac540-->
Las dos cotas coinciden. $\blacksquare$

<!--en:f402ec81-->
¿Qué dice el teorema sobre el modelo? Si entrenamos un rectified flow con un
emparejamiento óptimo, se cumple el deseo del comienzo: el suelo de la pérdida
es cero, el campo exacto es constante a lo largo de cada trayectoria y un solo
paso de Euler de longitud uno lo integra sin error. Ambas propiedades corresponden a
los casos de igualdad en la demostración, cuyas dos desigualdades ya encontramos
en la proposición de reflow. Cuando el flujo de un acoplamiento óptimo es
admisible alcanza la cota inferior, de modo que la desigualdad de III se
convierte en igualdad y la varianza condicional es cero: los segmentos de un
acoplamiento óptimo no se cruzan. La desigualdad de Jensen de II es ajustada
solo si cada partícula se mueve a velocidad constante, por lo que todo
minimizador desplaza sus partículas en línea recta a velocidad constante. El
recíproco falla, como mostró el giro de un cuarto de vuelta. Un flujo puede ser
recto, carecer de cruces y ser exacto en un solo paso sin ser el más económico;
solo alcanza $W_2^2$ si su emparejamiento también es óptimo (ejercicio
:exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:4566db42-->
El objetivo es, pues, un acoplamiento óptimo, y en la práctica existen dos
aproximaciones. Reflow reempareja mediante el modelo. Un emparejamiento por
*transporte óptimo en minilotes*
:cite:`Tong.Fatras.Malkin.ea.2023,Pooladian.BenHamu.DomingoEnrich.ea.2023` no
necesita ningún modelo entrenado: antes de cada paso de entrenamiento reempareja
los puntos de ruido y de datos del lote mediante la asignación de menor
distancia cuadrática total. El ejercicio
:exref:`ex_mdl-flow-matching-transport-minibatch-ot` entrena las dos lunas con
este emparejamiento y mide su efecto en la meseta de la pérdida, en la
puntuación en un paso y en la longitud de los pares. Ninguno de los dos métodos
encuentra el acoplamiento óptimo de las dos leyes. Un plan por lotes depende del
lote. Reflow se detiene en cualquier emparejamiento sin cruces, sea óptimo o no,
como mostró el cuarto de vuelta, y además hereda los errores del primer modelo.

<!--en:eba4c8e0-->
## Muestreo con un campo aprendido

<!--en:b534fa50-->
Enderezar el flujo es una forma de ahorrar llamadas a la red. La otra consiste
en aprovechar mejor esas llamadas: emplear un solucionador de orden superior o
colocar los pasos donde la trayectoria se mueve. Esto es válido tanto para un
score aprendido como para una velocidad aprendida, ya que la ecuación
diferencial ordinaria de flujo de probabilidad de la
:numref:`sec_mdl-score-based-generative-modeling` convierte un score en un
campo de velocidades y, sobre una trayectoria con preservación de varianza, en
el mismo campo que aprendería el flow matching. Generar una muestra cuesta una
evaluación del campo por cada etapa del solucionador, y la cuestión es cómo
repartir un presupuesto dado de evaluaciones. Planteamos un experimento sobre
un campo sin error de aprendizaje, de modo que todo error provenga únicamente
del solucionador.

<!--en:cd2ad25d-->
El método de Heun es de segundo orden, pero evalúa el campo dos veces por paso.
¿Compensa hacer dos evaluaciones? Tomamos la ecuación diferencial ordinaria de
flujo de probabilidad con el score *exacto* de la mezcla que venimos usando
(componentes en $\pm 2$ con varianza $0.25$) bajo la programación con
preservación de varianza en la que $\beta(t)$ crece linealmente de $0.1$ a
$20$. La celda integra desde $t = 1$ hasta $t = 0$ con el método de Euler y con
el de Heun (:numref:`sec_mdl-euler-runge-kutta`), y compara los puntos finales
de $8{,}000$ puntos de partida con una solución de Heun de $800$ pasos. Ambos
métodos reciben el mismo presupuesto de entre $10$ y $80$ evaluaciones del
campo (la fila NFE de la tabla impresa, del inglés «number of function
evaluations», número de evaluaciones de la función), distribuidas sobre dos
mallas temporales: pasos iguales en $t$ y la malla *cuadrática*
$t_k = (1 - k/K)^2$ para $k = 0, \ldots, K$, cuyos pasos se acortan hacia el
extremo de los datos $t = 0$. El error de Heun disminuye como el cuadrado del
paso y el de Euler como el paso, de modo que con suficientes evaluaciones Heun
debe imponerse. ¿Bastan diez?

<!--en:3df3dc47-->
En la malla uniforme, los órdenes se reflejan en las tasas de convergencia.
Cada vez que se duplica el presupuesto, el error de Euler se divide
aproximadamente por dos y el de Heun por un factor que crece desde cerca de
tres hasta aproximarse a cuatro. Sin embargo, a igual costo, Heun pierde con
$10$ evaluaciones (alrededor de $0.08$ frente a $0.04$ de Euler) y con $20$
(casi $0.03$ frente a $0.02$), y solo pasa al frente a partir de $40$. En la
malla cuadrática, Heun gana con todos los presupuestos y, con $10$
evaluaciones, su error (alrededor de $0.03$) es inferior al de Euler en
cualquiera de las dos mallas. Con Euler ocurre lo contrario: la malla
cuadrática más que duplica su error. En este campo, con presupuestos reducidos,
la malla decide qué solucionador gana.

<!--en:9faa611e-->
¿Cómo puede un método de primer orden superar a uno de segundo orden? El error
en el punto final es una suma de errores de paso con signo, y los errores con
signo pueden cancelarse entre sí. La siguiente celda mide en qué medida ocurre.
Toma el error del $k$-ésimo paso grueso, iniciado en un punto de la trayectoria
exacta, y lo multiplica por la sensibilidad del punto final ante un
desplazamiento en ese instante, obtenida a partir de una trayectoria vecina del
flujo exacto. El producto $c_k$ es la contribución del paso al error final a
primer orden. La celda imprime dos tablas: la fracción
$|\sum_k c_k| / \sum_k |c_k|$ que sobrevive a la suma y el total
$\sum_k |c_k|$ antes de cualquier cancelación, promediados sobre los puntos de
partida. Su última línea indica qué proporción de la longitud de cada
trayectoria se encuentra entre $t = 1$ y $t = 0.5$.

<!--en:8352b3bd-->
Al llegar a $t = 0.5$, las trayectorias han recorrido menos de una décima parte
de su longitud, porque durante la mayor parte de ese intervalo la distribución
con ruido es cercana a $\mathcal{N}(0, 1)$, cuyo score cancela la deriva. Los
pasos iguales en $t$ gastan la mitad del presupuesto en esa décima parte, lo
cual justifica probar una malla más densa cerca del final.

<!--en:76ee7482-->
Esas fracciones explican la ventaja de Euler. Con pasos iguales, solo alrededor
de una octava parte de los errores de paso de Euler sobrevive en el punto final
para todos los presupuestos, frente a más de la mitad en el caso de Heun. Antes
de la cancelación, los errores de paso de Euler son mayores: sus totales en la
segunda tabla superan el doble de los de Heun en todos los presupuestos. Si
hubiera sobrevivido una fracción igual de grande, Euler habría perdido en todos
los casos. Su ventaja se debe a la cancelación, una propiedad de este campo en
esta malla y no del método. La malla cuadrática elimina esa ventaja: en ella
sobrevive alrededor de un tercio de los errores de paso de Euler y entre un
cuarto y dos quintos de los de Heun.

<!--en:9d6a2105-->
Sorprendentemente, esto es casi todo lo que cambia la malla cuadrática. Los
totales apenas varían con la malla. Para Heun con $10$ evaluaciones, el total
es $0.13$ con pasos iguales y $0.125$ con la malla cuadrática, y ambos valores
se mantienen a unos pocos puntos porcentuales de distancia en todos los
presupuestos. El total de Euler es incluso menor en la malla cuadrática (cerca
de una séptima parte menos con $10$ evaluaciones y una décima parte menos con
$80$), y sin embargo su error final más que se duplica. Así pues, concentrar los
pasos solo redujo ligeramente el total de los errores de paso; lo que cambió
fue qué fracción se cancela, en beneficio de Heun y perjuicio de Euler. La
malla cuadrática es más gruesa de lo que parece: su paso en el instante $t$ es
aproximadamente $2\sqrt{t}$ veces el paso uniforme, más corto por debajo de
$t = 1/4$ y más largo por encima.

<!--en:6ab163b0-->
Los muestreadores para modelos de imágenes también concentran sus pasos hacia
los datos y ajustan en qué medida mediante mediciones empíricas
:cite:`Karras.Aittala.Aila.ea.2022`, como describe la
:numref:`sec_diffusion-samplers`. Estas tablas muestran por qué deben medir:
una comparación de solucionadores sobre una malla es una afirmación sobre esa
malla.

<!--en:b822572d-->
Quedan dos cuestiones abiertas. Nadie sabe cómo hallar el emparejamiento óptimo
a bajo costo en alta dimensión; reflow y el reemparejamiento por lotes solo se
aproximan a él. Y la pregunta con la que comenzó el capítulo —cuán pocos pasos
puede dar un modelo— sigue respondiéndose por tanteo para cada nuevo campo: el
número de pasos y su ubicación se ajustan, no se deducen. El
:numref:`chap_diffusion` retoma ambas cuestiones para imágenes.

<!--en:30ac03ff-->
## Resumen

<!--en:bf785e3e-->
La trayectoria del ruido a los datos se puede elegir. La velocidad que la
realiza es la media a posteriori de las velocidades de las trayectorias por
muestra, por lo que el flow matching condicional la entrena por mínimos
cuadrados, con un suelo de la pérdida $C$ que mide cuánto discrepan esas
trayectorias. Todos los modelos de esta sección y de la anterior se entrenan de
este modo: ajustan la media condicional de una magnitud por muestra conocida en
forma cerrada y muestrean con un solucionador. En una trayectoria gaussiana, el
score, el ruido y la velocidad son funciones afines de una misma media a
posteriori, de modo que una sola red puede interpretarse como cualquiera de
ellos. Las trayectorias condicionales rectas producen un flujo curvo allí donde
se cruzan los segmentos; reflow reempareja el ruido con los propios puntos
finales del flujo, no aumenta el costo de transporte y, en las dos lunas,
permite que un solo paso de Euler iguale a treinta y dos. El costo no puede
bajar de la distancia de Wasserstein al cuadrado, que es la menor energía
cinética de cualquier flujo entre los extremos y que el movimiento rectilíneo a
velocidad constante solo alcanza bajo un emparejamiento óptimo. Cuántos pasos
necesita un campo depende también de dónde se coloquen, porque la malla decide
qué parte de los errores de paso se cancela. En el campo exacto de la mezcla
que venimos usando, el método de Heun pierde frente a Euler por debajo de unas
$40$ evaluaciones en una malla uniforme y gana en todos los presupuestos en una
malla concentrada hacia los datos.

<!--en:2294243a-->
## Ejercicios

<!--en:107a5b9d-->
1. **Interpolantes estocásticos.** ● :citet:`Albergo.Boffi.VandenEijnden.2023`
   escriben las trayectorias de esta sección y de la anterior como
   $\mathbf{x}_t = a_t \mathbf{x}_0 + b_t \mathbf{x}_1 + c_t \mathbf{w}$,
   donde $(\mathbf{x}_0, \mathbf{x}_1)$ se extrae de un acoplamiento de $p_0$
   y $p_1$, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ es
   independiente de ambos, y las programaciones suaves satisfacen $a_0 = b_1 = 1$
   y $a_1 = b_0 = c_0 = c_1 = 0$. Con una distribución gaussiana $p_1$, las
   trayectorias de difusión y de rectified flow corresponden al caso unilateral
   $c \equiv 0$; el término latente $c_t \mathbf{w}$ sirve para trayectorias
   bilaterales entre distribuciones arbitrarias $p_0$ y $p_1$.
    1. Tome $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1, \mathbf{w})$ en la
       velocidad marginal de la :eqref:`eq_mdl-marginal-velocity`. Demuestre que es
       $\mathbb{E}[\dot{a}_t \mathbf{x}_0 + \dot{b}_t \mathbf{x}_1 + \dot{c}_t \mathbf{w} \mid \mathbf{x}_t = \mathbf{x}]$
       y escriba la pérdida CFM correspondiente de la :eqref:`eq_mdl-cfm-loss`.
    1. Indique programaciones que recuperen el rectified flow de la :eqref:`eq_mdl-rf-path`
       y la trayectoria coseno, cuyos coeficientes de datos y de ruido son
       $\cos \tfrac{\pi t}{2}$ y $\sin \tfrac{\pi t}{2}$, ambos con extremos
       independientes y $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Para $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$, extremos independientes
       y $c_t > 0$, demuestre que el interpolante tiene la misma velocidad
       marginal que el interpolante con $c \equiv 0$ y $\sqrt{b_t^2 + c_t^2}$
       en lugar de $b_t$.
    1. Para $c_t > 0$, demuestre que
       $\nabla \log p_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}_t = \mathbf{x}] / c_t$.
       ¿Qué aporta el ruido interior cuando $p_1$ es una distribución arbitraria
       en lugar de una gaussiana?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`

<!--en:8dd8e4b1-->
1. **Decisiones tardías.** Tome el ejemplo de los dos puntos con datos $\pm a$.
    1. Asigne al punto $+a$ el peso $w$ y al punto $-a$ el peso $1 - w$. Repita
       la deducción de la :eqref:`eq_mdl-two-point-velocity` y demuestre que la
       media a posteriori pasa a ser
       $a \tanh\big((1 - t)\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$.
       ¿Dónde aterriza ahora un paso de Euler de $t = 1$ a $t = 0$?
    1. Para pesos iguales, demuestre que
       $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$ y que, al
       disminuir $t$, el origen pasa de ser atractor a repulsor en
       $t^* = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$, que vale
       $2\sqrt{2} - 2 \approx 0.83$ para $a = 2$. ¿Cómo se comporta $t^*$
       cuando $a \to \infty$ y cuando $a \to 0$? Interprete ambos límites.
    1. Demuestre que lejos del origen la pendiente $\partial_x u_t$ tiende a
       $1/t$, y que un paso de Euler desde $t = h$ hasta $t = 0$ aterriza
       exactamente en $\pm a$ desde cualquier punto en el que la función $\tanh$
       esté saturada. ¿Qué parte del flujo limita entonces a un solucionador de
       paso fijo y en qué instantes?
    1. El suelo es
       $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2$, con
       $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$.
       Demuestre que $C \le a^2 + 1$. A continuación explique por qué los
       instantes cercanos a $t = 0$ apenas contribuyen a $C$, aunque la
       velocidad condicional $(x - x_0)/t$ no esté acotada allí. Utilice el
       hecho de que la densidad de $x_t$ cerca de $0$ es de orden
       $e^{-(1 - t)^2 a^2/2t^2}/t$.
   :exlabel:`ex_mdl-flow-matching-transport-late-decisions`

<!--en:f06f2ee0-->
1. **Energía cinética de las trayectorias gaussianas.**
    1. Demuestre que si $p_t = \mathcal{N}(0, s_t^2)$ en una dimensión, la
       velocidad $u_t(x) = (\dot{s}_t/s_t)\, x$ satisface la ecuación de
       continuidad y su energía cinética es $\int_0^1 \dot{s}_t^2\, dt$. ¿Por
       qué una nube gaussiana no necesita ninguna otra velocidad?
    1. Para datos $\mathcal{N}(0, 4)$ y ruido $\mathcal{N}(0, 1)$, escriba
       $s_t$ para los tres flujos de la celda: el flujo recto del
       emparejamiento ordenado, el flujo marginal de segmentos rectos bajo el
       emparejamiento independiente y la trayectoria coseno. Demuestre que
       las dos primeras energías cinéticas son exactamente $1$ y $5 - \pi$.
    1. Repita el emparejamiento independiente para datos $\mathcal{N}(0, 1)$.
       Demuestre que su flujo marginal tiene energía cinética
       $2 - \pi/2 \approx 0.43$ aunque $W_2^2 = 0$. ¿Qué emparejamiento tiene
       costo nulo y cuál es su flujo?
   :exlabel:`ex_mdl-flow-matching-transport-kinetic-energy`

<!--en:0f77541c-->
1. [code] **Una ronda de reflow en dos puntos.** Tome datos $\pm a$, ruido
   $\mathcal{N}(0, 1)$, el emparejamiento independiente y el flujo marginal de
   la :eqref:`eq_mdl-two-point-velocity` del ejemplo de los dos puntos.
    1. Con la proposición de preservación del orden de la
       :numref:`subsec_mdl-flow-order` y por simetría, demuestre que la
       aplicación de flujo de $t = 1$ a $t = 0$ es
       $\epsilon \mapsto a \operatorname{sign}(\epsilon)$, de modo que una ronda
       de reflow produce el emparejamiento ordenado.
    1. Demuestre que su costo es $a^2 - 2a\sqrt{2/\pi} + 1$, aproximadamente
       $1.81$ para $a = 2$, frente a $a^2 + 1 = 5$ para el emparejamiento
       independiente, y explique por qué este costo es $W_2^2$.
    1. Demuestre que los segmentos tras el reflow
       $(1 - t)\, a \operatorname{sign}(\epsilon) + t\, \epsilon$ nunca se
       cruzan, de modo que el suelo de la segunda ronda es $C = 0$, y escriba su
       campo. ¿Es exacto un paso de Euler sobre este campo?
    1. Integre el campo en forma cerrada con RK4 a partir de $20{,}000$
       realizaciones aleatorias gaussianas en $t = 1$ hasta $t = 10^{-3}$ (la
       pendiente del campo crece como $1/t$, así que deténgase antes de llegar a
       $0$) y compruebe los extremos y el costo.
    1. El suelo del emparejamiento independiente es $C \approx 2.03$ para
       $a = 2$. Calcúlelo por cuadratura a partir de la fórmula del apartado (d)
       del ejercicio :exref:`ex_mdl-flow-matching-transport-late-decisions` y
       halle el instante por encima del cual se acumula el $99\%$ del suelo.
       Compruebe la cota
       $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$
       de la proposición sobre reflow. ¿Cuánta holgura deja aquí?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-two-points`

<!--en:cd1a4b95-->
1. [code] **Emparejamiento por transporte óptimo en minilotes.** Sustituya
   `independent_pairs` por un muestreador que extraiga su lote en bloques de
   $256$ puntos de ruido y $256$ puntos de datos, reempareje cada bloque
   mediante la asignación de mínima distancia cuadrática total
   (`scipy.optimize.linear_sum_assignment` sobre la matriz de costos de
   $256 \times 256$) y entrene con `train_rf`.
    1. Indique la meseta de la pérdida, la distancia de energía al cuadrado con
       $1$, $2$, $8$ y $32$ pasos, y la longitud cuadrática media de los pares
       antes y después del reemparejamiento. Compare los resultados con el
       emparejamiento independiente y con reflow.
    1. Demuestre que un punto de ruido reemparejado sigue siendo una realización
       aleatoria gaussiana estándar y que un punto de datos reemparejado sigue
       siendo una realización aleatoria de los datos, de modo que el campo
       marginal sigue llevando $p_1$ a $p_0$.
    1. Explique por qué el emparejamiento por lotes no es un acoplamiento óptimo
       de las dos distribuciones y qué ocurre al crecer el tamaño del bloque.
       ¿Cuál de los dos métodos de reemparejamiento necesita un modelo entrenado
       y cuál hereda sus errores?
   :exlabel:`ex_mdl-flow-matching-transport-minibatch-ot`

<!--en:0d3460ff-->
1. **Condicionamiento de los valores objetivo de predicción.** Tome la
   trayectoria gaussiana de la :eqref:`eq_mdl-gaussian-path` con datos
   unidimensionales $x_0 \sim \mathcal{N}(0, 1)$ y la trayectoria coseno.
    1. Calcule, en función de $t$, las varianzas de los valores objetivo de
       entrenamiento muestreados de la :numref:`tab_mdl-score-noise-velocity`:
       el score condicional $-\epsilon/\sigma_t$, el ruido $\epsilon$, el punto
       limpio $x_0$, la velocidad $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$
       y el valor objetivo $\mathbf{v}$ dado por
       $\alpha_t \epsilon - \sigma_t x_0$. ¿Cuáles divergen y en qué extremo de
       la trayectoria?
    1. Una red entrenada sobre el ruido produce una salida $\hat{\epsilon}$ con
       error $\delta$. Demuestre que el punto limpio implícito
       $(x - \sigma_t \hat{\epsilon})/\alpha_t$ arrastra un error
       $\sigma_t \delta/\alpha_t$, y que el ruido implícito en una predicción
       del punto limpio con error $\delta$ arrastra un error
       $\alpha_t \delta/\sigma_t$. ¿En qué extremo de la trayectoria se
       amplifica cada uno?
    1. Demuestre que en la trayectoria coseno el valor objetivo de velocidad
       es igual a $\pi/2$ veces el valor objetivo $\mathbf{v}$, de modo que la
       predicción $\mathbf{v}$ es predicción de velocidad, y que la velocidad
       implícita en una predicción del ruido arrastra un error
       $\pi\delta/(2\alpha_t)$. ¿Qué parametrizaciones mantienen el error
       acotado en ambos extremos?
    1. Las conversiones de la :numref:`tab_mdl-score-noise-velocity` se cumplen
       para cualquier conjunto de datos. Compruebe la
       :eqref:`eq_mdl-score-velocity` numéricamente en la mezcla
       $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$ sobre la
       trayectoria coseno en $t = 0.4$. Sobre una cuadrícula de puntos $x$,
       calcule la velocidad marginal una vez como la media a posteriori de
       $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$, ponderando cada
       componente por su probabilidad a posteriori, y otra vez a partir del
       score de la mezcla con ruido. Ambos resultados deberían coincidir salvo
       error de redondeo. ¿Qué números del cálculo cambian cuando los pesos de
       la mezcla pasan a ser $0.8$ y $0.2$, y cuáles no?
   :exlabel:`ex_mdl-flow-matching-transport-target-conditioning`

<!--en:9d04625d-->
1. **Reflow conserva las marginales y puede estancarse.**
    1. Demuestre en detalle el apartado (i) de la proposición sobre reflow para
       la trayectoria recta, cuyas leyes condicionales son masas puntuales. Para
       una función de prueba suave $\varphi$ de soporte compacto, demuestre que
       $\frac{d}{dt}\mathbb{E}\,\varphi(\mathbf{X}_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}_t) \cdot \mathbf{u}_t(\mathbf{X}_t)\big]$,
       que es la ecuación de continuidad en forma débil. ¿Dónde se utiliza la
       propiedad de la torre y dónde la hipótesis de Lipschitz?
    1. Sea $\pi_k$ el emparejamiento tras $k$ rondas. Demuestre que
       $\mathbb{E}_{\pi_k}\|\mathbf{x}_1 - \mathbf{x}_0\|^2$ es no creciente y
       está acotada inferiormente por $W_2^2$, por lo que converge.
    1. Demuestre que si una ronda no cambia nada, $\pi_{k+1} = \pi_k$, entonces
       $C = 0$ para $\pi_k$. Identifique el punto fijo en una dimensión.
    1. En dos dimensiones, empareje cada
       $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ con
       $\mathbf{R}\mathbf{x}_0$, donde $\mathbf{R}$ es la rotación de un cuarto
       de vuelta. Demuestre que los segmentos
       $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ nunca se cruzan
       (la matriz es invertible para todo $t$, porque sus valores propios son
       $(1 - t) \pm \mathrm{i}\, t$), de modo que $C = 0$ y reflow no cambia
       nada, mientras que el costo es
       $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ frente a
       $W_2^2 = 0$. ¿Para qué matrices $\mathbf{A}$ es la transformación lineal
       $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ el gradiente de una función
       convexa y, por tanto, un emparejamiento óptimo de
       $\mathcal{N}(\mathbf{0}, \mathbf{I})$ con su imagen?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-fixed-points`

<!--en:c6fa5d85-->
1. [code] **Un muestreador estocástico para un modelo de flow matching.** ●
    1. En la trayectoria recta $\alpha_t = 1 - t$, $\sigma_t = t$, invierta la
       :eqref:`eq_mdl-score-velocity` para obtener
       $\nabla \log p_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\, \mathbf{u}_t(\mathbf{x})\big)/t$.
    1. Demuestre que, para todo $g \ge 0$, la SDE
       $d\mathbf{X} = \big[\mathbf{u}_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p_t(\mathbf{X})\big] dt + g\, d\bar{\mathbf{W}}$,
       integrada desde $t = 1$ hasta $t = 0$ con un movimiento browniano
       $\bar{\mathbf{W}}$ que evoluciona hacia atrás en el tiempo, tiene las
       marginales $p_t$. Sustituya $\tau = 1 - t$, escriba la ecuación de
       Fokker-Planck en $\tau$ y utilice $\nabla \cdot (p \nabla \log p) = \Delta p$.
       ¿Por qué entra aquí el término del score con signo menos? Un campo de
       velocidades entrenado define, por tanto, una familia de muestreadores
       estocásticos.
    1. Implemente el muestreador con Euler-Maruyama para el campo entrenado de
       las dos lunas, con $g \in \{0, \tfrac12, 1\}$ y $K \in \{8, 32, 128\}$
       pasos. Evalúe el score solo en $t = 1, 1 - 1/K, \ldots, 1/K$, porque es
       singular en $t = 0$, e indique la distancia de energía al cuadrado de
       cada ejecución. ¿Qué valor de $g$ necesita menos pasos para una calidad
       dada? ¿Ayuda el ruido en $K = 8$?
    1. Repita el experimento con el campo obtenido tras reflow. Explique, a
       partir de la rectitud de sus trayectorias, por qué ninguna muestra
       estocástica en un paso puede igualar a su muestra determinista en un
       paso.
   :exlabel:`ex_mdl-flow-matching-transport-stochastic-sampler`

<!--en:8d978bc2-->
[Discusiones](https://d2l.discourse.group/t/36869)

<!--en:de8e941a-->
Flow matching, rectified flows y transporte óptimo<br>**trayectorias de distribuciones de probabilidad · flow matching condicional · diccionario score-velocidad · reflow · transporte óptimo de Wasserstein**

<!--en:b6ff0af8-->
::: {.slide title="¿Por qué necesitan tantos pasos los muestreadores de difusión?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:4e7e144b-->
- **Trayectorias de difusión curvas:** Las trayectorias de la ODE de flujo de probabilidad heredadas de la adición de ruido OU / VP-SDE se curvan en el tiempo. En la mezcla de esta sección recorren más del $90\%$ de su longitud por debajo de $t = 0.5$, y un solucionador necesita 20-50 pasos para seguirlas.

<!--en:d758b261-->
- **Ideal recto a velocidad constante:** Si las partículas se desplazan según $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ sin cruces ($\dot{\mathbf{x}}_t = \mathbf{x}_1 - \mathbf{x}_0$), un **único** paso de Euler ($h = 1$) es $100\%$ exacto.

<!--en:30fadf6b-->
- **Paradigma del flow matching:** Prescribir $p_t$ directamente y ajustar $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ a las velocidades por muestra mediante mínimos cuadrados.

<!--en:b1b57b59-->
::: {.slide title="Convención temporal: datos en t = 0 y ruido en t = 1"}

<!--en:50236848-->
[Reloj unificado del capítulo]{.kicker}

<!--en:ccf7df02-->
Para comparar la difusión basada en el score (§{sec_mdl-score-matching-diffusion-flow}) y el flow matching (§{sec_mdl-flow-matching-transport}) en igualdad de condiciones, este libro mantiene **un solo reloj** en todo momento: los datos $\mathbf{x}_0 \sim p_0$ se sitúan en $t = 0$, y el ruido gaussiano estándar $\mathbf{x}_1 = \boldsymbol{\epsilon} \sim p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ en $t = 1$.

<!--en:230e31fe-->
- **El muestreo integra de $t = 1$ a $t = 0$:** La velocidad $\mathbf{u}_t(\mathbf{x})$ apunta en la dirección directa de adición de ruido ($t: 0 \to 1$), por lo que un paso generativo de Euler resta $\Delta t\,\mathbf{u}_t(\mathbf{x})$.

<!--en:ea5879c0-->
- **Traducción de los artículos de flow matching:** La convención bibliográfica con ruido en $t = 0$ y datos en $t = 1$ se obtiene sustituyendo $t \mapsto 1 - t$, intercambiando $(\mathbf{x}_0, \mathbf{x}_1)$ y cambiando el signo de la velocidad $\mathbf{u} \mapsto -\mathbf{u}$.

<!--en:46f0cd6c-->
::: {.slide title="Trayectorias de distribuciones de probabilidad y campo de velocidades marginal"}

<!--en:49a0efea-->
[Formulación del flow matching]{.kicker}

<!--en:ead67c6c-->
Un campo de velocidades $\mathbf{u}_t: \mathbb{R}^d \to \mathbb{R}^d$ **realiza** una trayectoria de distribuciones de probabilidad $(p_t)_{t \in [0, 1]}$ entre $p_0$ y $p_1$ si el par satisface la ecuación de continuidad $\partial_t p_t + \nabla \cdot (p_t\,\mathbf{u}_t) = 0$. ¿Cómo construir $(p_t, \mathbf{u}_t)$ cuando $p_0$ solo se conoce mediante muestras?

<!--en:483186a9-->
- **Construir $p_t$ a partir de cúmulos condicionales:** Sea $\mathbf{z} \sim q$ una variable de condicionamiento (un punto de datos limpio $\mathbf{x}_0$ o un par acoplado $(\mathbf{x}_0, \mathbf{x}_1)$); se elige una densidad condicional tratable $p_t(\mathbf{x} \mid \mathbf{z})$ con velocidad conocida $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ que satisfaga $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla\cdot\big(p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\big)$.

<!--en:d5ed02ce-->
- **Proposición (la velocidad marginal es una media a posteriori):** La mezcla $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z}$ satisface la ecuación de continuidad $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ con la **velocidad marginal**:
  $$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\!\left[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \,\middle|\, \mathbf{x}_t = \mathbf{x}\right] = \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,\frac{p_t(\mathbf{x} \mid \mathbf{z})\,q(\mathbf{z})}{p_t(\mathbf{x})}\,d\mathbf{z}$$

<!--en:2b3c177e-->
- **Demostración en una línea:** Al derivar bajo la integral se obtiene $\partial_t p_t(\mathbf{x}) = -\nabla\cdot\int p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z} = -\nabla\cdot\big(p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})\big)$.

<!--en:c630b1e8-->
::: {.slide title="Teorema de flow matching condicional (CFM)"}

<!--en:43edd1f9-->
[Entrenamiento sin simulación]{.kicker}

<!--en:4b266ef8-->
Como la velocidad marginal es la media a posteriori $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$, el lema de regresión iguala los objetivos marginal y condicional salvo un suelo constante $C$:

<!--en:8576d6b7-->
- **Suelo de varianza por cruces $C$:** $C = \mathbb{E}[\operatorname{Var}(\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t)]$ se anula ($C = 0$) si y solo si trayectorias muestrales distintas nunca se cruzan.

<!--en:09cb8b65-->
::: {.slide title="Diccionario score-velocidad en trayectorias gaussianas"}

<!--en:42c84e26-->
[Unificación de difusión y flow matching]{.kicker}

<!--en:e794630f-->
En cualquier trayectoria gaussiana $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$, el score $\mathbf{s}$, el ruido $\hat{\boldsymbol{\epsilon}}$, el punto limpio $\hat{\mathbf{x}}_0$ y la velocidad $\mathbf{u}_t$ son conversiones afines entre sí:

<!--en:deb85976-->
- **Una sola media a posteriori:** Aprender $\mathbf{s}_{\boldsymbol{\theta}}$, $\hat{\boldsymbol{\epsilon}} = -\sigma_t\mathbf{s}$, $\hat{\mathbf{x}}_0 = (\mathbf{x} + \sigma_t^2\mathbf{s})/\alpha_t$ o $\mathbf{u}_{\boldsymbol{\theta}}$ entrena exactamente la misma esperanza condicional subyacente.

<!--en:06c1d693-->
::: {.slide title="Forma cerrada: dos puntos de datos en ±2"}

<!--en:9dc306cb-->
[Flow matching analítico]{.kicker}

<!--en:fc682c88-->
Se consideran dos puntos de datos $x_0 \in \{-a, +a\}$ ($a = 2$, probabilidad $\frac{1}{2}$ cada uno) emparejados **de forma independiente** con ruido $\epsilon \sim \mathcal{N}(0, 1)$ a lo largo de la trayectoria recta $x_t = (1 - t)x_0 + t\epsilon$ ($\dot{x}_t = \epsilon - x_0 = \frac{x_t - x_0}{t}$):

<!--en:c37df62b-->
- **Velocidad marginal exacta:** Por el teorema de Bayes, $\mathbb{E}[x_0 \mid x_t = x] = a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)$, de donde resulta:
  $$u_t(x) = \frac{x - a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)}{t}$$

<!--en:7442a4e5-->
- **Decisión tardía de modo ($t^* = 2\sqrt{2} - 2 \approx 0.83$):** La pendiente en el origen es $\partial_x u_t(0) = \frac{1}{t}\big(1 - \frac{(1-t)a^2}{t^2}\big)$. Desde $t = 1$ hasta $t^* = 0.83$, $\partial_x u_t(0) > 0$ atrae las partículas *hacia* $x = 0$; solo por debajo de $t^* = 0.83$ el origen las repele hacia $\pm 2$.

<!--en:974f7053-->
::: {.slide title="Por qué un paso de Euler colapsa pares independientes a 0"}

<!--en:b1785a1c-->
[Colapso en 1 paso]{.kicker}

<!--en:a6025d39-->
En $t = 1$, una muestra de ruido $\mathbf{x}_1 = \boldsymbol{\epsilon}$ no aporta información alguna sobre su dato emparejado $\mathbf{x}_0$ extraído de forma independiente, por lo que $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_1 = \mathbf{x}] = \mathbb{E}[\mathbf{x}_0]$ y $\mathbf{u}_1(\mathbf{x}) = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$. Un único paso de Euler de longitud $1$ de $t = 1$ a $t = 0$ lleva, por tanto, **todas** las muestras a la media de los datos $\mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\mathbf{x}_0] = \mathbf{0}$:

<!--en:ac4adb7a-->
::: {.slide title="Rectified flow: segmentos rectos que se cruzan"}

<!--en:3d6d655b-->
[Por qué se curva el flujo marginal]{.kicker}

<!--en:6b62505a-->
El **rectified flow** empareja $\mathbf{x}_0 \sim p_0$ y $\boldsymbol{\epsilon} \sim p_1$ a lo largo de segmentos rectos a velocidad constante $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ y entrena $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ por mínimos cuadrados frente a la diferencia constante $\boldsymbol{\epsilon} - \mathbf{x}_0$:

<!--en:96f0d904-->
- **Segmentos que se cruzan frente a flujos ODE sin cruces:** Cuando dos segmentos rectos $(\mathbf{x}_0, \boldsymbol{\epsilon})$ y $(\mathbf{x}_0', \boldsymbol{\epsilon}')$ se cruzan en $(\mathbf{x}, t)$, exigen dos velocidades distintas.

<!--en:fc2ebf4f-->
- **El promediado causa curvatura:** El campo marginal $\mathbf{u}_t(\mathbf{x})$ promedia las velocidades que se cruzan. Como una ODE lipschitziana tiene una única trayectoria por cada punto, las trayectorias integradas no pueden cruzarse: **se curvan alejándose unas de otras** e intercambian sus extremos.

<!--en:3cc041e9-->
::: {.slide title="Benchmark de dos lunas y distancia de energía al cuadrado"}

<!--en:8c0c25b7-->
[Evaluación de la calidad de las muestras en 2D]{.kicker}

<!--en:48748b9e-->
Para evaluar el flow matching en $\mathbb{R}^2$, se estandarizan $8{,}192$ puntos de entrenamiento de la distribución de dos lunas y se mide la distancia entre distribuciones respecto a $2{,}048$ puntos reservados mediante la **distancia de energía al cuadrado**:

<!--en:4d073528-->
- **Calibración de la métrica:** Dos muestras independientes de tamaño $2{,}048$ de la distribución de datos real obtienen una puntuación a unas pocas milésimas de cero, mientras que colapsar todas las muestras sobre la media de los datos $\mathbf{0}$ (lo que hace 1 paso de Euler del campo independiente exacto) obtiene $\approx 0.9$.

<!--en:40f3d9ed-->
::: {.slide title="Predicción del suelo de la pérdida CFM antes del entrenamiento"}

<!--en:59d9b795-->
[El suelo de varianza por cruces]{.kicker}

<!--en:87bead3e-->
Antes de entrenar cualquier red neuronal, se puede calcular el suelo irreducible exacto de la pérdida CFM por coordenada, $C = \frac{1}{2}\mathbb{E}_{t, \mathbf{x}_t}\big[\operatorname{Var}(\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_t)\big]$, promediando la varianza a posteriori de $\mathbf{x}_0$ sobre los $8{,}192$ puntos de entrenamiento:

<!--en:9116056d-->
- **Casi el 70 % de la varianza objetivo total es suelo:** Como los segmentos rectos independientes se cruzan profusamente entre las dos lunas y $\mathcal{N}(\mathbf{0}, \mathbf{I})$, $C \approx 1.37$ del segundo momento objetivo total de $2.00$ por coordenada corresponde al desacuerdo irreducible por cruces.

<!--en:c6f89555-->
::: {.slide title="Entrenamiento de rectified flow con pares independientes"}

<!--en:7767e746-->
[Alcance de la meseta por cruces]{.kicker}

<!--en:e8475b34-->
Entrenamiento de un MLP con activación `tanh` y 2 capas ocultas (256 unidades por capa) con Adam y decaimiento de la tasa de aprendizaje por coseno durante $10{,}000$ minilotes de $2{,}048$ pares independientes $(\mathbf{x}_0, \boldsymbol{\epsilon})$:

<!--en:bb537e50-->
- **Por qué una pérdida de $1.4$ es un buen ajuste:** Por el teorema de CFM, $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$. La pérdida final de la red de $\approx 1.40$ se sitúa solo unas pocas centésimas por encima del suelo poblacional $C \approx 1.37$, lo que implica $\mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) \approx 0.03$ por coordenada.

<!--en:12e273c9-->
::: {.slide title="Calidad de las muestras frente a pasos de Euler en dos lunas"}

<!--en:86481fc6-->
[Error de discretización frente a error del campo]{.kicker}

<!--en:69b78d3c-->
Integración del campo de velocidades entrenado $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ hacia atrás desde $t = 1$ hasta $t = 0$ sobre $2{,}048$ puntos de ruido con $K \in \{1, 2, 4, 8, 16, 32, 64\}$ pasos de Euler:

<!--en:8d70307b-->
- **Colapso en 1 paso ($K = 1$, $\mathcal{E}^2 \approx 0.7$):** Refleja el colapso teórico hacia la media de los datos $\mathbf{0}$.

<!--en:03452278-->
- **Penalización por curvatura ($K = 16\text{–}32$, $\mathcal{E}^2 \le 0.01$):** Seguir las trayectorias curvas inducidas por el emparejamiento independiente requiere 16-32 evaluaciones de la red por muestra.

<!--en:eccfed89-->
::: {.slide title="Visualización de 1, 2, 8 y 32 pasos de Euler en dos lunas"}

<!--en:f84d987b-->
[Error del solucionador frente a error de la red]{.kicker}

<!--en:8bc0d1c0-->
Representar las nubes de puntos generadas según el número de pasos separa el error de discretización del solucionador del error de aproximación de la red:

<!--en:370ccd58-->
Aumentar el número de pasos de $K = 1$ a $K = 8$ despliega la nube centrada en la media en dos medias lunas, y $K = 32$ elimina la mayoría de los puntos dispersos entre ellas (suprimiendo el error de truncamiento de Euler). Las medias lunas ligeramente más gruesas y los pocos puntos sueltos que quedan con $K = 32$ no desaparecen al añadir pasos: provienen del exceso de pérdida de regresión de $\approx 0.03$ por encima del suelo $C$.

<!--en:bae04127-->
::: {.slide title="Reflow: enderezamiento de flujos por reemparejamiento del modelo"}

<!--en:8bda1188-->
[Reemparejamiento en rectified flow]{.kicker}

<!--en:1788e907-->
**Reflow** integra la ODE entrenada desde el ruido $\mathbf{Z}_1 = \mathbf{X}_1 \sim p_1$ hasta $t = 0$ para obtener pares deterministas $(\mathbf{Z}_0, \mathbf{Z}_1)$ y reentrena sobre sus cuerdas rectas:

<!--en:8763b38d-->
- **Conservación de marginales y reducción de costo:** Aplicar la desigualdad de Jensen sobre el tiempo y sobre la distribución a posteriori $\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]$ garantiza un menor costo de transporte convexo y elimina los cruces de segmentos ($C \to 0$).

<!--en:4e998bd2-->
::: {.slide title="Una ronda de reflow reduce la pérdida de 1.4 a menos de 0.001"}

<!--en:c2b6acda-->
[Eliminación de los cruces de segmentos]{.kicker}

<!--en:2bd0eb15-->
Generación de $8{,}192$ pares acoplados $(\hat{\mathbf{x}}_0(\boldsymbol{\epsilon}), \boldsymbol{\epsilon})$ al integrar la primera red durante $32$ pasos de Euler y reentrenamiento de exactamente la misma arquitectura sobre estos extremos reemparejados:

<!--en:2aa9d14e-->
- **Desaparición del suelo por cruces:** Como las trayectorias del flujo ODE determinista nunca se cruzan, las cuerdas rectas que unen $\boldsymbol{\epsilon}$ con $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ casi nunca se cruzan en el espacio-tiempo, lo que desploma el suelo de la pérdida de entrenamiento de $1.37$ a menos de $0.001$.

<!--en:9ba6ce66-->
::: {.slide title="Tras una ronda de reflow, 1 paso iguala a 32 pasos"}

<!--en:b060e29e-->
[Medición del reflow en dos lunas]{.kicker}

<!--en:1e5e5c14-->
Comparación entre la red original y la obtenida con reflow en $K \in \{1, 2, 32\}$ pasos de Euler y en costos de desplazamiento de pares:

<!--en:1bb33926-->
- **Aceleración de 32× en evaluación:** Un **solo paso de Euler** de la red obtenida con reflow alcanza la misma distancia de energía al cuadrado ($\le 0.002$, la resolución de la métrica) que $32$ pasos del modelo original, mientras que la longitud cuadrática media de los pares cae aproximadamente $13\times$ ($\approx 4.0 \to \approx 0.3$, muy por debajo de la cota teórica $4.00 - 2.75 = 1.25$).

<!--en:d7a8fb2c-->
::: {.slide title="Medición de la rectitud de trayectorias mediante desviación respecto a la cuerda"}

<!--en:3db9fce9-->
[Enderezamiento geométrico]{.kicker}

<!--en:fb969edc-->
¿Cuánto se desvían las trayectorias ODE de $32$ pasos del segmento recto (cuerda) que conecta su inicio de ruido $\mathbf{Z}_1$ con su extremo de datos generado $\mathbf{Z}_0$?

<!--en:7afeeb92-->
- **Trayectorias unas 50× más rectas:** Las trayectorias originales se curvan hacia el origen $\mathbf{0}$ antes de desviarse hacia las lunas (desviación media respecto a la cuerda de $0.25$), mientras que las obtenidas con reflow siguen líneas casi rectas (desviación media respecto a la cuerda de $\approx 0.005$).

<!--en:cd92c348-->
::: {.slide title="Transporte óptimo, distancia de Wasserstein y rotaciones"}

<!--en:a240bc11-->
[Acoplamientos estáticos frente a dinámicos]{.kicker}

<!--en:c50b132c-->
Un **acoplamiento** $\pi \in \Pi(p_0, p_1)$ es una distribución conjunta con marginales $p_0$ y $p_1$, y la **distancia de Wasserstein de orden 2** al cuadrado es el desplazamiento cuadrático medio mínimo entre todos los acoplamientos:

<!--en:af709b4f-->
- **Ordenamiento monótono en 1D frente a carrusel de un cuarto de vuelta en 2D:** En 1D, conservar el orden sin cruces basta para la optimalidad ($W_2^2(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)) = m^2 + (s - 1)^2 = 1$ para $m=0, s=2$, frente a $5$ con pares independientes).

<!--en:88bed06c-->
- **Por qué la ausencia de cruces no basta en $\mathbb{R}^d$ ($d \ge 2$):** Emparejar $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ con su rotación de $90^\circ$, $\mathbf{R}\mathbf{x}_0$, produce segmentos rectos $((1-t)\mathbf{I} + t\mathbf{R})\mathbf{x}_0$ que **nunca se cruzan** ($C = 0$, un punto fijo de reflow), pero tienen un costo $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ cuando $W_2^2 = 0$. Por el **teorema de Brenier**, una aplicación óptima debe ser el gradiente de una función convexa $\nabla\psi$ (matriz jacobiana simétrica), mientras que $\mathbf{R} \ne \mathbf{R}^\top$ tiene rotacional.

<!--en:95acb3f1-->
::: {.slide title="Teorema: transporte óptimo dinámico (Benamou-Brenier)"}

<!--en:1cd6fdda-->
[Cota inferior de la energía cinética]{.kicker}

<!--en:c914b350-->
¿Cómo se relaciona la distancia de Wasserstein estática $W_2^2(p_0, p_1)$ con los campos de velocidades continuos $\mathbf{u}_t(\mathbf{x})$ aprendidos por el flow matching?

<!--en:d9071ba9-->
**Teorema (Benamou-Brenier, 2000):** Entre todos los pares admisibles $(p_t, \mathbf{u}_t)$ que resuelven la ecuación de continuidad $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ de $p_0$ a $p_1$, la **energía cinética** mínima es igual a $W_2^2(p_0, p_1)$:
$$W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \int_{\mathbb{R}^d} \|\mathbf{u}_t(\mathbf{x})\|^2\,p_t(\mathbf{x})\,d\mathbf{x}\,dt$$
y se alcanza al mover cada par $(\mathbf{x}_0, \mathbf{x}_1)$ del acoplamiento óptimo de Brenier $\pi^\star$ en línea recta a velocidad constante ($C = 0$, exacto en $1$ paso de Euler).

<!--en:687e3afa-->
::: {.slide title="Orden del solucionador frente a ubicación de la malla temporal a igual presupuesto"}

<!--en:f1752f58-->
[Euler frente a Heun en la ODE de flujo de probabilidad]{.kicker}

<!--en:79c06b55-->
Al muestrear de una ODE de flujo de probabilidad curva con un presupuesto ajustado de $10$ a $80$ evaluaciones de la función (NFE), ¿supera siempre **Heun** de segundo orden ($2$ NFE/paso) a **Euler** de primer orden ($1$ NFE/paso)?

<!--en:14aecf94-->
- **Sensibilidad a la malla:** En una **malla uniforme**, Euler supera a Heun con 10 y 20 NFE. En una **malla cuadrática** $t_k = (1 - k/K)^2$ concentrada cerca del extremo de los datos $t = 0$, Heun gana con todos los presupuestos y reduce el error con 10 NFE a aproximadamente $0.034$.

<!--en:773d83c4-->
::: {.slide title="Por qué Euler lidera en mallas uniformes: cancelación de errores" layout="tall-output"}

<!--en:d30a4c4f-->
[Diagnóstico de los errores de paso]{.kicker}

<!--en:e721b421-->
Descomponer el error terminal en contribuciones de paso con signo $c_k$ propagadas hasta $t = 0$ muestra cómo interactúa la ubicación de la malla con el orden del solucionador:

<!--en:550e3d76-->
- **La mayor parte del movimiento llega tarde:** Las trayectorias recorren $>90\%$ de su longitud por debajo de $t = 0.5$; cerca de $t = 1$ la distribución es casi $\mathcal{N}(0, 1)$, por lo que los pasos uniformes gastan la mitad del presupuesto de NFE por encima de $t = 0.5$ en $<10\%$ del recorrido.

<!--en:264a8207-->
- **Cancelación accidental de signos:** Los errores absolutos de paso de Euler $\sum_k |c_k|$ son al menos aproximadamente $2\times$ los de Heun en ambas mallas, pero los signos opuestos cancelan el $88\%$ en la malla uniforme (fracción sobreviviente de $0.12$). Concentrar los pasos cerca de $t = 0$ permite que domine la exactitud $O(h^2)$ de Heun.

<!--en:774f5804-->
::: {.slide title="Repaso de conceptos: flow matching, reflow y transporte"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:250ced7e-->
Comprobar la comprensión de flow matching condicional, reflow y transporte óptimo:

<!--en:20923ef6-->
1. **Un paso de Euler con emparejamiento independiente:** Para un conjunto de datos en $\mathbb{R}^d$ con media $\boldsymbol{\mu} = (3, -1)$ emparejado de forma independiente con $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ a lo largo de $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, ¿adónde envía cada punto de ruido un único paso de Euler desde $t = 1$ hasta $t = 0$ con la velocidad marginal exacta $\mathbf{u}_1(\mathbf{x})$?

<!--en:10a07107-->
2. **Optimalidad del reflow en 1D:** Con datos 1D $p_0$ y ruido gaussiano $p_1$, ¿por qué **una** ronda de reflow exacto alcanza siempre el acoplamiento de transporte óptimo exacto en $W_2$ con suelo de la pérdida $C = 0$?

<!--en:57f423aa-->
3. **Puntos fijos del reflow en 2D:** Dar un ejemplo de un acoplamiento en 2D entre $p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ y $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ cuyos segmentos rectos nunca se crucen ($C = 0$, por lo que reflow no lo modifica) aunque su costo de transporte sea estrictamente mayor que $W_2^2(p_0, p_1) = 0$.

<!--en:fa6dac62-->
::: {.slide title="Repaso de conceptos: flow matching, reflow y transporte (cont.)"}

<!--en:26a317d8-2-->
[Repaso de conceptos]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:0c1d6ab0-->
1. En $t = 1$, $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0] = \mathbf{x} - \boldsymbol{\mu}$. Un paso de Euler $\mathbf{x} - 1 \cdot \mathbf{u}_1(\mathbf{x}) = \boldsymbol{\mu} = (3, -1)$ colapsa todos los puntos en la media de los datos.

<!--en:daf4f6b1-->
2. En 1D, las trayectorias de una ODE lipschitziana no pueden cruzarse, por lo que la aplicación de flujo $\Phi_{1 \to 0}$ es estrictamente creciente (monótona). En 1D, la única aplicación monótona es el acoplamiento por ordenación de cuantiles, que es el gradiente de una función convexa y minimiza todo costo de transporte convexo ($W_2^2$).

<!--en:652cb388-->
3. El emparejamiento por rotación de $90^\circ$, $\mathbf{x}_1 = \mathbf{R}\mathbf{x}_0$ con $\mathbf{R} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$: la matriz $(1-t)\mathbf{I} + t\mathbf{R}$ es invertible para todo $t \in [0, 1]$ (valores propios $(1-t) \pm \mathrm{i}t \ne 0$), por lo que los segmentos nunca se cruzan ($C = 0$), pero $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4 > W_2^2 = 0$.

<!--en:12176db9-->
::: {.slide title="Resumen: flow matching, reflow y transporte óptimo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f500b488-->
| Concepto / Teorema | Forma matemática | Papel en el modelado generativo y en sistemas |

<!--en:2afa6355-->
| **Velocidad marginal** | $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}\big]$ | La media a posteriori de las velocidades por muestra satisface $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ |

<!--en:8fcff639-->
| **Teorema de CFM** | $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$ | Entrena $\mathbf{u}_{\boldsymbol{\theta}}$ por mínimos cuadrados sin simulación; el suelo $C$ mide los cruces de trayectorias |

<!--en:dc2082bc-->
| **Identidad score-velocidad** | $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\mathbf{x} - (\sigma_t\dot{\sigma}_t - \sigma_t^2\frac{\dot{\alpha}_t}{\alpha_t})\nabla\log p_t$ | Convierte cualquier predictor de ruido o de score de difusión en una velocidad de flujo sin reentrenar |

<!--en:249131f9-->
| **Rectified flow y reflow** | $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, reemparejar $(\mathbf{Z}_0, \mathbf{Z}_1)$ | Elimina cruces ($C \to 0$), reduce el costo $\mathbb{E}\,c(\mathbf{Z}_1 - \mathbf{Z}_0)$ y permite generación con Euler en 1 paso |

<!--en:75e8328f-->
| **Teorema de Benamou-Brenier** | $W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \mathbb{E}_{p_t}\|\mathbf{u}_t\|^2\,dt$ | La energía cinética mínima es igual a $W_2^2$ y se alcanza con aplicaciones de Brenier rectilíneas a velocidad constante |
