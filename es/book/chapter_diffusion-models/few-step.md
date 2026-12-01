<!--en:5b1cad36-->
# Generación en pocos pasos

<!--en:1c229abd-->
Un modelo de difusión genera una muestra mediante llamadas repetidas a su red.
Los muestreadores de la :numref:`sec_diffusion-samplers` redujeron las mil
llamadas de la cadena ancestral a unas cincuenta, y los modelos latentes de la
:numref:`sec_diffusion-latent` abarataron cada llamada, pero cincuenta siguen
siendo cincuenta, mientras que el generador de una GAN (:numref:`chap_gans`)
solo necesitaba una. ¿Por qué no dar un único paso largo? Porque falla, y no
por falta de una buena red: incluso con el campo de velocidades exacto, un solo
paso de Euler de la ecuación diferencial ordinaria de flujo de probabilidad
envía cada punto inicial a la media de los datos
(:numref:`sec_diffusion-integration`). En una mezcla de tres nubes, ese punto
queda entre ellas, donde no hay datos.

<!--en:850f78ed-->
Una velocidad indica al muestreador en qué dirección moverse; un único paso
necesita saber dónde terminará. Por ello, hacemos que la red aprenda la
solución de la ODE en lugar de su miembro derecho: una aplicación que lleva un
punto en un instante dado al lugar que ocupa su trayectoria en un instante
anterior. :citet:`Song.Dhariwal.Chen.ea.2023` aprendieron el salto hasta los
datos al destilar un modelo de difusión entrenado, el *maestro* (en inglés,
teacher), en una nueva red, el *estudiante* (en inglés, student), y llamaron a
este estudiante *modelo de consistencia*. :citet:`Geng.Deng.Bai.ea.2025`
aprendieron saltos sobre cualquier intervalo únicamente a partir de los datos y
llamaron al método *MeanFlow*. El entrenamiento sigue siendo una regresión con
una sola red y el mismo ruido produce siempre la misma muestra, de modo que el
estudiante se puede comparar con el maestro imagen por imagen. En la
:numref:`sec_gan_beyond`, en cambio, se entrenaron generadores de un paso
frente a un crítico; volveremos a esa vía al final. Primero veremos qué hacen
mal uno y unos pocos pasos de Euler; después deduciremos una única pérdida para
ambos métodos y entrenaremos estudiantes en el ejemplo a lo largo del capítulo
y en Fashion-MNIST.

<!--en:521b2d3b-->
## Pasos largos de Euler

<!--en:a9700a6f-->
En un campo exacto, un paso largo de Euler comete un solo error: sigue la
tangente mientras la trayectoria se curva. En $t = 1$ este error alcanza su
máximo: desde cualquier punto inicial la velocidad apunta hacia la media de los
datos, y un paso de longitud uno aterriza allí
(:numref:`sec_diffusion-integration`). Los pasos posteriores parten de puntos
que ya han empezado a decantarse por un modo y apuntan mejor, pero cada uno
sigue cortando la curva en línea recta.

<!--en:4d26998e-->
### Pasos de Euler sobre el campo exacto

<!--en:54548251-->
La :numref:`sec_diffusion-integration` mostró uno, diez y cien pasos; ¿qué
producen dos y cuatro? `mix.velocity` evalúa el campo exacto de la mezcla,
`d2l.make_pred` lo convierte en el predictor que integra `d2l.ode_sample`, y
ejecutamos el método de Euler con 1, 2, 4 y 10 pasos desde los mismos 20 000
puntos iniciales gaussianos. Las filas de dos y cuatro pasos constituyen el
nivel de referencia que los estudiantes de esta sección deben superar.

<!--en:1fe83372-->
Un paso coloca todas las muestras en la media $(-0.5, -0.7)$, que `summary`
cuenta como muestras desviadas y asigna al modo más cercano, el de mayor peso:
de ahí los pesos 1/0/0. Dos pasos alcanzan los modos, pero dejan cerca de una
cuarta parte de las muestras entre ellos, con pesos aproximados de
0.64/0.22/0.14 en lugar de 0.5/0.3/0.2. El primer medio paso sigue apuntando a
la media, que está más cerca del modo de mayor peso, por lo que ese modo gana
masa. Cuatro pasos aún dejan alrededor de un 6.5 % de muestras desviadas, y
diez alrededor de un 2 %, frente a cerca de un 1 % en los propios datos. Con un
campo exacto, ese exceso es el error del paso.

<!--en:e53c3e6a-->
### Reflow

<!--en:f9300b8c-->
¿Por qué se curvan las trayectorias? Cada ejemplo de entrenamiento une un punto
de datos con un vector de ruido extraído de forma independiente mediante un
segmento recto, pero los segmentos de distintos ejemplos se cruzan. Donde se
cruzan, el campo promedia sus direcciones, y las trayectorias, que no pueden
cruzarse, se curvan unas alrededor de otras (:numref:`sec_mdl-rectified-flow`).
La curvatura proviene del emparejamiento entre el ruido y los datos, no de la
pérdida.

<!--en:2dce239f-->
*Reflow* :cite:`Liu.Gong.Liu.2022` cambia ese emparejamiento. Empareja cada
vector de ruido con la muestra que alcanza un modelo entrenado a partir de él y
vuelve a entrenar la red con esos pares. Cada nuevo segmento es la cuerda de
una trayectoria del modelo anterior y, como esas trayectorias nunca se cruzan,
sus cuerdas rara vez lo hacen. La :numref:`subsec_mdl-reflow` demuestra que
Reflow con el campo exacto conserva la distribución de datos y nunca aumenta el
costo de transporte, y que en los datos de dos lunas un solo paso de Euler del
modelo obtenido con Reflow rinde tan bien como muchos pasos del original.

<!--en:b6af0b58-->
Un campo entrenado debilita esa garantía. Los nuevos pares terminan en las
muestras del modelo, no en los datos reales, de modo que el modelo obtenido con
Reflow hereda los errores del original: en el conjunto de dos lunas reproduce
las muestras del original con todos sus defectos (:numref:`subsec_mdl-reflow`),
y un modelo de imágenes transmite de la misma forma cada imperfección de sus
muestras. Además, cada ronda cuesta una ejecución de entrenamiento completa, y
los mejores resultados en un paso de :citet:`Liu.Gong.Liu.2022` siguieron
proviniendo de destilar el modelo obtenido con Reflow. El resto de esta sección
cambia lo que devuelve la red en lugar de cómo se emparejan los datos.

<!--en:a37a065d-->
## Aplicaciones de flujo

<!--en:40ace210-->
Un modelo de velocidad indica hacia dónde apunta una trayectoria; una
aplicación de flujo indica adónde llega.

<!--en:269eef68-->
### La integral de la velocidad

<!--en:1c48246f-->
Integremos la ecuación diferencial ordinaria de flujo de probabilidad
$d\mathbf{x}_\tau / d\tau = \mathbf{u}_\tau(\mathbf{x}_\tau)$ desde un punto
$\mathbf{x}$ en el instante $t$ hacia atrás hasta un instante anterior
$s \leq t$. El punto al que llega es la *aplicación de flujo* (en inglés, flow
map) $\Phi_{t \to s}(\mathbf{x})$. Para un campo lipschitziano en $\mathbf{x}$,
la aplicación de flujo exacta es una biyección
(:numref:`sec_mdl-vector-fields-trajectories`), y el muestreador que buscamos
es $\Phi_{1 \to 0}$.

<!--en:55ce71ad-->
Al integrar la ODE a lo largo de la trayectoria $\mathbf{x}_\tau$ que pasa por
$\mathbf{x}_t$, la aplicación de flujo se expresa como un desplazamiento,

<!--en:3c363139-->
donde $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ es la *velocidad media* a lo largo
de la trayectoria entre ambos instantes. El método de Euler la sustituye por la
velocidad inicial, $\mathbf{u}_t(\mathbf{x}_t)$, con un error que crece con el
paso (:numref:`sec_mdl-euler-runge-kutta`). En un intervalo de longitud cero
ambas coinciden, $\bar{\mathbf{u}}(\mathbf{x}, t, t) = \mathbf{u}_t(\mathbf{x})$,
de modo que una red para $\bar{\mathbf{u}}$ es un modelo de velocidad con una
entrada adicional: el instante final.

<!--en:332f2d8a-->
El caso más sencillo muestra qué sabe la velocidad media que la velocidad
instantánea ignora. Supongamos que los datos son unidimensionales y gaussianos
con media $m$ y desviación estándar $\varsigma$. Entonces $x_t$ es gaussiana
con media $(1 - t)\, m$ y desviación estándar
$k_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$. En una dimensión las trayectorias
no pueden adelantarse entre sí, por lo que el flujo conserva el cuantil de cada
punto, y en una distribución gaussiana el cuantil queda determinado por la
posición estandarizada $(x - (1 - t) m) / k_t$. La aplicación de flujo es, por
tanto, afín:

<!--en:230810bd-->
Con $m = 2$ y $\varsigma = 0.5$, el salto completo $\Phi_{1 \to 0}(x) = 2 +
0.5\, x$ transforma el ruido gaussiano estándar en los datos
$\mathcal{N}(2, 0.5^2)$, con velocidad media $\bar{u}(x, 0, 1) = 0.5\, x - 2$.
La velocidad inicial es $u_1(x) = x - 2$, y su paso de Euler devuelve 2 para
todo $x$. La velocidad media elimina solo la mitad del ruido, porque la otra
mitad de su dispersión debe conservarse como la dispersión de los datos.

<!--en:2feb08c7-->
¿Cómo puede una red aprender $\Phi$ cuando nadie puede darle sus valores?
Mediante una identidad que solo satisface la verdadera aplicación de flujo,
convertida en una pérdida. Existe una identidad para cada forma de desplazar
los dos instantes a lo largo de una trayectoria
(:numref:`fig_diffusion-flow-map`). Sea $\mathbf{x}_\tau$ la trayectoria que
pasa por $\mathbf{x}$ en el instante $t$, y sean $s \leq r \leq t$.

<!--en:30435d4c-->
La identidad *composicional* afirma que dos saltos equivalen a uno:
$\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x})) = \Phi_{t \to s}(\mathbf{x})$.
Una pérdida construida a partir de ella no necesita ninguna derivada, solo el
modelo en un instante intermedio, y su valor objetivo es tan exacto como los
saltos más cortos a partir de los cuales se construye. La destilación
progresiva :cite:`Salimans.Ho.2022` y los modelos de atajo (en inglés, shortcut
models) :cite:`Frans.Hafner.Levine.ea.2025` la emplean.

<!--en:c9cf5b9f-->
La identidad *lagrangiana* fija el inicio y desplaza el final. El punto
transformado se mueve entonces con el campo, como una partícula:
$\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$.
Una pérdida basada en ella necesita la velocidad en el punto donde aterriza el
salto. Un ejemplo de entrenamiento solo proporciona su velocidad condicional en
su propio $\mathbf{x}_t$, por lo que un maestro debe suministrar la velocidad
en ese punto, o bien la propia aplicación de flujo (ejercicio
:exref:`ex_few-step-lagrangian`).

<!--en:843e9b63-->
La identidad *euleriana* fija el final y desliza el inicio a lo largo de la
trayectoria: todos los puntos de una misma trayectoria se proyectan al mismo
lugar,

<!--en:f41aab77-->
Una pérdida basada en ella necesita un producto jacobiana-vector y la
velocidad en el inicio, donde el ejemplo de entrenamiento ya dispone de una;
además, su valor objetivo solo involucra un único par de instantes, sin
instante intermedio ni tamaño de paso.

<!--en:e4d43372-->
En el ejemplo gaussiano se pueden comprobar las tres a mano: los cocientes
$k_s / k_t$ se componen; el punto $\Phi_{t \to s}(x)$, al seguirlo conforme
varía $s$, conserva su posición estandarizada y se mueve así como un punto del
flujo; y la posición estandarizada es constante a lo largo de una trayectoria.

<!--en:e2ccd38d-->
![La aplicación de flujo. Izquierda: trayectorias de la ecuación diferencial ordinaria de flujo de probabilidad para una mezcla unidimensional de dos gaussianas, desde el ruido en $t = 1$ (arriba) hasta los datos en $t = 0$ (abajo); la cuerda de $(\mathbf{x}_t, t)$ a $(\mathbf{x}_s, s)$ es un salto de la aplicación de flujo. Derecha, sobre una misma trayectoria: dos saltos a través de $r$ equivalen a uno (composicional); inicio fijo en $t$ con final móvil (lagrangiana); final fijo en $s$ con inicio móvil (euleriana).](../img/mdl-diffusion-flow-map.svg)

<!--en:2324de23-->
Junto con la condición en $s = t$, donde la aplicación es la identidad y su
pendiente respecto a $s$ es la velocidad, cada identidad determina la aplicación
de flujo. Solo difieren en lo que debe calcular la pérdida. La composición es
la más sencilla; la identidad euleriana es la única que no necesita ni un
instante intermedio ni una velocidad en el punto de llegada, sino un producto
jacobiana-vector. Tanto los modelos de consistencia como MeanFlow
utilizan la identidad euleriana; :citet:`Boffi.Albergo.VandenEijnden.2025`
clasifican los métodos de pocos pasos según la identidad que imponen.

<!--en:b6303e1c-->
### Modelos de consistencia

<!--en:0dd99107-->
El primer método basado en aplicaciones de flujo conservó únicamente el salto
hasta los datos. Un *modelo de consistencia* :cite:`Song.Dhariwal.Chen.ea.2023`
es una red $f(\mathbf{x}, t)$ entrenada para devolver $\Phi_{t \to 0}(\mathbf{x})$
en todo instante. Su condición de entrenamiento exige que la salida no cambie
cuando la entrada se desplaza a lo largo de una trayectoria:
$\frac{d}{dt} f(\mathbf{x}_t, t) = \mathbf{0}$ con $f(\mathbf{x}, 0) = \mathbf{x}$,
es decir, la identidad euleriana de la :eqref:`eq_diffusion-eulerian` en
$s = 0$.

<!--en:3eae2600-->
En la *destilación de consistencia*, Song et al. hacen que el maestro dé un
paso de la ODE entre instantes vecinos de una cuadrícula y exigen que las
salidas del estudiante coincidan en ambos puntos. La salida en el instante
anterior sirve como valor objetivo; se mantiene fija y se calcula con una media
móvil de los pesos del estudiante. Al refinar la cuadrícula, la diferencia
dividida por el paso se convierte en la derivada anterior, que
:citet:`Lu.Song.2025` utilizan directamente. El *entrenamiento de consistencia*
no necesita maestro: sustituye la velocidad del maestro por la velocidad
$\boldsymbol\epsilon - \mathbf{x}_0$ del segmento recto de cada ejemplo de
entrenamiento, la velocidad condicional del flow matching.

<!--en:72593339-->
Una sola evaluación de un modelo de consistencia produce una muestra. Una
segunda evaluación no puede saltar de $t = 1$ a $t = 0.5$, porque el modelo
solo sabe dónde terminan las trayectorias. En su lugar, *vuelve a añadir ruido*
(en inglés, re-noising): devuelve la muestra a $t = 0.5$ con ruido nuevo,
$\mathbf{x}_{0.5} = 0.5\, \mathbf{x}_0 + 0.5\, \boldsymbol\epsilon'$, y la
proyecta de nuevo hacia los datos desde un punto donde las trayectorias se
curvan menos. Una aplicación de flujo con ambos instantes no necesita volver a
añadir ruido: dos evaluaciones son dos saltos a lo largo de una misma
trayectoria, y la muestra sigue dependiendo únicamente del ruido inicial.

<!--en:5ed1008e-->
### La velocidad media y la identidad de MeanFlow

<!--en:234bb6b8-->
Expresar la aplicación de flujo mediante la velocidad media de la
:eqref:`eq_diffusion-flow-map` convierte la identidad euleriana en un objetivo
de regresión. Multiplicamos la velocidad media por la longitud de su intervalo,
lo que da la integral de la velocidad, y derivamos respecto a $t$ a lo largo de
la trayectoria manteniendo $s$ fijo:

<!--en:e534d2e7-->
La regla del producto en el miembro izquierdo da la *identidad de MeanFlow* de
:citet:`Geng.Deng.Bai.ea.2025`,

<!--en:6b4c4de3-->
La velocidad media es la velocidad inicial corregida según la rapidez con que
cambia esa media al deslizar el inicio a lo largo de la trayectoria. Al
sustituir la :eqref:`eq_diffusion-flow-map` en la
:eqref:`eq_diffusion-eulerian` se comprueba que ambas identidades son
equivalentes. La derivada total es
$\partial_t \bar{\mathbf{u}} + (\nabla_{\mathbf{x}} \bar{\mathbf{u}})\,
\mathbf{u}_t$, el producto jacobiana-vector de la red
$(\mathbf{x}, t) \mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ con la tangente
$(\mathbf{u}_t, 1)$, que la diferenciación en modo directo calcula junto con la
salida aproximadamente al costo de una pasada hacia atrás. Así, un paso de
entrenamiento cuesta aproximadamente una pasada hacia atrás más que un paso de
un modelo de velocidad, además de una evaluación del maestro cuando lo hay.

<!--en:1d0eabaf-->
La identidad se convierte en una pérdida al ajustar la red por regresión a su
miembro derecho, calculado con la propia red y mantenido fijo. La velocidad
marginal $\mathbf{u}_t$ no está disponible, pero existen dos sustitutos. Un
maestro proporciona su estimación $\hat{\mathbf{u}}$ de
$\mathbf{u}_t(\mathbf{x}_t)$. Sin maestro, sirve la velocidad condicional
$\boldsymbol\epsilon - \mathbf{x}_0$ del ejemplo de entrenamiento, por la misma
razón que hace funcionar el flow matching. El valor objetivo es afín en la
velocidad, tanto de forma directa como a través de la tangente del producto
jacobiana-vector. Por tanto, al promediarlo sobre los ejemplos que
podrían haber producido $\mathbf{x}_t$, se obtiene el valor objetivo con
$\mathbf{u}_t(\mathbf{x}_t)$ en lugar de la velocidad condicional, y el error
cuadrático se minimiza precisamente en ese promedio. Si denotamos por
$\mathbf{u}_{\textrm{ref}}$ la velocidad utilizada, la *velocidad de
referencia*, la pérdida en un punto de entrenamiento es

<!--en:7879cfa7-->
donde $\mathrm{sg}$, la *detención del gradiente* (en inglés, stop-gradient),
señala una cantidad que se trata como constante al derivar la pérdida. Es
indispensable para el argumento de promediado anterior, que solo se cumple si
la red interviene en la pérdida únicamente a través de la predicción. Si se
derivara a través del valor objetivo, la red podría reducir la pérdida
alterando la matriz jacobiana dentro de dicho objetivo —lo que cambia cuánto
varía el valor objetivo entre ejemplos— en lugar de satisfacer la identidad
(ejercicio :exref:`ex_few-step-stop-gradient`). De todos los pasos de la
deducción, este es el que más fácilmente sale mal al reimplementarlo, ya que el
código con detención del gradiente y sin ella difiere en una sola llamada.

<!--en:80bf9430-->
La llamada es `.detach()`.

<!--en:d31efb89-->
La llamada es `jax.lax.stop_gradient`.

<!--en:15b4f873-->
La pérdida deja dos decisiones abiertas: de dónde proviene
$\mathbf{u}_{\textrm{ref}}$ y si el instante final $s$ es libre o está fijado
en cero. Los métodos principales corresponden a las cuatro combinaciones,
aunque algunos imponen la identidad por otros medios distintos de esta pérdida
y cada uno añade detalles propios que se describen en la
:numref:`sec_diffusion-further-reading`.

<!--en:ea0749c3-->
| velocidad $\mathbf{u}_{\textrm{ref}}$ | un instante, $s = 0$ | dos instantes, $s \leq t$ |

<!--en:f75485aa-->
| $\hat{\mathbf{u}}$ de un maestro | destilación de consistencia | destilación de aplicaciones de flujo :cite:`Kim.Lai.Liao.ea.2024` |

<!--en:5773ffa6-->
| $\boldsymbol\epsilon - \mathbf{x}_0$ del ejemplo | entrenamiento de consistencia | MeanFlow |

<!--en:438ccfea-->
En $s = 0$, la :eqref:`eq_diffusion-flow-map` adopta la forma
$f(\mathbf{x}, t) = \mathbf{x} - t\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$, de
modo que la celda superior izquierda es la destilación de consistencia en la
formulación en tiempo continuo de :citet:`Lu.Song.2025`. `flow_map_error`
implementa la :eqref:`eq_diffusion-flow-map-loss` por ejemplo sobre la
trayectoria lineal para los cuatro casos: la red `u` calcula $\bar{\mathbf{u}}$,
`teacher=None` selecciona la velocidad condicional, y quien la llama elige los
instantes y promedia.

<!--en:e9216092-->
La derivada respecto a $t$ atraviesa las características temporales de la red,
razón por la cual las aplicaciones de flujo emplean frecuencias más lentas que
el resto del capítulo. Una característica $\sin(\omega t)$ tiene como derivada
$\omega \cos(\omega t)$, de modo que cada característica entra en el valor
objetivo multiplicada por su frecuencia. Las demás redes reciben $t$ con
frecuencias de hasta 64 (:numref:`sec_diffusion-denoising`); las aplicaciones
de flujo pasan `time_freqs=slow`, es decir, frecuencias desde $10^{-4}$ hasta
uno, que el código siguiente define como `slow`. Las frecuencias altas
introducen factores grandes en la derivada (el código que codifica $1000\, t$
la multiplica hasta por mil), una fuente de inestabilidad que
:citet:`Lu.Song.2025` señalan para los modelos de consistencia.

<!--en:e394de6f-->
Una aplicación de flujo lleva $\mathbf{x}_t$ a $\mathbf{x}_s$ en un solo salto,
$\mathbf{x}_s = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$,
por lo que un muestreador de pocos pasos divide $[0, 1]$ en intervalos iguales
y salta sobre cada uno.

<!--en:4436e780-->
Con la velocidad $\mathbf{u}_t$ en lugar de $\bar{\mathbf{u}}$, la misma
función coincide con el método de Euler, de modo que un único muestreador sirve
tanto para el maestro como para el estudiante. Los saltos van en un solo
sentido: todas las pérdidas de esta sección muestrean $s \leq t$, por lo que
invertir una muestra, como se invirtió la ODE en la
:numref:`sec_diffusion-samplers`, requeriría entrenar la aplicación también en
sentido contrario.

<!--en:3bac0a19-->
Para el experimento con imágenes del final de la sección siguiente, el
estudiante parte de una copia de la U-Net del maestro. El intervalo $t - s$
entra mediante su propio embedding temporal y una transformación lineal
inicializada en cero, que se suma al embedding de la U-Net, de modo que al
principio $\bar{\mathbf{u}}(\mathbf{x}, s, t) = \hat{\mathbf{u}}(\mathbf{x}, t)$,
la velocidad del maestro.

<!--en:21765bae-->
## Entrenamiento de aplicaciones de flujo

<!--en:6dd0082b-->
### La mezcla de tres modos

<!--en:a5a2604c-->
¿Funciona la pérdida? ¿Importa de dónde proviene la velocidad de referencia?
La mezcla permite responder a ambas preguntas, porque su campo exacto muestra
qué produciría un muestreador perfecto. El maestro es un modelo de velocidad
entrenado como en la :numref:`sec_diffusion-gaussian-paths`: una red `TimeMLP`
que pasa el punto y las características sinusoidales de $t$ por capas de
anchura 256, entrenada aquí durante 20 000 pasos.

<!--en:f26a1270-->
Tres estudiantes ocupan tres celdas de la :numref:`tab_diffusion-flow-map-methods`.
Todos son redes `TimeMLP` que reciben el inicio $t$ y el intervalo $t - s$, y se
entrenan como el maestro seis veces cada uno (semillas 2 a 7), para distinguir
una propiedad del método de una casualidad de una sola ejecución. El estudiante
de consistencia muestrea $t$ de forma uniforme, fija $s = 0$ y usa la velocidad
del maestro. El estudiante de destilación de aplicaciones de flujo muestrea dos
tiempos uniformes, toma el menor como $s$ y también usa la velocidad del
maestro; el estudiante de MeanFlow muestrea sus tiempos del mismo modo y
prescinde de maestro. La cuarta celda, el entrenamiento de consistencia, no
necesita un estudiante propio: sus dos elecciones, un único tiempo y la
velocidad del ejemplo, ya se ponen a prueba por separado en otros estudiantes.

<!--en:b55f9ce4-->
¿Qué pérdidas cabe esperar? El valor objetivo de un estudiante destilado es una
función del punto y de los tiempos, por lo que su pérdida puede acercarse a
cero. El valor objetivo de MeanFlow contiene dos veces la velocidad propia de
cada ejemplo, una como $\mathbf{u}_{\textrm{ref}}$ y otra como dirección de la
tangente, de modo que su pérdida no puede bajar por debajo de la variación de
ese valor objetivo entre ejemplos en el mismo punto y los mismos tiempos.

<!--en:02d839cd-->
Los estudiantes destilados terminan cerca de cero: alrededor de 0.03 en el
estudiante de dos tiempos y de 0.06 a 0.08 en el de consistencia. MeanFlow
termina entre 76 y 85 en sus seis ejecuciones, aproximadamente mil veces la
pérdida del estudiante de consistencia. Gran parte de ese valor puede deberse
al límite inferior, la discrepancia entre ejemplos que ninguna red puede
eliminar; la celda no mide ese límite inferior, así que la cifra dice poco
sobre el estudiante. Las ejecuciones de MeanFlow se juzgan por sus muestras, no
por sus pérdidas.

<!--en:7e0e784e-->
Todos los modelos parten ahora de los 20 000 puntos del experimento de Euler:
el maestro con cincuenta pasos de Euler, el estudiante de consistencia con un
salto o con dos mediante reintroducción de ruido en $t = 0.5$, y los estudiantes
de dos tiempos con uno, dos o cuatro saltos. Una realización aleatoria nueva de
la mezcla muestra qué produciría un muestreador perfecto. Cada fila de la tabla
indica el mayor error entre los tres pesos en cada ejecución: seis valores para
un estudiante en el orden de sus semillas y uno para los datos y el maestro. A
continuación ofrece, como intervalo sobre las ejecuciones, las muestras
desviadas (las situadas a más de tres desviaciones estándar del centro de cada
modo) y la dispersión (la distancia cuadrática media de las muestras no
desviadas al centro de su modo; :numref:`sec_diffusion-denoising`).

<!--en:14aa570c-->
Tras una sola evaluación, cada ejecución de todos los estudiantes sitúa sus
muestras en los tres modos con pesos a menos de 0.007 de 0.5/0.3/0.2. Una
realización aleatoria nueva de 20 000 puntos se desvía entre 0.004 y 0.005, de
modo que un salto acierta los pesos aproximadamente dentro del margen del ruido
de muestreo, y el estudiante destilado de dos tiempos los mantiene igual de cerca
con dos y cuatro saltos. En la realización nueva se desvía alrededor del 1 % de las
muestras (la cola de cada gaussiana más allá de tres desviaciones estándar) y
en el maestro con cincuenta pasos, alrededor del 1.5 %. En ambos estudiantes
destilados se desvía alrededor del 2 % tras una evaluación y ambos conservan la
dispersión de los datos, de 0.45 a 0.46 frente a 0.47. Una segunda evaluación
reduce sus muestras desviadas al nivel del maestro o por debajo, ya sea
volviendo a añadir ruido (del 1.2 % al 1.5 %) o dando otro salto (del 1.0 % al
1.1 %). En la mezcla, volver a añadir ruido no tiene ningún costo visible en
estas cifras; lo que conserva el segundo salto es el emparejamiento de cada
muestra con su ruido. En MeanFlow se desvía alrededor del 4 % tras un salto y su
panel revela un segundo defecto: los modos quedan demasiado concentrados, con
una dispersión de 0.31 a 0.34 tras un salto y de 0.35 a 0.40 tras dos y cuatro.
Por eso también sus cuatro saltos no producen más muestras desviadas que los
propios datos.

<!--en:74d1d19f-->
Las seis ejecuciones también muestran dónde induciría a error una sola
ejecución. Los pesos del estudiante destilado se mantienen a menos de 0.006 con
dos y cuatro saltos en todas las ejecuciones. Los de MeanFlow no: tras cuatro
saltos, una o dos ejecuciones de cada seis terminan con una desviación de 0.013
a 0.023, entre dos y seis veces el error de una realización aleatoria nueva,
mientras que las demás permanecen por debajo de 0.010. Así pues, los pesos de
MeanFlow tras varios saltos dependen de la ejecución de entrenamiento y una sola
ejecución no sirve de guía, mientras que los del estudiante destilado no
presentan esa dependencia.

<!--en:46f9bd89-->
En esta pestaña, la ejecución que se desvía es la de la semilla 6, la quinta
columna de la tabla: 0.023 de error tras cuatro saltos.

<!--en:3d45b42b-->
En esta pestaña, las ejecuciones que se desvían son las de las semillas 3 y 6,
la segunda y la quinta columnas de la tabla: 0.020 y 0.013 de error tras cuatro
saltos. La ejecución con semilla 3 ya presenta 0.012 de error tras dos saltos.

<!--en:5873a2dc-->
La comparación permite localizar el defecto. Los estudiantes de dos tiempos
comparten la red, los pares de tiempos y las actualizaciones, y solo difieren en
la velocidad dentro del valor objetivo. Sus dispersiones nunca se solapan: toda
ejecución destilada queda más de 0.1 por encima de cualquier ejecución de
MeanFlow tras un salto y al menos 0.06 por encima tras dos y cuatro, mientras
que las seis ejecuciones de un mismo estudiante abarcan como máximo 0.013
(destilado) y alrededor de 0.04 (MeanFlow). En este experimento, por tanto, la
contracción procede de entrenar con las velocidades de los ejemplos. Las
ejecuciones no explican por qué un valor objetivo ruidoso acaba produciendo una
aplicación demasiado contraída en lugar de una ruidosa. Un estudiante que solo
ha aprendido parte del término de corrección de la :eqref:`eq_diffusion-meanflow`
se comporta en parte como un paso de Euler, y los pasos largos de Euler contraen
los modos precisamente así (:numref:`sec_diffusion-samplers`), pero esa es una
interpretación plausible, no un resultado demostrado. En la mezcla merece la
pena contar con un maestro: entrenar solo a partir de los datos ahorra la
ejecución del maestro, pero deja al estudiante un valor objetivo mucho más
ruidoso que promediar.

<!--en:e44c6205-->
### Fashion-MNIST

<!--en:5a8b5886-->
El maestro para imágenes es una U-Net de velocidad incondicional,
`UNet(ch=64)`, con alrededor de 1.2 millones de parámetros, entrenada durante
10 000 actualizaciones con las características temporales lentas, ya que el
estudiante parte como una copia suya. `train_regression` devuelve una media
móvil de los pesos junto con la red entrenada, y esa red promediada actúa como
maestro.

<!--en:fd0aba3f-->
Evaluamos 1000 muestras mediante la distancia de Fréchet (FD) de la
:numref:`sec_diffusion-images` frente a 1000 imágenes de prueba: la distancia
entre gaussianas ajustadas a las características que un clasificador de
Fashion-MNIST extrae de ambos conjuntos. Esta cifra se interpreta frente al
límite inferior obtenido con dos conjuntos disjuntos de 1000 imágenes de prueba.

<!--en:caed21cb-->
El estudiante es `UNetFlowMap`, definido anteriormente, a partir de una copia
del maestro, entrenado con la velocidad del maestro y ambos tiempos libres. La
mitad de los pares tienen $s = t$, donde el valor objetivo es la propia
velocidad del maestro: el estudiante parte del maestro y estos pares buscan
evitar que olvide la velocidad mientras aprende a saltar. La otra mitad muestrea
$s < t$ como en la mezcla. Partiendo de pesos ya entrenados, el estudiante se
entrena con una tasa de aprendizaje de $2 \cdot 10^{-4}$ durante 5000
actualizaciones de 128 imágenes, la mitad de las 10 000 del maestro. Entrenamos
dos estudiantes a partir del mismo maestro, con semillas 2 y 3, para ver qué
parte del resultado depende de la ejecución.

<!--en:07c8f955-->
A partir de las mismas 1000 imágenes de ruido, el maestro da de 1 a 50 pasos de
Euler y cada estudiante da 1, 2 o 4 saltos, y representamos la FD frente al
número de evaluaciones de la red. El paso único del maestro debería caer en la
imagen media, la versión en píxeles del fallo de la mezcla, de modo que su FD
en ese punto debería superar con creces a cualquier otro.

<!--en:f9f09d61-->
La FD del maestro desciende de unos 145 a 170 con un paso de Euler y unos 80
con dos, hasta unos 7 con diez y unos 2.6 con cincuenta, frente a un límite
inferior cercano a 0.8. Los estudiantes quedan muy por debajo de esta curva con
presupuestos pequeños: un salto obtiene entre 11 y 12 (entre cuatro y cinco
veces la FD del maestro con cincuenta pasos), dos saltos casi el doble y cuatro
saltos entre 1.4 y 1.5 veces, cerca de lo que alcanza el maestro en veinte
pasos. Al leer la gráfica horizontalmente, dos saltos de un estudiante se sitúan
entre diez y veinte pasos de Euler del maestro, y un salto entre cuatro y diez.
Los dos estudiantes coinciden con una diferencia inferior a una décima parte de
su FD en cada presupuesto, por lo que estas conclusiones valen para ambos.

<!--en:265c9156-->
Un estudiante destilado puede, como máximo, reproducir la ODE de su maestro, por
lo que su objetivo es la FD de la ODE exacta del maestro (a la que cincuenta
pasos de Euler se aproximan por arriba) y no el límite inferior. Estas
ejecuciones no permiten saber qué parte de la brecha restante se debe al
entrenamiento. Cada estudiante vio 640 000 imágenes; los estudiantes publicados
se entrenan con muchas más y se acercan mucho más a sus maestros en un solo paso
:cite:`Song.Dhariwal.Chen.ea.2023,Lu.Song.2025`.

<!--en:448f60f6-->
Las filas siguientes se generan a partir de las mismas ocho imágenes de ruido:
el maestro con cincuenta y con dos pasos de Euler, y el estudiante con semilla 2
con uno y con dos saltos.

<!--en:cef5a803-->
Las filas se corresponden columna por columna. Dos pasos de Euler del maestro
producen promedios grises de prendas, el fallo de la mezcla trasladado a
píxeles, y en algunas columnas ni siquiera el mismo tipo de prenda que con
cincuenta pasos. El estudiante, a partir del mismo ruido, genera la prenda del
maestro en casi todas las columnas tras una sola evaluación. Lo que se pierde
con un solo salto es el detalle: los estampados y las rayas se emborronan,
algún contorno queda irregular y aparecen unas cuantas manchas. Un segundo salto
acerca la mayoría de las columnas a los cincuenta pasos del maestro.

<!--en:b01123f9-->
## Emparejamiento de distribuciones

<!--en:b53f5081-->
Una aplicación de flujo está limitada por las trayectorias de las que aprende: un estudiante destilado, por la ODE de su maestro, y un estudiante entrenado solo con datos, por lo bien que aprenda el campo exacto, que en la mezcla se quedó corto en dispersión.

<!--en:744ba2b7-->
La otra ruta entrena un generador de un solo paso
$g_{\boldsymbol\theta}(\mathbf{z})$ para igualar una distribución en lugar de
una trayectoria. Si se ajusta mediante error cuadrático a las muestras de un
maestro, un generador así produce promedios: una red incapaz de reproducir en
una sola pasada el largo cálculo del maestro percibe varios vectores de ruido
como similares, y el error cuadrático premia la media de sus imágenes
(:numref:`sec_gan_beyond`). Esa sección también ofreció dos soluciones: un
crítico frente a imágenes reales :cite:`Sauer.Lorenz.Blattmann.ea.2023` y la
destilación por emparejamiento de distribuciones (en inglés, distribution
matching distillation) :cite:`Yin.Gharbi.Zhang.ea.2024`, que no necesita
crítico. Esta última añade ruido a las muestras del generador,
$\mathbf{x}_t = (1 - t)\,
g_{\boldsymbol\theta}(\mathbf{z}) + t\, \boldsymbol\epsilon$, y reduce la
divergencia de Kullback-Leibler entre su ley $q_{\boldsymbol\theta, t}$ y los
datos con ruido $p_t$. Su gradiente es

<!--en:75b29f79-->
El gradiente es el score del estudiante menos el del maestro, de modo que un
paso de descenso desplaza cada muestra con ruido hacia regiones donde los datos
concentran más masa de la que asigna el estudiante. El maestro proporciona
$\nabla \log p_t$, ya que en el camino lineal el score es una función afín de
la velocidad (:numref:`sec_diffusion-gaussian-paths`), y un segundo modelo de
difusión, entrenado en paralelo con las propias muestras del estudiante,
proporciona $\nabla \log q_{\boldsymbol\theta, t}$
(:numref:`fig_diffusion-dmd`). Un estudiante así está limitado por la
distribución de su maestro y no por sus trayectorias; solo una pérdida que
incorpore imágenes reales, mediante un crítico como en la destilación
adversarial o añadido al emparejamiento de distribuciones
:cite:`Yin.Gharbi.Park.ea.2024`, permite que el estudiante supere a su maestro
(:numref:`sec_gan-further-reading`). Ninguna de las dos variantes se entrena a
lo largo de trayectorias de la ODE, por lo que la muestra del generador para un
vector de ruido dado no tiene por qué coincidir con la del maestro, y ya no se
aplican la inversión ni la edición a través de la ODE.

<!--en:7248aa96-->
![Destilación por emparejamiento de distribuciones. El estudiante lleva el ruido $\mathbf{z}$ a una muestra en un solo paso, y a esa muestra se le añade ruido hasta un instante $t$. El maestro congelado proporciona el score $\nabla \log p_t$ de los datos con ruido en $\mathbf{x}_t$. Un segundo modelo de difusión, entrenado en paralelo con las muestras del estudiante (naranja), proporciona el score $\nabla \log q_{\boldsymbol\theta, t}$ de las muestras con ruido. La diferencia de ambos scores es el gradiente que llega al estudiante (rojo).](../img/mdl-diffusion-dmd.svg)

<!--en:8995d7f6-->
La elección depende del presupuesto. Con cincuenta evaluaciones, un maestro con
un buen integrador no necesita una segunda ejecución de entrenamiento. Cuando
la latencia importa, conviene destilar una aplicación de flujo de dos tiempos a
partir del maestro: en Fashion-MNIST, dos de sus saltos quedaron entre los diez
y los veinte pasos de Euler del maestro. Sin maestro, MeanFlow entrena una
aplicación de flujo solo con datos, pero en la mezcla, con el error cuadrático
simple que empleamos, generó modos demasiado estrechos; la receta publicada
repondera la pérdida (ejercicio :exref:`ex_few-step-stop-gradient`). El
emparejamiento de distribuciones, con o sin crítico, también logra generar en
un solo paso, pero renuncia a la aplicación del ruido a la muestra que
requieren la inversión y la edición.

<!--en:467d7b29-->
Ambas rutas parten del mismo objeto: un camino continuo a lo largo del cual se
define una velocidad o un score. Ninguno de los dos existe cuando $\mathbf{x}$
es una secuencia de tokens, tema de la :numref:`sec_diffusion-discrete`.

<!--en:30ac03ff-->
## Resumen

<!--en:da278d8b-->
Un solo paso de Euler de la ecuación diferencial ordinaria de flujo de probabilidad desde $t = 1$ hasta $t = 0$ colapsa cada punto inicial en la media de los datos $\mathbb{E}[\mathbf{x}_0]$, porque sigue la tangente inicial de una trayectoria curva. En su lugar, una aplicación de flujo $\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ predice el desplazamiento integrado a lo largo de la trayectoria de la ODE mediante la velocidad media $\bar{\mathbf{u}}$. Al derivar respecto a $t$ se obtiene la identidad euleriana o de MeanFlow, $\bar{\mathbf{u}} = \mathbf{u}_t - (t - s)\, \frac{d}{dt}\bar{\mathbf{u}}$, que se puede entrenar con un único producto jacobiana-vector en modo directo y un objetivo con detención del gradiente. Combinar la elección de la velocidad de referencia $\mathbf{u}_{\textrm{ref}}$ (un maestro preentrenado $\hat{\mathbf{u}}$ frente a la velocidad condicional $\boldsymbol\epsilon - \mathbf{x}_0$) con el dominio temporal ($s = 0$ frente a $s \le t$) unifica la destilación de consistencia, el entrenamiento de consistencia, la destilación de aplicaciones de flujo y MeanFlow. En la mezcla de tres modos y en Fashion-MNIST, la destilación de aplicaciones de flujo a partir de un maestro conserva la dispersión dentro de cada modo e iguala de 10 a 20 pasos de Euler del maestro en entre 2 y 4 saltos del estudiante, mientras que MeanFlow sin maestro, entrenado con error cuadrático simple sobre las velocidades ruidosas de cada ejemplo, contrae los modos de la mezcla.

<!--en:2294243a-->
## Ejercicios

<!--en:3e4abab7-->
1. **Uno y dos pasos de Euler.**
    1. Un solo paso del muestreador determinista desde ruido puro hasta $t = 0$
       devuelve $\mathbb{E}[\mathbf{x}_0]$ desde cualquier punto inicial, sea
       cual sea el camino (:numref:`sec_diffusion-integration`). ¿Ocurre lo
       mismo con un paso de Euler en $t$,
       $\mathbf{x} - \mathbf{u}_1(\mathbf{x})$, en el camino coseno
       $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$?
       ¿Qué devuelve ese paso y por qué un paso de Euler en $t$ depende del
       camino mientras que un paso en $\bar\sigma$ no?
    1. Sean los datos los dos puntos $\pm a$ en una dimensión, con igual
       probabilidad, en el camino lineal. Demuestre que
       $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$
       y que dos pasos de Euler de longitud $\tfrac12$ llevan un punto inicial
       $x$ a $a \tanh(a x)$. La :numref:`subsec_mdl-fm-two-point` contiene el
       flujo exacto de este ejemplo.
    1. Para $a = 2$, ¿qué fracción de las muestras de dos pasos queda a una
       distancia menor o igual que $0.1$ de un punto de datos? ¿Adónde envía la
       aplicación de flujo exacta $\Phi_{1 \to 0}$ el punto $x$?
   :exlabel:`ex_few-step-one-step-mean`

<!--en:e8965bb6-->
1. [code] **Reflow en la mezcla.** ● Reflow :cite:`Liu.Gong.Liu.2022` reentrena
   un modelo de velocidad con pares formados por un vector de ruido y la
   muestra que el modelo actual produce a partir de él.
    1. Extraiga 20 000 vectores de ruido, integre el maestro de esta sección
       con cincuenta pasos de Euler y entrene un nuevo `TimeMLP` con esos pares
       usando la pérdida de velocidad y la configuración del maestro.
    1. Indique los pesos y las muestras desviadas del nuevo modelo con 1, 2,
       4 y 10 pasos de Euler, así como la distancia media de sus trayectorias
       de cincuenta pasos respecto a sus cuerdas, junto con las mismas
       magnitudes para el maestro.
    1. ¿Cuáles de los errores del maestro elimina Reflow, cuáles hereda y
       cuáles añade? ¿Qué efecto tendría una segunda ronda sobre cada uno?
   :exlabel:`ex_few-step-reflow`

<!--en:c31bae40-->
1. **La pérdida lagrangiana.** ● :citet:`Boffi.Albergo.VandenEijnden.2025`
   entrenan aplicaciones de flujo con la identidad lagrangiana.
    1. Sustituya la :eqref:`eq_diffusion-flow-map` en $\partial_s
       \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$
       y deduzca una identidad para $\bar{\mathbf{u}}$ en la que intervenga la
       velocidad en la salida del salto.
    1. ¿Por qué no puede servir la velocidad condicional
       $\boldsymbol\epsilon - \mathbf{x}_0$ en esta identidad, de modo que se
       necesita un modelo de velocidad? Demuestre que la propia velocidad de la
       aplicación de flujo $\bar{\mathbf{u}}(\cdot, s, s)$ sí puede servir, de
       modo que una sola red se entrena a sí misma.
    1. [code] Entrene un estudiante de este tipo en la mezcla y compárelo con el
       estudiante de MeanFlow en muestras desviadas y en costo de
       entrenamiento por paso.
   :exlabel:`ex_few-step-lagrangian`

<!--en:48baa9c3-->
1. [code] **La detención del gradiente y la ponderación.** Dos detalles de la
   :eqref:`eq_diffusion-flow-map-loss` determinan cuál es su minimizador.
    1. Copie `flow_map_error` en una celda y elimine la detención del gradiente
       sobre el objetivo. Entrene el estudiante de MeanFlow en la mezcla con
       esta pérdida e indique sus pesos, sus muestras desviadas y su
       dispersión en un paso. Escriba el gradiente de la pérdida al derivar
       también el objetivo e identifique el término que elimina la detención
       del gradiente. ¿Qué puede cambiar la red para reducir esta pérdida sin
       satisfacer la :eqref:`eq_diffusion-meanflow`?
    1. En su lugar, Song et al. calculan el objetivo con una media móvil de los
       pesos del estudiante. Impleméntelo con `d2l.EMA` y compare los
       resultados.
    1. La receta de MeanFlow para ImageNet :cite:`Geng.Deng.Bai.ea.2025` divide
       el error cuadrático $e$ de cada ejemplo por $e + c$, mantenido fijo, con
       un $c$ pequeño, de modo que el gradiente coincide con el de
       $\log(e + c)$. El error cuadrático alcanza su mínimo en la media
       condicional del objetivo; ¿cerca de qué valor sitúa la pérdida ponderada
       su minimizador? Sin maestro, los objetivos en un punto con ruido de la
       mezcla se reparten entre los tres modos: prediga los pesos de los modos
       en las muestras de un salto, luego entrene el estudiante de MeanFlow con
       este peso y $c = 10^{-3}$, y compruebe el resultado.
    1. En una imagen de $28 \times 28$, $e$ suma 784 errores cuadráticos.
       Argumente por qué entonces varía mucho menos entre ejemplos para el
       mismo $(s, t)$ que en dos dimensiones, de modo que el peso actúa sobre
       todo como una ponderación entre instantes de tiempo. ¿Qué indica el
       experimento en la mezcla sobre la receta en imágenes y qué no?
   :exlabel:`ex_few-step-stop-gradient`

<!--en:57410adb-->
1. [code] **Un estudiante guiado.** ● El guiado sin clasificador, como en la
   :numref:`subsec_diffusion-images-guided`, evalúa la red dos veces por paso.
   :citet:`Meng.Rombach.Gao.ea.2023` destilan la velocidad guiada en una sola
   red, lo que reduce a la mitad el costo de cada paso incluso antes de
   disminuir el número de pasos. Entrene la U-Net condicional por clase de la
   :numref:`sec_diffusion-images` con `time_freqs=slow`, tal como se entrenó el
   maestro de imágenes de esta sección, y destílela en un estudiante de dos
   tiempos cuya velocidad de referencia $\mathbf{u}_{\textrm{ref}}$ sea la
   velocidad guiada $\tilde{\mathbf{u}}$, `d2l.cfg(teacher, c, 2.0)`, para
   etiquetas aleatorias $c$, con la etiqueta como entrada del estudiante.
    1. Compare la FD y la concordancia entre la clase predicha y la solicitada
       para el maestro con cincuenta pasos de Euler guiados y el estudiante con
       uno, dos y cuatro saltos.
    1. ¿Cuántas evaluaciones de la red cuesta cada muestra en cada caso?
    1. Meng et al. también proporcionan al estudiante la intensidad de guiado
       como entrada. ¿Cómo extraería las intensidades durante el entrenamiento
       y qué ofrece entonces ese estudiante que no ofrece uno destilado con
       $\gamma = 2$?
   :exlabel:`ex_few-step-guided-student`

<!--en:8b826e5b-->
1. **Emparejamiento de distribuciones con ruido.** ● La destilación por
   emparejamiento de distribuciones :cite:`Yin.Gharbi.Zhang.ea.2024` entrena un
   generador de un solo paso $\mathbf{x} = g_{\boldsymbol\theta}(\mathbf{z})$
   mediante el gradiente de la :eqref:`eq_diffusion-dmd-gradient`, donde
   $q_{\boldsymbol\theta, t}$ es la ley de las muestras con ruido
   $\mathbf{x}_t$.
    1. Deduzca la :eqref:`eq_diffusion-dmd-gradient`. ¿Por qué se anula el
       término procedente de la dependencia de $q_{\boldsymbol\theta, t}$
       respecto a $\boldsymbol\theta$?
    1. En una dimensión, sea el generador $m + b z$ con $b > 0$ y los datos
       $\mathcal{N}(\mu, v)$. Escriba $D_{\textrm{KL}}(q_t \,\|\, p_t)$ en el
       camino lineal en forma cerrada y demuestre que $m = \mu$, $b^2 = v$ es
       su único minimizador para todo $t < 1$.
    1. Sean los datos
       $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$. Evalúe
       $D_{\textrm{KL}}(q_t \,\|\, p_t)$ mediante cuadratura en una cuadrícula
       de $(m, b)$ para $t \in \{0.1, 0.3, 0.5, 0.9\}$ y localice el minimizador
       en cada $t$. ¿Por qué el mínimo está cerca de $\log 2$ para valores
       pequeños de $t$? Relacione el resultado con la omisión de modos en las
       GAN (:numref:`subsec_gan_mode_dropping`) y con la fusión de modos bajo
       ruido (ejercicio
       :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` de la
       :numref:`sec_mdl-fokker-planck-probability-flow`). ¿Qué aporta a un
       generador gaussiano ponderar los niveles hacia valores grandes de $t$ y
       qué no puede conseguir ninguna ponderación?
   :exlabel:`ex_few-step-matching-noised`

<!--en:5903b8ca-->
[Discusiones](https://d2l.discourse.group/t/36893)

<!--en:27c0d252-->
Generación en pocos pasos: aplicaciones de flujo, consistencia y destilación<br>**trayectorias curvas de la ODE · Rectified Flow y Reflow · aplicaciones de flujo y velocidad media · identidad de MeanFlow · modelos de consistencia · DMD**

<!--en:e9910006-->
::: {.slide title="¿Por qué un modelo de difusión estándar no puede dar un solo paso?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:2feb9d48-->
- **Velocidad $\neq$ desplazamiento:** Una red de velocidad $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t)$ predice la tangente instantánea $d\mathbf{x}_t/dt$ en el instante $t$, no la cuerda hasta $t = 0$.

<!--en:37249119-->
- **Las trayectorias curvas desvían la tangente:** Incluso con el campo exacto $\mathbf{u}_t$, un salto de Euler en 1 paso desde $t = 1$ sigue $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$ y colapsa todas las muestras en la media global $\mathbb{E}[\mathbf{x}_0]$.

<!--en:831c010a-->
- **Dos vías hacia 1-4 pasos:** Enderezar o integrar trayectorias mediante **Reflow / aplicaciones de flujo**, o emparejar densidades directamente mediante **DMD / ADD**.

<!--en:974c824b-->
::: {.slide title="Cuantificación del fallo de Euler en pocos pasos sobre el campo exacto"}

<!--en:9da8fb83-->
[1, 2, 4 y 10 pasos de Euler en la mezcla 2D]{.kicker}

<!--en:89bd23a5-->
Ejecutar el método de Euler sobre la velocidad exacta de la mezcla `mix.velocity` desde $20{,}000$ puntos iniciales gaussianos establece el nivel de referencia que los generadores de pocos pasos deben superar:

<!--en:bf5a1771-->
- **1 paso de Euler:** Colapsa el $100\%$ de los puntos iniciales en $(-0.5, -0.7)$, en el valle vacío entre modos (`weights` $[1, 0, 0]$, $100\%$ de muestras desviadas).

<!--en:ebe49c62-->
- **2 pasos de Euler:** Separa en tres grupos, pero deja **$\approx 25\%$ de muestras desviadas** y distorsiona notablemente los pesos de los modos a **$[0.64, 0.22, 0.14]$** (frente a $[0.50, 0.30, 0.20]$), porque el primer medio paso atrae todos los puntos hacia $(-0.5, -0.7)$, más cercano al modo 1.

<!--en:d60f8ae8-->
- **4 frente a 10 pasos de Euler:** Las muestras desviadas siguen en $\approx 6.5\%$ con $4$ pasos y bajan a $\approx 2\%$ con $10$ pasos ($\approx 1\%$ en los datos reales).

<!--en:44fb27e0-->
::: {.slide title="Rectified Flow y Reflow: enderezamiento de trayectorias"}

<!--en:76f3c8c6-->
[Reemparejamiento de ruido y datos según cuerdas de la ODE]{.kicker}

<!--en:628e3c59-->
- **Por qué las cuerdas independientes curvan la ODE:** Los segmentos extraídos de forma independiente $(1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ se cruzan por todas partes, lo que obliga a las trayectorias marginales de la ODE —que no pueden cruzarse— a curvarse alrededor de las intersecciones.

<!--en:0efdcd20-->
- **Reflow (Liu, Gong y Liu, 2022):** Empareja el ruido $\mathbf{z}$ con los puntos finales de la ODE del maestro $\hat{\mathbf{x}}_0 = \Phi_{1 \to 0}(\mathbf{z})$ para obtener cuerdas que casi no se cruzan, aunque requiere generar un conjunto de datos sintético completo y hereda los errores del maestro.

<!--en:085dfa47-->
::: {.slide title="Aplicaciones de flujo y campo de velocidad media"}

<!--en:46254f66-->
[Aprendizaje de la solución de la ODE en lugar de su derivada]{.kicker}

<!--en:dbfea6e7-->
En lugar de enderezar trayectorias reemparejando datos, se puede entrenar una red para que devuelva la **aplicación de flujo** $\Phi_{t \to s}(\mathbf{x}_t)$: el punto exacto al que llega la trayectoria de la ODE que pasa por $(\mathbf{x}_t, t)$ en el instante $s \le t$:

<!--en:ac2a95af-->
- **Velocidad media $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$:** Velocidad promediada en el tiempo a lo largo de la trayectoria curva sobre $[s, t]$.

<!--en:9f8c486b-->
- **Condición de contorno en paso cero ($s \to t$):** Cuando $s \to t$, la velocidad media se reduce a la velocidad instantánea:
  $$\bar{\mathbf{u}}(\mathbf{x}_t, t, t) = \mathbf{u}_t(\mathbf{x}_t)$$

<!--en:c4cd88ab-->
- **Muestreo en uno y varios pasos:** Una sola evaluación $\mathbf{x}_1 - \bar{\mathbf{u}}(\mathbf{x}_1, 0, 1)$ salta directamente del ruido a los datos.

<!--en:887b2032-->
::: {.slide title="Ejemplo resuelto: aplicación de flujo exacta en datos gaussianos 1D"}

<!--en:1a2b1e35-->
[Por qué la velocidad media conserva la dispersión mientras Euler colapsa]{.kicker}

<!--en:dd4c9df7-->
- **Conservación exacta del cuantil:** Para $x_0 \sim \mathcal{N}(2, 0.5^2)$ con $k_t = \sqrt{0.25(1-t)^2 + t^2}$, la ODE 1D conserva el valor estandarizado desde $t=1$ ($k_1 = 1$) hasta $s=0$ ($k_0 = 0.5$).

<!--en:0d139b3f-->
- **Salto de Euler en 1 paso ($u_1(x) = x - 2$):** Aterriza en $x - (x - 2) = \mathbf{2}$ y colapsa la varianza a cero.

<!--en:2ed7c331-->
- **Salto de aplicación de flujo en 1 paso ($\bar{u}(x, 0, 1) = 0.5x - 2$):** Aterriza en $x - (0.5x - 2) = \mathbf{2 + 0.5x} \sim \mathcal{N}(2, 0.5^2)$.

<!--en:68a9a2e7-->
::: {.slide title="Tres identidades diferenciales que caracterizan las aplicaciones de flujo"}

<!--en:66b729a6-->
[Formulaciones composicional, lagrangiana y euleriana]{.kicker}

<!--en:84e2afd4-->
- **1. Composicional (semigrupo):** $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x}_t)) = \Phi_{t \to s}(\mathbf{x}_t)$, con dos pasadas del estudiante en $r$ y sin derivadas (destilación progresiva, modelos de atajo).

<!--en:89007d56-->
- **2. Lagrangiana (final móvil $s$):** $\partial_s \Phi_{t \to s}(\mathbf{x}_t) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}_t))$, que evalúa la velocidad $\mathbf{u}_s$ en el punto de llegada $\Phi_{t \to s}(\mathbf{x}_t)$.

<!--en:81563c96-->
- **3. Euleriana (inicio móvil $t$):** $\partial_t \Phi_{t \to s} + (\nabla_{\mathbf{x}}\Phi_{t \to s})\mathbf{u}_t = \mathbf{0}$, que evalúa la velocidad $\mathbf{u}_t$ en el punto inicial $\mathbf{x}_t$ mediante 1 JVP en modo directo (modelos de consistencia, MeanFlow).

<!--en:766b5296-->
::: {.slide title="Modelos de consistencia: aprendizaje del salto a t = 0"}

<!--en:91947990-->
[Imposición de invariancia a lo largo de trayectorias]{.kicker}

<!--en:65d67025-->
- **Final fijo $s = 0$ (Song et al., 2023):** Impone $f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \Phi_{t \to 0}(\mathbf{x}_t)$ a lo largo de cada trayectoria con la condición de contorno $f_{\boldsymbol\theta}(\mathbf{x}_0, 0) = \mathbf{x}_0$.

<!--en:ea2fc585-->
- **Por qué el muestreo en varios pasos requiere volver a añadir ruido:** Como $f_{\boldsymbol\theta}$ solo salta a $s = 0$, un segundo paso debe volver a corromper $\hat{\mathbf{x}}_0$ hasta $t = 0.5$ con ruido nuevo $\boldsymbol\epsilon'$, con lo que se pierde la biyección determinista de la ODE.

<!--en:58d1ab89-->
::: {.slide title="Deducción de la identidad de MeanFlow en dos instantes"}

<!--en:90b806c5-->
[Objetivo de regresión exacto para la velocidad media]{.kicker}

<!--en:e176a08d-->
- **Deducción por regla del producto (Geng et al., 2025):** Al derivar $(t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau$ respecto a $t$ con $s$ fijo se obtiene un objetivo explícito de punto fijo para $\bar{\mathbf{u}}$.

<!--en:51f93131-->
- **Un solo JVP en modo directo:** A lo largo de $d\mathbf{x}_t/dt = \mathbf{u}_t$, la derivada total $\frac{d}{dt}\bar{\mathbf{u}} = \partial_t\bar{\mathbf{u}} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}})\mathbf{u}_t$ es un único JVP en la dirección de la tangente $(\mathbf{u}_t, 1)$.

<!--en:117e3ad0-->
::: {.slide title="La pérdida unificada de aplicación de flujo y la regla de detención del gradiente"}

<!--en:a43f5721-->
[Cuatro métodos de pocos pasos en una sola ecuación]{.kicker}

<!--en:d243c163-->
- **Unificación 2×2:** Elegir la velocidad del maestro $\hat{\mathbf{u}}_{\boldsymbol\phi}$ frente a la condicional $\boldsymbol\epsilon - \mathbf{x}_0$ y $s = 0$ frente a $s \le t$ recupera la **destilación de consistencia**, la **destilación de aplicaciones de flujo**, el **entrenamiento de consistencia** y **MeanFlow**.

<!--en:c81eeecb-->
- **Detención del gradiente obligatoria $\mathrm{sg}[\cdot]$:** Congelar $\boldsymbol\theta$ dentro del valor objetivo impide que el estudiante minimice la varianza al colapsar $\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta}$.

<!--en:266e9593-->
::: {.slide title="Implementación del error de aplicación de flujo y embeddings temporales lentos" layout="tight"}

<!--en:63942fb9-->
[Prevención de la inestabilidad del JVP en las características temporales]{.kicker}

<!--en:ff3ca392-->
En código, `flow_map_error` evalúa $\bar{\mathbf{u}}_{\boldsymbol\theta}$ y su derivada direccional $d\bar{\mathbf{u}}_{\boldsymbol\theta}/dt$ simultáneamente en una sola llamada a `jvp`:

<!--en:94fc7b67-->
::: {.slide title="Implementación del error de aplicación de flujo y embeddings temporales lentos (cont.)" layout="tight"}

<!--en:63942fb9-2-->
[Prevención de la inestabilidad del JVP en las características temporales]{.kicker}

<!--en:9a939d0b-->
- **Por qué las aplicaciones de flujo usan frecuencias temporales sinusoidales lentas (`slow = (1e-4, 1.0)`):**
  - Al derivar $\sin(\omega t)$ respecto a $t$, la característica queda multiplicada por su frecuencia angular: $\frac{d}{dt}\sin(\omega t) = \omega\cos(\omega t)$.
  - Los embeddings de difusión estándar usan valores de $\omega$ de hasta $64$ o $1{,}000$, lo que amplifica los gradientes del JVP dentro del valor objetivo entre $64\times$ y $1{,}000\times$ y desestabiliza el entrenamiento de consistencia (Lu y Song, 2025). Restringir $\omega \le 1.0$ mantiene las derivadas temporales en $O(1)$.

<!--en:886854c4-->
::: {.slide title="Entrenamiento de tres estudiantes en pocos pasos sobre la mezcla 2D"}

<!--en:90d5136c-->
[Comparación de la destilación frente a MeanFlow sin maestro]{.kicker}

<!--en:eb5ae780-->
Con una red maestro `TimeMLP` entrenada durante 20 000 pasos, se entrenan seis semillas aleatorias (`seeds 2..7`) de tres tipos de estudiante: `consistency` ($s = 0$, con maestro), `distillation` ($s \le t$, con maestro) y `MeanFlow` ($s \le t$, sin maestro):

<!--en:e51530de-->
- **Por qué las pérdidas destiladas se acercan a $0$ mientras MeanFlow alcanza una meseta en $\approx 80$:**
  - Los estudiantes destilados se ajustan por regresión a una función determinista de $(\mathbf{x}_t, s, t)$ proporcionada por el maestro, y alcanzan $\approx 0.03$-$0.08$.
  - MeanFlow sustituye la velocidad condicional ruidosa de cada ejemplo $\boldsymbol\epsilon - \mathbf{x}_0$ tanto en $\mathbf{u}_{\textrm{ref}}$ como en la tangente JVP $(\mathbf{u}_{\textrm{ref}}, 1)$, lo que genera un gran límite inferior irreducible de varianza condicional ($\approx 76$-$85$).

<!--en:bd038e9f-->
::: {.slide title="Evaluación comparativa de estudiantes en pocos pasos sobre la mezcla 2D"}

<!--en:c785151a-->
[1, 2 y 4 evaluaciones en seis semillas de entrenamiento]{.kicker}

<!--en:e042bd6e-->
Se evalúan las 18 redes estudiante entrenadas sobre $20{,}000$ puntos iniciales gaussianos frente al maestro con 50 pasos de Euler y los datos reales:

<!--en:8c984381-->
::: {.slide title="Evaluación comparativa de estudiantes en pocos pasos sobre la mezcla 2D (resultados)" layout="tall-output"}

<!--en:c785151a-2-->
[1, 2 y 4 evaluaciones en seis semillas de entrenamiento]{.kicker}

<!--en:250b2c66-->
Error en los pesos de los modos para cada una de las seis semillas, fracción de muestras desviadas entre modos y dispersión dentro de cada modo:

<!--en:08c5edb8-->
::: {.slide title="Análisis del defecto de contracción de modos sin maestro"}

<!--en:e3258ce8-->
[Por qué merece la pena una velocidad de maestro preentrenado]{.kicker}

<!--en:5dc9d79a-->
Al comparar las seis semillas independientes de `distillation` en dos tiempos frente a `MeanFlow` sin maestro, se aísla el efecto exacto de sustituir la velocidad marginal del maestro $\hat{\mathbf{u}}_t(\mathbf{x}_t)$ por $\boldsymbol\epsilon - \mathbf{x}_0$:

<!--en:e65bc74c-->
| Método y presupuesto de pasos | Error máx. de pesos (6 semillas) | Fracción de desviadas ($>3s$) | Dispersión intramodo | Resultado clave |

<!--en:e607fb1d-->
| **Datos reales de la mezcla** | $0.005$ (ruido de muestreo) | $1.1\%$ | **$0.474$** | *(Objetivo de referencia)* |

<!--en:f3d8be69-->
| **Maestro (50 pasos de Euler)** | $0.003$ | $1.5\%$ | **$0.46$** | Se ajusta bien a la distribución de datos |

<!--en:764444a3-->
| **Consistencia ($s=0$), 1 salto** | $0.002$-$0.006$ | $1.9\%$-$2.1\%$ | **$0.453$-$0.463$** | Pesos y dispersión precisos en 1 salto |

<!--en:e482c9f9-->
| **Destilación ($s \le t$), 1 / 2 / 4 saltos** | $0.001$-$0.006$ (todas las semillas) | $2.0\% \to \mathbf{1.0\%}$ | **$0.45$-$0.47$** | Conserva la dispersión y la aplicación determinista |

<!--en:cf5191fe-->
| **MeanFlow (sin maestro), 1 / 4 saltos** | $\le 0.007 \to$ hasta $\mathbf{0.02}$ | $\approx 4\% \to \approx 1\%$ | **$0.31$-$0.34 \to 0.35$-$0.39$** | **Contrae la dispersión de los modos en $\approx 30\%$ (1 salto) y $15$-$25\%$ (4 saltos)** |

<!--en:36470879-->
**Por qué las tangentes JVP ruidosas contraen la dispersión:** Cuando $\boldsymbol\epsilon - \mathbf{x}_0$ define la tangente JVP, la alta varianza del término de corrección $(t - s)\,d\bar{\mathbf{u}}/dt$ hace que el estudiante subajuste la corrección de curvatura, con lo que revierte parcialmente hacia un paso grueso de Euler que reduce la varianza de los modos.

<!--en:182acf08-->
::: {.slide title="Destilación de un estudiante U-Net en pocos pasos en Fashion-MNIST" layout="tight"}

<!--en:d93768c7-->
[Condicionamiento por intervalo inicializado en cero]{.kicker}

<!--en:97f31606-->
Para destilar la U-Net de velocidad en Fashion-MNIST de $1.2\text{M}$ parámetros en una aplicación de flujo de dos tiempos `UNetFlowMap`, se inicializa el estudiante como una copia exacta del maestro y se inyecta el intervalo de paso $t - s$ mediante una **capa lineal inicializada en cero**:

<!--en:b94f7df2-->
::: {.slide title="Destilación de un estudiante U-Net en pocos pasos en Fashion-MNIST (cont.)" layout="tight"}

<!--en:d93768c7-2-->
[Condicionamiento por intervalo inicializado en cero]{.kicker}

<!--en:52a70e40-->
- **Arranque en caliente en la velocidad del maestro:** Como `self.gap` se inicializa en cero, $\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) = \hat{\mathbf{u}}_{\textrm{teacher}}(\mathbf{x}_t, t)$ en el paso $0$.

<!--en:69df9fb3-->
- **Anclaje diagonal del 50 % ($s = t$):** En la mitad de cada minilote se fija $s = t$ (donde el valor objetivo es la velocidad instantánea del maestro $\hat{\mathbf{u}}_{\textrm{teacher}}$) para que el estudiante no olvide el campo tangente mientras aprende saltos largos $s < t$ durante $5{,}000$ actualizaciones.

<!--en:9e3f80c5-->
::: {.slide title="Pasos de Euler del maestro frente a saltos del estudiante en Fashion-MNIST" layout="tight"}

<!--en:b5aa76d0-->
[Evolución de la FD de 1 a 50 evaluaciones]{.kicker}

<!--en:3962846e-->
La evaluación del maestro (de $1$ a $50$ pasos de Euler) y de dos estudiantes destilados (`seed 2, 3` con $1, 2, 4$ saltos) sobre $1{,}000$ imágenes de ruido compartidas muestra una ganancia notable en pocos pasos:

<!--en:64785e68-->
- **1 evaluación:** El método de Euler del maestro colapsa en la media gris del conjunto de datos ($\mathrm{FD} \approx 160$), mientras que 1 salto del estudiante alcanza **$\mathrm{FD} \approx 11.5$** ($14\times$ menor).

<!--en:e149c5d1-->
- **2 evaluaciones:** El método de Euler del maestro obtiene $\mathrm{FD} \approx 80$, mientras que 2 saltos del estudiante alcanzan **$\mathrm{FD} \approx 4.5$ a $5$** (superando los 10 pasos del maestro, cercanos a $7$).

<!--en:ab9f30bf-->
- **4 evaluaciones:** El estudiante alcanza **$\mathrm{FD} \approx 3.7$**, igualando 20 pasos de Euler del maestro ($3.5$ a $4$) y a un factor de $1.4\times$ del maestro con 50 pasos ($2.6$).

<!--en:14e677c8-->
::: {.slide title="Conservación de trayectorias: Euler del maestro frente al estudiante"}

<!--en:3a98bc9d-->
[Comparación del maestro en 50 y 2 pasos frente a 1-2 saltos del estudiante]{.kicker}

<!--en:c15b83d0-->
`UNetFlowMap` sigue la ODE determinista del maestro, por lo que cada columna parte del mismo ruido $\mathbf{z}_i$ y produce la **misma prenda**:

<!--en:7cc92fc9-->
- **Fila 1 frente a fila 2 (maestro con 50 frente a 2 pasos de Euler):** Dos pasos de Euler producen siluetas borrosas de bajo contraste que a menudo no aciertan siquiera la categoría de prenda.

<!--en:959aea82-->
- **Fila 3 frente a fila 4 (estudiante con 1 frente a 2 saltos):** Incluso un **solo salto** (fila 3) recupera la silueta y el tono de la prenda del maestro de 50 pasos en casi todas las columnas; **dos saltos** (fila 4) afinan los bordes y las texturas hasta acercarse a la calidad del maestro.

<!--en:a8767445-->
::: {.slide title="Destilación por emparejamiento de distribuciones (DMD) y críticos"}

<!--en:dca14e55-->
[Emparejamiento de densidades marginales en lugar de trayectorias de la ODE]{.kicker}

<!--en:bc57c726-->
- **Destilación por emparejamiento de distribuciones (DMD; Yin et al., 2024):** Vuelve a añadir ruido a muestras sintéticas de 1 paso $\mathbf{x}_t = (1-t)g_{\boldsymbol\theta}(\mathbf{z}) + t\boldsymbol\epsilon$ y desciende según la diferencia de scores de la KL inversa en distintos niveles de ruido $t$.

<!--en:77e23247-->
- **Compromiso frente a las aplicaciones de flujo:** Añadir un crítico adversarial con imágenes reales (ADD / DMD2) puede superar la FD del maestro en 1 paso, pero renuncia a la biyección determinista de trayectorias de la ODE $\mathbf{z} \leftrightarrow \mathbf{x}_0$.

<!--en:a5c4b78c-->
::: {.slide title="Repaso de conceptos: aplicaciones de flujo, MeanFlow y detención del gradiente"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:1a4350d9-->
Comprobación de las identidades de aplicaciones de flujo y la destilación en pocos pasos:

<!--en:6177c482-->
1. **Verificación de la identidad de MeanFlow en gaussianas 1D:** Para $x_0 \sim \mathcal{N}(2, 0.5^2)$ en $s = 0, t = 1$, se obtuvo $\bar{u}(x, 0, 1) = 0.5x - 2$ y velocidad instantánea $u_1(x) = x - 2$. Según la identidad de MeanFlow $\bar{u} = u_1 - (1 - 0)\frac{d}{dt}\bar{u}$, ¿a qué debe ser igual la derivada total $\frac{d}{dt}\bar{u}(x_t, 0, t)$ en $t = 1$?

<!--en:d0546e71-->
2. **Por qué los pesos de dos pasos se sesgan hacia el modo de mayor peso:** En la mezcla 2D con pesos $(0.5, 0.3, 0.2)$, ¿por qué 2 pasos de Euler sobre el campo de velocidad exacto asignan peso $0.64$ al modo 1 en lugar de $0.50$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:ffb1ef36-->
1. Por la identidad de MeanFlow, $\frac{d}{dt}\bar{u} = u_1(x) - \bar{u}(x, 0, 1) = (x - 2) - (0.5x - 2) = \mathbf{0.5\,x}$. (Directamente: a lo largo de una trayectoria $\bar{u}(x_t, 0, t) = (x_t - x_0)/t$, por lo que $\frac{d}{dt}\bar{u} = (u_t - \bar{u})/t = 0.5x$ en $t = 1$.)

<!--en:c15c69e6-->
2. En $t = 1$, el primer medio paso dirige cada punto hacia la media global de los datos $\mathbb{E}[\mathbf{x}_0] = (-0.5, -0.7)$, que es el punto más cercano espacialmente al modo de mayor peso $(-2.5, -1.5)$, y desplaza masa adicional hacia la cuenca de atracción del modo 1 en $t = 0.5$.

<!--en:951704c8-->
::: {.slide title="Repaso de conceptos: aplicaciones de flujo, MeanFlow y detención del gradiente (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:96b8286c-->
3. **Conservación del emparejamiento ruido-imagen con 2 NFE:** Entre un modelo de consistencia ($s = 0$), una aplicación de flujo de dos tiempos ($s \le t$) y un generador de 1 paso destilado de forma adversarial, ¿qué modelo produce una muestra en 2 evaluaciones que sigue siendo una función puramente determinista del ruido inicial $\mathbf{z}$?

<!--en:23db34b8-->
**Respuesta:**

<!--en:8f6ac6ae-->
3. **Solo la aplicación de flujo de dos tiempos ($\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$):** Compone dos saltos deterministas $\Phi_{0.5 \to 0}(\Phi_{1 \to 0.5}(\mathbf{z}))$ a lo largo de la misma trayectoria de la ODE, mientras que los modelos de consistencia y los generadores de 1 paso deben inyectar ruido aleatorio nuevo $\boldsymbol\epsilon'$ en $t = 0.5$.

<!--en:2bd73df3-->
::: {.slide title="Resumen: paradigmas de generación en pocos pasos"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:48593f33-->
| Método | Salida y dominio de la red | Requisito de entrenamiento | Mecanismo multipaso | Fortaleza y limitación clave |

<!--en:e0c8e903-->
| **Solucionador de ODE de Euler** | Instantánea $\mathbf{u}_t(\mathbf{x}_t)$ | Regresión CFM estándar | $K$ pasos tangentes | Colapsa en $\mathbb{E}[\mathbf{x}_0]$ con $K = 1$; necesita $20$-$50$ NFE |

<!--en:3864e296-->
| **Reflow (Rectified Flow)** | Instantánea $\mathbf{u}_t(\mathbf{x}_t)$ | Reentrenar con pares del maestro $(\hat{\mathbf{x}}_0, \mathbf{z})$ | Pasos de Euler enderezados | Endereza las cuerdas, pero hereda los errores de las muestras del maestro |

<!--en:572a9391-->
| **Destilación de consistencia** | Extremo $\Phi_{t \to 0}(\mathbf{x}_t)$ ($s = 0$) | Maestro preentrenado + 1 JVP | Reintroducción estocástica de ruido en $t'$ | Buen salto en 1 paso; el segundo paso requiere ruido nuevo $\boldsymbol\epsilon'$ |

<!--en:25529e5c-->
| **Destilación de aplicaciones de flujo** | Velocidad media $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Maestro preentrenado + 1 JVP | Saltos deterministas $t \to r \to s$ | Conserva la dispersión de los modos y la biyección ruido-muestra ($2$ saltos $\approx 15$ pasos de Euler) |

<!--en:bdb0ff6f-->
| **MeanFlow** | Velocidad media $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | Sin maestro ($\boldsymbol\epsilon - \mathbf{x}_0$) + 1 JVP | Saltos deterministas $t \to r \to s$ | Sin ejecución de entrenamiento de maestro, pero la tangente ruidosa contrae la dispersión |

<!--en:c5c2f7a5-->
| **DMD / Adversarial (ADD)** | Generador de 1 paso $g_{\boldsymbol\theta}(\mathbf{z})$ | Maestro + score sintético / crítico | Reintroducción de ruido si $>1$ paso | Puede igualar o superar la FD del maestro en 1 paso; pierde la invertibilidad de la ODE |
