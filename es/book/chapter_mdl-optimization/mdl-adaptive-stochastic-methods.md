<!--en:f28333bc-->
# Métodos adaptativos

<!--en:b4d32036-->
Los Transformers de este libro, al igual que la mayoría de las redes neuronales
de gran tamaño, se entrenan con Adam o con su variante AdamW
(:numref:`sec_adamw`) en lugar de con descenso de gradiente estocástico simple.
Una razón principal es el tamaño de paso. Los métodos de la
:numref:`sec_mdl-stochastic-gradient-methods` aplican un único tamaño de paso a
todas las coordenadas y solo lo ajustan a lo largo del tiempo. Sin embargo, una
red moderna tiene entre $10^7$ y $10^{11}$ parámetros cuyas curvaturas difieren
en órdenes de magnitud y no se conocen de antemano. Cuando todas las
coordenadas comparten un mismo tamaño de paso, la dirección más pronunciada
limita el paso y las direcciones planas apenas avanzan. En esta sección
examinamos cómo un optimizador puede elegir un tamaño de paso distinto para
cada coordenada a partir únicamente de los gradientes, y dónde deja de
funcionar esa estrategia.

<!--en:6cd120e1-->
Nuestro ejemplo a lo largo del capítulo ilustra cuánto está en juego.
Consideremos el valle estrecho
$f(\mathbf{x}) = \tfrac12\bigl(x_1^2 + 1000\, x_2^2\bigr)$ partiendo de
$(1, 1)$. El descenso de gradiente con el tamaño de paso único óptimo,
$\eta = 2/1001$, necesita 6160 pasos para llevar $f$ por debajo de $10^{-8}$,
porque un paso lo bastante pequeño para mantener estable a $x_2$ resulta mil
veces demasiado pequeño para $x_1$. El método de la bola pesada de la
:numref:`sec_mdl-gradient-based-optimization`, que suma una fracción del paso
anterior a cada nuevo paso, reduce ese recuento a 296 pasos. (Ambos recuentos
quedan ligeramente por debajo de los $6{,}908$ y $315$ pasos citados allí,
porque aquella sección se detenía según la distancia al minimizador y esta lo
hace según el valor de $f$). Un optimizador que asigna a cada coordenada su
propio tamaño de paso, estimado únicamente a partir de los gradientes
observados, solo necesita unas pocas decenas. Aún más llamativo es aquello de
lo que ese recuento no depende: si hacemos el valle cien veces más estrecho
todavía, el número de iteraciones aumenta en apenas seis pasos.

<!--en:3879fea3-->
Recuentos tan llamativos como estos son fáciles de producir y fáciles de
malinterpretar, por lo que buena parte de esta sección se dedica a plantear una
comparación justa. Ejecutaremos el método de la bola pesada con sus parámetros
teóricamente óptimos, aplicaremos en Adam un barrido sencillo de tamaños de
paso y también rotaremos el valle $45^\circ$. En esa prueba más
justa, la ventaja de Adam resulta muy distinta de lo que sugiere el primer
recuento.

<!--en:bf050975-->
El mecanismo subyacente es sencillo: dividir el paso de cada coordenada por la
media cuadrática de sus gradientes pasados, como hacen AdaGrad, RMSProp y Adam.
Primero demostramos que esta normalización hace que Adam sea insensible a la
escala de cada coordenada, y luego seguimos esa simetría hasta los límites
donde se rompe: una rotación del valle, una secuencia periódica de pérdidas
convexas, el decaimiento de pesos, los pasos iniciales del entrenamiento y la
estructura matricial de una capa. Dos resultados tienen el mayor peso: la
proposición de invariancia de escala y el análisis de puntos fijos de AdamW.
Las cotas de arrepentimiento de AdaGrad y los precondicionadores estructurados
del final se pueden omitir en una primera lectura. En toda la sección, $t$
indexa los pasos del optimizador, $h_i$ denota la curvatura de la coordenada
$i$ y $\lambda$ es el coeficiente de decaimiento de pesos.

<!--en:b8cb0084-->
## Tamaños de paso por coordenada

<!--en:048b9652-->
### Una cuadrática diagonal

<!--en:9f17ce41-->
El descenso de gradiente sobre una función cuadrática requiere un número de
pasos proporcional al número de condición $\kappa = h_{\max}/h_{\min}$, porque
su tamaño de paso único debe mantenerse por debajo de $2/h_{\max}$
(:numref:`sec_mdl-gradient-based-optimization`). El escenario más sencillo donde
se aprecia una solución es la cuadrática diagonal de dos variables,

<!--en:40c33980-->
Como cada derivada parcial depende únicamente de su propia coordenada, nada
obliga a que ambas coordenadas compartan tamaño de paso. Con un paso
independiente $\eta_i$ para cada coordenada, $x_i$ se actualiza a
$x_i - \eta_i h_i x_i = (1 - \eta_i h_i)\, x_i$, y elegir $\eta_i = 1/h_i$
lleva cada coordenada a cero en un solo paso. Para $h = (1, 1000)$, los pasos
ideales son $1$ y $10^{-3}$. Este es el método de Newton para una hessiana
diagonal, y el número de condición desaparece del recuento de iteraciones.

<!--en:9c090f49-->
Dos obstáculos separan este ideal de un optimizador práctico: las curvaturas
$h_i$ son desconocidas y cambian a lo largo del entrenamiento, y los gradientes
que observamos son estimaciones ruidosas de minilote. Por tanto, debemos
inferir el tamaño de paso de cada coordenada únicamente a partir de los
gradientes, usando la magnitud del gradiente como aproximación. En la
cuadrática diagonal, el elemento del gradiente $g_i = h_i x_i$ tiene magnitud
$h_i |x_i|$. Siempre que las coordenadas sean de tamaño comparable, una
coordenada con gradientes grandes también tiene una curvatura elevada, de modo
que dividir por la magnitud de su gradiente equivale en la práctica a dividir
por su curvatura. Sin embargo, cuando las coordenadas difieren mucho en escala,
$g_i/|g_i|$ sigue teniendo magnitud unitaria: la normalización fija en $\eta$
la distancia recorrida por paso, en lugar de dar el verdadero paso de Newton
$x_i$.

<!--en:6bfb8f01-->
### AdaGrad

<!--en:e90d9fc2-->
La curvatura variable es una razón para asignar a cada coordenada su propio
tamaño de paso. Una segunda razón, independiente de la anterior, es que las
coordenadas se actualizan con frecuencias muy distintas. Un tamaño de paso
global decreciente como $\eta/\sqrt{t}$ (la elección clásica en optimización
convexa en línea y no suave) trata a todas las coordenadas por igual.
Supongamos que la coordenada 1 recibe un gradiente de $\pm 1$ en cada paso
mientras que la coordenada 2 solo recibe uno cada $10^4$ pasos, como ocurre con
el peso de una palabra poco frecuente en un modelo de bolsa de palabras. Para
$t = 10^4$, una programación global reduce ambos tamaños de paso a $\eta/100$,
de modo que la única observación sobre la coordenada poco frecuente solo la
desplaza una centésima parte de $\eta$. Si, en cambio, cada coordenada acumula
sus propios gradientes al cuadrado, las sumas acumuladas son $10^4$ y $1$, y
dividir $\eta$ por sus raíces cuadradas asigna $\eta/100$ a la coordenada
frecuente mientras deja la coordenada poco frecuente en $\eta$.

<!--en:521c1141-->
Este método es **AdaGrad** :cite:`Duchi.Hazan.Singer.2011`. Escribimos
$\mathbf{g}_t \odot \mathbf{g}_t$ para el vector de los elementos del gradiente
al cuadrado (abreviado en adelante como $\mathbf{g}_t^2$), aplicando igualmente
elemento a elemento las raíces cuadradas y las divisiones de vectores. AdaGrad
mantiene la suma acumulada $\mathbf{s}_t$ de los gradientes al cuadrado y
divide el paso por su raíz cuadrada:

<!--en:04ee4944-->
partiendo de $\mathbf{s}_0 = \mathbf{0}$, donde una pequeña constante
$\epsilon$ evita la división por cero (la :numref:`sec_adam` del texto
principal coloca $\epsilon$ dentro de la raíz cuadrada, lo cual no produce aquí
ninguna diferencia cualitativa). El tamaño de paso de cada coordenada decae
ahora según su propio historial de gradientes y no según el recuento global de
pasos.

<!--en:a5e0521d-->
*La perspectiva métrica.* El descenso más pronunciado depende de cómo midamos
la longitud del paso. Bajo la norma ponderada
$\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$
para una matriz definida positiva $\mathbf{P}$, la dirección de descenso más
pronunciado es $-\mathbf{P}^{-1}\nabla f$ (ejercicio
:exref:`ex_mdl-gradient-based-optimization-show-that-is-de` de la
:numref:`sec_mdl-gradient-based-optimization`). AdaGrad es el descenso más
pronunciado en la métrica diagonal $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$:
avanzar a lo largo de la coordenada $i$ se penaliza en proporción a la
información acumulada $\sqrt{\sum_{\tau \le t} g_{\tau,i}^2}$ de que su
gradiente ha sido grande. Una matriz como $\mathbf{P}_t$ que cambia la escala
del gradiente antes de dar un paso se denomina **precondicionador**. Mientras
que el método de Newton usa la curvatura verdadera $\mathrm{diag}(h_i)$,
AdaGrad la sustituye por el historial de gradientes (ejercicio
:exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`).

<!--en:4309c785-->
*La perspectiva del arrepentimiento.* AdaGrad se diseñó originalmente para la
**optimización convexa en línea**, en la que llegan pérdidas convexas
$f_1, f_2, \ldots$ de una en una y el algoritmo debe elegir $\mathbf{x}_t$
antes de ver $f_t$. El rendimiento a lo largo de $T$ rondas se mide mediante el
**arrepentimiento** (en inglés, regret),
$\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$:
el exceso de pérdida acumulado respecto al mejor punto fijo elegido a
posteriori. Un algoritmo aprende en este marco cuando su arrepentimiento
promedio (el arrepentimiento dividido por $T$) tiende a cero.

<!--en:69eba129-->
En un conjunto convexo de diámetro euclidiano $D_2$ con gradientes acotados
$\|\mathbf{g}_t\| \le G$, el descenso de gradiente en línea con un tamaño de
paso global ajustado alcanza un arrepentimiento de orden $D_2 G \sqrt{T}$
(demostrado en el ejercicio
:exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`). AdaGrad, en cambio,
alcanza un arrepentimiento de orden :cite:`Duchi.Hazan.Singer.2011`

<!--en:500e447f-->
donde $D_\infty$ es el diámetro del conjunto en la norma $\ell_\infty$. Cada
una de las $d$ coordenadas paga solo por su propio historial de gradientes y no
por la norma del gradiente en el peor caso de todas las coordenadas.

<!--en:d259a5e5-->
En la caja $[-1, 1]^d$, tenemos $D_2 = \sqrt{d}\, D_\infty$. Cuando la masa del
gradiente se concentra en un pequeño subconjunto de coordenadas, la cota de
AdaGrad es hasta un factor $\sqrt{d}$ menor; cuando la masa se reparte de
manera uniforme entre las coordenadas, ambas cotas coinciden. Para gradientes
one-hot que inciden en la coordenada $i$ con probabilidad $p_i$, la razón
esperada entre ambas cotas es como máximo $\sum_i \sqrt{p_i}/\sqrt{d}$
(ejercicio
:exref:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`). Con $p_i$
uniforme esta razón es $1.00$ aunque cada gradiente individual sea disperso,
mientras que para frecuencias de palabras que siguen la ley de Zipf con
exponente $1$ en $d = 10^4$ baja a $0.63$. La ventaja de AdaGrad proviene, por
tanto, de la *concentración* de la masa del gradiente en ciertas coordenadas y
no de la dispersidad por sí sola.

<!--en:150aae49-->
La raíz cuadrada de la :eqref:`eq_mdl-opt-adagrad` no es arbitraria: es el
exponente exacto que equilibra los dos términos contrapuestos en la
demostración del arrepentimiento (ejercicio
:exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`c).

<!--en:3820097b-->
Sin embargo, fuera de la optimización convexa en línea, la acumulación sin cota
se convierte en la principal debilidad de AdaGrad. Bajo ruido del gradiente
persistente de varianza $\sigma^2$, la suma crece como $s_{t,i} \approx \sigma^2 t$,
por lo que el tamaño de paso efectivo se reduce como $\eta/(\sigma\sqrt{t})$.
AdaGrad lleva así integrada una programación de decaimiento ligada al recuento
de pasos y no al progreso de la optimización. Esa tasa $1/\sqrt{t}$ es óptima
para el arrepentimiento convexo, pero en ejecuciones de entrenamiento largas y
no convexas hace que el tamaño de paso decaiga sin tregua, siga o no mejorando
la pérdida, y deja un tamaño de paso casi nulo cuando el optimizador alcanza
una meseta tardía.

<!--en:edc5ebc3-->
### RMSProp

<!--en:5ed10ad8-->
**RMSProp** :cite:`Tieleman.Hinton.2012` corrige este decaimiento sustituyendo
la suma acumulada total por una media móvil exponencial, de modo que la
estimación de escala responde a los gradientes recientes:

<!--en:b940d53b-->
Al desenrollar la recurrencia se observa que $\mathbf{v}_t$ asigna al gradiente
al cuadrado de hace $k$ pasos el peso $(1 - \beta_2)\beta_2^k$, por lo que el
peso de los gradientes antiguos se reduce a la mitad aproximadamente cada
$\log 2/(1 - \beta_2)$ pasos: cada 7 pasos con el valor habitual
$\beta_2 = 0.9$ de RMSProp, y cada 693 pasos con $\beta_2 = 0.999$. Los tamaños
de paso ya no se anulan por construcción. La contrapartida es que cualquier
gradiente grande aislado se olvida en esa misma escala temporal, una
vulnerabilidad que aprovecharemos en un contraejemplo más adelante.

<!--en:2f22123d-->
### Adam y su corrección de sesgo

<!--en:7c73fcf4-->
**Adam** :cite:`Kingma.Ba.2014` combina la estimación del segundo momento de
RMSProp con una media móvil exponencial del propio gradiente, y corrige ambas
medias por su inicialización en cero. Con la notación de la :numref:`sec_adam`,
la actualización es

<!--en:533062a7-->
con $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ y los valores predeterminados
estándar $\beta_1 = 0.9$, $\beta_2 = 0.999$ y $\epsilon = 10^{-8}$. El primer
momento $\mathbf{m}_t$ es la velocidad de bola pesada de la
:numref:`subsec_mdl-momentum-acceleration` escalada por $1 - \beta_1$, lo que
convierte una suma acumulada en una media ponderada y suaviza el ruido de
minilote sobre el que RMSProp simple avanza directamente.

<!--en:37466fe4-->
Dividir por $1 - \beta_2^t$ compensa el haber partido de
$\mathbf{v}_0 = \mathbf{0}$. Al desenrollar la recurrencia obtenemos
$\mathbf{v}_t = (1 - \beta_2) \sum_{\tau \le t} \beta_2^{\,t-\tau}\, \mathbf{g}_\tau^2$.
Si la escala del gradiente al cuadrado es estacionaria, con
$\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$ para todo $\tau$,
sumar la serie geométrica produce

<!--en:7dfcc360-->
Así pues, $\hat{\mathbf{v}}_t$ es una estimación insesgada de
$\overline{\mathbf{g}^2}$ en cada paso $t$ bajo estacionariedad, y el mismo
cálculo con $\beta_1$ muestra que $\hat{\mathbf{m}}_t$ es insesgada para el
gradiente medio.

<!--en:7e2584b3-->
Sin esta corrección, el déficit inicial es a la vez grande y duradero: con el
valor predeterminado $\beta_2 = 0.999$, $\mathbf{v}_{10}$ captura solo
alrededor del $1\%$ de su valor objetivo estacionario, e incluso en $t = 1000$
apenas ha alcanzado el $63\%$ (:numref:`sec_adam`). Más llamativo aún es cómo
evoluciona el error con el tiempo. Omitir ambas correcciones de sesgo altera la
escala de la actualización $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ por el factor
$(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$, que empieza en $3.16$ en $t = 1$ y,
quizá de forma sorprendente, sube hasta un pico de $6.6$ en $t = 12$. La media
del primer momento se completa en unos diez pasos, mientras que la del segundo
momento necesita alrededor de mil. La :numref:`fig_mdl-opt-bias-correction`
representa tanto este déficit como la amplificación resultante del paso.

<!--en:fcba4800-->
![Corrección de sesgo en Adam. Izquierda: al partir de cero, la media móvil $\mathbf{v}_t$ captura solo la fracción $1-\beta_2^t$ de la escala del gradiente al cuadrado ($63\%$ en $t=1000$ para $\beta_2=0.999$); dividir por $1-\beta_2^t$ restablece la escala completa en cada paso. Derecha: sin corrección de sesgo, la actualización $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ queda amplificada por $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$: empieza en $3.16$ en $t=1$, alcanza un máximo de $6.6$ en $t=12$ porque el numerador se completa en diez pasos mientras el denominador tarda mil, y vuelve a $1$ solo en la escala temporal de $1/(1-\beta_2)$. Así, Adam sin corrección da sus pasos más grandes precisamente cuando su precondicionador se apoya en el menor número de gradientes.](../img/mdl-opt-bias-correction.svg)

<!--en:c1db5e82-->
Incluso una estimación insesgada $\hat{\mathbf{v}}_t$ no hace que el tamaño de
paso en sí sea insesgado. Como Adam divide por $\sqrt{\hat{\mathbf{v}}_t}$ en
lugar de por $\hat{\mathbf{v}}_t$, la concavidad de la raíz cuadrada sesga el
denominador hacia abajo: por la desigualdad de Jensen,
$\mathbb{E}\sqrt{\hat{v}_t} < \sqrt{\mathbb{E}[\hat{v}_t]}$ salvo que
$\hat{v}_t$ sea constante. El primer paso es el caso extremo. En $t = 1$,
$\hat{m}_1 = g_1$ y $\sqrt{\hat{v}_1} = |g_1|$, por lo que el cociente es
$\mathrm{sign}(g_1)$ y el paso tiene magnitud $\eta$ en todas las coordenadas,
sea cual sea el gradiente, en lugar de $\eta\,|g_1|/\sigma$ para un gradiente
de escala $\sigma$. Analizamos cuánto importa esto en la
:numref:`subsec_mdl-schedules-warmup`.

<!--en:b651f2b7-->
### Invariancia de escala

<!--en:a4db9f9c-->
En nuestro ejemplo inicial, $h_2 = 1000\, h_1$, y sin embargo Adam atraviesa el
valle como si esa relación de mil a uno no existiera. La razón es una simetría
exacta de la actualización, que constituye el resultado central de esta
sección.

<!--en:cc559ffa-->
**Proposición (Adam ignora la escala de cada coordenada).** *Sean
$\epsilon = 0$ y $\mathbf{C} = \mathrm{diag}(c_1, \ldots, c_d)$ con todo $c_i > 0$. Supongamos que dos problemas tienen gradientes relacionados por
$\nabla \tilde{f}(\mathbf{x}) = \mathbf{C}\, \nabla f(\mathbf{x})$ en todo
$\mathbf{x}$. Entonces Adam, con los mismos $\beta_1$, $\beta_2$, programación
de pasos y punto inicial, produce iterados idénticos en ambos problemas
mientras las actualizaciones sigan bien definidas.*

<!--en:2fc71354-->
En otras palabras, el segundo problema es el primero con el gradiente de cada
coordenada $i$ reescalado por una constante positiva $c_i$. Denotamos sus
magnitudes con una tilde.

<!--en:e02a93e7-->
**Demostración.** Procedemos por inducción sobre $t$. Supongamos que los
iterados coinciden hasta $\mathbf{x}_t$. Entonces
$\tilde{\mathbf{g}}_\tau = \mathbf{C}\mathbf{g}_\tau$ para todo $\tau \le t$.
Como las recurrencias de $\mathbf{m}$ y $\mathbf{v}$ son lineales en
$\mathbf{g}_\tau$ y $\mathbf{g}_\tau^2$, obtenemos
$\tilde{m}_{t,i} = c_i m_{t,i}$ y $\tilde{v}_{t,i} = c_i^2 v_{t,i}$. Los
denominadores de corrección de sesgo son los mismos escalares en ambos
problemas, por lo que el cociente corregido
$\hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$ del segundo problema es
$c_i \hat{m}_{t,i}/(c_i \sqrt{\hat{v}_{t,i}}) = \hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$.
Por tanto, las actualizaciones coinciden y se tiene
$\tilde{\mathbf{x}}_{t+1} = \mathbf{x}_{t+1}$. $\blacksquare$

<!--en:8b8b3462-->
En la cuadrática diagonal, $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$
es el gradiente del cuenco circular $\tfrac12\|\mathbf{x}\|^2$ multiplicado por
$\mathbf{C} = \mathrm{diag}(h)$. En consecuencia, Adam sobre el valle
$1000{:}1$ traza, paso a paso, exactamente la misma trayectoria que sobre el
cuenco circular, y en dicho cuenco dos coordenadas que parten del mismo valor
permanecen iguales para siempre. Cada coordenada sigue la misma iteración
unidimensional sobre $\tfrac12 x^2$,

<!--en:b56dc9eb-->
donde $\hat{v}_t$ promedia los cuadrados pasados $x_\tau^2$ para $\tau \le t$.
Como los iterados anteriores eran mayores, $\sqrt{\hat{v}_t}$ supera a $|x_t|$
a partir del segundo paso, de modo que cada actualización avanza menos que
$\eta$ y se contrae geométricamente por el factor $1 - \eta/\sqrt{\hat{v}_t}$.
Con $\eta = 0.1$, este factor se estrecha desde $0.9$ en $t = 1$ hasta $0.67$
en $t = 48$ a medida que $\hat{v}_t$ alcanza a los iterados cada vez menores.
Los iterados en sí son por completo independientes de $h_2/h_1$. Solo el
criterio de parada depende de la relación de curvaturas, porque
$f(\mathbf{x}_t) = \tfrac12(h_1 + h_2)\, x_t^2$ pondera el iterado común por
las curvaturas. Hacer el valle mucho más estrecho debería añadir, por tanto,
solo un puñado de pasos de contracción geométrica, nunca un factor de $\kappa$.

<!--en:1e4bfbe8-->
De lo que *sí* depende el recuento de pasos es de la distancia inicial medida
en unidades de $\eta$, ya que los primeros pasos tienen una longitud aproximada
de $\eta$ por coordenada con independencia de la curvatura. Un experimento en
la subsección siguiente comprueba directamente ambas predicciones.

<!--en:b77b3ded-->
En resumen, Adam mide cada coordenada en unidades del tamaño de su propio
gradiente, por lo que el cambio de escala coordenada a coordenada le resulta
invisible. Tres salvedades delimitan esta invariancia. Primero, $\epsilon > 0$
rompe la simetría en cuanto los gradientes de una coordenada se reducen al
orden de $\epsilon$. Segundo, la proposición no dice nada sobre un cambio de
base que mezcle coordenadas, algo que probaremos a continuación en el valle
rotado. Tercero, Adam no es en general descenso por signo: su actualización se
reduce al **paso de signo** (en inglés, sign step)
$\eta\,\mathrm{sign}(\mathbf{g}_t)$ únicamente en tres casos especiales: en
$t = 1$; cuando $\beta_1 = \beta_2 = 0$ (ejercicio
:exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d); y, para
$\beta_1 = 0$, siempre que la magnitud del gradiente de cada coordenada
permanezca constante a lo largo de la memoria de $\hat{\mathbf{v}}$.

<!--en:599b401d-->
## Escalado por coordenadas y sus límites

<!--en:19e92af2-->
### Valles alineados y rotados

<!--en:5b375ea8-->
¿Cuántos de los 6160 pasos del descenso de gradiente elimina el escalado por coordenadas por sí solo? ¿Se mantiene esa ganancia cuando se rota el valle? Para separar el escalado por coordenadas del momentum, comparamos cuatro métodos: el descenso de gradiente con su único tamaño de paso óptimo; el método de la bola pesada con su tamaño de paso y su momentum óptimos; Adam con $\beta_1 = 0$, que solo reescala; y Adam con su momentum predeterminado $\beta_1 = 0.9$. Para rotar el problema un ángulo $\theta$, sustituimos $\mathrm{diag}(h)$ por $\mathbf{A}_\theta = \mathbf{R}_\theta\, \mathrm{diag}(h)\, \mathbf{R}_\theta^\top$, donde $\mathbf{R}_\theta$ es la matriz de rotación de $2 \times 2$, y rotamos también el punto inicial, $\mathbf{x}_0 = \mathbf{R}_\theta (1, 1)^\top$, para que conserve las mismas componentes a lo largo de ambos ejes de curvatura. Con $\theta = \pi/4$, esto da $\mathbf{A} = \left(\begin{smallmatrix}500.5 & -499.5\\ -499.5 & 500.5\end{smallmatrix}\right)$. El código siguiente define el valle, un bucle que cuenta los pasos hasta alcanzar la tolerancia deseada y las tres actualizaciones de los optimizadores.

<!--en:4908b919-->
Antes de leer los recuentos de pasos, observemos qué información recibe cada método. El descenso de gradiente y el método de la bola pesada se ejecutan con sus parámetros teóricamente óptimos, calculados en forma cerrada a partir de las curvaturas reales $1$ y $1000$. Se trata de una ventaja generosa, ya que en la práctica nadie conoce las curvaturas extremas de una red neuronal. Adam no tiene una fórmula en forma cerrada, por lo que le damos lo que se usaría en la práctica: un barrido de siete tamaños de paso espaciados logarítmicamente de $0.002$ a $2$ (separados por factores de aproximadamente tres), y tomamos el mejor valor de cada fila. La cuadrícula omite deliberadamente $\eta = 1$: como el primer paso de Adam tiene longitud $\eta$ en cada coordenada (:numref:`subsec_mdl-schedules-warmup`), partir de $(1, 1)$ con $\eta = 1$ llevaría directamente al origen en un solo paso. Eso sería una coincidencia del punto inicial, no una medida justa de la velocidad del optimizador.

<!--en:3e6314ec-->
Consideremos primero el valle alineado. El escalado por coordenadas por sí solo ($\beta_1 = 0$) necesita apenas 22 pasos con su mejor tamaño de paso, frente a los 6160 del descenso de gradiente y los 296 del método de la bola pesada: trece veces menos pasos que un método de la bola pesada al que se le facilitan ambas curvaturas reales, logrados por un optimizador que no conoce ninguna. Esa fila también aclara qué modifica en realidad el ajuste de Adam. El número de iteraciones escala aproximadamente como $1/\eta$, porque los primeros pasos tienen una longitud cercana a $\eta$ y el recuento total refleja sobre todo la distancia al minimizador medida en longitudes de paso. Sin embargo, con los dos tamaños de paso mayores, el escalado por sí solo nunca converge: el iterado sobrepasa el mínimo y entra en un ciclo en el que cada coordenada rebota entre $+\eta/2$ y $-\eta/2$. Así, Adam cambia una incógnita (la curvatura) por otra: la distancia al minimizador en unidades de $\eta$.

<!--en:65d8a2e1-->
Añadir el momentum predeterminado de Adam ($\beta_1 = 0.9$) sitúa el recuento entre 165 y 205 pasos en todo el intervalo de tamaños de paso de $0.02$ a $2$. Destacan dos aspectos. El primero es la robustez: variar $\eta$ en un factor de cien cambia el número de iteraciones en solo una cuarta parte, y los dos tamaños de paso mayores que oscilaban indefinidamente sin momentum convergen ahora con limpieza porque el promedio de momentum amortigua los signos alternos. El método de la bola pesada no dispone de ese margen: su tamaño de paso óptimo se encuentra a un $0.1\%$ de su límite de estabilidad $(2 + 2\beta)/\lambda_{\max}$ (ejercicio :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a de la :numref:`sec_mdl-gradient-based-optimization`), por lo que su resultado de 296 pasos presupone un conocimiento casi exacto de la mayor curvatura. El segundo aspecto es el precio de esa robustez: el momentum hace que Adam sea aproximadamente siete veces más lento que el escalado por sí solo. La causa es el límite de contracción $\sqrt\beta$ de la :numref:`subsec_mdl-momentum-acceleration`: una iteración con momentum $\beta$ contrae cualquier modo con raíces complejas a una tasa de $\sqrt\beta$ por paso, y no más rápido. Tras el escalado por coordenadas, ambas coordenadas evolucionan en la práctica sobre un cuenco redondo de número de condición uno, donde el momentum óptimo es cero. Con $\beta_1 = 0.9$, el factor de contracción es $\sqrt{0.9} \approx 0.95$ por paso, lo que predice unos 230 pasos para alcanzar la tolerancia, en estrecha concordancia con los recuentos observados. El momentum que acelera el avance en un valle mal condicionado actúa como un freno en un cuenco redondo, pero la configuración predeterminada de Adam lo aplica de forma incondicional.

<!--en:7bd57a4e-->
Pasemos ahora al valle rotado. El descenso de gradiente y el método de la bola pesada requieren exactamente el mismo número de pasos que antes, porque sus actualizaciones son invariantes a las rotaciones y giran junto con el problema. Las de Adam no lo son. El escalado por sí solo no alcanza la tolerancia con ningún tamaño de paso de la cuadrícula. Adam con momentum sí converge, pero solo hacia el extremo superior de la cuadrícula: su mejor recuento es 559 en $\eta = 2$, casi el doble de los 296 del método de la bola pesada, y con el tamaño de paso más pequeño necesita 12 862 pasos, el doble que el descenso de gradiente básico. Su robustez frente al tamaño de paso también desaparece, y los recuentos abarcan ahora un factor superior a veinte a lo largo de la cuadrícula.

<!--en:6ef861f0-->
El veredicto justo tiene, por tanto, dos mitades. Cuando los ejes de coordenadas se alinean con las direcciones principales de curvatura, el escalado por coordenadas supera en un orden de magnitud a un método de la bola pesada ajustado a la perfección y requiere mucho menos conocimiento previo. Cuando el valle está rotado, el beneficio del escalado diagonal desaparece por completo; la convergencia que subsiste proviene del momentum, y un método de la bola pesada bien ajustado lo hace el doble de rápido. Examinemos ambas mitades con mayor detalle.

<!--en:acd76d3c-->
En el valle alineado, la proposición de invariancia de escala predice que ambas coordenadas siguen iterados idénticos, mientras que la coordenada rígida recibe un paso efectivo mil veces menor. A continuación imprimimos los iterados y los tamaños de paso efectivos $\eta/\sqrt{\hat{\mathbf{v}}_t}$ de Adam solo con escalado ($\epsilon = 0$, $\eta = 0.1$). Las dos últimas líneas comprueban luego qué controla realmente el número de iteraciones al variar la razón de curvaturas a lo largo de cinco órdenes de magnitud y alejar el punto inicial cien veces más del origen.

<!--en:99fcdd29-->
Desde el primer paso, los tamaños de paso efectivos guardan la razón exacta $1000{:}1$: la razón real de curvaturas recuperada únicamente a partir de las magnitudes del gradiente, sin formar nunca una hessiana. Las dos coordenadas coinciden hasta la precisión de punto flotante durante todo el recorrido, y el paso efectivo en la coordenada plana crece de $0.1$ a $0.33$ a medida que $\hat{v}_t$ se adapta a los gradientes cada vez menores. Aumentar la razón de curvaturas de $1$ a $10^3$ y a $10^5$ solo eleva el recuento de pasos de 40 a 48 y a 54: empeorar el condicionamiento en un factor de cien mil cuesta apenas catorce pasos adicionales. Sin embargo, alejar el punto inicial cien veces más dispara el recuento hasta 4145. El número de iteraciones mide la distancia inicial en unidades de $\eta$ y apenas acusa la curvatura.

<!--en:41e7682b-->
¿Por qué resulta fatal una rotación de $45^\circ$ para todo esto? La matriz rotada tiene elementos diagonales cercanos a $500$, y su dirección pronunciada $(-1, 1)/\sqrt{2}$ se proyecta por igual sobre ambos ejes de coordenadas. En consecuencia, el gradiente de cada coordenada queda dominado por el modo pronunciado, de modo que ambas acumulan estimaciones de escala casi idénticas (a lo largo de las ejecuciones, sus valores de $\hat{v}$ coinciden con menos de un uno por ciento de diferencia). Como un precondicionador por coordenadas asigna un solo escalar a cada coordenada, no puede reducir la componente pronunciada del gradiente de una coordenada sin reducir en la misma medida su componente plana. Con escalas iguales en ambas coordenadas, el precondicionador se reduce a un múltiplo escalar de la identidad. Adam solo con escalado ($\beta_1 = 0$) vuelve así al descenso de gradiente cuyo tamaño de paso viene dictado por el modo pronunciado, lo que obliga al modo plano a avanzar muy despacio. Adam con $\beta_1 = 0.9$ vuelve a comportarse como el método de la bola pesada: su momentum está cerca del valor óptimo $0.88$, pero su paso efectivo $\eta/\sqrt{\hat{v}_t}$ está regido por el historial de gradientes y no por la curvatura, de modo que incluso el mejor punto de la cuadrícula resulta el doble de lento que el método de la bola pesada ajustado.

<!--en:311747ef-->
Sin momentum, la ejecución rotada acaba oscilando. A medida que la componente pronunciada se reduce al principio, $\hat{\mathbf{v}}$ disminuye y el tamaño de paso efectivo crece hasta superar el límite de estabilidad $2/h_{\max}$ del modo pronunciado. Con $\eta = 0.2$ (el tamaño de paso óptimo para el valle alineado), la pérdida desciende hasta aproximadamente $10^{-3}$ en torno a $t = 1{,}700$, momento en el que el modo pronunciado comienza a oscilar. Esa oscilación sostenida fija la magnitud del gradiente y lleva a $\hat{\mathbf{v}}_t \to \mathbf{g}_t^2$, de modo que la actualización colapsa al paso de signo $\eta\,\mathrm{sign}(\mathbf{g}_t)$ de longitud $\eta\sqrt{2}$ a través del valle. El iterado queda atrapado para siempre en un ciclo de periodo dos de amplitud $\eta/\sqrt{2}$ con pérdida $f = 250\,\eta^2 = 10$ (el ejercicio :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity` verifica esta fórmula en toda la cuadrícula de tamaños de paso). El momentum promedia estos pasos alternos, motivo por el cual las ejecuciones con $\beta_1 = 0.9$ acaban alcanzando la tolerancia deseada. La :numref:`fig_mdl-opt-per-coordinate` ilustra los tres comportamientos en un valle lo bastante suave como para representarlo con claridad.

<!--en:2ce1db85-->
![Comparación en un valle bidimensional ($\kappa=20$; las ejecuciones del texto usan $\kappa=10^3$, cuyas curvas de nivel son demasiado estrechas para dibujarlas) desde el mismo punto inicial. (a) El descenso de gradiente con un único tamaño de paso cercano al límite de estabilidad oscila en la dirección pronunciada mientras avanza muy despacio por la plana. (b) La normalización por coordenadas (Adam con $\beta_1=0$) desplaza ambas coordenadas a la misma velocidad y describe una curva suave hacia el mínimo. (c) Rotar el valle y el punto inicial $45^\circ$ desalinea los ejes de coordenadas respecto de las direcciones de curvatura, lo que hace que el iterado avance lentamente por el fondo del valle ($f=0.19$ tras 40 pasos, frente a $4\times10^{-7}$ en (b)).](../img/mdl-opt-per-coordinate.svg)

<!--en:310c0576-->
**El escalado por coordenadas elimina el mal condicionamiento si y solo si los ejes de coordenadas se alinean con los vectores propios de la curvatura.** El escalado cambia la métrica mediante una matriz diagonal, y ninguna matriz diagonal puede captar la curvatura a lo largo de direcciones que mezclan coordenadas. Una matriz completa construida a partir de productos exteriores $\mathbf{g}_\tau\mathbf{g}_\tau^\top$ rota con el problema y evita este defecto, pero almacenarla e invertirla resulta demasiado costoso para redes neuronales grandes. Los precondicionadores estructurados del final de esta sección abordan esta limitación en matrices de pesos mediante factores compactos que mezclan coordenadas.

<!--en:2a362872-->
### Un contraejemplo convexo para Adam

<!--en:26a8ad8c-->
RMSProp y Adam olvidan los gradientes pasados, mientras que AdaGrad los recuerda indefinidamente. ¿Puede ese olvido hacer irresoluble incluso un problema convexo sencillo? :citet:`Reddi.Kale.Kumar.2019` demostraron que sí, mediante una secuencia periódica unidimensional de pérdidas convexas.

<!--en:7ab5b8c6-->
**Proposición (Adam no tiene por qué converger).** *Sea $C > 2$ y consideremos la optimización en línea sobre $x \in [-1, 1]$ con las pérdidas periódicas*

<!--en:218e7b84-->
*Ejecutemos Adam sin corrección de sesgo, con $\beta_1 = 0$, $\beta_2 = 1/(1 + C^2)$, tamaños de paso $\eta_t = \eta/\sqrt{t}$ tales que $\eta < \sqrt{1 - \beta_2}$ y proyección de cada iterado sobre $[-1, 1]$, partiendo de $x_1 = 1$. Entonces $x_t > 0$ para todo $t$ y $x_{3k+1} = 1$ para todo $k \ge 0$. Cada periodo de tres pasos suma al menos $2C - 4 > 0$ al arrepentimiento, por lo que el arrepentimiento medio nunca tiende a cero.* :cite:`Reddi.Kale.Kumar.2019`

<!--en:0e799958-->
Aquí, la proyección sobre $[-1, 1]$ consiste únicamente en recortar el valor (la :numref:`sec_mdl-constrained-optimization-duality` trata la proyección en general). Como los gradientes de cada periodo de tres pasos suman $C - 2 > 0$, el mejor punto fijo a posteriori es $x^\star = -1$. Sin embargo, Adam regresa a $x = +1$, el peor punto del intervalo, al comienzo de cada periodo. Cada periodo le cuesta a Adam al menos $C - 2$ (incurre en $C$ en el primer paso en $x = 1$, y al menos en $-1$ en cada uno de los otros dos), mientras que $x^\star = -1$ incurre en $-(C - 2)$, lo que produce un incremento del arrepentimiento de al menos $2C - 4$ por periodo. La demostración procede por inducción sobre los periodos; el ejercicio :exref:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand` desarrolla el paso clave, donde $\eta < \sqrt{1 - \beta_2}$ garantiza que el paso descendente permanezca en $(0, 1]$. Este fallo tampoco es un artefacto de fijar $\beta_1 = 0$: el mismo artículo construye, para todo par fijo con $\beta_1 < \sqrt{\beta_2}$, tanto una secuencia convexa en línea como un problema convexo estocástico en los que Adam no converge.

<!--en:cfeb61e0-->
Podemos ver el mecanismo directamente en un solo periodo con $C = 4$ y $\beta_2 = 1/17$, una vez que $v$ se estabiliza en su ciclo periódico estacionario. Tras los gradientes $+4, -1, -1$, la estimación del segundo momento $v$ toma los valores $15.12$, $1.83$ y $1.05$, por lo que $\sqrt{v}$ vale $3.89$, $1.35$ y $1.02$. Los tres desplazamientos resultantes $-\eta g_t/\sqrt{v_t}$ son

<!--en:e2f22645-->
lo que produce una deriva neta de $+0.69\,\eta$ por periodo hacia $+1$. La normalización limita el gradiente grande y poco frecuente $+C$ a un desplazamiento de aproximadamente $\eta$ (apenas mayor que el producido por un gradiente de tamaño $1$), y $v$ olvida el pico de magnitud $C^2$ en dos pasos. En conjunto, los dos gradientes de $-1$ empujan $x$ hacia arriba más de lo que el único gradiente $+C$ lo hace bajar. En cambio, el SGD básico con paso $\eta g_t/C$ avanza $-\eta$, $+0.25\,\eta$ y $+0.25\,\eta$, con un resultado neto de $-0.5\,\eta$ hacia el óptimo. A diferencia de la pérdida mínima debida al ruido del SGD con paso constante (:numref:`sec_mdl-stochastic-gradient-methods`), la deriva en sentido contrario de Adam no desaparece al reducir el tamaño de paso: apunta hacia $+1$ para cualquier tamaño de paso.

<!--en:c89fcc42-->
Para corregir este defecto, :citet:`Reddi.Kale.Kumar.2019` propusieron **AMSGrad**, que sustituye $\mathbf{v}_t$ en el denominador por el máximo acumulado $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$ del promedio sin corregir. El paso efectivo $\eta_t/\sqrt{\tilde{v}_t}$ pasa a ser no creciente, de modo que un gradiente grande nunca se olvida. En este ejemplo periódico, $\tilde{v}$ permanece fijo en $15.12$ en todo momento, lo que cambia los tres desplazamientos a $-1.03\,\eta$, $+0.26\,\eta$ y $+0.26\,\eta$: un neto de $-0.51\,\eta$ hacia el óptimo. Por tanto, Adam debería converger a $+1$, mientras que AMSGrad y SGD convergen a $-1$. La celda siguiente evalúa los tres métodos con el mismo decaimiento $1/\sqrt{t}$ partiendo de $x = 0$, el punto medio del intervalo, de modo que Adam ni siquiera parte del extremo desfavorable.

<!--en:9b327bb1-->
Aquí `alpha` desempeña el papel de $\eta$ en la proposición, y $\eta = 0.5 < \sqrt{16/17}$, por lo que se cumple la hipótesis sobre el tamaño de paso. Incluso desde el punto medio del intervalo, Adam avanza directamente hacia $+1$: a partir de $t \approx 300$ regresa a $+1$ en cada periodo y nunca baja de $0.97$. Mientras tanto, AMSGrad y SGD se acercan de forma constante al óptimo $-1$ y coinciden hasta dos decimales. Este contraejemplo demuestra que Adam carece de una garantía de convergencia convexa general, aunque conviene interpretarlo como un resultado de existencia y no como una predicción de fallo en los problemas habituales de aprendizaje profundo.

<!--en:23148934-->
## Decaimiento desacoplado de pesos

<!--en:b3edf4e9-->
### Decaimiento acoplado y desacoplado

<!--en:724c667f-->
Casi todas las recetas de entrenamiento modernas incluyen decaimiento de pesos,
lo que obliga a todo optimizador adaptativo a tomar una decisión de diseño:
¿debe pasar el término de decaimiento por el precondicionador? En SGD esta
distinción no existe. Añadir una penalización $\ell_2$,
$\tfrac{\lambda}{2}\|\mathbf{w}\|^2$, a la pérdida suma $\lambda \mathbf{w}$ al
gradiente, y la actualización resultante
$\mathbf{w}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{w}_t) = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\, \mathbf{g}_t$
constituye a la vez un paso de gradiente sobre la pérdida y una contracción
uniforme de los pesos (véase la :numref:`sec_adamw`, que usa $\mathbf{x}$ para
los pesos). En Adam, sin embargo, ambos mecanismos divergen. Al introducir el
gradiente penalizado en la :eqref:`eq_mdl-opt-adam` y aislar el término de
decaimiento (con $\beta_1 = 0$ para mayor claridad, de modo que la actualización
es $-\eta\,(\mathbf{g}_t + \lambda\mathbf{w}_t)/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$),
la contracción por paso de la coordenada $i$ pasa a ser

<!--en:de0b11f2-->
En Adam acoplado, el precondicionador divide tanto el gradiente de la pérdida
como el gradiente de la penalización, de modo que la tasa de contracción de una
coordenada es inversamente proporcional a la escala de su gradiente: los pesos
con gradientes grandes apenas decaen, mientras que los pesos con gradientes
pequeños decaen con fuerza. **AdamW** :cite:`Loshchilov.Hutter.2019` desacopla
ambas operaciones para que solo el gradiente de la pérdida pase por el
precondicionador, mientras que el decaimiento de pesos actúa directamente sobre
los parámetros:

<!--en:302a6c6f-->
Ahora todas las coordenadas se contraen por el mismo factor $1 - \eta\lambda$
en cada paso, igual que en SGD, y los promedios de momentos solo siguen al
gradiente de la pérdida.

<!--en:56064a30-->
`torch.optim.Adam(weight_decay=...)` suma $\lambda\mathbf{w}$ al gradiente:
implementa la regla acoplada. `torch.optim.AdamW` implementa la regla
desacoplada de la :eqref:`eq_mdl-opt-adamw-decoupled`.

<!--en:12fe1b77-->
`mx.optimizer.Adam(wd=...)` suma $\lambda\mathbf{w}$ al gradiente: implementa
la regla acoplada. `mx.optimizer.AdamW` aplica el decaimiento de pesos fuera
del precondicionador.

<!--en:dcfaee23-->
En Keras, `weight_decay` es un argumento de todos los optimizadores y se aplica
a los pesos fuera del precondicionador, por lo que tanto
`keras.optimizers.Adam(weight_decay=...)` como `keras.optimizers.AdamW`
implementan la regla desacoplada. La regla acoplada requiere añadir una
penalización $\ell_2$ explícita a la pérdida.

<!--en:b8ef462e-->
`optax.adam` no tiene argumento de decaimiento de pesos; `optax.adamw`
implementa la regla desacoplada. La regla acoplada requiere una penalización
explícita en la pérdida o
`optax.chain(optax.add_decayed_weights(lam), optax.adam(eta))`, que suma
$\lambda\mathbf{w}$ al gradiente antes de que lo reciba Adam.

<!--en:20363763-->
La prueba más clara de la :eqref:`eq_mdl-opt-adamw` es un peso cuyo gradiente
de pérdida es ruido puro de media cero, de modo que el decaimiento de pesos es
la única deriva sistemática. Si el ruido tiene desviación estándar $\sigma$,
entonces $\sqrt{\hat{v}} \approx \sigma$, por lo que cabe esperar que Adam
acoplado contraiga el peso hasta aproximadamente $e^{-\eta\lambda T/\sigma}$
tras $T$ pasos, mientras que AdamW debería contraer todo peso hasta
$(1 - \eta\lambda)^T$ con independencia de $\sigma$. A continuación
inicializamos $10^4$ pesos con escala de ruido $\sigma = 10$ y $10^4$ con
$\sigma = 0.1$ (todos en $w = 1$). Ejecutamos 4000 pasos de cada método con
$\eta = 10^{-3}$ y $\lambda = 0.1$ y comparamos las medias de cada grupo con
estas predicciones.

<!--en:d367a808-->
Un único valor de $\lambda$ asigna a los dos grupos tasas de decaimiento
acoplado de $10^{-5}$ y $10^{-3}$ por paso: una diferencia de cien veces. Los
pesos ruidosos conservan $0.96$ de su magnitud inicial según lo previsto,
mientras que los pesos con poco ruido caen hasta cerca de $0.03$, ligeramente
por encima de la estimación de $0.018$. Esa pequeña desviación tiene una causa
sencilla: cerca de $w = 1$, el gradiente de penalización $\lambda w = 0.1$ en
un peso con poco ruido es comparable a su ruido e infla su propio $\hat{v}$, lo
que frena su decaimiento inicial. Con AdamW, en cambio, ambos grupos terminan
exactamente en $0.67 = (1 - \eta\lambda)^{4000}$. En el caso de AdamW esta
predicción es exacta en esperanza, porque los pasos normalizados de ruido
tienen media cero y el decaimiento multiplicativo es idéntico en cada paso.

<!--en:fffcc2e8-->
### Puntos fijos

<!--en:31a51a35-->
El experimento de ruido puro carece de punto estacionario porque sus gradientes
nunca se estabilizan. Con gradientes exactos, sin embargo, un optimizador puede
detenerse, y en un punto fijo $\lambda$ adquiere un significado
sorprendentemente distinto.

<!--en:a83d47ae-->
**Proposición (puntos fijos del decaimiento acoplado y desacoplado).** *Sea
exacto (sin ruido) el gradiente $\mathbf{g}(\mathbf{w}) = \nabla\ell(\mathbf{w})$
de una pérdida $\ell$, sea $\epsilon > 0$, y llamemos a $\mathbf{w}$ punto fijo
de una actualización si esta se anula allí una vez estabilizadas las
estimaciones de los momentos. (a) Adam sobre
$\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ tiene un punto fijo en $\mathbf{w}$
si y solo si $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$, el
mismo punto estacionario que SGD sobre la pérdida penalizada. (b) AdamW tiene
un punto fijo en $\mathbf{w}$ si y solo si, para toda coordenada $i$,*

<!--en:b4d018d0-->
*Por tanto, todo punto fijo de AdamW se sitúa estrictamente en el interior de
la caja $|w_i| < 1/\lambda$, y cuando $\epsilon \to 0$ la condición se reduce a
una dicotomía: o bien $g_i = 0$, o bien $|w_i| = 1/\lambda$ con $w_i$ de signo
opuesto a $g_i$.*

<!--en:0dbecf85-->
**Demostración.** En un punto fijo, el vector $\mathbf{u}$ que entra en los
promedios de momentos es constante, de modo que
$\hat{\mathbf{m}}_t \to \mathbf{u}$ y $\hat{\mathbf{v}}_t \to \mathbf{u}^2$.
(a) En Adam acoplado, $\mathbf{u} = \mathbf{g} + \lambda\mathbf{w}$, y la
actualización de la coordenada $i$ tiende a $-\eta\, u_i/(|u_i| + \epsilon)$,
que se anula si y solo si $u_i = 0$. (b) En AdamW, $\mathbf{u} = \mathbf{g}$,
por lo que la actualización de la coordenada $i$ tiende a
$-\eta\lambda w_i - \eta\, g_i/(|g_i| + \epsilon)$; al igualarla a cero y
multiplicar por $(|g_i| + \epsilon)/\eta$ se obtiene la
:eqref:`eq_mdl-opt-adamw-fixed-point`. Al tomar valores absolutos resulta
$|w_i| = |g_i|/\bigl(\lambda(|g_i| + \epsilon)\bigr) < 1/\lambda$. Al hacer
$\epsilon \to 0$, la condición se convierte en $\lambda w_i |g_i| = -g_i$, que
se cumple exactamente cuando $g_i = 0$ o $\lambda w_i = -\mathrm{sign}(g_i)$.
$\blacksquare$

<!--en:05dcd101-->
Esta proposición caracteriza los puntos fijos; no afirma que exista uno ni que
las iteraciones converjan a él. La dicotomía tampoco es una mera curiosidad en
el límite: como $1 - \lambda|w_i| = \epsilon/(|g_i| + \epsilon)$, para
$\epsilon = 10^{-8}$ toda coordenada se halla a una fracción $\epsilon/|g_i|$
de la frontera de la caja o bien tiene un gradiente de orden $\epsilon$.

<!--en:f4d7c4be-->
Un ejemplo unidimensional ilustra con claridad este contraste. Consideremos
$\ell(w) = \tfrac12 (w - 3)^2$, cuyo minimizador sin restricciones es $w = 3$.
Con $\lambda = \tfrac14$, Adam acoplado se detiene en el minimizador penalizado
$3/(1 + \lambda) = 2.4$, mientras que AdamW se detiene en $3.0$: la caja
$|w| \le 4$ no se activa, por lo que el decaimiento desacoplado deja intacto el
minimizador. Con $\lambda = 1$, Adam acoplado se detiene en $1.5$, mientras que
AdamW queda fijado en $1.0$, justo en la frontera de la caja.

<!--en:097017df-->
Las dos interpretaciones de $\lambda$ son, por tanto, completamente distintas.
En el régimen de entrenamiento dominado por el ruido, AdamW aplica una
contracción uniforme por paso en todas las coordenadas, mientras que Adam
acoplado la distorsiona según la escala del gradiente. En los puntos fijos con
gradientes exactos, los papeles se invierten: Adam acoplado conserva la
solución de máximo a posteriori (MAP) de una distribución a priori gaussiana
sobre los pesos (:numref:`sec_mdl-maximum_likelihood`), mientras que AdamW
convierte $\lambda$ en el radio $1/\lambda$ de una caja de restricción
$\ell_\infty$ :cite:`Xie.Li.2024`. El ejercicio
:exref:`ex_mdl-adaptive-stochastic-methods-adamw-linf` conecta directamente esta
caja con la optimización con restricciones.

<!--en:8ba51c39-->
## Calentamiento

<!--en:662df56c-->
En el paso $t = 1$, los momentos con corrección de sesgo de Adam son $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ y $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, por lo que la actualización es $\eta\,\mathrm{sign}(\mathbf{g}_1)$, es decir, un paso de tamaño completo $\eta$ en cada coordenada. Una coordenada cuyo gradiente es $10^{-6}$ se desplaza tanto como una cuyo gradiente es $10^3$, a partir de un solo minilote. El **calentamiento** (en inglés, warmup) incrementa progresivamente el tamaño de paso desde un valor cercano a cero durante los primeros pasos del entrenamiento :cite:`Goyal.Dollar.Girshick.ea.2017`, para mantener pequeñas estas actualizaciones iniciales. Resulta tentador atribuir esta inestabilidad temprana al precondicionador $\hat{\mathbf{v}}_t$, que en $t = 1$ se apoya en una sola muestra. Un experimento sencillo muestra que interviene otro factor.

<!--en:91368d6f-->
¿Es en realidad demasiado grande un paso de tamaño $\eta$? No para una coordenada con un gradiente coherente, cuyo paso en régimen estacionario también es $\eta$. Sin embargo, para una coordenada cuyo gradiente es ruido puro, supone un desplazamiento inútil. Para medir la magnitud de ese desplazamiento, extraemos $2 \times 10^4$ coordenadas de gradiente independientes de $\mathcal{N}(0, 1)$ en cada paso, ejecutamos Adam con su configuración predeterminada y registramos la media cuadrática de la actualización en unidades de $\eta$. Comparamos cuatro curvas: Adam estándar; Adam con $\hat{\mathbf{v}}_t$ sustituido por la varianza exacta $\sigma^2 = 1$ (lo que elimina por completo el error de estimación del precondicionador); Adam sin ninguna de las dos correcciones de sesgo; y Adam multiplicado por un calentamiento lineal durante los primeros $20$ pasos.

<!--en:8f93d401-->
Adam estándar parte de una media cuadrática de la actualización de $1.00\,\eta$, desciende a $0.33\,\eta$ en $t = 10$ y se estabiliza en unos cincuenta pasos en $\sqrt{(1 - \beta_1)/(1 + \beta_1)}\,\eta = 0.23\,\eta$, que es el tamaño en régimen estacionario de una media móvil exponencial de ruido independiente de varianza unitaria. En una coordenada de ruido puro, los pasos iniciales de Adam son, por tanto, aproximadamente cuatro veces mayores que su tamaño en régimen estacionario, y este transitorio dura unos diez pasos.

<!--en:1f64076c-->
¿Tiene la culpa el precondicionador ruidoso? La segunda curva indica que no. Sustituir $\hat{\mathbf{v}}_t$ por la varianza exacta deja la media cuadrática de la actualización prácticamente inalterada, con una diferencia inferior a $0.01$ en cada paso (el ruido de muestreo de $2 \times 10^4$ coordenadas). El aumento por un factor de cuatro proviene del promedio de *momentum*, que necesita aproximadamente $1/(1 - \beta_1) = 10$ pasos para promediar el ruido independiente. Lo que el precondicionador hace en realidad en $t = 1$ es igualar coordenadas de distintas escalas, un efecto oculto cuando todas las coordenadas comparten $\sigma = 1$.

<!--en:0a3d43a1-->
La corrección de sesgo influye mucho más. Sin ella, la actualización inicial salta a $3.16\,\eta$ (en consonancia con el factor $(1 - \beta_1)/\sqrt{1 - \beta_2}$ de la :numref:`fig_mdl-opt-bias-correction`) y el transitorio se alarga de diez pasos a cientos: la actualización sigue rondando $0.75\,\eta$ en $t = 100$ y $0.29\,\eta$ en $t = 1000$, porque $\mathbf{v}_t$ sin corregir se llena en la escala temporal lenta $1/(1 - \beta_2) = 1000$. Un optimizador sin corrección necesitaría un calentamiento de mil pasos solo para compensar su inicialización a cero. Con la corrección de sesgo activada, una rampa lineal de apenas $20$ pasos controla el excedente restante y mantiene la curva de calentamiento por debajo de $0.26\,\eta$ en todo momento.

<!--en:03533d22-->
Esto explica los calentamientos de decenas de pasos, pero no los de miles de pasos que suelen emplearse en el entrenamiento a gran escala. Los calentamientos más largos responden a un segundo mecanismo ausente en este modelo de ruido: la curvatura. Un tamaño de paso solo es estable por debajo del techo $2/\lambda_{\max}$ impuesto por la dirección de mayor curvatura (:numref:`subsec_mdl-quadratic-model`). Justo después de la inicialización aleatoria, esa curvatura puede ser inusualmente grande y cambiar con rapidez, de modo que un tamaño de paso seguro más adelante en el entrenamiento puede resultar inestable al principio. La :numref:`subsec_scheduler-warmup` retoma ambos mecanismos en una red neuronal real y mide directamente los tamaños de paso iniciales.

<!--en:88072fff-->
## Precondicionadores estructurados

<!--en:60b912af-->
### Factores de Kronecker

<!--en:ddb91a09-->
El valle rotado derrotó a todos los precondicionadores diagonales. Todos los métodos de esta sección comparten la forma precondicionada $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \mathbf{P}_t^{-1} \mathbf{g}_t$ con una matriz definida positiva $\mathbf{P}_t$: el descenso de gradiente usa $\mathbf{P} = \mathbf{I}$, el método de Newton usa la hessiana $\nabla^2 f$ y Adam usa una matriz diagonal estimada a partir de gradientes pasados. Una matriz de curvatura completa capta la pendiente en cualquier dirección, esté o no alineada con los ejes, pero resulta demasiado grande para almacenarla. Una sola matriz de pesos de $4096 \times 4096$ ya tiene $1.7 \times 10^7$ parámetros; su matriz de curvatura completa contendría $2.8 \times 10^{14}$ elementos, lo que requeriría aproximadamente dos petabytes en precisión doble.

<!--en:5459c0b2-->
Lo que hace posible un término medio es que los parámetros de una red neuronal se organizan en matrices. Consideremos una capa lineal $\mathbf{y} = \mathbf{W}\mathbf{a}$ con matriz de pesos $\mathbf{W} \in \mathbb{R}^{m \times n}$, entrada $\mathbf{a} \in \mathbb{R}^n$ y gradiente de salida $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$. El gradiente respecto a $\mathbf{W}$ es el producto exterior de rango uno $\boldsymbol{\delta}\mathbf{a}^\top$. Si denotamos por $\mathrm{vec}(\mathbf{V})$ el vector obtenido al apilar las columnas de una matriz $\mathbf{V}$, tenemos $\mathrm{vec}(\boldsymbol{\delta}\mathbf{a}^\top) = \mathbf{a} \otimes \boldsymbol{\delta}$, donde el **producto de Kronecker** $\mathbf{B} \otimes \mathbf{D}$ es la matriz por bloques cuyo bloque $(i, j)$ es $b_{ij}\mathbf{D}$.

<!--en:142468bc-->
La curvatura por producto exterior de esta capa —el bloque de la matriz de información de Fisher $\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$ (que estudiaremos en la :numref:`sec_mdl-maximum_likelihood`) correspondiente a $\mathbf{W}$— es, por tanto, $\mathbb{E}\bigl[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)\bigr]$. **K-FAC** :cite:`Martens.Grosse.2015` aproxima esta esperanza mediante el producto de Kronecker $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$, donde $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top]$ es de $n \times n$ y $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top]$ es de $m \times m$. Esta factorización sería exacta si las entradas y los gradientes de salida fueran estadísticamente independientes; nadie espera que eso se cumpla en una red entrenada, pero la aproximación se adopta porque se puede invertir a bajo costo.

<!--en:886d89a0-->
En concreto, la inversa de un producto de Kronecker actúa directamente sobre la matriz de gradientes sin apilar. Para factores simétricos invertibles,

<!--en:bdd447e3-->
Para verificar esta identidad, escribimos la columna $j$ del producto $\mathbf{D}\mathbf{V}\mathbf{B}$ como $\sum_k b_{kj}\, \mathbf{D}\mathbf{v}_k$, donde $\mathbf{v}_k$ es la columna $k$ de $\mathbf{V}$. Al apilar estas columnas se obtiene el producto por bloques $(\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$, por lo que $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$. Si usamos $(\mathbf{B} \otimes \mathbf{D})^{-1} = \mathbf{B}^{-1} \otimes \mathbf{D}^{-1}$ junto con la simetría de los factores y tomamos $\mathbf{B} = \mathbf{S}_{\mathrm{in}}^{-1}$ y $\mathbf{D} = \mathbf{S}_{\mathrm{out}}^{-1}$, obtenemos la :eqref:`eq_mdl-opt-kronecker`. De este modo, una matriz de curvatura con $(mn)^2$ elementos se invierte y se aplica mediante dos inversas modestas de tamaños $n$ y $m$. La celda siguiente compara el almacenamiento y el número de operaciones para la capa de $4096 \times 4096$.

<!--en:65faa8c8-->
La factorización reduce el almacenamiento de $2.8 \times 10^{14}$ elementos a $3.4 \times 10^7$, y reduce el costo de inversión de $4.7 \times 10^{21}$ operaciones a aproximadamente $1.4 \times 10^{11}$.

<!--en:fa8c223c-->
### K-FAC, Shampoo y Muon

<!--en:39747b8b-->
La identidad de Kronecker deja abiertas dos decisiones: qué matrices factorizar y qué exponente aplicarles. Los optimizadores estructurados modernos comparten la forma de precondicionamiento bilateral $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-a}$ aplicada a la matriz de gradientes $\mathbf{G}$ de una capa (en negrita, para distinguirla de la cota escalar del gradiente $G$ del análisis de arrepentimiento). En conjunto, forman una progresión natural desde el escalado diagonal de Adam hasta la normalización a escala matricial.

<!--en:0d6c4c71-->
K-FAC construye sus factores a partir de los segundos momentos de las entradas de la capa y los gradientes de salida con exponente $a = 1$. Así aproxima el precondicionamiento con la matriz de información de Fisher, esto es, el **gradiente natural** :cite:`Amari.1998`, que corresponde a la interpretación métrica de AdaGrad cuando se usa la matriz de Fisher como métrica. Para la entropía cruzada con softmax y la pérdida cuadrática, la matriz de Fisher (con etiquetas muestreadas del modelo) coincide con la matriz de Gauss-Newton, una aproximación semidefinida positiva a la hessiana que omite el término con las segundas derivadas de la red. Para estas pérdidas, K-FAC aproxima, por tanto, la curvatura real.

<!--en:0cf51a1e-->
**Shampoo** :cite:`Gupta.Koren.Singer.2018`, en cambio, construye sus factores izquierdo y derecho directamente a partir de matrices de gradientes acumuladas al estilo de AdaGrad, mediante $\mathbf{P}_{\mathrm{l}} = \sum_t \mathbf{G}_t\mathbf{G}_t^\top$ y $\mathbf{P}_{\mathrm{r}} = \sum_t \mathbf{G}_t^\top\mathbf{G}_t$ con $a = \tfrac14$. **Muon** :cite:`Jordan.Jin.Boza.ea.2024` puede verse como un Shampoo sin memoria: si se usa solo la matriz actual $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (que suponemos cuadrada e invertible),

<!--en:5f530062-->
que es el factor polar de $\mathbf{G}$. Conserva los vectores singulares de $\mathbf{G}$ y fija todos los valores singulares en uno. Mientras Adam iguala las coordenadas de la actualización, Muon iguala sus direcciones singulares; además, a diferencia de la normalización por coordenada, esta aplicación conmuta con las rotaciones ortogonales de filas y columnas (ejercicio :exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d). Muon como optimizador práctico, que aplica esta ortogonalización a la matriz de momentum, se estudia en el texto principal (:numref:`sec_muon`), mientras que la iteración de Newton-Schulz que calcula el factor polar únicamente mediante multiplicaciones de matrices se analiza en la :numref:`subsec_mdl-orthogonalized-updates`.

<!--en:3bb1f9b7-->
Ninguno de estos tres métodos reproduce el método de Newton completo. Muon no almacena matrices de segundo momento y solo requiere unos pocos productos matriciales por paso, mientras que K-FAC y Shampoo invierten o calculan raíces matriciales de sus dos factores, y por lo general amortizan ese costo a lo largo de varios pasos. Además, todos los resultados positivos de esta sección suponen que la curvatura se alinea con los ejes de coordenadas o con la estructura de Kronecker de las capas individuales. Dado que la curvatura real de una red neuronal profunda no es diagonal ni fija, explicar por qué estos métodos adaptativos rinden tan bien en la práctica sigue siendo una cuestión abierta y activa.

<!--en:30ac03ff-->
## Resumen

<!--en:ab35c525-->
Dividir la actualización de cada coordenada por la media cuadrática de sus
gradientes pasados —el hilo conductor que une a AdaGrad, RMSProp y Adam—
elimina el número de condición siempre que la curvatura se alinee con los
ejes de coordenadas. Con $\epsilon = 0$, los iterados de Adam son
estrictamente invariantes ante el cambio de escala por coordenada, de modo
que el cambio de escala por sí solo supera en un orden de magnitud al método
de la bola pesada con ajuste óptimo en un valle alineado. Sin embargo, si se
rota el valle $45^\circ$, esa ventaja desaparece: el cambio de escala por sí
solo nunca converge, y Adam con momentum requiere aproximadamente el doble de
pasos que el método de la bola pesada.

<!--en:ca71d1bd-->
Olvidar los gradientes pasados introduce sutilezas adicionales. En una
secuencia periódica de pérdidas convexas, la corta memoria del segundo
momento en Adam puede llevarlo al peor punto del dominio, un fallo que
corrige el máximo acumulado de AMSGrad. Con decaimiento de pesos, pasar una
penalización $\ell_2$ a través de Adam escala la contracción de cada
coordenada de forma inversamente proporcional al tamaño de su gradiente, al
tiempo que conserva el punto fijo MAP. AdamW desacopla el decaimiento para
que todas las coordenadas se contraigan de manera uniforme en cada paso y
convierte $\lambda$ en el radio $1/\lambda$ de una caja $\ell_\infty$ en los
puntos fijos con gradiente exacto.

<!--en:9896e968-->
Por último, las actualizaciones iniciales de Adam en coordenadas de ruido
puro son aproximadamente cuatro veces mayores que su tamaño en régimen
estacionario debido al promedio de momentum y no al precondicionador, y
omitir la corrección de sesgo las amplifica aún más durante cientos de pasos;
en la práctica, los calentamientos más largos responden en cambio a la
curvatura inicial. Más allá del cambio de escala diagonal, los
precondicionadores con factorización de Kronecker, como K-FAC, Shampoo y
Muon, capturan la estructura entre coordenadas dentro de las matrices de
pesos mediante dos factores compactos, y Muon iguala las direcciones
singulares de la actualización de una capa.

<!--en:2294243a-->
## Ejercicios

<!--en:915d4364-->
1. **AdaGrad desde el punto de vista métrico.** En el ejercicio
   :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b de la
   :numref:`sec_mdl-gradient-based-optimization` se demostró que la dirección
   de descenso más pronunciado bajo la norma
   $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P} \mathbf{d}}$
   es proporcional a $-\mathbf{P}^{-1}\nabla f$.
    1. Fije $\mathbf{P}_t = \mathrm{diag}\bigl(\sqrt{\mathbf{s}_t}\bigr) + \epsilon \mathbf{I}$
       con $\mathbf{s}_t = \sum_{\tau \le t} \mathbf{g}_\tau^2$ y recupere
       la :eqref:`eq_mdl-opt-adagrad`.
    1. Sustituya el objetivo $f$ por $cf$ para una constante $c > 0$ y fije
       $\epsilon = 0$. ¿Cómo cambia la actualización de AdaGrad? ¿Cómo
       cambiaría si $\mathbf{P}_t$ se construyera a partir de $\mathbf{s}_t$
       en lugar de $\sqrt{\mathbf{s}_t}$? Compare ambos casos con el descenso
       de gradiente y con el método de Newton.
    1. Suponga que los gradientes de una coordenada son i.i.d. con
       $\mathbb{E}[g_{t,i}^2] = \sigma^2$. ¿Con qué rapidez decae en $t$ el
       paso efectivo de esa coordenada en cada una de las dos opciones, y
       cómo depende de $\sigma$?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`

<!--en:ddefe05e-->
1. **Gradientes concentrados y la cota de AdaGrad.** Salvo factores
   constantes, el descenso de gradiente proyectado en línea con un paso
   global ajustado tiene arrepentimiento $D_2 G \sqrt{T}$ en un conjunto
   convexo de diámetro euclidiano $D_2$ cuando $\|\mathbf{g}_t\| \le G$
   (ejercicio :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`).
   AdaGrad diagonal tiene arrepentimiento
   $D_\infty \sum_{i=1}^{d} \sqrt{\sum_{t=1}^{T} g_{t,i}^2}$, donde
   $D_\infty$ es el diámetro del conjunto en la norma $\ell_\infty$
   :cite:`Duchi.Hazan.Singer.2011`. Tome la caja $[-1, 1]^d$ y gradientes
   one-hot: en cada paso una coordenada $i$, elegida de forma independiente
   con probabilidad $p_i$, recibe el gradiente $+1$ o $-1$, y todas las
   demás coordenadas reciben $0$.
    1. Calcule ambas cotas. Para AdaGrad, acote la esperanza de cada raíz
       cuadrada mediante la desigualdad de Jensen y demuestre que el cociente
       entre la cota de AdaGrad y la del descenso de gradiente es como máximo
       $\sum_i \sqrt{p_i}/\sqrt{d}$.
    1. Evalúe el cociente para $p_i$ uniforme y para frecuencias de Zipf
       $p_i \propto i^{-\alpha}$ con $d = 10^4$ y $\alpha \in \{1, 2, 3\}$.
    1. Las frecuencias de las palabras en texto natural siguen la ley de Zipf
       con $\alpha \approx 1$, donde el cociente es aproximadamente $0.63$.
       ¿Qué parte del factor $\sqrt{d}$ de la
       :numref:`subsec_mdl-per-coordinate` obtiene un modelo de bolsa de
       palabras? ¿Qué distribución de la masa de gradiente lo obtendría por
       completo?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`

<!--en:d7f40a1b-->
1. **El ejemplo de Reddi a mano.** Tome $C = 4$, $\beta_1 = 0$, el valor
   $\beta_2 = 1/(1 + C^2) = 1/17$ de la proposición y sin corrección de
   sesgo, como en `online`.
    1. Suponga un paso fijo $\eta$, un iterado en el interior de $[-1, 1]$ y
       que $v_t$ ya ha alcanzado su patrón periódico. Denote por $v_a$ el
       valor de $v$ tras el paso $+C$, resuelva en forma cerrada la
       recursión de tres pasos para $v_a$ y deduzca los valores periódicos
       $15.12$, $1.83$ y $1.05$, así como los tres desplazamientos del texto.
       Calcule los tres pasos $\eta g_t/C$ de SGD. ¿Qué pasos amplifica Adam
       en comparación con SGD y por qué?
    1. AMSGrad sustituye $v_t$ por
       $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$. Demuestre que su paso
       efectivo $\eta_t/\sqrt{\tilde{v}_t}$ es no creciente en $t$ siempre
       que $\eta_t$ lo sea. Calcule sus tres desplazamientos en el régimen
       periódico y demuestre que el desplazamiento neto es $-0.51\,\eta$.
    1. La proposición requiere $\eta < \sqrt{1 - \beta_2}$ para los pasos
       $\eta_t = \eta/\sqrt{t}$. Muestre dónde se utiliza esta condición: al
       comenzar un periodo en $x = 1$, utilice $v \ge (1-\beta_2)C^2$ tras el
       gradiente $+C$ para demostrar que el primer paso del periodo cae en
       $(0, 1)$, de modo que la proyección no actúa sobre él.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand`

<!--en:2e9f42d0-->
1. **Arrepentimiento del descenso de gradiente en línea.** ● El descenso de
   gradiente proyectado en línea aplica
   $\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}(\mathbf{x}_t - \eta_t \mathbf{g}_t)$
   con $\mathbf{g}_t = \nabla f_t(\mathbf{x}_t)$, donde $\Pi_{\mathcal{C}}$
   es la proyección euclidiana sobre un conjunto convexo cerrado
   $\mathcal{C}$ de diámetro $D$, $\|\mathbf{g}_t\| \le G$ y los pasos
   $\eta_t$ son no crecientes :cite:`Zinkevich.2003`.
    1. Demuestre que el arrepentimiento satisface

       $$\sum_{t=1}^{T} f_t(\mathbf{x}_t) - \min_{\mathbf{x} \in \mathcal{C}} \sum_{t=1}^{T} f_t(\mathbf{x}) \;\le\; \frac{D^2}{2\eta_T} + \frac{G^2}{2} \sum_{t=1}^{T} \eta_t.$$

       Parta de $f_t(\mathbf{x}_t) - f_t(\mathbf{x}) \le \mathbf{g}_t^\top(\mathbf{x}_t - \mathbf{x})$
       y utilice que la proyección no aumenta las distancias a los puntos de
       $\mathcal{C}$.
    1. Demuestre que $\eta_t = D/(G\sqrt{t})$ produce un arrepentimiento de
       como máximo $\tfrac32 DG\sqrt{T}$, y que para $\eta_t = c/t$ la cota
       crece linealmente en $T$ para todo $c > 0$.
    1. Combine estas dos cotas con las tasas de decaimiento del ejercicio
       :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`c para
       explicar por qué AdaGrad divide por $\sqrt{\mathbf{s}_t}$ en lugar de
       por $\mathbf{s}_t$.
   :exlabel:`ex_mdl-adaptive-stochastic-methods-regret-ogd`

<!--en:235dcc95-->
1. [code] **Sensibilidad a la rotación.** ● Utilice `rotated`, `run` y las
   funciones generadoras de actualizaciones de la celda
   `#adaptive-stochastic-methods-adam-vs-gd`.
    1. Demuestre que los iterados del descenso de gradiente y del método de
       la bola pesada sobre $\mathbf{A}_\theta$ desde
       $\mathbf{R}_\theta(1, 1)^\top$ equivalen a multiplicar por
       $\mathbf{R}_\theta$ sus iterados en el valle alineado, de modo que sus
       recuentos de pasos no dependen de $\theta$.
    1. Para $\beta_1 = 0$ con $\theta = \pi/4$, imprima $f$ tras $40{,}000$
       pasos en cada $\eta$ de la cuadrícula de la tabla y compárelo con el
       valor $250\,\eta^2$ del texto. ¿Qué componente de Adam aporta lo que
       conserva de su ventaja sobre el descenso de gradiente?
    1. Imprima los pasos efectivos por coordenada de Adam en
       $\theta = \pi/16$. ¿Por qué incluso esta pequeña rotación elimina la
       mayor parte de la razón de tamaños de paso que Adam construye en el
       valle alineado?
    1. El ejercicio
       :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` de la
       :numref:`sec_mdl-gradient-based-optimization` identifica
       $-\mathrm{sign}(\mathbf{g})$ como la dirección de descenso más
       pronunciado bajo la norma $\ell_\infty$ y $-\mathbf{U}\mathbf{V}^\top$
       como la dirección de descenso más pronunciado bajo la norma espectral,
       donde $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$.
       Demuestre que Adam con $\beta_1 = \beta_2 = 0$ y $\epsilon = 0$ avanza
       en la dirección de $-\mathrm{sign}(\mathbf{g}_t)$. A continuación,
       sean $\mathbf{Q}_1$ y $\mathbf{Q}_2$ ortogonales; demuestre que la
       aplicación $\mathbf{G} \mapsto \mathbf{U}\mathbf{V}^\top$ conmuta con
       $\mathbf{G} \mapsto \mathbf{Q}_1 \mathbf{G} \mathbf{Q}_2$ y dé un
       ejemplo de $2 \times 2$ en el que la aplicación signo no lo hace. ¿Qué
       sugiere esto sobre la sensibilidad a la rotación de Muon en
       comparación con Adam?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`

<!--en:990611fd-->
1. [extended] **La restricción $\ell_\infty$ implícita de AdamW.** ●● La
   proposición de la :numref:`subsec_mdl-decoupled-weight-decay` mostró que
   los puntos fijos de AdamW se encuentran en la caja $|w_i| < 1/\lambda$ y,
   cuando $\epsilon \to 0$, en su frontera allí donde el gradiente no se
   anula. :citet:`Xie.Li.2024` demuestran que si AdamW de lote completo con
   $\beta_1 \le \beta_2$ y una programación de pasos no creciente de suma
   divergente converge, su límite es un punto KKT de
   $\min_{\mathbf{w}} \ell(\mathbf{w})$ sujeto a
   $\|\mathbf{w}\|_\infty \le 1/\lambda$.
    1. Un vector factible $\mathbf{w}$ es un punto KKT de este problema (la
       :numref:`sec_mdl-constrained-optimization-duality` deduce las
       condiciones en general) cuando cada coordenada satisface
       $\partial_i \ell(\mathbf{w}) = 0$ si $|w_i| < 1/\lambda$ y
       $w_i\, \partial_i \ell(\mathbf{w}) \le 0$ si $|w_i| = 1/\lambda$.
       Demuestre que en un punto así ninguna dirección factible disminuye
       $\ell$ a primer orden.
    1. Fije $\epsilon = 0$, el caso del teorema, en la condición de AdamW de
       la :eqref:`eq_mdl-opt-adamw-fixed-point`. Demuestre que toda
       coordenada con $\partial_i \ell \ne 0$ satisface las condiciones KKT.
       ¿Por qué esta condición por sí sola no demuestra $|w_i| \le 1/\lambda$
       para una coordenada cuyo gradiente se anula?
    1. Genere datos de regresión logística linealmente separables con
       $n = 100$, $d = 5$, características con distribución normal estándar y
       etiquetas
       $y_i = \mathrm{sign}(\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}})$,
       de modo que la pérdida sin regularización no tenga un minimizador
       finito. Ejecute AdamW de lote completo con $\epsilon = 10^{-16}$
       durante $5 \times 10^4$ pasos, en los que $\eta$ decae de $10^{-2}$ a
       $0$ mediante una programación cosenoidal, para
       $\lambda \in \{0.05, 0.1, 0.2\}$. Compare el resultado con la solución
       del problema con restricción de caja calculada mediante descenso de
       gradiente proyectado —que aquí recorta cada coordenada a
       $[-1/\lambda, 1/\lambda]$ tras cada paso de gradiente— y con Adam
       sobre $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Repita las ejecuciones de AdamW con gradientes de minilote de tamaño
       $10$ y $50$. ¿Dónde termina el iterado respecto a la caja y por qué?
    1. ¿Qué controla $\lambda$ en AdamW según estos resultados, y en qué se
       diferencia de la interpretación de $\lambda$ como distribución a
       priori gaussiana de la :numref:`sec_mdl-maximum_likelihood`?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adamw-linf`

<!--en:a60e1f77-->
1. **La identidad de Kronecker y su costo.** Utilice el apilamiento por
   columnas para $\mathrm{vec}$.
    1. Demuestre
       $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$
       al escribir explícitamente la columna $j$ del producto, y demuestre
       $(\mathbf{B} \otimes \mathbf{D})(\mathbf{B}' \otimes \mathbf{D}') = (\mathbf{B}\mathbf{B}') \otimes (\mathbf{D}\mathbf{D}')$.
    1. Deduzca la :eqref:`eq_mdl-opt-kronecker` para factores simétricos
       invertibles. ¿Qué fórmula la sustituye para factores no simétricos y
       cuál para el apilamiento por filas?
    1. Para una capa de $m \times n$, cuente las operaciones necesarias para
       invertir la matriz completa de $mn \times mn$ y aplicarla, frente a
       invertir los dos factores y aplicarlos mediante la
       :eqref:`eq_mdl-opt-kronecker` ($O(m^3 + n^3 + mn(m + n))$). Evalúe
       ambos recuentos en $m = n = 4096$ y en $m = 4096$, $n = 16384$.
    1. Para un único gradiente $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$,
       fije $\mathbf{P}_{\mathrm{l}} = \mathbf{G}\mathbf{G}^\top$ y
       $\mathbf{P}_{\mathrm{r}} = \mathbf{G}^\top\mathbf{G}$. Demuestre que
       el paso de Shampoo $\mathbf{P}_{\mathrm{l}}^{-1/4}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-1/4}$
       es igual a $\mathbf{U}\mathbf{V}^\top$. ¿Qué debe significar la raíz
       cuarta inversa cuando $\mathbf{G}$ no es cuadrada, y qué vectores
       singulares conserva el resultado?

<!--en:f53f2a34-->
[Discusiones](https://d2l.discourse.group/t/36829)

<!--en:b694fbe2-->
Métodos adaptativos<br>**AdaGrad · RMSProp · Adam y corrección de sesgo · invariancia de escala · sensibilidad a rotaciones · AdamW · calentamiento · K-FAC y Muon**

<!--en:9654e43b-->
::: {.slide title="Por qué una tasa de aprendizaje global frena a las redes"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:25d8c212-->
Las redes neuronales modernas tienen entre $10^7$ y $10^{11}$ parámetros cuyas curvaturas difieren en órdenes de magnitud entre capas y coordenadas. En $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ desde $(1, 1)$ hasta $f(\mathbf{x}) < 10^{-8}$:

<!--en:250c7aad-->
- **GD con paso único óptimo ($\eta = 2/1001$):** $6{,}160$ pasos.

<!--en:c790cd3d-->
- **Momentum de bola pesada ajustado:** $296$ pasos.

<!--en:2382bcd5-->
- **Cambio de escala RMS por coordenada (alineado):** **$22$ pasos**, y aumentar $\kappa$ de $10^3$ a $10^5$ añade solo $6$ pasos.

<!--en:dfb2be84-->
- **Rotado $45^\circ$:** El cambio de escala por sí solo **nunca** alcanza $10^{-8}$.

<!--en:1b295193-->
::: {.slide title="Precondicionamiento diagonal ideal frente a aproximaciones por gradiente"}

<!--en:a292733c-->
[Cambio de escala por coordenada]{.kicker}

<!--en:c764f46d-->
En un cuenco diagonal $f(\mathbf{x}) = \tfrac12\sum_i h_i x_i^2$, cada coordenada se actualiza mediante $x_{t+1,i} = (1 - \eta_i h_i)x_{t,i}$:

<!--en:65f5dfc6-->
- **Ideal de Newton diagonal:** Elegir $\eta_i = 1/h_i$ alcanza cero en 1 paso y elimina $\kappa = h_{\max}/h_{\min}$.

<!--en:19092a99-->
- **Curvaturas desconocidas y ruidosas:** En aprendizaje profundo, $h_i$ se desconoce y queda enmascarada por el ruido de minilote.

<!--en:090e1d6e-->
- **Aproximación con la RMS del gradiente:** Como $|g_i| = h_i|x_i|$, dividir cada paso por una media cuadrática (RMS) móvil de gradientes pasados $\sqrt{v_{t,i}}$ asigna automáticamente pasos menores a los ejes más pronunciados.

<!--en:b1927b21-->
::: {.slide title="AdaGrad: normalización acumulada por coordenada"}

<!--en:260a9800-->
[AdaGrad]{.kicker}

<!--en:25a4f19e-->
**AdaGrad** acumula elemento a elemento la suma de gradientes al cuadrado $\mathbf{s}_t$ y divide cada paso por $\sqrt{s_{t,i}}$:

<!--en:a57928d1-->
- **Características raras frente a frecuentes:** Tras $10^4$ pasos, una característica frecuente ($g_{t,1} = \pm 1$) recibe un paso $\eta/100$, mientras que el embedding de un token poco frecuente que aparece una vez recibe un paso completo $\eta$.

<!--en:46b4d4ab-->
- **Métrica diagonal:** Descenso más pronunciado bajo $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$.

<!--en:fa9992cb-->
::: {.slide title="Arrepentimiento convexo en línea y decaimiento integrado de AdaGrad"}

<!--en:260a9800-2-->
[AdaGrad]{.kicker}

<!--en:20310b10-->
AdaGrad se diseñó para la **optimización convexa en línea**, con el objetivo de minimizar el arrepentimiento acumulado $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$:

<!--en:b5ac5605-->
- **Cota de arrepentimiento adaptativa por coordenada:** En una caja de diámetro $\ell_\infty$ igual a $D_\infty$ ($D_2 = \sqrt{d}\,D_\infty$), el descenso de gradiente en línea alcanza un arrepentimiento $O(D_2 G\sqrt{T})$, mientras que AdaGrad alcanza:
  $$\text{Regret}_T(\text{AdaGrad}) = O\!\left(D_\infty \sum_{i=1}^d \sqrt{\sum_{t=1}^T g_{t,i}^2}\right)$$
  Cuando la masa del gradiente se concentra en un pequeño subconjunto de coordenadas (p. ej., frecuencias de palabras de Zipf), la cota de AdaGrad es hasta $\sqrt{d}$ veces menor.

<!--en:97e879f1-->
- **Por qué AdaGrad se estanca en redes profundas:** Bajo ruido de minilote persistente de varianza $\sigma^2$, la suma acumulada crece linealmente ($s_{t,i} \approx \sigma^2 t$), lo que hace que el tamaño de paso efectivo $\eta/(\sigma\sqrt{t})$ decaiga sin cesar hacia cero incluso lejos de un mínimo.

<!--en:92b46ebf-->
::: {.slide title="RMSProp: media móvil exponencial de los cuadrados"}

<!--en:574f0b23-->
[RMSProp]{.kicker}

<!--en:347d2c90-->
**RMSProp** sustituye la suma acumulada total de AdaGrad por una media móvil exponencial (EMA) de los gradientes al cuadrado:

<!--en:226fb179-->
- **Ventana de memoria finita:** El peso de los gradientes al cuadrado pasados se reduce a la mitad cada $k_{1/2} = \frac{\log 2}{1 - \beta_2}$ pasos ($\approx 7$ pasos con $\beta_2 = 0.9$, $\approx 693$ pasos con $\beta_2 = 0.999$).

<!--en:e128daba-->
- **Pasos que no se anulan:** Los tamaños de paso efectivos se mantienen acotados lejos de cero bajo ruido estacionario y siguen los cambios de curvatura.

<!--en:b7ef2396-->
::: {.slide title="Adam: combinación de momentum y normalización RMS"}

<!--en:4fdf6ec1-->
[Adam]{.kicker}

<!--en:fc28ac09-->
**Adam** combina la EMA del segundo momento $\mathbf{v}_t$ de RMSProp con una EMA de momentum del primer momento $\mathbf{m}_t$, y corrige ambas por la inicialización en cero:

<!--en:e75da66f-->
- **Valores predeterminados estándar:** $\beta_1 = 0.9$ (semivida $\approx 7$ pasos), $\beta_2 = 0.999$ (semivida $\approx 693$ pasos), $\epsilon = 10^{-8}$.

<!--en:31d19444-->
- **Acción doble:** $\hat{\mathbf{m}}_t$ promedia las oscilaciones de alta frecuencia antes del cambio de escala por $\sqrt{\hat{\mathbf{v}}_t}$.

<!--en:e318e5f1-->
::: {.slide title="Por qué la inicialización en cero exige corrección de sesgo"}

<!--en:4fdf6ec1-2-->
[Adam]{.kicker}

<!--en:d0e9eca6-->
Si la escala del gradiente al cuadrado es estacionaria ($\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$), al sumar la serie geométrica se obtiene:

<!--en:b13cf763-->
- Con $\beta_2 = 0.999$, $\mathbf{v}_{10}$ retiene solo el $1\%$ de $\overline{\mathbf{g}^2}$, y $\mathbf{v}_{1000}$ retiene apenas el $63\%$.

<!--en:8fdff086-->
- **Amplificación del paso sin corrección:** Omitir ambas correcciones multiplica la actualización por $\frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}}$: empieza en $3.16\times$ ($t=1$) y alcanza un máximo de **$6.6\times$** ($t=12$) porque $\mathbf{m}_t$ se completa $100\times$ más rápido que $\mathbf{v}_t$.

<!--en:4cada730-->
::: {.slide title="Invariancia exacta de escala por coordenada en Adam"}

<!--en:3142969a-->
[Invariancia de escala]{.kicker}

<!--en:02aab5fa-->
Cuando $\epsilon = 0$ y $\nabla\tilde{f}(\mathbf{x}) = \mathrm{diag}(c_1, \ldots, c_d)\nabla f(\mathbf{x})$ ($c_i > 0$), la linealidad de las EMA produce $\tilde{m}_{t,i} = c_i m_{t,i}$ y $\tilde{v}_{t,i} = c_i^2 v_{t,i}$:

<!--en:1a77bd6b-->
- **Trayectorias idénticas:** Adam sobre $\tfrac12(x_1^2 + 1000\,x_2^2)$ desde $(1, 1)$ sigue exactamente la misma trayectoria $x_{t,1} = x_{t,2}$ que sobre la esfera circular $\tfrac12(x_1^2 + x_2^2)$.

<!--en:54c5cecd-->
::: {.slide title="Consecuencias y límites de la invariancia de escala"}

<!--en:3142969a-2-->
[Invariancia de escala]{.kicker}

<!--en:7a7a8004-->
Aplicar el teorema de invariancia de escala a $f(\mathbf{x}) = \tfrac12\sum_{i=1}^d h_i x_i^2$ explica tanto la fortaleza de Adam en valles alineados como sus límites estructurales:

<!--en:cb22dd60-->
- **Todo valle alineado es un cuenco circular:** Como $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ es el gradiente de la esfera isótropa $\tfrac12\|\mathbf{x}\|^2$ reescalado por $c_i = h_i$, Adam sobre $\tfrac12(x_1^2 + 1000\,x_2^2)$ desde $(1, 1)$ sigue *exactamente la misma trayectoria* $x_{t,1} = x_{t,2}$ que sobre $\tfrac12(x_1^2 + x_2^2)$.

<!--en:c0ace18b-->
- **La distancia sustituye a la curvatura:** Como los primeros pasos desplazan cada coordenada aproximadamente $\pm\eta$ con independencia de $h_i$, el recuento de iteraciones escala con la distancia inicial $\|\mathbf{x}_0\|_\infty / \eta$ y no con $\kappa = h_{\max}/h_{\min}$.

<!--en:a5b0c075-->
- **Tres límites de la invariancia:**
  1. $\epsilon > 0$ rompe la invariancia cuando $|g_{t,i}| \lesssim \epsilon$.
  2. Adam *no* es descenso por signo en general: se reduce a $-\eta\,\mathrm{sign}(\mathbf{g}_t)$ solo en $t=1$, cuando $\beta_1 = \beta_2 = 0$, o cuando $|g_{t,i}|$ es constante a lo largo de la memoria de $\hat{v}_t$.
  3. La invariancia solo se cumple para cambios de escala *diagonales* por coordenada y falla bajo rotaciones ortogonales.

<!--en:d49581f7-->
::: {.slide title="Comparación justa: valle alineado frente a valle rotado 45°"}

<!--en:61096002-->
[Sensibilidad a la rotación]{.kicker}

<!--en:069f4ab7-->
Se comparan GD y el método de la bola pesada ajustados de forma óptima (con los valores propios exactos $\mu = 1, L = 1000$) frente a un barrido de 7 valores de la tasa de aprendizaje para Adam ($\beta_1 = 0$, solo escalado, frente a $\beta_1 = 0.9$) en el valle alineado y en el rotado $\theta = 45^\circ$:

<!--en:3e8670ce-->
::: {.slide title="Análisis de la comparación: robustez frente a rotación"}

<!--en:61096002-2-->
[Sensibilidad a la rotación]{.kicker}

<!--en:d4c5362d-->
- **Alineado ($\theta = 0^\circ$):** Adam solo con escalado ($\beta_1 = 0$) termina en **$22$ pasos**, y Adam predeterminado ($\beta_1 = 0.9$) termina en $165$-$205$ pasos a lo largo de un intervalo de $100\times$ en $\eta$.

<!--en:e5f02348-->
- **Rotado ($\theta = 45^\circ$):** GD ($6{,}160$ pasos) y el método de la bola pesada ($296$ pasos) son invariantes a las rotaciones, mientras que Adam solo con escalado queda atrapado en un ciclo de periodo 2 y Adam predeterminado se ralentiza a $559$-$12{,}862$ pasos.

<!--en:2264e929-->
- **Por qué $45^\circ$ rompe el escalado diagonal:** El modo pronunciado $(-1, 1)/\sqrt{2}$ se proyecta por igual sobre ambos ejes, lo que hace que $\hat{v}_{t,1} \approx \hat{v}_{t,2}$ y el precondicionador diagonal colapse a un escalar.

<!--en:0440115c-->
::: {.slide title="Tamaños de paso efectivos según la razón de curvaturas"}

<!--en:61096002-3-->
[Sensibilidad a la rotación]{.kicker}

<!--en:0107200e-->
En el valle alineado ($\beta_1 = 0, \eta = 0.1, \epsilon = 0$), Adam descubre la razón de curvaturas $1000{:}1$ en el paso 1 solo a partir de las magnitudes del gradiente:

<!--en:eac28b69-->
- Aumentar $\kappa$ en $10^5\times$ ($1$ $\to$ $10^3$ $\to$ $10^5$) añade solo $14$ pasos ($40$ $\to$ $48$ $\to$ $54$), mientras que alejar $\mathbf{x}_0$ en $100\times$ ($1$ $\to$ $100$) multiplica el número de pasos por $\approx 86\times$ ($48$ $\to$ $4{,}145$).

<!--en:31d4da85-->
::: {.slide title="Contraejemplo convexo de Reddi: cuándo diverge Adam"}

<!--en:b72f7060-->
[Límites de convergencia]{.kicker}

<!--en:5e7d86f7-->
En $x \in [-1, 1]$, se consideran las pérdidas convexas de periodo 3 $(+4x, -x, -x)$, cuyas pendientes suman $+2$ en cada periodo, con óptimo único $x^\star = -1$:

<!--en:a75ecaf2-->
- **Memoria corta de la EMA ($\beta_2 = 1/17, \beta_1 = 0$):** A lo largo de $(+4, -1, -1)$, $\sqrt{v_t}$ se estabiliza en $(3.89, 1.35, 1.02)$ y produce pasos normalizados $-1.03\eta, +0.74\eta, +0.98\eta$ (deriva neta **$+0.69\eta > 0$** hacia el peor punto $x = +1$).

<!--en:57a5cb31-->
- **Corrección de AMSGrad:** Usar el máximo acumulado $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$ fija $\sqrt{\tilde{v}_t} = 3.89$ y restablece una deriva neta de $-0.51\eta$ hacia $x^\star = -1$.

<!--en:43db8fef-->
::: {.slide title="AMSGrad restablece la convergencia mediante máximos acumulados"}

<!--en:b72f7060-2-->
[Límites de convergencia]{.kicker}

<!--en:de40e535-->
**AMSGrad** corrige el contraejemplo de Reddi sustituyendo $\mathbf{v}_t$ en el denominador por su máximo acumulado $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$, lo que garantiza pasos efectivos no crecientes $\eta_t / \sqrt{\tilde{\mathbf{v}}_t}$:

<!--en:0fa73d66-->
- Con $\tilde{v}_t$ fijo en $15.12$, los tres pasos pasan a ser $-1.03\eta, +0.26\eta, +0.26\eta$ (deriva neta $-0.51\eta$ hacia $x^\star = -1$), igualando a SGD mientras Adam estándar queda bloqueado en $x = +1$.

<!--en:1cb52370-->
::: {.slide title="Decaimiento de pesos en métodos adaptativos: acoplado frente a AdamW"}

<!--en:1fdef517-->
[Decaimiento desacoplado de pesos]{.kicker}

<!--en:de06a05d-->
En SGD básico, añadir una penalización $\ell_2$ de la forma $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ a la pérdida ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{w}_t$) equivale a multiplicar los pesos por $(1 - \eta\lambda)$ en cada paso. En Adam, pasar $\lambda\mathbf{w}_t$ por el precondicionador $\sqrt{\hat{\mathbf{v}}_t}$ acopla el decaimiento a la escala del gradiente:

<!--en:8073ff85-->
- **El defecto del decaimiento $\ell_2$ acoplado:** Las coordenadas con gradientes históricos grandes ($\sqrt{\hat{v}_{t,i}} \gg 1$) reciben un decaimiento de pesos casi nulo, mientras que las coordenadas con gradientes pequeños ($\sqrt{\hat{v}_{t,i}} \ll 1$) se contraen con fuerza.

<!--en:c0526a26-->
- **La actualización de AdamW (Loshchilov y Hutter, 2019):**
  $$\mathbf{w}_{t+1} = (1 - \eta\lambda)\,\mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
  Solo el gradiente de la pérdida de datos entra en $\mathbf{m}_t$ y $\mathbf{v}_t$, mientras que la contracción multiplicativa $(1 - \eta\lambda)$ actúa de manera uniforme sobre todos los parámetros.

<!--en:339f1e6f-->
::: {.slide title="Cómo el decaimiento acoplado distorsiona la contracción bajo ruido"}

<!--en:1fdef517-2-->
[Decaimiento desacoplado de pesos]{.kicker}

<!--en:096e57bb-->
Simular dos grupos de $10^4$ pesos inicializados en $w_0 = 1$ que reciben ruido gaussiano puro de media cero en el gradiente con escalas $\sigma_1 = 10$ y $\sigma_2 = 0.1$ durante $T = 4{,}000$ pasos ($\eta = 10^{-3}, \lambda = 0.1$):

<!--en:c86a3eec-->
- Adam acoplado hace decaer los pesos con poco ruido $100\times$ más rápido ($10^{-3}$ frente a $10^{-5}$ por paso, con valores finales de aprox. $0.03$ frente a $0.96$), mientras que AdamW contrae ambos grupos de forma uniforme hasta $(1 - \eta\lambda)^T \approx \exp(-0.4) \approx 0.670$.

<!--en:b5ab4f4f-->
::: {.slide title="Puntos fijos con gradientes exactos: MAP frente a caja ℓ∞"}

<!--en:1fdef517-3-->
[Decaimiento desacoplado de pesos]{.kicker}

<!--en:fed116f0-->
Cuando los gradientes exactos se estabilizan ($\hat{\mathbf{m}}_t \to \mathbf{u}, \hat{\mathbf{v}}_t \to \mathbf{u}^2$), Adam acoplado y AdamW convergen a puntos estacionarios distintos:

<!--en:2b28feef-->
- **Adam acoplado:** Se anula si y solo si $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ (MAP gaussiano).

<!--en:01558ae1-->
- **AdamW desacoplado ($\epsilon \to 0$):** Impone las condiciones KKT de una restricción implícita de caja $\ell_\infty$, $\min_{\|\mathbf{w}\|_\infty \le 1/\lambda} \ell(\mathbf{w})$.

<!--en:050a06db-->
::: {.slide title="Anatomía de los pasos iniciales y calentamiento de la tasa de aprendizaje"}

<!--en:88464b8d-->
[Dinámica del calentamiento]{.kicker}

<!--en:fae3482b-->
En el paso $t = 1$, la corrección de sesgo da $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ y $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, por lo que la primera actualización de Adam es un paso de signo completo en todas las coordenadas:

<!--en:ba615cc3-->
- **Por qué las coordenadas de ruido puro saltan $4\times$ más lejos en $t = 1$:** En una coordenada cuyo gradiente es ruido independiente de media cero $g_t \sim \mathcal{N}(0, \sigma^2)$, el paso en $t = 1$ tiene magnitud RMS $1.00\,\eta$.

<!--en:b389e874-->
- **Varianza en régimen estacionario de la EMA de momentum:** Una vez que $\mathbf{m}_t = (1 - \beta_1)\sum_{\tau \le t}\beta_1^{t-\tau}g_\tau$ ha promediado $\sim \frac{1}{1-\beta_1} = 10$ muestras independientes, su varianza cae a $\frac{1 - \beta_1}{1 + \beta_1}\sigma^2$, por lo que la actualización RMS en régimen estacionario es solo:
  $$\text{RMS}\!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\right) \to \sqrt{\frac{1 - \beta_1}{1 + \beta_1}} = \sqrt{\frac{0.1}{1.9}} \approx 0.23$$\

<!--en:0f7f8b3e-->
::: {.slide title="Descomposición de la inestabilidad inicial: momentum frente a sesgo"}

<!--en:88464b8d-2-->
[Dinámica del calentamiento]{.kicker}

<!--en:aca4ddae-->
El seguimiento de la media cuadrática de la actualización (en unidades de $\eta$) en $20{,}000$ coordenadas de ruido independientes separa el papel de la ventana de momentum, la corrección de sesgo y el calentamiento lineal:

<!--en:e787d57a-->
::: {.slide title="Descomposición de la inestabilidad inicial: momentum frente a sesgo (cont.)"}

<!--en:88464b8d-3-->
[Dinámica del calentamiento]{.kicker}

<!--en:dbfd61e5-->
- Sustituir $\hat{\mathbf{v}}_t$ por la varianza exacta $\sigma^2 = 1$ deja intacta la curva $1.00 \to 0.23$: el aumento inicial del paso en coordenadas ruidosas proviene de la ventana de momentum de $10$ pasos (que un calentamiento de $20$ pasos controla), mientras que los calentamientos más largos en redes profundas protegen frente a una agudeza inicial elevada de la hessiana $\lambda_{\max}$.

<!--en:e154f377-->
::: {.slide title="Más allá del escalado diagonal: métricas factorizadas con Kronecker"}

<!--en:03593d93-->
[Precondicionadores estructurados]{.kicker}

<!--en:603ac64b-->
Para tratar valles rotados en los que la curvatura mezcla coordenadas sin pagar $O(d^2)$ de almacenamiento por un precondicionador completo de $d \times d$, los métodos estructurados aprovechan la **forma matricial** de las capas de las redes neuronales:

<!--en:78c115b8-->
- **Gradientes de capa de rango uno:** En una capa lineal $\mathbf{y} = \mathbf{W}\mathbf{a}$ con $\mathbf{W} \in \mathbb{R}^{m \times n}$, entrada $\mathbf{a} \in \mathbb{R}^n$ y gradiente de salida $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$, el gradiente de los pesos es $\mathbf{G} = \boldsymbol{\delta}\mathbf{a}^\top$, o en forma de vector apilado $\mathrm{vec}(\mathbf{G}) = \mathbf{a} \otimes \boldsymbol{\delta}$.

<!--en:27c59ab3-->
- **Factorización de Kronecker:** Aproximar la curvatura por producto exterior de $(mn) \times (mn)$, $\mathbb{E}[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)]$, mediante $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$ (donde $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top] \in \mathbb{R}^{n \times n}$ y $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top] \in \mathbb{R}^{m \times m}$) permite invertir y aplicar el precondicionador con dos productos matriciales pequeños:
  $$\big(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\big)^{-1}\mathrm{vec}(\mathbf{V}) = \mathrm{vec}\big(\mathbf{S}_{\mathrm{out}}^{-1}\,\mathbf{V}\,\mathbf{S}_{\mathrm{in}}^{-1}\big)$$

<!--en:d1ed3954-->
::: {.slide title="Ahorro de almacenamiento y operaciones de punto flotante con Kronecker"}

<!--en:03593d93-2-->
[Precondicionadores estructurados]{.kicker}

<!--en:9822a076-->
Para una sola matriz de pesos de Transformer de $4096 \times 4096$ ($d = mn \approx 1.68 \times 10^7$ parámetros), comparar una matriz de curvatura completa de $(mn) \times (mn)$ frente a dos factores de Kronecker de $4096 \times 4096$:

<!--en:6514b2d5-->
- La factorización de Kronecker reduce el almacenamiento en un factor de **$8.4 \times 10^6\times$** (de $2.8 \times 10^{14}$ elementos a $3.4 \times 10^7$) y el costo de inversión en **$3.4 \times 10^{10}\times$** (de $4.7 \times 10^{21}$ a $1.4 \times 10^{11}$ operaciones de punto flotante).

<!--en:9548be14-->
::: {.slide title="Escala de precondicionamiento: K-FAC, Shampoo y Muon"}

<!--en:03593d93-3-->
[Precondicionadores estructurados]{.kicker}

<!--en:c4bc3293-->
Los optimizadores matriciales modernos aplican un precondicionamiento bilateral $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ a una matriz de gradiente o momentum de $m \times n$, $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$:

<!--en:79e6fe78-->
- **K-FAC ($a = 1$) y Shampoo ($a = 1/4$):** Aproximan los factores de Fisher o de AdaGrad matricial mediante covarianzas de filas y columnas.

<!--en:14ca6977-->
- **Muon (factor polar $\mathbf{U}\mathbf{V}^\top$):** Iguala todos los valores singulares a $1$ mediante iteraciones rápidas de Newton-Schulz y conmuta con rotaciones ortogonales arbitrarias.

<!--en:c798e3a3-->
::: {.slide title="Repaso de conceptos: invariancia de escala, AdamW y Muon"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:d5f3fdb4-->
Comprobar la comprensión de los optimizadores adaptativos y con precondicionamiento matricial:

<!--en:7e3f3b1c-->
1. En el paso $t = 1$, ¿cuánto desplaza Adam con corrección de sesgo ($\epsilon = 10^{-8}$) una coordenada con gradiente $g_{1,i} = 10^{-6}$, y al cabo de cuántos pasos reduce a la mitad $\beta_2 = 0.999$ el peso de un gradiente al cuadrado antiguo?

<!--en:3b6989ab-->
2. En la pérdida 1D $\ell(w) = \tfrac12(w - 3)^2$ con gradientes exactos y $\lambda = 1$, ¿cuál es el punto fijo estacionario de Adam acoplado (penalización $\ell_2$) frente a AdamW desacoplado ($\epsilon \to 0$)?

<!--en:6fce0983-->
3. ¿Por qué rotar el valle de $1000{:}1$ un ángulo de $45^\circ$ anula el escalado diagonal de Adam, mientras que el factor polar $\mathbf{U}\mathbf{V}^\top$ de Muon permanece equivariante?

<!--en:399b9ffa-->
**Respuestas:** **(1)** En $t = 1$, $\hat{m}_{1,i}/\sqrt{\hat{v}_{1,i}} = \mathrm{sign}(g_{1,i})$, por lo que el tamaño de paso es $\eta \frac{10^{-6}}{10^{-6} + 10^{-8}} \approx \mathbf{0.99\,\eta}$. La semivida para $\beta_2 = 0.999$ es $\frac{\log 2}{1 - 0.999} \approx \mathbf{693\text{ steps}}$. **(2) Adam acoplado** resuelve $(w - 3) + \lambda w = 0 \implies w^\star = \frac{3}{1+1} = \mathbf{1.5}$. **AdamW** recorta el minimizador sin restricciones $w = 3$ a la caja $\ell_\infty$ $|w| \le 1/\lambda = 1$, y se detiene en $w^\star = \mathbf{1.0}$. **(3)** Una rotación de $45^\circ$ mezcla las coordenadas de modo que ambos ejes perciben el modo pronunciado ($\hat{v}_1 \approx \hat{v}_2$), lo que reduce el precondicionador diagonal de Adam a un múltiplo escalar de la identidad. En cambio, bajo rotaciones ortogonales $\mathbf{Q}_1\mathbf{G}\mathbf{Q}_2^\top = (\mathbf{Q}_1\mathbf{U})\boldsymbol{\Sigma}(\mathbf{Q}_2\mathbf{V})^\top$, el factor polar se transforma en $\mathbf{Q}_1(\mathbf{U}\mathbf{V}^\top)\mathbf{Q}_2^\top$ y rota limpiamente con la base.

<!--en:912429bf-->
::: {.slide title="Resumen: precondicionadores adaptativos y estructurados"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:b5b0979a-->
| Optimizador | Precondicionador / forma de actualización | Propiedad de invariancia | Costo adicional de memoria | Fortaleza principal y limitación |

<!--en:96274ca8-->
| **AdaGrad** | $\mathbf{s}_t = \sum_{\tau \le t}\mathbf{g}_\tau^2$, paso $\propto \mathbf{s}_t^{-1/2}\mathbf{g}_t$ | Escala diagonal por coordenada | $1$ vector ($d$) | Arrepentimiento convexo disperso óptimo; el decaimiento $1/\sqrt{t}$ estanca redes profundas |

<!--en:b5b66ecb-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | Escala diagonal por coordenada | $1$ vector ($d$) | Pasos que no se anulan; ruidoso sin suavizado por momentum |

<!--en:d7397442-->
| **Adam / AMSGrad** | Con corrección de sesgo $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | Escala diagonal exacta ($\epsilon=0$) | $2$ vectores ($2d$) | Rápido y robusto en valles alineados con los ejes; falla bajo rotación de $45^\circ$ |

<!--en:a17d0641-->
| **AdamW** | Desacoplado $(1-\eta\lambda)\mathbf{w}_t - \eta\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$ | Decaimiento uniforme entre escalas | $2$ vectores ($2d$) | Estándar en Transformers; los puntos fijos quedan en la caja $\ell_\infty$ $\|\mathbf{w}\|_\infty \le 1/\lambda$ |

<!--en:1a64a295-->
| **K-FAC / Shampoo** | Bilateral $\mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$ (capa de $m \times n$) | Transformaciones de filas/columnas de capa | $m^2 + n^2$ por capa | Capta correlaciones entre coordenadas; raíces e inversas matriciales periódicas |

<!--en:6fe15f13-->
| **Muon** | Factor polar ortogonal $\mathbf{U}\mathbf{V}^\top$ de $\mathbf{M}_t$ | Rotaciones ortogonales de filas/columnas | $1$ matriz ($mn$) | Iguala los valores singulares mediante productos matriciales rápidos de Newton-Schulz |
