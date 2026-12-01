<!--en:ff7f2011-->
# Ecuaciones diferenciales estocásticas

<!--en:7c0f24b1-->
En las secciones anteriores, cada trayectoria quedaba determinada por su punto de partida, y un flujo nunca olvida de dónde viene: dos puntos iniciales distintos llegan siempre a dos destinos distintos. Los modelos de difusión del :numref:`chap_diffusion` se basan en un proceso que sí olvida. Su *proceso directo* (en inglés, forward process) mezcla poco a poco ruido nuevo en el estado hasta que no queda rastro del punto inicial; así, la generación, que lo recorre en sentido inverso, dispone de un punto de partida conocido. Un proceso así también resuelve una ecuación diferencial, pero no una que el cálculo ordinario pueda abordar.

<!--en:b435d507-->
Empecemos por un caso lo bastante sencillo como para seguirlo a mano. Tomemos un único número, $x_0 = 2$. En cada paso conservamos el $99\%$ de su valor y le sumamos una realización aleatoria gaussiana independiente con desviación estándar $\sqrt{0.02} \approx 0.14$:

<!--en:e2f2b0d5-->
Tras $400$ pasos, la media es $2 \cdot 0.99^{400} \approx 0.036$ y la varianza se acerca a $1$, punto en el que el $2\%$ que elimina cada paso compensa el $0.02$ que añade. Cualquier otro punto de partida termina en el mismo lugar: casi una realización aleatoria de $\mathcal{N}(0, 1)$. Hay un aspecto extraño en esta recurrencia. Si describe un proceso en tiempo continuo con paso temporal $h = 0.01$, el decaimiento $0.99 = 1 - h$ cambia $x$ en una cantidad de orden $h$, mientras que el ruido tiene tamaño $\sqrt{h}$, no $h$. Esta elección es obligada. Un ruido de tamaño $h$ desaparecería cuando $h \to 0$, mientras que uno de tamaño $\sqrt{h}$ sobrevive y su cuadrado es de orden $h$, el mismo orden que la deriva (en inglés, drift). Como el cálculo ordinario descarta los cuadrados de cambios pequeños, este único hecho exige un cálculo nuevo.

<!--en:0538cde5-->
El límite de este tipo de ruido es el movimiento browniano, llamado así por el botánico Robert Brown, quien en 1827 observó agitarse en el agua partículas procedentes de granos de polen. Norbert Wiener lo convirtió en un objeto matemático en 1923, y Kiyoshi Itô construyó su cálculo en la década de 1940 :cite:`Ito.1944` a partir de una sola regla: los cuadrados de los incrementos brownianos breves suman el tiempo transcurrido, de modo que la regla de la cadena adquiere un término de segunda derivada.

<!--en:61777fbc-->
Construimos el movimiento browniano a partir de lanzamientos de moneda y desarrollamos su cálculo a partir de esa regla. Después resolvemos el proceso que subyace a la recurrencia, el proceso directo de la :numref:`sec_diffusion-gaussian-paths`. Dado el punto inicial, su distribución en cualquier instante es gaussiana, por lo que un modelo de difusión puede añadir ruido a los datos hasta cualquier nivel en una sola realización aleatoria. La simulación y la medición de su error pueden quedar para una segunda lectura. Solo la regla de los cuadrados resulta difícil de creer, y su demostración ocupa seis líneas.

<!--en:30ccf6fd-->
## Movimiento browniano

<!--en:f453f989-->
### El ruido como proceso directo

<!--en:ee5b333a-->
Antes de construir ninguna herramienta, comprobemos qué debe hacer un proceso directo. Partiendo de datos distribuidos según $p_0 = p_{\textrm{data}}$, debe terminar en una única distribución conocida, sea cual sea la forma de los datos,

<!--en:153024a1-->
de modo que la generación sepa siempre dónde empezar. Ningún flujo fijo logra esto para dos conjuntos de datos a la vez. Un flujo es una aplicación invertible $\Phi$ (:numref:`sec_mdl-odes-solvers`); por tanto, si llevara dos distribuciones $p$ y $q$ a una misma distribución, al aplicar $\Phi^{-1}$ se obtendría $p = q$.

<!--en:373a4ef7-->
Probemos tres procesos sobre dos «conjuntos de datos» tan simples como es posible: masas puntuales en $x_0 = 2$ y en $x_0 = -2$.

<!--en:173cba01-->
- **Solo deriva**, $\dot{x} = -x$. La solución $x(t) = x_0 e^{-t}$ sitúa ambos puntos iniciales en $\pm 2e^{-3} = \pm 0.0996$ en $t = 3$. Se acercan al punto $0$, que no es una gaussiana, y en cualquier instante finito siguen siendo dos puntos distintos.

<!--en:3321b299-->
- **Solo ruido**, $dX = \sqrt{2}\, dW$, lo que significa $X_t = x_0 + \sqrt{2}\, W_t$ para un ruido $W$ cuya varianza crece linealmente con el tiempo (lo construimos en la siguiente subsección). La distribución de $X_t$, su *ley*, es $\mathcal{N}(x_0, 2t)$: cada nube mantiene su centro en $\pm 2$ mientras su desviación estándar $\sqrt{2t}$ crece sin límite ($2.45$ en $t = 3$). El punto inicial solo se olvida en relación con esta anchura creciente, y no existe una ley límite.

<!--en:83bfd0b9-->
- **Ambos a la vez**, $dX = -X\,dt + \sqrt{2}\, dW$. Desde cualquiera de los dos puntos iniciales, la ley en $t = 3$ es $\mathcal{N}(\pm 0.0996,\, 0.9975)$, como demuestra la :numref:`sec_mdl-ornstein-uhlenbeck`. Las dos leyes resultan casi indistinguibles entre sí y de $\mathcal{N}(0, 1)$.

<!--en:35ba17f3-->
![Un proceso fallido, uno utilizable y el que se emplea en el texto, a partir de los dos puntos iniciales $x_0=\pm2$. La deriva por sí sola lleva todo punto inicial al punto $0$. El ruido por sí solo mantiene cada punto inicial como centro de una nube cuya envolvente de dos desviaciones estándar $x_0\pm2\sqrt{2t}$ (línea discontinua) crece sin límite. Ambos combinados llevan todo punto inicial a la misma ley límite $\mathcal N(0,1)$, dibujada de costado a la derecha. Las líneas verdes muestran las medias.](../img/mdl-dyn-sde-paths.svg)

<!--en:cf1ad5c4-->
La :numref:`fig_mdl-dyn-sde-paths` muestra los tres procesos. Solo el primero fracasa por completo. El segundo es utilizable y se emplea en la práctica: una vez que su varianza $2t$ es mucho mayor que la de los datos, el punto de partida apenas importa. Los procesos de este tipo se denominan de *explosión de varianza* (en inglés, variance-exploding), porque al carecer de ley límite necesitan que su varianza final sea enorme. El tercero es el ejemplo que seguiremos a lo largo de esta sección, y la recurrencia del inicio lo simula. Su deriva atrae cada punto inicial hacia cero mientras el ruido repone la varianza que la deriva elimina, y ambos se equilibran en varianza $1$.

<!--en:45d6d527-->
En general, un proceso directo de este tipo consiste en un campo vectorial determinista más un término de ruido. Para datos en $\mathbb{R}^d$, escribimos

<!--en:0af15bdd-->
que se interpreta así: durante un tiempo breve $dt$, el estado se desplaza según la velocidad $\mathbf{f}$ multiplicada por $dt$ y recibe un impulso aleatorio cuyo tamaño viene dado por la amplitud del ruido $g$. La deriva guía la media y la difusión inyecta varianza. Hasta ahora el impulso $d\mathbf{W}$ es solo un símbolo. Le daremos significado en una sola coordenada y solo volveremos a $\mathbb{R}^d$ al final del cálculo de Itô.

<!--en:e0cc7d24-->
### De los paseos aleatorios al proceso de Wiener

<!--en:5c4b8f66-->
Damos contenido matemático al símbolo tomando el límite del proceso estocástico más sencillo que existe: un paseo guiado por lanzamientos de moneda. Este límite explica la raíz cuadrada que aparece en la recurrencia.

<!--en:2ea9e82e-->
Fijemos una duración de paso $\Delta t$ y supongamos que un caminante da pasos independientes de tamaño $\pm\sqrt{\Delta t}$, con cada signo elegido mediante una moneda justa. Tras $k$ pasos, en el instante $t = k\,\Delta t$, la posición es la suma de $k$ pasos independientes de media cero y varianza $\Delta t$ cada uno. Las varianzas de términos independientes se suman (:numref:`subsec_mdl-covariance`), de modo que

<!--en:eaac1a0f-->
sea cual sea el tamaño de paso. Con $\Delta t = 0.01$, por ejemplo, $100$ pasos de $\pm 0.1$ producen una varianza de $100 \cdot 0.01 = 1$ en el instante $1$. Pasos de $\pm 0.01$ con el mismo reloj darían varianza $0.01$, y pasos de $\pm 1$ darían $100$. En general, pasos de tamaño $c\,\Delta t^{a}$ producen una varianza $c^2\, t\, \Delta t^{2a - 1}$ en el instante $t$, que tiende a $0$ para $a > \tfrac12$ y a $\infty$ para $a < \tfrac12$. Solo la raíz cuadrada deja en el límite una varianza finita y distinta de cero; por eso reaparece en el término de ruido de todos los esquemas numéricos que veremos más adelante.

<!--en:e45351f9-->
Cuando $\Delta t \to 0$, el número de pasos anteriores al instante $t$ crece sin límite, y el teorema del límite central (:numref:`subsec_mdl-gaussian-clt`) hace que la posición sea gaussiana: una suma de muchos términos independientes de media cero con varianza total $t$ se distribuye aproximadamente como $\mathcal{N}(0, t)$.

<!--en:59b3439d-->
El proceso límite se denomina **movimiento browniano** o **proceso de Wiener** :cite:`Wiener.1923`. Se define mediante cuatro propiedades:

<!--en:7ed5f095-->
2. **incrementos independientes**: para $s < t$, el incremento $W_t - W_s$ es independiente de toda la trayectoria hasta el instante $s$;

<!--en:8608fa13-->
3. **incrementos gaussianos**: $W_t - W_s \sim \mathcal{N}(0,\, t - s)$;

<!--en:3570656f-->
4. trayectorias muestrales continuas.

<!--en:fadae081-->
La existencia de un proceso con estas propiedades es el teorema de Wiener, y la convergencia de los paseos reescalados hacia él es el teorema de Donsker; daremos ambos resultados por sentados. El proceso se dispersa indefinidamente con desviación estándar $\sqrt{t}$ (:numref:`fig_mdl-dyn-brownian-paths`), y sus incrementos tienen la forma

<!--en:c5870210-->
una realización aleatoria de la distribución normal estándar escalada por $\sqrt{\Delta t}$.

<!--en:258ca581-->
![Un paseo de lanzamientos de moneda de $1000$ pasos $\pm\sqrt{0.001}$, observado en las mallas $\Delta t=0.1$, $0.01$ y $0.001$ (en gris tenue: la trayectoria completa). Cada vista es a su vez un paseo aleatorio con varianza de paso $\Delta t$; al refinar la malla se añaden detalles sin alterar la trayectoria a gran escala. En cada instante fijo, la dispersión sigue las envolventes $\pm\sqrt t$ y $\pm2\sqrt t$.](../img/mdl-dyn-brownian-paths.svg)

<!--en:3aab2198-->
Los incrementos independientes también determinan cómo se relacionan los valores de $W$ en dos instantes. Para $s \le t$, escribimos $W_t = W_s + (W_t - W_s)$. El incremento es independiente de $W_s$ y tiene media cero, por lo que $\textrm{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = s = \min(s, t)$: el paseo conserva su posición del instante $s$ y le suma ruido no correlacionado con ella. Esta fórmula vale más de lo que sugiere su demostración de una línea. Como los valores conjuntamente gaussianos quedan determinados por sus medias y covarianzas, todo proceso con valores conjuntamente gaussianos en cualquier conjunto finito de instantes, media cero, covarianza $\min(s, t)$ y trayectorias continuas es un movimiento browniano.

<!--en:8a51c6d8-->
Esos mismos incrementos hacen que la trayectoria sea irregular. Las trayectorias brownianas son continuas pero no diferenciables en ningún punto, resultado demostrado por Paley, Wiener y Zygmund :cite:`Paley.Wiener.Zygmund.1933`. La escala de los incrementos de la :eqref:`eq_mdl-sde-increment` ofrece la razón heurística:

<!--en:86b22cbf-->
de modo que el cociente de diferencias crece sin límite al reducirse el paso. Esto no constituye una demostración (descarta la existencia de derivada en cada instante fijo, mientras que «en ningún punto» afecta a todos los instantes a la vez), pero deja ver el obstáculo.

<!--en:f7a154dd-->
Aplicar un cambio de escala de factor $c$ al tiempo y de $\sqrt{c}$ al espacio devuelve de nuevo un movimiento browniano (ejercicio :exref:`ex_mdl-sdes-brownian-scaling-exit-times`), por lo que acercar la vista sobre una trayectoria muestra la misma irregularidad a todas las escalas, allí donde una curva diferenciable se aplanaría hasta coincidir con su tangente. Por consiguiente, $dW/dt$ no existe y hay que dar sentido a $dW$ dentro de las integrales. El cálculo de Itô proporciona ese sentido.

<!--en:b5bcac24-->
### Simulación de trayectorias brownianas

<!--en:34c5c28c-->
La forma incremental de la :eqref:`eq_mdl-sde-increment` es también una receta de simulación: basta con calcular sumas acumuladas de pasos $\sqrt{\Delta t}\,\xi$. Generamos $20{,}000$ trayectorias en $[0, 1]$ con $500$ pasos y les planteamos una pregunta. En cualquier instante concreto, $W_t \sim \mathcal{N}(0, t)$, de modo que el $95.4\%$ de las trayectorias se encuentra dentro de $\pm 2\sqrt{t}$, la envolvente exterior de la :numref:`fig_mdl-dyn-brownian-paths`. ¿Qué fracción permanece dentro de la envolvente en todos los instantes? Conviene arriesgar una estimación antes de ejecutar la celda.

<!--en:0b61dce5-->
En el instante aislado $t = 1$, la fracción ronda el $95\%$, como debe ser. Sin embargo, solo unas siete de cada diez trayectorias permanecen dentro en los $50$ instantes equiespaciados, y apenas algo más de la mitad en los $500$. Una banda que se cumple en cada instante no se cumple para toda la trayectoria: cada observación ofrece una nueva oportunidad de encontrarla fuera. Si se vigila en todo instante, ninguna trayectoria permanece dentro, ya que cerca de $t = 0$ una trayectoria browniana cruza $\pm 2\sqrt{t}$ una y otra vez (la ley del logaritmo iterado, que no demostramos). Una afirmación sobre la ley en un instante es mucho más débil que una afirmación sobre trayectorias completas, y ambas distinciones reaparecen como el error débil y el error fuerte de una simulación (:numref:`sec_mdl-sde-strong-weak`).

<!--en:c0dbd53c-->
## Cálculo de Itô

<!--en:46e155d7-->
### Variación cuadrática

<!--en:b75cb6df-->
El cálculo ordinario detiene los desarrollos de Taylor en el primer orden porque el cuadrado de un cambio pequeño es despreciable. Para el movimiento browniano esto falla, y el resultado de esta subsección indica en qué medida. Es la base sobre la que se apoya el resto de la sección.

<!--en:67452993-->
Consideremos una partición $0 = t_0 < t_1 < \cdots < t_n = t$ con incrementos $\Delta t_i = t_{i+1} - t_i$ y malla $h_{\max} = \max_i \Delta t_i$, y sumemos los cuadrados de los incrementos de una trayectoria a lo largo de ella. Para una trayectoria diferenciable $x$ con $|x'| \le M$, el teorema del valor medio da $|\Delta x_i| \le M\, \Delta t_i$, de modo que

<!--en:59fc8cc0-->
al reducirse la malla: el cuadrado de un incremento suave es de orden $\Delta t^2$. En cambio, el cuadrado de un incremento browniano es de orden $\Delta t$, puesto que $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$, y estos suman $t$ por fina que sea la malla (:numref:`fig_mdl-dyn-qv-convergence`). La suma es aleatoria, pero sus fluctuaciones desaparecen en el límite.

<!--en:7cf34bb8-->
**Proposición (variación cuadrática del movimiento browniano).** *Cuando la malla $h_{\max} \to 0$,*

<!--en:c0743fc3-->
**Demostración.** Cada incremento sigue una distribución $\mathcal{N}(0, \Delta t_i)$, por lo que $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$ y $\mathbb{E}[Q_n] = \sum_i \Delta t_i = t$ para toda partición. En cuanto a la dispersión, una gaussiana tiene cuarto momento $3\,\Delta t_i^2$, de modo que $\textrm{Var}\!\left((\Delta W_i)^2\right) = 3\Delta t_i^2 - \Delta t_i^2 = 2\Delta t_i^2$; como los incrementos son independientes, sus varianzas se suman:

<!--en:1128b7ca-->
de donde se sigue la convergencia en media cuadrática. $\blacksquare$

<!--en:ba1cb219-->
El enunciado merece una segunda lectura: cada incremento es aleatorio y, en el límite, la suma de sus cuadrados no lo es. En una cuadrícula uniforme de $n$ intervalos de $[0, 1]$, la demostración da a la suma una desviación estándar de $\sqrt{2/n}$, que vale $0.35$ para $n = 16$ y $0.003$ para $n = 2^{18}$.

<!--en:e3320174-->
![Sumas acumuladas de incrementos al cuadrado a lo largo de una trayectoria browniana para mallas de $n = 16$, $256$ y $4096$ intervalos (los tonos más oscuros corresponden a mallas más finas). Las sumas se aproximan a $y = t$, mientras que las de la trayectoria suave $\sin 2\pi t$ (gris) decrecen como $2\pi^2/n$.](../img/mdl-dyn-qv-convergence.svg)

<!--en:cf3592df-->
Esta proposición suele escribirse como la **tabla de multiplicación de Itô**, las reglas prácticas para los productos de diferenciales:

<!--en:bd648622-->
La primera regla resume la :eqref:`eq_mdl-sde-qv` y constituye una afirmación sobre sumas. Un único incremento al cuadrado es $\Delta t\,\xi^2$, que rara vez está cerca de $\Delta t$: aproximadamente una de cada cuatro veces queda por debajo de una décima parte de $\Delta t$, y alrededor de una de cada seis supera el doble de $\Delta t$. Solo la suma a lo largo de muchos pasos se estabiliza, como mostró la demostración. (En el paseo aleatorio de lanzamientos de moneda, cada paso al cuadrado es igual a $\Delta t$ y nada necesita estabilizarse). Las otras dos reglas indican que $dW\,dt$, de orden $\Delta t^{3/2}$, y $(dt)^2$ se anulan más rápido que $\Delta t$ y no aportan nada en el límite.

<!--en:30afdaba-->
Con mallas finas las fluctuaciones son tan pequeñas que una sola trayectoria muestra el límite. Muestreamos una trayectoria en $2^{18}$ intervalos de $[0, 1]$, la observamos en subcuadrículas más gruesas e imprimimos su suma de cuadrados junto a la desviación estándar predicha. Para comparar, imprimimos la misma suma para la trayectoria suave $x(t) = \sin 2\pi t$ junto a $2\pi^2/n$, es decir, la malla $1/n$ multiplicada por $\int_0^1 x'(t)^2\,dt = 2\pi^2$.

<!--en:9c6cf51c-->
La columna browniana se dispersa alrededor de $1$ con la desviación estándar $\sqrt{2/n}$ que predice la demostración. Con $16$ intervalos suele caer aproximadamente entre $0.5$ y $1.6$, y en $n = 2^{18}$ queda a menos de $0.01$ de $1$. La columna suave todavía vale $1.22$ en $n = 16$, pero decrece como $2\pi^2/n$ y coincide con esa predicción hasta tres dígitos a partir de $n = 256$.

<!--en:ec6da67a-->
### La integral de Itô

<!--en:9b573eeb-->
La irregularidad de la trayectoria nos obliga a definir directamente las integrales respecto a $dW$. Comenzamos con la más sencilla, $\int_0^t W\,dW$, y comprobamos que la definición habitual mediante sumas de Riemann no determina una única respuesta.

<!--en:b5a4fad2-->
Para un integrador suave, las sumas de Riemann con el integrando evaluado en el extremo izquierdo, el extremo derecho o el punto medio de cada intervalo convergen todas al mismo límite. Aquí no ocurre así. Con el propio $W$ como integrando, la suma en el extremo derecho supera a la suma en el extremo izquierdo en

<!--en:f95d2e80-->
por la proposición que acabamos de demostrar. Las dos discretizaciones de «la misma» integral discrepan en una cantidad finita y determinista. Veamos una trayectoria de $1000$ pasos.

<!--en:432fa0c6-->
La suma izquierda es un número aleatorio que cambia en cada ejecución. La suma derecha la supera por la suma de los incrementos al cuadrado en todos los dígitos impresos, como exige la identidad anterior. Lo que añade la ejecución es el tamaño de la brecha: suele situarse en un margen de unos $0.1$ en torno a $1$ (su desviación estándar es $\sqrt{2/1000} \approx 0.045$), y una malla más fina no la cerraría.

<!--en:6191f2fb-->
Ambas sumas tienen límite, y podemos hallarlos con lo que ya tenemos. Su suma total es telescópica, porque $\left(W_{t_{i+1}} + W_{t_i}\right)\Delta W_i = W_{t_{i+1}}^2 - W_{t_i}^2$ suma $W_t^2$ en cualquier partición, y su diferencia tiende a $t$. Por tanto, la suma izquierda tiende a $\tfrac12\left(W_t^2 - t\right)$ y la suma derecha a $\tfrac12\left(W_t^2 + t\right)$, en media cuadrática. El cálculo ordinario respondería $\tfrac12 W_t^2$, que no es ninguno de los dos límites, sino su promedio. Debemos elegir un punto de evaluación, y la elección cambia el resultado. ¿Cuál de las dos sumas debe definir la integral?

<!--en:8000af2e-->
La elección de Itô es el extremo izquierdo, de modo que el integrando nunca vea el incremento futuro. Un juego justo explica por qué. Pensemos en $\Delta W_i$ como el resultado de la $i$-ésima apuesta justa y en $H_i$ como el importe apostado en ella. Quien apuesta debe elegir ese importe a partir de lo que se conoce en el instante $t_i$, antes de que se resuelva la apuesta, y las ganancias totales son $\sum_i H_i\,\Delta W_i$. Como el incremento $\Delta W_i$ es independiente de todo lo conocido en $t_i$, incluido $H_i$, cada apuesta tiene una ganancia esperada $\mathbb{E}[H_i\,\Delta W_i] = \mathbb{E}[H_i]\,\mathbb{E}[\Delta W_i] = 0$, de modo que ninguna estrategia de apuesta tiene ganancia esperada positiva. Una apuesta que pudiera espiar el resultado ganaría dinero en promedio. La suma en el extremo derecho hace precisamente eso, y su media es en efecto $t$, no cero.

<!--en:a3c0dd36-->
La definición formaliza esta regla. Un integrando es *predecible* si su valor en cada intervalo queda decidido antes de extraer el incremento sobre ese intervalo. Un **proceso predecible simple** $H$ es constante en cada intervalo, $H_s = H_i$ para $s \in (t_i, t_{i+1}]$, donde $H_i$ queda determinado por la trayectoria hasta el instante $t_i$ y $\mathbb{E}[H_i^2] < \infty$. Su **integral de Itô** es la suma de las ganancias,

<!--en:a7902a57-->
El argumento del juego justo muestra que tiene media cero, $\mathbb{E}\!\left[\int_0^t H\,dW\right] = 0$. Su varianza también se puede calcular.

<!--en:f76364ea-->
**Proposición (isometría de Itô).** *Para un proceso predecible simple $H$,*

<!--en:a4fff5f4-->
**Demostración.** Desarrollamos el cuadrado de la suma en la :eqref:`eq_mdl-sde-ito-integral`. El paso que requiere cuidado son los términos cruzados. Un término cruzado con $i < j$ contiene el factor $\Delta W_j$, que es independiente de todo lo conocido en el instante $t_j$, incluido el producto $H_i\,\Delta W_i\,H_j$. Por tanto, la esperanza se factoriza: $\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\, \Delta W_j\right] = \mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\right]\mathbb{E}[\Delta W_j] = 0$. Un término diagonal se factoriza del mismo modo en $\mathbb{E}\!\left[H_i^2\right]\mathbb{E}\!\left[(\Delta W_i)^2\right] = \mathbb{E}\!\left[H_i^2\right]\Delta t_i$. Al sumar la diagonal obtenemos $\sum_i \mathbb{E}[H_i^2]\,\Delta t_i = \int_0^t \mathbb{E}[H_s^2]\,ds$. $\blacksquare$

<!--en:7d4392d9-->
La isometría también extiende la definición más allá de los procesos escalonados, a integrandos como el propio $H = W$. Establece que $H \mapsto \int H\,dW$ conserva la norma $\|H\|^2 = \int_0^t \mathbb{E}[H_s^2]\,ds$. Así, si unos procesos predecibles simples convergen a $H$ en esta norma, sus integrales convergen en media cuadrática, y se toma ese límite como definición de $\int_0^t H\,dW$. La media cero y la isometría sobreviven al paso al límite y se cumplen para todo $H$ predecible de norma finita, y las sumas en el extremo izquierdo de un integrando continuo de este tipo convergen a su integral. No demostramos estas afirmaciones; véase :citet:`Oksendal.2003`, capítulo 3.

<!--en:9283919a-->
La integral de la que partimos tiene ahora un valor, el límite de sus sumas en el extremo izquierdo:

<!--en:3cd55abe-->
Este es el resultado del cálculo ordinario menos $t/2$. El término $-t/2$ le da la media cero que debe tener un juego justo, puesto que $\mathbb{E}[W_t^2] = t$. También podemos comprobar en ella la isometría, que convierte la varianza de una integral de ruido en una integral ordinaria de un segundo momento: aquí $\int_0^1 \mathbb{E}[W_s^2]\,ds = \int_0^1 s\,ds = \tfrac12$ en $t = 1$, y la forma cerrada coincide, pues $W_1^2$ es el cuadrado de una normal estándar, con varianza $2$, de modo que $\textrm{Var}\big(\tfrac12(W_1^2 - 1)\big) = \tfrac14 \cdot 2 = \tfrac12$.

<!--en:a9432953-->
Los demás puntos de evaluación definen otras integrales. La elección del punto medio, o el promedio de las sumas izquierda y derecha, define la *integral de Stratonovich* :cite:`Stratonovich.1966`. Esta obedece la regla de la cadena ordinaria, como sugiere el promedio $\tfrac12 W_t^2$ anterior, pero renuncia a la media cero porque su integrando ve la mitad del incremento futuro. Este libro adopta la convención de Itô por dos razones: la media cero facilita el cálculo de esperanzas, y el paso de simulación más sencillo, que evalúa los coeficientes al inicio del paso, es una suma de Itô (ejercicio :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:b9f07385-->
### Deriva, difusión y soluciones

<!--en:47ea1c17-->
Con la integral ya definida, la plantilla del proceso directo de la :eqref:`eq_mdl-sde-template` cobra sentido. Una **ecuación diferencial estocástica** se escribe

<!--en:5fbc76c3-->
y la forma diferencial es una abreviatura de la ecuación integral

<!--en:7c7c35dc-->
una integral ordinaria más una integral de Itô. En un paso corto, con los coeficientes fijos en su valor inicial, $\mathbb{E}[dX] = f\,dt$ y $\textrm{Var}(dX) = g^2\,dt$. Así, la **deriva** $f$ es la velocidad media condicional, y el coeficiente de **difusión** $g$ fija la tasa $g^2$ a la que se inyecta varianza. Con $g \equiv 0$, la ecuación es la ODE de la :numref:`sec_mdl-odes-solvers`, y con $f \equiv 0$ y $g$ constante es el proceso de solo ruido $X_t = X_0 + g\,W_t$ de la :numref:`fig_mdl-dyn-sde-paths`.

<!--en:c1903223-->
¿Qué es una solución? Para una ODE es una curva; aquí es una curva por cada trayectoria browniana. Si $f$ y $g$ son lipschitzianas en $x$ y crecen como máximo linealmente, $|f(x, t)| + |g(x, t)| \le C(1 + |x|)$, y $X_0$ es independiente de $W$ con $\mathbb{E}[X_0^2] < \infty$, entonces el punto inicial y la trayectoria browniana determinan de forma única la trayectoria solución (:citet:`Oksendal.2003`, teorema 5.2.1). La demostración es una versión estocástica de la iteración de Picard de la :numref:`sec_mdl-ode-existence-uniqueness`, con la isometría en lugar de la cota integral. Toda la aleatoriedad reside, por tanto, en $W$. Ejecutar la ecuación muchas veces desde el mismo punto inicial con ruido nuevo produce una nube de trayectorias como las de la :numref:`fig_mdl-dyn-sde-paths`, y lo que importa a un modelo generativo es la ley de esa nube en cada instante.

<!--en:2c0938be-->
Hay una distinción que cobrará importancia al simular. El ruido es **aditivo** si su amplitud depende solo del tiempo, $g = g(t)$, como en la plantilla de la :eqref:`eq_mdl-sde-template` y en todas las SDE de modelos de difusión de este capítulo, incluido el ejemplo de esta sección. Es **multiplicativo** si la amplitud depende del estado, $g = g(X, t)$, como en el precio de una acción cuyas fluctuaciones son proporcionales a su nivel. La diferencia parece superficial, pero decide con qué exactitud sigue una trayectoria simulada a la verdadera (:numref:`sec_mdl-sde-strong-weak`).

<!--en:11c1a042-->
### Lema de Itô

<!--en:b9dfa6b4-->
Para calcular con una SDE necesitamos la regla de la cadena: si $X$ resuelve una SDE, ¿qué ecuación satisface una función $\phi(X_t, t)$? La regla de la cadena ordinaria daría $d(W^2) = 2W\,dW$, y sabemos que esto es erróneo, puesto que $\int_0^t 2W\,dW = W_t^2 - t$ por la :eqref:`eq_mdl-sde-wdw`. Falta algo.

<!--en:ab8ee5bc-->
Un solo paso de un paseo aleatorio muestra de dónde proviene el término que falta y cuál es para otras funciones. Tomemos $\phi(x) = x^2$ y un paso $\pm\sqrt{\Delta t}$ desde $x$, cada signo con probabilidad $\tfrac12$. El promedio de $\phi$ tras el paso es

<!--en:3a685135-->
puesto que $\phi'' = 2$. El aumento proviene del cuadrado del paso, que en un lanzamiento de moneda vale siempre $\Delta t$ y que la regla de la cadena ordinaria descarta.

<!--en:7e430f27-->
Con $x = 0.7$ y $\Delta t = 0.25$, el paso cae en $0.2$ o en $1.2$, donde $\phi$ vale $0.04$ o $1.44$. El promedio $0.74$ supera a $\phi(0.7) = 0.49$ en $0.25 = \Delta t$ (:numref:`fig_mdl-dyn-ito-jensen`). Una función convexa gana con el ruido simétrico y, dado que el cuadrado de un incremento browniano es de orden $dt$, la ganancia por unidad de tiempo, $\tfrac12\phi''$, no se anula en el límite.

<!--en:f140fa45-->
![La corrección de Itô como brecha de Jensen. Un paso de $\pm\sqrt{\Delta t}$ desde $x$ lleva a una función convexa $\phi$ a un promedio que supera a $\phi(x)$ en $\tfrac12\phi''(x)\,\Delta t$; aquí $\phi=x^2$, $x=0.7$, $\Delta t=0.25$, y la brecha es $0.25$.](../img/mdl-dyn-ito-jensen.svg)

<!--en:0330b8ed-->
La fórmula general surge del mismo cálculo. Sea $X$ una solución de $dX = f\,dt + g\,dW$ y sea $\phi(x, t)$ suave. Un pequeño cambio de $\phi$, desarrollado hasta segundo orden porque el primer orden ya no basta, es

<!--en:02647c3f-->
Sustituimos $dX = f\,dt + g\,dW$ y desarrollamos $(dX)^2$ con la tabla de la :eqref:`eq_mdl-sde-ito-table`:

<!--en:e44c5aa2-->
El término de deriva y el término cruzado se anulan, y el término de ruido sobrevive en el primer orden. Al agrupar términos obtenemos la regla de la cadena del cálculo estocástico. Lo que hemos presentado es una deducción heurística, por lo que enunciamos el resultado como teorema sin demostración.

<!--en:7e9636b5-->
**Teorema (lema de Itô).** *Sea $X$ una solución de $dX = f\,dt + g\,dW$ bajo las condiciones de la subsección anterior, y sea $\phi \in C^{1,2}$, una vez continuamente diferenciable respecto al tiempo y dos veces respecto al estado. Entonces $Y_t = \phi(X_t, t)$ satisface*

<!--en:d515740c-->
Esta es la fórmula fundamental de la materia: la regla de la cadena ordinaria más la mitad de la segunda derivada multiplicada por la tasa a la que llega la varianza. El nuevo término $\tfrac12 g^2 \phi_{xx}\,dt$ se denomina **corrección de Itô**. La demostración debe controlar los términos de residuo del desarrollo de Taylor en media cuadrática (:citet:`Oksendal.2003`, capítulo 4) y requiere ambas derivadas respecto al estado: el lema no se aplica tal cual a una función con un punto anguloso, como $\phi(x) = |x|$.

<!--en:9f2202fa-->
**Ejemplo 1: $W^2$.** Tomemos $X = W$ (de modo que $f = 0$, $g = 1$) y $\phi(x) = x^2$. El lema da $d(W^2) = 2W\,dW + dt$, con el término $dt$ que la regla de la cadena ordinaria descartaba. En forma integral, esto es $W_t^2 = \int_0^t 2W_s\,dW_s + t$, que vuelve a ser la :eqref:`eq_mdl-sde-wdw`. Una sola línea del lema ha sustituido a las sumas telescópicas.

<!--en:4a7dcef9-->
Podemos observar cómo se acumula la corrección. En cualquier cuadrícula, la brecha entre $W_t^2$ y la suma en el extremo izquierdo para $\int_0^t 2W\,dW$ es telescópica, $W_t^2 - \sum_{t_i < t} 2W_{t_i}\Delta W_i = \sum_{t_i < t} (\Delta W_i)^2$, de modo que coincide con la variación cuadrática acumulada y debe seguir la recta $t$. Reutilizamos la trayectoria de las sumas izquierda y derecha.

<!--en:65e79715-->
La curva etiquetada como «naive» es la integral de Itô $\int_0^t 2W\,dW$, que la regla de la cadena ordinaria tomaría por $W_t^2$. Queda por debajo de $W_t^2$, y sumarle $t$ vuelve a hacerlas coincidir. A lo largo de toda la trayectoria, la brecha suele mantenerse a menos de unos $0.1$ de $t$, ya que, por la demostración de la :eqref:`eq_mdl-sde-qv`, su desviación estándar en el instante $t$ es $\sqrt{2t\,\Delta t} \le 0.045$ en esta cuadrícula. En $t = 1$, la brecha es la suma de incrementos al cuadrado que imprimió la celda anterior.

<!--en:af10d78e-->
**Ejemplo 2: movimiento browniano geométrico.** La SDE $dX = \mu X\,dt + \nu X\,dW$ con $X_0 > 0$ modela una magnitud que crece a tasa media $\mu$ con un ruido proporcional a su tamaño. Es el modelo de Samuelson para el precio de una acción :cite:`Samuelson.1965`, sobre el que se apoya la fórmula de valoración de opciones de Black y Scholes :cite:`Black.Scholes.1973`. Su ruido es multiplicativo. Aplicamos el lema a $\phi(x) = \log x$, con $\phi' = 1/x$, $\phi'' = -1/x^2$ y $g^2 = \nu^2 x^2$. El logaritmo solo es suave para $x > 0$, así que supongamos por el momento que $X$ permanece positivo:

<!--en:91a7fa37-->
La fórmula que obtenemos es positiva, y aplicarle el lema como función de $W_t$ y $t$ confirma que resuelve la ecuación, lo que elimina el supuesto. El término $-\tfrac12\nu^2$ es la corrección con $\phi'' < 0$: una función cóncava pierde con el ruido simétrico. Por tanto, el ruido rebaja la tasa de crecimiento típica $\mu - \tfrac12\nu^2$ por debajo de la tasa de crecimiento media $\mu$, y el ejercicio :exref:`ex_mdl-sdes-geometric-brownian-motion-correction` muestra cuánto llegan a separarse la media y la mediana de $X_t$. Mediremos los errores de simulación frente a esta solución exacta.

<!--en:02564ffd-->
En varias dimensiones el patrón es el mismo y damos el resultado por sentado :cite:`Oksendal.2003`. Para $d\mathbf{X} = \mathbf{f}\,dt + \mathbf{G}\,d\mathbf{W}$ con $\mathbf{X} \in \mathbb{R}^d$, una matriz $\mathbf{G}$ y un movimiento browniano $\mathbf{W}$ cuyas coordenadas son movimientos brownianos escalares independientes, la tabla de multiplicación es $dW_i\, dW_j = \delta_{ij}\,dt$, y una función $\phi$ dos veces continuamente diferenciable satisface

<!--en:c8cc6353-->
La corrección pondera cada segunda derivada por la tasa de covarianza $\mathbf{G}\mathbf{G}^\top$ del ruido. Las SDE de modelos de difusión de este capítulo tratan todas las coordenadas por igual, $\mathbf{G} = g(t)\,\mathbf{I}$, y para ellas se reduce a $\tfrac12 g(t)^2 \sum_i \partial^2\phi/\partial x_i^2\; dt$, un múltiplo del laplaciano de $\phi$. La siguiente sección necesita el lema en esta forma.

<!--en:11c515af-->
## El proceso de Ornstein-Uhlenbeck

<!--en:af719b6c-->
El ejemplo que venimos siguiendo recibe ahora su nombre y su solución. El
proceso de Ornstein-Uhlenbeck (OU) :cite:`Uhlenbeck.Ornstein.1930` es

<!--en:780b2058-->
la ODE de decaimiento $\dot{x} = -\theta x$ de la :numref:`sec_mdl-linear-odes-stability`
a la que se añade ruido de amplitud constante $g$. Sus autores la plantearon para
describir la velocidad de una partícula impulsada por choques con moléculas y frenada
por la fricción. La deriva atrae de vuelta hacia cero las desviaciones a tasa $\theta$,
mientras que el ruido genera nuevas perturbaciones de forma continua
(:numref:`fig_mdl-dyn-ou-mean-reversion`). La recurrencia del inicio corresponde a este
proceso con $\theta = 1$ y $g = \sqrt{2}$, que avanza sobre una cuadrícula de paso
$h = 0.01$ con la deriva fija en cada paso: cada iteración multiplica por
$1 - \theta h = 0.99$ y suma un ruido de desviación estándar $g\sqrt{h} = \sqrt{0.02}$.

<!--en:d507611c-->
![Reversión a la media. La deriva $-\theta x$ (flechas) atrae cada trayectoria hacia $0$ a tasa $\theta=1$, mientras que el ruido de amplitud $g=\sqrt2$ la mantiene en movimiento; las trayectorias que parten de tres puntos iniciales los olvidan tras unos pocos múltiplos de $1/\theta$ y luego fluctúan dentro de la banda de dos desviaciones estándar de la distribución límite, $\pm2\sqrt{g^2/2\theta}=\pm2$ (etiquetada como «stationary»). A la derecha: su densidad.](../img/mdl-dyn-ou-mean-reversion.svg)

<!--en:84154bbb-->
### El núcleo de transición

<!--en:78af57e3-->
El proceso OU es una de las pocas SDE cuya distribución se conoce en forma cerrada en
todo instante, y por eso los modelos de difusión se construyen sobre él. La distribución
de $X_t$ dado el valor inicial $X_0 = x_0$, vista como función de dicho inicio, se
denomina *núcleo de transición* (en inglés, transition kernel; sin relación con los
núcleos de una convolución). Para el proceso OU es gaussiana. De todos los resultados
de esta sección, este es el que más se utiliza en el resto del libro.

<!--en:64c36531-->
**Proposición (núcleo de transición del proceso OU).** *Para el proceso OU de la
:eqref:`eq_mdl-sde-ou`,*

<!--en:93858840-->
**Demostración.** El factor integrante $e^{\theta t}$ resolvió la ecuación de
decaimiento con una entrada en la :numref:`subsec_mdl-ode-driven-linear` (mediante la
fórmula de variación de las constantes), y también funciona cuando la entrada es ruido.
Aplicamos el lema de Itô (:eqref:`eq_mdl-sde-ito-lemma`) a $\phi(x, t) = e^{\theta t} x$,
para la cual $\phi_t = \theta e^{\theta t} x$, $\phi_x = e^{\theta t}$ y
$\phi_{xx} = 0$, de modo que no hay corrección:

<!--en:3eb10e7a-->
La deriva se cancela y, al integrar de $0$ a $t$ y multiplicar por $e^{-\theta t}$,
obtenemos

<!--en:b8331baa-->
La integral restante tiene un integrando determinista, por lo que es un límite de sumas
ponderadas de incrementos gaussianos independientes y resulta gaussiana con media cero
(damos por hecho que los límites en media cuadrática de variables gaussianas son
gaussianos). La isometría de Itô (:eqref:`eq_mdl-sde-ito-isometry`) proporciona su
varianza:

<!--en:e089bc74-->
La solución de la :eqref:`eq_mdl-sde-ou-solution` se interpreta como una memoria que se
desvanece. El valor inicial decae a tasa $\theta$, y un impulso de ruido del instante $s$
sobrevive con peso $e^{-\theta(t-s)}$: el ruido reciente cuenta y el antiguo se olvida.
En la recurrencia, un impulso de hace $k$ pasos sobrevive con peso
$0.99^k \approx e^{-0.01k}$. Todas las secciones posteriores, así como la
:numref:`sec_diffusion-gaussian-paths` del texto principal, escriben el núcleo con dos
coeficientes, el factor de la media y la desviación estándar,

<!--en:c67668ee-->
Los datos intervienen solo a través de la media $\alpha_t x_0$, y el ruido solo a través
de la varianza $\sigma_t^2$. Para el ejemplo de esta sección ($\theta = 1$,
$g = \sqrt{2}$, $\sigma_t^2 = 1 - e^{-2t}$) iniciado en $x_0 = 2$, el núcleo es
$\mathcal{N}(1.213,\, 0.795^2)$ en $t = 0.5$, $\mathcal{N}(0.736,\, 0.930^2)$ en $t = 1$
y $\mathcal{N}(0.037,\, 1.000^2)$ en $t = 4$. Como el núcleo es gaussiano en todo
instante y para cualquier valor inicial, todo lo relativo al estado con ruido dado su
inicio se conoce en forma cerrada, incluido el gradiente de su log-densidad,
$-(x-\alpha_t x_0)/\sigma_t^2$. Veremos que la generación depende precisamente de este
gradiente.

<!--en:923c6380-->
La recurrencia es solo una discretización del proceso, de modo que su nube de puntos
debe seguir de cerca al núcleo, aunque no necesariamente de forma exacta. La ejecutamos
como un bucle sencillo sobre $10{,}000$ copias de $x_0 = 2$, guardamos la nube en cinco
instantes e imprimimos su media y su desviación estándar junto a $2\alpha_t$ y
$\sigma_t$, así como la fracción de la nube contenida en $2\alpha_t \pm 2\sigma_t$.

<!--en:dc3d66c6-->
Las medias y las desviaciones estándar coinciden con el núcleo en un margen de dos o tres
errores estándar (alrededor de $0.01$ para la media y $0.007$ para la desviación
estándar con $10{,}000$ muestras). Aproximadamente el $95\%$ de la nube se mantiene
dentro de la banda en todo instante, como en cualquier distribución gaussiana. La nube
que empezó concentrada en el punto $2$ se ensancha rápidamente y luego deja de
expandirse. Con este tamaño de muestra no se aprecia el efecto de la discretización.

<!--en:59f58997-->
### La distribución estacionaria

<!--en:ca240089-->
Un proceso directo debe olvidar su punto de partida, y el núcleo de la
:eqref:`eq_mdl-sde-ou-kernel` muestra que el proceso OU lo hace. Cuando $t \to \infty$,
la media $x_0 e^{-\theta t}$ decae a cero y la varianza tiende a $g^2/(2\theta)$, por
lo que

<!--en:e218d924-->
Este es el destino final, idéntico para cualquier conjunto de datos, que exigía la
:numref:`sec_mdl-why-randomness`. El límite es más que un punto de llegada: un proceso
que parte de esa distribución permanece en ella, y una distribución con esta propiedad
se llama *estacionaria*. Para comprobarlo, sea $X_0 \sim \mathcal{N}(0, g^2/2\theta)$
independiente de $W$. Por la :eqref:`eq_mdl-sde-ou-solution`, $X_t$ es entonces la suma
de $X_0 e^{-\theta t}$ y una variable gaussiana independiente de varianza $\sigma_t^2$,
por lo que es gaussiana con media cero y varianza

<!--en:abf917f1-->
El decaimiento del valor inicial elimina tanta varianza como añade el ruido. ¿Cuánto
tarda en olvidarse el inicio? Su escala temporal es $1/\theta$, el *tiempo de
relajación*, y tras unos pocos múltiplos de este valor, $e^{-\theta t}$ resulta
despreciable. En el ejemplo de esta sección, $g^2/2\theta = 1$ y $1/\theta = 1$, de
modo que la distribución estacionaria es $\mathcal{N}(0, 1)$, y en $t = 4$ la media ya
había caído de $2$ a $0.037$.

<!--en:05714b79-->
La recurrencia tiene su propia distribución estacionaria, ligeramente distinta. Un paso
lleva una varianza $v$ a $(1 - \theta h)^2 v + g^2 h$. A partir de $v = 1$, un paso del
ejemplo de esta sección produce $0.9801 + 0.02 = 1.0001$, algo más que $1$, y el punto
fijo de la aplicación es

<!--en:c7caefea-->
Por tanto, la recurrencia se estabiliza medio por ciento por encima de la
varianza exacta $1$. Ninguna nube de $10{,}000$ puntos permite distinguir ese medio por
ciento, pero el cálculo a mano sí. Este es el primer indicio de un error de
discretización, y la :numref:`sec_mdl-sde-strong-weak` muestra que disminuye en
proporción a $h$.

<!--en:5aebc59f-->
### La normalización con preservación de varianza

<!--en:fbcfb4d3-->
La varianza estacionaria $g^2/2\theta$ es un parámetro libre, y los modelos de difusión
la fijan en $1$ eligiendo

<!--en:2b5e9e1b-->
El ejemplo de esta sección adopta esta elección. Con ella se tiene
$\sigma_t^2 = 1 - \alpha_t^2$, de modo que un solo coeficiente describe el núcleo.

<!--en:d3cf7cdc-->
Hasta ahora el inicio era un único número $x_0$. Sea ahora una muestra $X_0$ extraída
de los datos. En distribución, la solución de la :eqref:`eq_mdl-sde-ou-solution` se
escribe entonces como $X_t = \alpha_t X_0 + \sqrt{1 - \alpha_t^2}\,\epsilon$, con una
variable gaussiana estándar $\epsilon$ independiente de $X_0$. La distribución de este
$X_t$, que corresponde al núcleo promediado sobre los datos, se denomina *marginal* en
el instante $t$. La mayoría de los artículos la escriben con otra letra: siguen el
modelo probabilístico de difusión con eliminación de ruido (DDPM) de
:citet:`ho2020denoising`, el modelo de difusión en tiempo discreto de la
:numref:`sec_diffusion-gaussian-paths`, que usa $\bar{\alpha}_t$ para nuestro
$\alpha_t^2 = e^{-2\theta t}$. El texto principal adopta esa notación, y aquí hacemos
lo mismo:

<!--en:298e5a08-->
La marginal es una combinación ponderada de los datos y ruido nuevo, con pesos cuyos
cuadrados suman uno. Supongamos que los datos tienen media cero y varianza unitaria. Al
tomar varianzas de los dos términos independientes obtenemos

<!--en:5752e78a-->
Esto es lo que significa **preservación de varianza** (en inglés, variance-preserving,
VP). Para datos de varianza unitaria, la varianza marginal es igual a $1$ en todo
instante, no solo en el límite. El proceso transfiere varianza de los datos al ruido
(una fracción $\bar{\alpha}_t$ aún aportada por los datos y $1 - \bar{\alpha}_t$ ya
sustituida por ruido) sin alterar el total. El nombre solo es exacto para datos con
varianza unitaria: para datos de varianza $s^2$, la varianza marginal evoluciona de
$s^2$ a $1$ (ejercicio :exref:`ex_mdl-sdes-variance-preservation-exactly`), de modo que
la escala de los datos importa. Las imágenes escaladas a $[-1, 1]$, como en la
:numref:`sec_diffusion-denoising`, tienen una varianza inferior a uno, mientras que los
modelos de difusión latente reescalan sus variables latentes para que tengan
aproximadamente varianza unitaria :cite:`Rombach.Blattmann.Lorenz.ea.2022`.

<!--en:ee8a9630-->
La varianza se conserva, pero la forma de la distribución no. Tomemos datos que valen
$\pm 1$ con probabilidad $\tfrac12$ cada uno, como el resultado de lanzar una moneda.
Su cuarto momento es $1$, frente a $3$ en una gaussiana estándar, y a lo largo del
proceso crece según $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2$, que vale $2.264$ en
$t = 0.25$ y $2.963$ en $t = 1$ para el ejemplo de esta sección (mismo ejercicio). La
moneda se transforma en una campana de Gauss sin que su varianza cambie en ningún
momento.

<!--en:88cc19c8-->
Los modelos de difusión suelen permitir que la tasa varíe con el tiempo. La **VP-SDE**
de la difusión basada en score :cite:`song2021score`,

<!--en:f9c3b012-->
es un proceso OU con tasa dependiente del tiempo $\theta(t) = \beta(t)/2$ y amplitud de
ruido $g(t)^2 = \beta(t)$; el ejemplo de esta sección corresponde a la programación
constante $\beta = 2$. Mantiene $g^2 = 2\theta$ en todo instante, de modo que la
varianza permanece en $1$ a lo largo de toda la programación, y su marginal viene dada
por la :eqref:`eq_mdl-sde-vp-marginal` con $\bar{\alpha}_t = e^{-\int_0^t \beta(s)\,ds}$
(el ejercicio :exref:`ex_mdl-sdes-exact-vp-discretization` demuestra que sus
transiciones son gaussianas exactas). Esta es la trayectoria con preservación de
varianza de la :numref:`sec_diffusion-gaussian-paths`, el proceso directo que un modelo
de difusión aprende a invertir.

<!--en:3bce61f4-->
## Simulación

<!--en:46dcb863-->
### El esquema de Euler-Maruyama

<!--en:6a836bb8-->
La mayoría de las SDE no tienen solución en forma cerrada, por lo que debemos simularlas. La recurrencia ya muestra cómo hacerlo. Para simular la :eqref:`eq_mdl-sde-general` en una malla $t_n = n\,\Delta t$, congelamos los coeficientes durante cada paso, como hace Euler explícito para las ODE (:numref:`sec_mdl-euler-runge-kutta`), y añadimos un impulso gaussiano cuyo tamaño viene dado por la forma de los incrementos de la :eqref:`eq_mdl-sde-increment`. La actualización de **Euler-Maruyama** :cite:`Maruyama.1955` es

<!--en:e1ff17da-->
donde $\hat{X}_n$ aproxima a $X_{t_n}$ y $\hat X_0 = X_0$. El impulso escala como $\sqrt{\Delta t}$, ya que cualquier otro exponente hace que el ruido se anule o explote en el límite (:numref:`sec_mdl-wiener-process`), y con $g = 0$ el esquema se reduce a Euler explícito.

<!--en:241ee22c-->
Para el proceso OU, el paso adopta la forma

<!--en:c065d864-->
donde la segunda forma corresponde al ejemplo de esta sección con $\Delta t = h = 0.01$, la recurrencia que hemos ejecutado desde el principio.

<!--en:b8a9f24c-->
Para este proceso podríamos haberlo hecho mejor. Con $g^2 = 2\theta$, el núcleo de la :eqref:`eq_mdl-sde-ou-kernel` en un intervalo es $\mathcal{N}(e^{-\theta\Delta t}x, 1 - e^{-2\theta\Delta t})$, y muestrear de él constituye el paso directo de DDPM (:numref:`sec_diffusion-gaussian-paths`), $x_k = \sqrt{1 - \beta_k}\, x_{k-1} + \sqrt{\beta_k}\,\epsilon_k$ con $\beta_k = 1 - e^{-2\theta\Delta t}$. Por tanto, el paso de DDPM es exacto para cualquier tamaño de paso, y el método de Euler-Maruyama es su aproximación de primer orden. Con $\theta = 1$ y $\Delta t = 0.01$, el paso exacto multiplica por $e^{-0.01} = 0.99005$ y añade ruido de varianza $\beta_k = 1 - e^{-0.02} = 0.0198$, frente a $0.99$ y $0.02$. No deben confundirse las dos betas: la $\beta_k$ del paso es la fracción de la varianza que un paso sustituye por ruido, aproximadamente $\beta(t)\,\Delta t$ para la tasa $\beta(t)$ de la :eqref:`eq_mdl-sde-vp-sde`, aquí $0.0198$ frente a $2 \cdot 0.01$. Los pasos exactos requieren una ecuación lineal (ejercicio :exref:`ex_mdl-sdes-exact-vp-discretization`). Una deriva general carece de ley de transición en forma cerrada, y el esquema aproximado es todo lo que tenemos.

<!--en:c19c3a1c-->
La función auxiliar siguiente implementa la :eqref:`eq_mdl-sde-em` para todo un lote de trayectorias. Recibe los incrementos $\Delta W$ como argumento, de modo que dos simulaciones pueden impulsarse con el mismo ruido. Lo necesitaremos de inmediato: con el ruido activado, el propio concepto de «error» requiere una definición, y existen dos.

<!--en:bb80f981-->
### Convergencia fuerte y débil

<!--en:9cd8bc55-->
Una trayectoria simulada es aleatoria, y la verdadera también. Las dos definiciones de error difieren en lo que comparan: trayectorias o leyes, los dos tipos de afirmación que distinguió el experimento de la banda.

<!--en:64820ec8-->
Sea $N = T/\Delta t$ el número de pasos, de modo que $\hat{X}_N$ aproxima a $X_T$. Impulsemos el esquema y la solución exacta con los mismos incrementos brownianos. El **error fuerte** $\mathbb{E}\,|\hat{X}_N - X_T|$ mide el seguimiento trayectoria a trayectoria: ¿sigue la trayectoria simulada a la trayectoria verdadera impulsada por ese ruido? El **error débil** $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)|$, para funciones de prueba suaves $\varphi$, mide únicamente si la ley en el instante $T$ resulta correcta. Un modelo generativo necesita exactitud débil, ya que solo utiliza las muestras en el instante final. La exactitud fuerte importa cuando las trayectorias se acoplan entre resoluciones, como en Monte Carlo multinivel, que construye la mayor parte de su estimación con trayectorias gruesas baratas y la corrige con unas pocas trayectorias finas costosas (ejercicio :exref:`ex_mdl-sdes-multilevel-monte-carlo`). La :numref:`fig_mdl-dyn-strong-weak` muestra ambas nociones una junto a otra.

<!--en:5afb5655-->
![Convergencia fuerte frente a convergencia débil del método de Euler-Maruyama en el ejemplo de esta sección desde $X_0=2$ en $[0,1]$. Izquierda: una trayectoria gruesa ($16$ pasos, naranja) frente a una referencia fina ($4096$ pasos, azul) impulsadas por los mismos incrementos brownianos; la banda inferior amplía su diferencia en los instantes de la malla gruesa, que es lo que mide el error fuerte. Derecha: los histogramas finales de $20{,}000$ trayectorias con ambos tamaños de paso casi coinciden entre sí y con la ley exacta (negro), aunque con $16$ pasos la varianza resulta aproximadamente un $4\%$ demasiado grande.](../img/mdl-dyn-strong-weak.svg)

<!--en:af6c929a-->
Un esquema tiene orden fuerte $p$ si su error fuerte es como máximo $C\,\Delta t^{p}$, y de manera análoga para el orden débil $p$. Los órdenes del método de Euler-Maruyama son clásicos.

<!--en:4e84df19-->
**Teorema (órdenes de Euler-Maruyama; enunciado sin demostración).** *Sean $f$, $g$ y $\varphi$ funciones suaves, con las condiciones de crecimiento y los momentos de $X_0$ que :citet:`Kloeden.Platen.1992` precisan.*

<!--en:29dc6d4b-->
1. *El método de Euler-Maruyama tiene orden fuerte $\tfrac12$:
   $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^{1/2}$.*

<!--en:96f1c7f2-->
2. *Si el ruido es aditivo, $g = g(t)$, el orden fuerte es $1$:
   $\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t$.*

<!--en:d6c24f09-->
3. *El orden débil es $1$, tanto para ruido aditivo como multiplicativo:
   $|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t$.*

<!--en:ad330462-->
Un recuento de los errores de un solo paso explica los exponentes. No constituye una demostración: suma los errores de cada paso como si cada uno permaneciera donde se cometió, mientras que las demostraciones también deben controlar cómo la dinámica posterior arrastra un error temprano.

<!--en:a5f62fe5-->
El método de Euler-Maruyama congela $g$ durante el paso, pero $g$ varía con la trayectoria. En un instante $s$ dentro del paso, la trayectoria se ha desplazado aproximadamente $g\,(W_s - W_{t_n})$, por lo que el coeficiente de ruido allí vale aproximadamente $g + g\,\partial_x g\,(W_s - W_{t_n})$. El término principal que el esquema omite es la integral de la segunda parte respecto a $dW$, que corresponde a la :eqref:`eq_mdl-sde-wdw` para el movimiento browniano $W_s - W_{t_n}$ que comienza de nuevo en $t_n$:

<!--en:d3e1ae72-->
El esquema de Milstein reincorpora este término :cite:`Milstein.1975`. Su factor aleatorio refleja la regla de los cuadrados vista paso a paso: $(\Delta W)^2 = \Delta t$ se cumple en las sumas, pero en cada paso discrepa en una cantidad de media cero y tamaño $\Delta t$. Los $N = T/\Delta t$ pasos aportan términos no correlacionados de este tipo, que se suman como un paseo aleatorio hasta alcanzar $\sqrt{N}\,\Delta t = \sqrt{T\,\Delta t}$. Eso equivale a un orden $\tfrac12$.

<!--en:f2f660d0-->
En el caso de ruido aditivo, $\partial_x g = 0$ elimina este término. Los siguientes términos estocásticos omitidos tienen tamaño $\Delta t^{3/2}$ por paso y se acumulan hasta $\sqrt{N}\,\Delta t^{3/2} = O(\Delta t)$, al igual que los restos deterministas, $N\,\Delta t^2 = O(\Delta t)$, por lo que el orden es $1$. Para el error débil solo importan las medias: todo término estocástico omitido tiene media cero, el sesgo de un paso es de orden $\Delta t^2$ y $N$ pasos producen $O(\Delta t)$, sea cual sea el ruido.

<!--en:9d6d27ac-->
Medimos ambos órdenes fuertes con el mismo ruido. Comparamos el movimiento browniano geométrico ($\mu = \nu = 1$, $X_0 = 1.5$) con su solución exacta de la :eqref:`eq_mdl-sde-gbm`, y el ejemplo de esta sección desde $X_0 = 2$ con una referencia en una malla de $4096$ pasos, ya que la integral de ruido en su solución exacta de la :eqref:`eq_mdl-sde-ou-solution` también solo puede evaluarse en una malla. Los incrementos gruesos son sumas de incrementos finos consecutivos, de modo que cada resolución observa la misma trayectoria browniana.

<!--en:49423cff-->
Las pendientes medidas están cerca de $1$ para el proceso OU con ruido aditivo y cerca de $\tfrac12$ para el movimiento browniano geométrico con ruido multiplicativo, los dos órdenes fuertes del teorema. Ambas curvas tienen alturas distintas porque los procesos poseen escalas diferentes. Lo que se puede comparar es cómo descienden: reducir el paso a la mitad divide por dos el error del proceso OU y divide el del movimiento browniano geométrico por aproximadamente $\sqrt{2}$.

<!--en:15edc738-->
Para el orden débil no se necesita muestreo. El método de Euler-Maruyama aplicado al proceso OU es una recursión lineal gaussiana: si $\hat{X}_n$ es gaussiana, también lo es $\hat{X}_{n+1}$. Así, la marginal simulada es gaussiana en cada paso, con media y varianza

<!--en:1c30aaeb-->
La media se multiplica por $1 - \theta\Delta t$ en cada paso, mientras que la solución exacta multiplica por $e^{-\theta\Delta t}$ ($0.900$ frente a $0.905$ para $\Delta t = 0.1$). La recursión de la varianza suma una serie geométrica, $v_n = g^2\Delta t\,(1 - a^{2n})/(1 - a^2)$ con $a = 1 - \theta\Delta t$ y $v_0 = 0$, cuyo límite es el punto fijo $v_\infty$ hallado antes. Evaluar estas expresiones en forma cerrada en $T = 1$ desde $X_0 = 2$ para seis números de pasos proporciona los errores de la ley simulada sin error de muestreo que desdibuje sus pendientes.

<!--en:bb422d4f-->
Con $10$ pasos, la ley simulada tiene media $0.697$ y varianza $0.925$, frente a los valores exactos $0.736$ y $0.865$ (el núcleo $\mathcal{N}(0.736,\, 0.930^2)$ de antes), y con $320$ pasos alcanza $0.735$ y $0.866$. Ambas pendientes ajustadas son $1.01$: dividir el paso a la mitad reduce a la mitad el error de la ley simulada, lo que corresponde al orden débil $1$.

<!--en:cf934efd-->
El mismo cálculo para el movimiento browniano geométrico también da orden débil $1$, de modo que el ruido multiplicativo cuesta medio orden en las trayectorias y nada en la ley. Un esquema que parece más exacto puede incluso converger a la ecuación equivocada: el método de Heun, que promedia el coeficiente de ruido a lo largo del paso, converge a la solución de Stratonovich en lugar de la de Itô (ejercicio :exref:`ex_mdl-sdes-ito-versus-stratonovich`).

<!--en:78628b03-->
La simulación produce muestras del proceso directo, y el núcleo proporciona su ley desde un único punto inicial. La generación exige más. Los datos no son un solo punto: la marginal $p_t$ de los datos con ruido es el núcleo promediado sobre todos los puntos iniciales y, para datos reales que solo conocemos mediante muestras, no tiene forma cerrada. Sin embargo, invertir el proceso requerirá el gradiente de $\log p_t$, la magnitud que pudimos escribir para un solo inicio, y hasta ahora ni siquiera disponemos de una ecuación que satisfaga $p_t$.

<!--en:30ac03ff-->
## Resumen

<!--en:3b0da499-->
Un proceso directo debe olvidar su punto de partida, algo que ningún flujo
determinista puede hacer, por lo que está impulsado por ruido. El ruido que
sobrevive al límite de pasos pequeños tiene tamaño $\sqrt{\Delta t}$, y los
cuadrados de sus incrementos suman el tiempo transcurrido, $(dW)^2 = dt$. Por
tanto, una integral respecto a $dW$ depende del punto donde se evalúe el
integrando; la elección del extremo izquierdo de Itô le confiere media cero y
la isometría $\mathbb{E}[(\int H\,dW)^2] = \int \mathbb{E}[H^2]\,ds$. Por la
misma razón, la regla de la cadena incorpora la corrección
$\tfrac12 g^2 \phi_{xx}\,dt$. Con estas herramientas se resuelve el proceso de
Ornstein-Uhlenbeck $dX = -\theta X\,dt + g\,dW$: dado su punto inicial $x_0$,
es gaussiano en todo instante, con media $x_0 e^{-\theta t}$ y varianza
$\tfrac{g^2}{2\theta}(1 - e^{-2\theta t})$, y con $g^2 = 2\theta$ constituye el
proceso directo con preservación de varianza de los modelos de difusión. Las
ecuaciones sin forma cerrada se simulan con el método de Euler-Maruyama, que
combina el paso de Euler con un impulso de tamaño $\sqrt{\Delta t}$; este
esquema sigue las trayectorias con orden $1$ para ruido aditivo y orden
$\tfrac12$ para ruido multiplicativo, y reproduce las distribuciones con orden
$1$ en ambos casos.

<!--en:2294243a-->
## Ejercicios

<!--en:92f8c4cc-->
1. **Variación total infinita.** La variación total de una trayectoria $x$ a lo
   largo de una partición $0 = t_0 < t_1 < \cdots < t_n = t$ es
   $V_n = \sum_i |x(t_{i+1}) - x(t_i)|$. Las integrales por trayectoria
   $\int H\,dx$, definidas como límites de sumas $\sum_i H(s_i)\,\Delta x_i$
   con puntos de evaluación arbitrarios $s_i \in [t_i, t_{i+1}]$, existen para
   toda función continua $H$ cuando $V_n$ permanece acotada a medida que se
   refina la malla.
    1. Tome $x = W$ y use la partición uniforme con $\Delta t_i = t/n$. Calcule
       $\mathbb{E}[V_n]$ y $\textrm{Var}(V_n)$ con
       $\mathbb{E}|\xi| = \sqrt{2/\pi}$ para $\xi \sim \mathcal{N}(0, 1)$, y
       concluya que $V_n \to \infty$ en probabilidad cuando $n \to \infty$.
    1. Sea $x$ continua con $V_n \le V$ para toda partición. Demuestre que
       $\max_i |\Delta x_i| \to 0$ a medida que se refina la malla y deduzca
       que $\sum_i (\Delta x_i)^2 \le \max_i |\Delta x_i| \cdot V \to 0$: una
       trayectoria así tiene variación cuadrática nula. ¿Por qué ofrece
       entonces la :eqref:`eq_mdl-sde-qv` una segunda demostración de que las
       trayectorias brownianas tienen variación total no acotada?
    1. Sea $x$ continua con variación total acotada. Demuestre que tanto las
       sumas en el extremo izquierdo $\sum_i x(t_i)\,\Delta x_i$ como las sumas
       en el extremo derecho $\sum_i x(t_{i+1})\,\Delta x_i$ convergen a
       $\tfrac12\left(x(t)^2 - x(0)^2\right)$. Compárelas con los dos límites
       para $x = W$ de la :numref:`sec_mdl-ito-integral`. ¿Qué paso de su
       argumento falla para una trayectoria browniana?
   :exlabel:`ex_mdl-sdes-infinite-total-variation`

<!--en:009f2a64-->
1. [code] **Escalamiento browniano y tiempos de salida.**
    1. Para $c > 0$, sea $\tilde{W}_t = W_{ct}/\sqrt{c}$. Compruebe las
       propiedades 1 a 4 de la :numref:`sec_mdl-wiener-process` y concluya que
       $\tilde{W}$ es un movimiento browniano. ¿Qué propiedad del paseo con
       pasos $\pm\sqrt{\Delta t}$ queda así establecida de forma exacta?
    1. Sea $\tau_a$ el primer instante en que $|W_t|$ alcanza un nivel $a > 0$.
       Use (a) para demostrar que $\tau_a$ tiene la misma distribución que
       $a^2 \tau_1$, de modo que $\mathbb{E}[\tau_a] = a^2\, \mathbb{E}[\tau_1]$.
    1. Si se da por sentado que $\mathbb{E}[\tau_1] = 1$ (se sigue de
       $\mathbb{E}[W_{\tau}^2] = \mathbb{E}[\tau]$, consecuencia de la
       :eqref:`eq_mdl-sde-wdw` y de la media cero de la integral de Itô hasta
       un tiempo de parada), simule $4{,}000$ paseos con pasos gaussianos de
       varianza $\Delta t = 10^{-3}$ y estime $\mathbb{E}[\tau_a]$ para
       $a = 0.5, 1, 2$, con sus errores estándar de Monte Carlo. Las
       estimaciones suelen quedar ligeramente por encima de $a^2$, sobre todo
       para valores pequeños de $a$. Explique el signo del sesgo a partir de
       cómo un paseo discreto cruza un nivel e indique cómo escala con $a$ y
       $\Delta t$.
    1. En el experimento del texto, algo más de la mitad de las trayectorias
       permanecen dentro de $\pm 2\sqrt{t}$ en los $500$ instantes de la
       cuadrícula. Use (a) para demostrar que esta fracción solo depende del
       número $n$ de instantes de la cuadrícula y no de la longitud del
       intervalo. Mídala para $n = 50$, $500$ y $5000$. ¿Por qué factor
       disminuye cada vez que $n$ se multiplica por diez, y qué indica esto
       sobre el límite $n \to \infty$?
   :exlabel:`ex_mdl-sdes-brownian-scaling-exit-times`

<!--en:4753adec-->
1. **Movimiento browniano geométrico y la corrección $-\nu^2/2$.** Considere
   $dX = \mu X\,dt + \nu X\,dW$ con $X_0 > 0$ y su solución, dada por la
   :eqref:`eq_mdl-sde-gbm`.
    1. A partir de $\mathbb{E}\big[e^{\lambda Z}\big] = e^{\lambda^2 v/2}$ para
       $Z \sim \mathcal{N}(0, v)$, demuestre que
       $\mathbb{E}[X_t] = X_0 e^{\mu t}$ y
       $\mathbb{E}[X_t^2] = X_0^2 e^{(2\mu + \nu^2) t}$. Halle la mediana de
       $X_t$.
    1. Tome $\mu = 0.1$ y $\nu = 0.6$. ¿Qué ocurre con la media, con la mediana
       y con una trayectoria típica cuando $t \to \infty$? ¿Cómo pueden
       cumplirse estas afirmaciones al mismo tiempo?
    1. ¿Para qué valores de $\nu$, con $\mu > 0$ fijo, deja de crecer la
       mediana? Compruebe la condición para los parámetros de (b) en $100$
       trayectorias simuladas con `euler_maruyama` hasta $t = 20$ con
       $\Delta t = 10^{-2}$: ¿qué fracción de las trayectorias termina por
       debajo de $X_0$ y qué fracción predice la solución exacta de la
       :eqref:`eq_mdl-sde-gbm`?

   *Adaptado de Simo Särkkä y Arno Solin,
   [Applied Stochastic Differential Equations](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf),
   ejercicio 4.3.*
   :exlabel:`ex_mdl-sdes-geometric-brownian-motion-correction`

<!--en:2d0da9b6-->
1. [code] **Orden fuerte y corrección de Milstein.** Como explica la
   :numref:`sec_mdl-sde-strong-weak`, el método de Euler-Maruyama omite el
   término de Milstein
   $\tfrac12 g\,\partial_x g\left((\Delta W)^2 - \Delta t\right)$, y su orden
   fuerte es $\tfrac12$ salvo que ese término se anule.
    1. Por la :eqref:`eq_mdl-sde-gbm`, $Y = \log X$ satisface una SDE con ruido
       aditivo. Aplique `euler_maruyama` a esa SDE con los incrementos `dW_f` y
       los tamaños de paso del experimento de orden fuerte, calcule la
       exponencial de los valores finales y mida el error fuerte respecto a
       `gbm_exact`. Explique el resultado.
    1. Use el lema de Itô para demostrar que para $dX = f(X)\,dt + g(X)\,dW$
       con $g > 0$, la variable $Y = \psi(X)$ con $\psi' = 1/g$ tiene ruido
       aditivo unitario, y halle su deriva.
    1. El esquema de Milstein :cite:`Milstein.1975` añade ese término al paso
       de Euler-Maruyama,

       $$\hat X_{n+1} = \hat X_n + f\,\Delta t + g\,\Delta W_n + \tfrac12\, g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right),$$

       con $f$, $g$ y $\partial_x g$ evaluadas en $(\hat X_n, t_n)$.
       Impleméntelo para el movimiento browniano geométrico del experimento de
       orden fuerte y mida su pendiente de orden fuerte con los mismos
       incrementos y tamaños de paso. ¿Por qué factor reduce el error fuerte en
       $\Delta t = 2^{-8}$?
   :exlabel:`ex_mdl-sdes-milstein-correction`

<!--en:2450ea4a-->
1. **Preservación de varianza exacta.** Suponga que $X_t$ sigue la
   :eqref:`eq_mdl-sde-vp-marginal` con datos $X_0$ de media cero.
    1. Suponga datos con varianza unitaria y demuestre que
       $\mathbb{E}[X_t^4] = 3 + \bar{\alpha}_t^2\left(\mathbb{E}[X_0^4] - 3\right)$.
       Particularice el resultado para datos de Rademacher $X_0 = \pm 1$ para
       obtener la predicción $3 - 2\bar{\alpha}_t^2$ del texto.
    1. El exceso de curtosis $\mathbb{E}[X^4]/\textrm{Var}(X)^2 - 3$ es cero
       para toda distribución gaussiana. ¿A qué ritmo en $t$ decae para $X_t$?
       Compare este ritmo con aquel al que la media condicional
       $\mathbb{E}[X_t \mid X_0]$ olvida los datos.
    1. Suponga en cambio que los datos tienen varianza $s^2$. Halle
       $\textrm{Var}(X_t)$. Para $s = 2$ y $\theta = 1$, ¿cuánto tiempo debe
       transcurrir para que $\textrm{Var}(X_T)$ quede a menos de un $1\%$ de la
       varianza de la distribución de referencia $\mathcal{N}(0, 1)$?
   :exlabel:`ex_mdl-sdes-variance-preservation-exactly`

<!--en:84dcc604-->
1. [code] **Itô frente a Stratonovich.** ● Las sumas en el extremo izquierdo y
   en el extremo derecho para $\int_0^t W\,dW$ suman $W_t^2$ en toda partición
   (véase la :numref:`sec_mdl-ito-integral`), de modo que su promedio es igual
   a $\tfrac12 W_t^2$. Las sumas de este tipo definen la integral de
   Stratonovich :cite:`Stratonovich.1966`, que obedece la regla de la cadena
   ordinaria.
    1. El método de Heun de la :numref:`sec_mdl-euler-runge-kutta` se extiende
       a las SDE si el término de ruido se trata como una segunda pendiente. El
       predictor es el paso de Euler-Maruyama
       $\tilde{X} = \hat X_n + f(\hat X_n)\,\Delta t + g(\hat X_n)\,\Delta W_n$,
       y el corrector promedia ambos coeficientes:

       $$\hat X_{n+1} = \hat X_n + \tfrac12\left[f(\hat X_n) + f(\tilde{X})\right]\Delta t + \tfrac12\left[g(\hat X_n) + g(\tilde{X})\right]\Delta W_n.$$

       Impleméntelo para el movimiento browniano geométrico del experimento de
       orden fuerte, con sus incrementos `dW_f` y tamaños de paso. Compare sus
       valores finales con la solución exacta de Itô de la
       :eqref:`eq_mdl-sde-gbm` y con $X_0 \exp(\mu T + \nu W_T)$. ¿A cuál de
       las dos converge el esquema?
    1. Desarrolle el término de ruido del corrector hasta primer orden en
       $\tilde{X} - \hat X_n$ y use $(\Delta W_n)^2 \approx \Delta t$ para
       demostrar que el esquema se comporta como el método de Euler-Maruyama
       para una SDE de Itô con una deriva modificada. Halle esa deriva y
       compruebe que explica el límite de (a).
    1. ¿Por qué ambas convenciones dan la misma solución para toda SDE con la
       forma dada por la :eqref:`eq_mdl-sde-template`?
   :exlabel:`ex_mdl-sdes-ito-versus-stratonovich`

<!--en:f02d88d6-->
1. **Transiciones exactas de SDE lineales.** ● Considere la SDE lineal
   $dX = -\theta(t) X\,dt + g(t)\,dW$ con $\theta$ y $g$ continuas, y sea
   $\Theta(t) = \int_0^t \theta(u)\,du$.
    1. Aplique el lema de Itô a $\phi(x, t) = e^{\Theta(t)} x$ y demuestre que,
       dado $X_s$, el estado $X_t$ en un instante posterior $t$ es gaussiano
       con media $e^{-(\Theta(t) - \Theta(s))} X_s$ y varianza
       $\int_s^t e^{-2(\Theta(t) - \Theta(u))}\, g(u)^2\, du$.
    1. Particularice (a) para la VP-SDE de la :eqref:`eq_mdl-sde-vp-sde` y
       demuestre que una transición de cualquier longitud lleva un estado de
       varianza unitaria a otro estado de varianza unitaria. Recíprocamente,
       suponga para la SDE lineal de (a) que $\textrm{Var}(X_t) = 1$ para todo
       $t \ge 0$ siempre que $\textrm{Var}(X_0) = 1$, y demuestre que
       $g(t)^2 = 2\,\theta(t)$ en todo $t$.
    1. Considere la SDE semilineal
       $dX = \left(-\theta X + q(X)\right)dt + g\,dW$ con constantes
       $\theta, g > 0$ y una función suave $q$. El paso exponencial de
       Euler-Maruyama mantiene $q$ fija en el valor $q(\hat X_n)$ durante un
       paso de longitud $\Delta t$ y resuelve exactamente la SDE lineal
       resultante mediante el método de (a). Escriba el paso. Demuestre que
       coincide con el paso de Euler-Maruyama de la :eqref:`eq_mdl-sde-em`
       hasta primer orden en $\Delta t$ y que es exacto cuando $q$ es
       constante. Para $q \equiv 0$, el método de Euler-Maruyama amortigua la
       media solo si $\Delta t < 2/\theta$ (véase la
       :numref:`sec_mdl-stiffness-implicit`). ¿Qué limita el tamaño de paso del
       paso exponencial?
    1. Los pasos exactos tienen error débil nulo para cualquier tamaño de paso.
       ¿Qué propiedad de la deriva y la difusión de la VP-SDE hace que existan?
       El muestreador generativo de un modelo de difusión simula, hacia atrás
       en el tiempo, una SDE cuya deriva es
       $-\tfrac12\beta(t)\,x - \beta(t)\,\nabla \log p_t(x)$: la deriva VP más
       un múltiplo de $\nabla \log p_t$, el *score* de la marginal directa, que
       es una función no lineal de $x$ para datos no gaussianos. ¿Por qué no
       pueden hacerse exactos sus pasos? Los integradores exponenciales para
       muestreadores de difusión :cite:`Zhang.Chen.2023` aplican la idea de (c)
       a la contraparte determinista de este muestreador, una ODE cuya deriva
       tiene las mismas dos partes con la mitad del término de score (véase la
       :numref:`sec_mdl-fokker-planck-probability-flow`). ¿Qué parte de dicha
       deriva trata de forma exacta el paso y cuál aproxima?
   :exlabel:`ex_mdl-sdes-exact-vp-discretization`

<!--en:91a99091-->
1. [extended] **Monte Carlo multinivel.** ●● Estimar $\mathbb{E}[\varphi(X_T)]$
   al promediar sobre trayectorias de Euler-Maruyama tiene dos fuentes de
   error: el sesgo débil del esquema y el ruido de muestreo. El método de Monte
   Carlo multinivel :cite:`Giles.2008` reduce el costo al acoplar trayectorias
   entre distintos tamaños de paso, que es uno de los usos de la exactitud
   fuerte mencionados en la :numref:`sec_mdl-sde-strong-weak`. En todo el
   ejercicio, el error fuerte en media cuadrática
   $\mathbb{E}\big[(\hat X_N - X_T)^2\big]^{1/2}$ tiene los mismos órdenes que
   el error fuerte de esa sección.
    1. El método de Monte Carlo estándar promedia $\varphi(\hat X_N)$ sobre $M$
       trayectorias independientes con un costo de $MT/\Delta t$ pasos. Suponga
       un sesgo débil $c_1\,\Delta t$ y una varianza $v$ para
       $\varphi(\hat X_N)$. Demuestre que lograr un error cuadrático medio
       inferior a $\varepsilon^2$ tiene un costo de orden $\varepsilon^{-3}$
       pasos con la mejor elección de $M$ y $\Delta t$.
    1. Sea $P_l$ el valor de $\varphi$ en el punto final de Euler-Maruyama con
       paso $h_l = T\,2^{-l}$, y escriba
       $\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{l=1}^{L}\mathbb{E}[P_l - P_{l-1}]$.
       Cada término se estima a partir de $M_l$ pares independientes en los que
       la trayectoria gruesa usa las sumas de pares consecutivos de incrementos
       finos, como en el experimento de orden fuerte. Para $\varphi$
       lipschitziana, acote $V_l = \textrm{Var}(P_l - P_{l-1})$ mediante el
       error fuerte en media cuadrática. Tome $\varphi(x) = x$ y prediga cómo
       escala $V_l$ con $h_l$ para el proceso OU y el movimiento browniano
       geométrico de ese experimento, con sus parámetros. Mida $V_l$ para
       $l = 1, \ldots, 8$ con `euler_maruyama` y ajuste las pendientes en los
       niveles más finos.
    1. Minimice el costo total $\sum_l M_l / h_l$ sujeto a
       $\sum_l V_l / M_l \le \varepsilon^2 / 2$ mediante un multiplicador de
       Lagrange. Elija el nivel más fino $L$ de modo que el sesgo permanezca
       por debajo de $\varepsilon / \sqrt{2}$. Si $V_l \propto h_l^{r}$,
       demuestre que el costo es de orden $\varepsilon^{-2}$ para $r = 2$ y de
       orden $\varepsilon^{-2} (\log \varepsilon)^2$ para $r = 1$.
    1. Implemente ambos estimadores para $\mathbb{E}[X_T] = X_0 e^{\mu T}$ del
       movimiento browniano geométrico del experimento de orden fuerte, con los
       $M_l$ obtenidos en (c) y sus valores medidos de $V_l$. Para
       $\varepsilon \in \{0.2, 0.1, 0.05, 0.02\}$, registre el número total de
       pasos que emplea cada estimador y compruebe su error a lo largo de unas
       cuantas repeticiones. Represente gráficamente $\varepsilon^2$
       multiplicado por el costo frente a $\varepsilon$. Repita el
       procedimiento con el esquema de Milstein del ejercicio
       :exref:`ex_mdl-sdes-milstein-correction`c en lugar de Euler-Maruyama.
       Como `euler_maruyama` almacena cada trayectoria completa, simule valores
       grandes de $M_l$ por lotes.
    1. Repita la medición de (b) para la función discontinua
       $\varphi(x) = \mathbf{1}(x > X_0)$. ¿Por qué decae $V_l$ más lentamente
       y qué efecto tiene ese decaimiento más lento sobre el costo?
   :exlabel:`ex_mdl-sdes-multilevel-monte-carlo`

<!--en:620e008f-->
[Discusiones](https://d2l.discourse.group/t/36838)

<!--en:20d5f936-->
Ecuaciones diferenciales estocásticas, movimiento browniano y lema de Itô<br>**Proceso de Wiener · variación cuadrática (dW)² = dt · integral e isometría de Itô · lema de Itô · Ornstein-Uhlenbeck**

<!--en:76824be1-->
::: {.slide title="Una recurrencia que lleva cualquier inicio a N(0, 1)"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:667aadf1-->
Iniciar 10 000 copias en $x_0 = 2$ e iterar $x_{k+1} = 0.99\,x_k + \sqrt{0.02}\,\xi_k$ con $\xi_k \sim \mathcal{N}(0, 1)$ ($h = 0.01$, $t = kh$). Tras 400 pasos, todo rastro de $x_0 = 2$ se ha desvanecido en $\mathcal{N}(0, 1)$:

<!--en:bea83f3a-->
**¿Por qué $\sqrt{h}$ en lugar de $h$?** En un paso $h = 0.01$, el decaimiento determinista $0.99 = 1 - h$ cambia $x$ en $O(h)$, pero el impulso de ruido $\sqrt{2h} = \sqrt{0.02} \approx 0.141$ tiene tamaño $O(\sqrt{h})$. Su **cuadrado** es $O(h)$, lo que rompe la regla de la cadena ordinaria.

<!--en:3372cbd5-->
::: {.slide title="Por qué los flujos deterministas no pueden olvidar su inicio"}

<!--en:3933e91a-->
[Procesos directos de adición de ruido]{.kicker}

<!--en:c2f4136f-->
Un modelo generativo de difusión necesita un proceso directo que lleve **toda** distribución de datos $p_0 = p_{\text{data}}$ a una misma distribución a priori tratable $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$. Ningún flujo invertible de una ODE $\Phi_T$ puede lograrlo (si $\Phi_T$ llevara dos distribuciones $p \ne q$ a la misma, aplicar $\Phi_T^{-1}$ forzaría $p = q$):

<!--en:2fe0490c-->
- **Solo deriva ($\dot{x} = -x$):** Colapsa $x_0 = \pm 2$ a la masa puntual $0$ ($\pm 0.0996$ en $t=3$), no a una gaussiana.

<!--en:aca2d67e-->
- **Solo ruido ($dX = \sqrt{2}\,dW$):** Dispersa cada inicio como $\mathcal{N}(x_0, 2t)$ (**explosión de varianza**); utilizable cuando $\sqrt{2t} \gg |x_0|$, pero sin límite estacionario.

<!--en:75cd536e-->
- **Deriva más ruido ($dX = -X\,dt + \sqrt{2}\,dW$):** El decaimiento de la media y la inyección de ruido se equilibran en la distribución estacionaria $\mathcal{N}(0, 1)$ ($\mathcal{N}(\pm 0.0996, 0.9975)$ en $t = 3$).

<!--en:77479dd9-->
::: {.slide title="De los paseos aleatorios a la ley de escala √Δt"}

<!--en:3ba610f8-->
[Construcción del movimiento browniano]{.kicker}

<!--en:0699e8e8-->
Tras $k = t/\Delta t$ pasos independientes de tamaño $\pm c(\Delta t)^a$, la varianza total en el instante $t$ escala como:

<!--en:9ade3d15-->
- **Exponente crítico único ($a = 1/2$):** Si $a > 1/2$, la varianza se anula cuando $\Delta t \to 0$; si $a < 1/2$, diverge a $\infty$. Solo los pasos $\pm\sqrt{\Delta t}$ sobreviven en el límite $W_t \sim \mathcal{N}(0, t)$.

<!--en:b95d8fc4-->
::: {.slide title="El proceso de Wiener: axiomas, covarianza e irregularidad"}

<!--en:6c410b17-->
[Movimiento browniano]{.kicker}

<!--en:608ec6fc-->
El límite en tiempo continuo $W_t$ (**movimiento browniano** o **proceso de Wiener**) se caracteriza por cuatro axiomas: (1) $W_0 = 0$; (2) **incrementos independientes** $W_t - W_s$ para $s < t$; (3) **incrementos gaussianos** $W_t - W_s \sim \mathcal{N}(0, t - s)$; y (4) **trayectorias continuas**.

<!--en:67d9d233-->
- **Fórmula exacta del incremento:** En cualquier intervalo $\Delta t$,
  $$\Delta W = W_{t + \Delta t} - W_t = \sqrt{\Delta t}\,\xi, \quad \xi \sim \mathcal{N}(0, 1)$$

<!--en:df4454e4-->
- **Covarianza en dos instantes:** Para $s \le t$, escribir $W_t = W_s + (W_t - W_s)$ da $\operatorname{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = \min(s, t)$.

<!--en:9548ed42-->
- **Trayectorias no diferenciables en ningún punto:** El cociente de diferencias diverge cuando $\Delta t \to 0$:
  $$\left|\frac{\Delta W}{\Delta t}\right| = \frac{|\xi|}{\sqrt{\Delta t}} \;\xrightarrow{\Delta t \to 0}\; \infty$$

<!--en:1766f82f-->
::: {.slide title="Marginales puntuales frente a envolventes de trayectorias"}

<!--en:06508599-->
[Simulación de trayectorias brownianas]{.kicker}

<!--en:547b7a4e-->
En cualquier instante fijo $t$, $W_t \sim \mathcal{N}(0, t)$ permanece dentro de la envolvente de dos desviaciones estándar $\pm 2\sqrt{t}$ con probabilidad $95.4\%$. ¿Qué fracción de $20{,}000$ trayectorias simuladas permanece dentro de $\pm 2\sqrt{t}$ en *todos* los instantes de la cuadrícula sobre $[0, 1]$?

<!--en:9d52a2d8-->
**Leyes puntuales frente a trayectorias completas:** Cada instante adicional de inspección ofrece a una trayectoria irregular otra oportunidad de cruzar la frontera (un $70\%$ permanece dentro en 50 instantes, un $54\%$ en 500 instantes y un $0\%$ en tiempo continuo, porque las trayectorias brownianas cruzan $\pm 2\sqrt{t}$ infinitas veces cerca de $t = 0$).

<!--en:44b26d4d-->
::: {.slide title="Variación cuadrática del movimiento browniano: (dW)² = dt"}

<!--en:8e75e3d7-->
[Fundamento del cálculo de Itô]{.kicker}

<!--en:84603f1c-->
Particionar $[0, t]$ en $0 = t_0 < t_1 < \cdots < t_n = t$ con paso máximo $h_{\max} = \max_i \Delta t_i$. Para una trayectoria suave con $|x'(t)| \le M$, la suma de los incrementos al cuadrado se anula ($\sum_i (\Delta x_i)^2 \le M^2 h_{\max} t \to 0$). Para el movimiento browniano, la suma aleatoria converge al tiempo determinista $t$:

<!--en:f3c12dd2-->
- **Media igual al tiempo transcurrido:** Como $\Delta W_i \sim \mathcal{N}(0, \Delta t_i)$,
  $$\mathbb{E}[Q_n] = \sum_{i=0}^{n-1} \mathbb{E}\!\left[(\Delta W_i)^2\right] = \sum_{i=0}^{n-1} \Delta t_i = t$$

<!--en:b5d9b412-->
- **La varianza se anula como $O(h_{\max})$:** Con $\mathbb{E}[\xi^4] = 3$, se obtiene $\operatorname{Var}((\Delta W_i)^2) = 2\Delta t_i^2$, y por independencia:
  $$\mathbb{E}\!\left[(Q_n - t)^2\right] = \operatorname{Var}(Q_n) = 2\sum_{i=0}^{n-1} \Delta t_i^2 \le 2h_{\max}t \to 0$$

<!--en:2a0e94bf-->
::: {.slide title="Medición de la variación cuadrática en una sola trayectoria"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:a71a297d-->
Observar una sola realización browniana en $[0, 1]$ sobre subcuadrículas de $n = 16$ hasta $2^{18}$ intervalos confirma que $\sum_{i=0}^{n-1} (\Delta W_i)^2 \to 1$ con desviación estándar $\sqrt{2/n}$, mientras que $\sum (\Delta \sin 2\pi t_i)^2 \approx 2\pi^2 / n \to 0$:

<!--en:e561605a-->
**Tabla de multiplicación de Itô:** En los diferenciales estocásticos, los incrementos brownianos al cuadrado sobreviven a primer orden mientras que los productos de orden superior se anulan:
$$(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0$$

<!--en:b3073999-->
::: {.slide title="Por qué las sumas de Riemann discrepan en integrales estocásticas"}

<!--en:c7e31ce8-->
[El dilema del punto de evaluación]{.kicker}

<!--en:e0b6d591-->
Para una curva suave, las sumas de Riemann en el extremo izquierdo y en el extremo derecho convergen a la misma integral. Para $\int_0^t W_s\,dW_s$, su diferencia es la variación cuadrática:

<!--en:7ce63e77-->
- **Dos límites distintos:** Como la suma de las aproximaciones izquierda y derecha es telescópica ($\sum_i (W_{t_{i+1}} + W_{t_i})\Delta W_i = \sum_i (W_{t_{i+1}}^2 - W_{t_i}^2) = W_t^2$), la suma por el extremo izquierdo converge a $\frac{1}{2}(W_t^2 - t)$ mientras que la suma por el extremo derecho converge a $\frac{1}{2}(W_t^2 + t)$.

<!--en:9e130fd3-->
::: {.slide title="La integral de Itô y la isometría de Itô"}

<!--en:70094b5f-->
[Integración estocástica]{.kicker}

<!--en:7be09125-->
La **integral de Itô** evalúa $H_s$ en el **extremo izquierdo** $t_i$, de modo que $H_i$ es independiente del impulso futuro $\Delta W_i = W_{t_{i+1}} - W_{t_i}$:

<!--en:d5d6278f-->
- **Martingala e isometría de Itô:** La evaluación en el extremo izquierdo garantiza media cero y elimina todos los términos cruzados $i < j$ al elevar la suma al cuadrado.

<!--en:e7f2a5bb-->
::: {.slide title="Ecuaciones diferenciales estocásticas de Itô: deriva y ruido"}

<!--en:28e7d8c8-->
[Anatomía de una SDE]{.kicker}

<!--en:0f1f3be9-->
Una **ecuación diferencial estocástica (SDE) de Itô** combina una velocidad determinista con un impulso browniano aleatorio:

<!--en:e380486b-->
- **Deriva $f(X, t)$:** Velocidad media condicional en un intervalo corto, $\mathbb{E}[dX \mid X_t] = f(X_t, t)\,dt$.

<!--en:a8224196-->
- **Difusión $g(X, t)$:** Amplitud del ruido que fija la tasa local de inyección de varianza, $\operatorname{Var}(dX \mid X_t) = g(X_t, t)^2\,dt$.

<!--en:980103ea-->
- **Ruido aditivo frente a ruido multiplicativo:**
  - **Ruido aditivo ($g = g(t)$):** La amplitud del ruido solo depende del tiempo (empleado en todos los modelos de difusión estándar).
  - **Ruido multiplicativo ($g = g(X, t)$):** La amplitud del ruido escala con el estado (p. ej., movimiento browniano geométrico $g(X) = \nu X$).

<!--en:e6c2b101-->
::: {.slide title="Por qué falla la regla de la cadena ordinaria: brecha de Jensen"}

<!--en:9f64ac72-->
[Intuición geométrica del lema de Itô]{.kicker}

<!--en:35527ae0-->
La regla de la cadena ordinaria predice $d(W_t^2) = 2W_t\,dW_t$, cuya integral es $\int_0^t 2W_s\,dW_s = W_t^2 - t$, sin el término $+t$. Un paso de un paseo con moneda muestra por qué toda función curva $\phi(x)$ sufre una deriva determinista bajo ruido simétrico:

<!--en:e15e7ce4-->
- **Impulso simétrico sobre una curva convexa:** Desde $x$, un paso $\pm\sqrt{\Delta t}$ cae en $x + \sqrt{\Delta t}$ o en $x - \sqrt{\Delta t}$ con probabilidad $\frac{1}{2}$ cada uno.

<!--en:2a2e92a5-->
- **Brecha de Jensen de segundo orden:** Para $\phi(x) = x^2$ ($\phi''(x) = 2$), el valor medio tras el paso es:
  $$\frac{1}{2}\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right] = x^2 + \Delta t = \phi(x) + \frac{1}{2}\phi''(x)\,\Delta t$$

<!--en:52a12212-->
- **Tasa que no se anula:** Como $(\Delta W)^2 \approx \Delta t$, la ganancia por curvatura $+\frac{1}{2}\phi''(x)$ por unidad de tiempo sobrevive en el límite $\Delta t \to 0$.

<!--en:9075a0b2-->
::: {.slide title="Teorema: lema de Itô (regla de la cadena estocástica)"}

<!--en:0fcbf466-->
[Teorema central]{.kicker}

<!--en:2bd74413-->
Al desarrollar $\phi(X_t, t)$ hasta segundo orden en $dX = f\,dt + g\,dW$ y aplicar $(dX)^2 = g^2(dW)^2 = g^2\,dt$ se obtiene el **lema de Itô**:

<!--en:d4e551db-->
- **Forma isótropa multivariante ($\mathbb{R}^d$):** $d\phi = (\partial_t\phi + \nabla\phi\cdot\mathbf{f} + \tfrac12 g(t)^2\Delta\phi)\,dt + g(t)\nabla\phi\cdot d\mathbf{W}_t$, donde $\tfrac12 g^2\Delta\phi$ es la corrección de curvatura de Itô.

<!--en:a3b5abee-->
::: {.slide title="Acumulación de la corrección de Itô en una trayectoria"}

<!--en:27b6be3c-->
[Verificación numérica del lema de Itô]{.kicker}

<!--en:c5557f79-->
Para $X_t = W_t$ ($f = 0, g = 1$) con $\phi(x) = x^2$, el lema de Itô da $d(W_t^2) = 2W_t\,dW_t + dt$, de modo que $W_t^2 - \int_0^t 2W_s\,dW_s = t$ de forma determinista en cada trayectoria individual:

<!--en:27a5bbd1-->
La curva ingenua de la regla de la cadena $\int_0^t 2W_s\,dW_s$ queda por debajo de $W_t^2$ en una cantidad igual a la variación cuadrática acumulada $\sum (\Delta W_i)^2 \approx t$; sumar $+t$ restablece la coincidencia exacta trayectoria a trayectoria.

<!--en:084a3349-->
::: {.slide title="Aplicación resuelta: movimiento browniano geométrico"}

<!--en:4c31277e-->
[Ruido multiplicativo y desplazamiento cóncavo de la deriva]{.kicker}

<!--en:6d4cb371-->
La SDE $dX_t = \mu X_t\,dt + \nu X_t\,dW_t$ ($X_0 > 0$) modela una magnitud positiva cuya amplitud de ruido $g(X) = \nu X$ es proporcional a su nivel actual (**ruido multiplicativo**):

<!--en:0f295729-->
- **Transformación logarítmica mediante el lema de Itô:** Aplicar el lema de Itô a $\phi(x) = \log x$, con $\phi'(x) = \frac{1}{x}$ y $\phi''(x) = -\frac{1}{x^2}$:
  $$d\log X_t = \frac{1}{X_t}\,dX_t + \frac{1}{2}\left(-\frac{1}{X_t^2}\right)(\nu^2 X_t^2)\,dt = \left(\mu - \frac{1}{2}\nu^2\right)dt + \nu\,dW_t$$

<!--en:e7f05325-->
- **Solución exacta en forma cerrada:** Integrar de $0$ a $t$ y aplicar la exponencial produce:
  $$X_t = X_0 \exp\!\left(\left(\mu - \frac{1}{2}\nu^2\right)t + \nu W_t\right)$$

<!--en:ebbb50ab-->
- **Divergencia entre media y mediana:** Como $\log x$ es estrictamente cóncava ($\phi'' < 0$), el ruido simétrico reduce la tasa de crecimiento de la mediana a $\mu - \frac{1}{2}\nu^2$, aunque la esperanza sigue creciendo a la tasa de deriva $\mathbb{E}[X_t] = X_0 e^{\mu t}$.

<!--en:06c17415-->
::: {.slide title="El proceso de Ornstein-Uhlenbeck y la reversión a la media"}

<!--en:ef07149e-->
[El proceso de difusión canónico]{.kicker}

<!--en:2be01088-->
Añadir ruido browniano de amplitud constante $g\,dW$ a la ecuación de decaimiento lineal $\dot{x} = -\theta x$ ($\theta > 0$) produce el **proceso de Ornstein-Uhlenbeck (OU)**:

<!--en:6b36e8a2-->
- **Solución exacta mediante factor integrante:** Aplicar el lema de Itô a $\phi(x, t) = e^{\theta t}x$. Como $\phi$ es lineal en $x$ ($\phi_{xx} = 0$), la corrección de Itô es **cero**:
  $$d\!\left(e^{\theta t}X_t\right) = \theta e^{\theta t}X_t\,dt + e^{\theta t}(-\theta X_t\,dt + g\,dW_t) = g\,e^{\theta t}\,dW_t$$

<!--en:aa0aed6c-->
- **Integral de memoria decreciente:** Integrar de $0$ a $t$ da:
  $$X_t = X_0\,e^{-\theta t} + g\int_0^t e^{-\theta(t-s)}\,dW_s$$

<!--en:7e194dd6-->
::: {.slide title="Núcleo gaussiano del proceso OU y distribución estacionaria"}

<!--en:5d61fcfa-->
[Núcleo de transición]{.kicker}

<!--en:08ad679a-->
Como el integrando $e^{-\theta(t-s)}$ es determinista, $\int_0^t e^{-\theta(t-s)}\,dW_s$ es una variable aleatoria gaussiana con media $0$ y varianza dada directamente por la **isometría de Itô**:

<!--en:ff48566c-->
**Proposición (núcleo de transición del proceso OU):** Dado $X_0 = x_0$, el estado en cualquier instante $t > 0$ es exactamente gaussiano:
$$X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(\alpha_t x_0,\; \sigma_t^2\right), \qquad \alpha_t = e^{-\theta t}, \qquad \sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)$$

<!--en:fba642dd-->
- **Distribución estacionaria ($t \to \infty$):** Tras unos pocos múltiplos del tiempo de relajación $1/\theta$, la media $x_0 e^{-\theta t} \to 0$ y la varianza se satura en $\sigma_\infty^2 = \frac{g^2}{2\theta}$, por lo que $X_t \to \mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right)$ desde cualquier estado inicial $x_0$.

<!--en:1aa97064-->
::: {.slide title="Normalización con preservación de varianza y la VP-SDE"}

<!--en:af937992-->
[Fundamento de DDPM]{.kicker}

<!--en:1243e560-->
Elegir $g^2 = 2\theta$ fija la varianza estacionaria en $\frac{g^2}{2\theta} = 1$ y vincula la varianza del ruido directamente al decaimiento de la señal mediante $\sigma_t^2 = 1 - \alpha_t^2$. Con $\bar{\alpha}_t = \alpha_t^2 = e^{-2\theta t}$ (notación de DDPM):

<!--en:e949f841-->
- **Por qué se denomina de preservación de varianza (VP):** Si la distribución de datos $X_0$ tiene media $0$ y varianza unitaria $\operatorname{Var}(X_0) = 1$, entonces en **todo** instante $t \ge 0$:
  $$\operatorname{Var}(X_t) = \bar{\alpha}_t \operatorname{Var}(X_0) + (1 - \bar{\alpha}_t) = \bar{\alpha}_t + 1 - \bar{\alpha}_t = 1$$

<!--en:c61845c4-->
- **Transformación de la forma:** Los momentos de orden superior siguen evolucionando hacia una gaussiana; para datos de Rademacher $X_0 \in \{\pm 1\}$, el cuarto momento crece suavemente de $\mathbb{E}[X_0^4] = 1$ a $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2 \to 3$.

<!--en:34245be2-->
- **Programación dependiente del tiempo (VP-SDE):** Permitir que la tasa $\beta(t) = 2\theta(t) = g(t)^2$ crezca con el tiempo da $dX = -\frac{1}{2}\beta(t)X\,dt + \sqrt{\beta(t)}\,dW$, cuya marginal tiene $\bar{\alpha}_t = \exp\!\big(-\int_0^t \beta(s)\,ds\big)$.

<!--en:b3ec95de-->
::: {.slide title="Simulación de SDE: Euler-Maruyama frente a transiciones exactas"}

<!--en:4ea66207-->
[Esquemas numéricos para SDE]{.kicker}

<!--en:4e0b6dcb-->
**Euler-Maruyama** mantiene constantes $f$ y $g$ al inicio de cada paso $\Delta t$ e inyecta un impulso gaussiano de tamaño $\sqrt{\Delta t}$:

<!--en:003b6f63-->
- **OU exacto frente a Euler-Maruyama ($\theta = 1, g = \sqrt{2}, \Delta t = 0.01$):** Los pasos exactos de DDPM usan $a = e^{-\theta\Delta t}$ y $b = 1 - e^{-2\theta\Delta t}$ ($v_\infty = 1.000$), mientras que el factor $1 - \theta\Delta t$ de Euler-Maruyama infla $v_\infty = 1.005$ (sesgo de $+0.5\%$).

<!--en:7b14f5c0-->
::: {.slide title="Implementación por lotes de Euler-Maruyama con ruido compartido"}

<!--en:038c5778-->
[Simulador limpio de SDE]{.kicker}

<!--en:32f3aee1-->
Pasar los incrementos brownianos `dW` como argumento explícito permite impulsar mallas temporales gruesa y fina con la **misma realización exacta del ruido** al medir la convergencia fuerte por trayectorias:

<!--en:c476c19a-->
- **Corrección de orden superior de Milstein ($p_{\text{strong}} = 1$):** Sumar la integral de difusión omitida dentro del paso $\frac{1}{2}g(\hat{X}_n)\,\partial_x g(\hat{X}_n)\big((\Delta W_n)^2 - \Delta t\big)$ a la actualización de Euler-Maruyama recupera el orden fuerte $1$ incluso con ruido multiplicativo.

<!--en:76ffcbdc-->
::: {.slide title="Error fuerte por trayectorias frente a error débil en distribución"}

<!--en:8ad08df4-->
[Dos nociones de convergencia]{.kicker}

<!--en:9a076ce0-->
Como las soluciones de una SDE son variables aleatorias, la exactitud numérica se puede evaluar según con qué precisión sigue una trayectoria simulada a una realización concreta de $W_t$, o según cuánto coincide el histograma en el instante $T$ con la ley marginal verdadera:

<!--en:2d512ff9-->
- **Error fuerte ($\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^p$):** Acopla simulaciones gruesas y finas con la **misma trayectoria browniana exacta** $W_t$. Necesario para Monte Carlo multinivel.

<!--en:29ce00b0-->
- **Error débil ($|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t^p$):** Compara esperanzas o histogramas en el instante $T$ con realizaciones aleatorias independientes del ruido. **Los muestreadores generativos de difusión solo requieren convergencia débil.**

<!--en:3e9a4d21-->
::: {.slide title="Orden fuerte: ruido aditivo frente a ruido multiplicativo"}

<!--en:10d0da67-->
[Convergencia por trayectorias]{.kicker}

<!--en:022123aa-->
¿Por qué el método de Euler-Maruyama alcanza orden fuerte $p = 1$ en el proceso OU con ruido aditivo, pero desciende a orden fuerte $p = 1/2$ en el movimiento browniano geométrico con ruido multiplicativo ($g(X) = \nu X$)?

<!--en:3ed729ed-->
- **El término omitido de Milstein:** Congelar $g(X)$ ignora su variación dentro del paso $g(X_s) - g(X_{t_n}) \approx g\,\partial_x g\,(W_s - W_{t_n})$, cuya integral de Itô en $[t_n, t_{n+1}]$ es:
  $$g\,\partial_x g \int_{t_n}^{t_{n+1}} (W_s - W_{t_n})\,dW_s = \frac{1}{2}g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right)$$

<!--en:aadcfa03-->
- **Paseo aleatorio de los errores por paso:** Cada paso omite un error de media cero y tamaño $O(\Delta t)$; sumar $N = T/\Delta t$ errores independientes produce $\sqrt{N}\,\Delta t = O(\Delta t^{1/2})$, salvo cuando $\partial_x g = 0$ (ruido aditivo, donde el orden fuerte es $O(\Delta t)$).

<!--en:fd805158-->
::: {.slide title="Medición del orden débil 1 mediante recursiones exactas de momentos"}

<!--en:d1b9c9ed-->
[Convergencia en distribución]{.kicker}

<!--en:7c641fb2-->
Como todo término estocástico omitido tiene **media cero**, el sesgo en distribución de un paso de Euler-Maruyama es $O(\Delta t^2)$ y se acumula a lo largo de $N = T/\Delta t$ pasos hasta dar **orden débil $1$** ($O(\Delta t)$) tanto para ruido aditivo como multiplicativo:

<!--en:64908a6a-->
**Trampa entre Itô y Stratonovich:** Los solucionadores ingenuos de orden superior para ODE no se pueden trasladar sin más a SDE multiplicativas: usar el predictor-corrector de Heun sobre $g(X)$ promedia los extremos izquierdo y derecho y converge a la solución de **Stratonovich** $X_0 e^{\mu T + \nu W_T}$ en lugar de la solución de Itô $X_0 e^{(\mu - \nu^2/2)T + \nu W_T}$.

<!--en:1cc0de35-->
::: {.slide title="Repaso de conceptos: cálculo de Itô y Ornstein-Uhlenbeck"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:f5ee458d-->
Resolver estos tres problemas de cálculo estocástico:

<!--en:ecd2d85d-->
1. **Lema de Itô en un cubo:** Para el movimiento browniano estándar $W_t$, calcular el diferencial estocástico $d(W_t^3)$ y hallar $\mathbb{E}[W_t^3]$ y $\mathbb{E}[W_t^2]$.

<!--en:f106d5cc-->
2. **Varianza estacionaria:** Considerar el proceso OU $dX_t = -3X_t\,dt + \sqrt{3}\,dW_t$ iniciado en $X_0 = 5$. ¿Cuál es su distribución límite cuando $t \to \infty$?

<!--en:8e2ca0aa-->
3. **Orden fuerte frente a orden débil:** Si se divide entre cuatro el tamaño de paso $\Delta t \to \Delta t / 4$ en Euler-Maruyama para una SDE con ruido multiplicativo, ¿en qué factor se reduce el **error fuerte** y en qué factor se reduce el **error débil**?

<!--en:557b98b6-->
**Respuestas:**

<!--en:5b4fbf91-->
1. Con $\phi(x) = x^3$, $\phi' = 3x^2$ y $\phi'' = 6x$, por lo que $d(W_t^3) = 3W_t^2\,dW_t + \frac{1}{2}(1)^2(6W_t)\,dt = 3W_t^2\,dW_t + 3W_t\,dt$. Por simetría, $\mathbb{E}[W_t^3] = 0$, mientras que $d(W_t^2) = 2W_t\,dW_t + dt \implies \mathbb{E}[W_t^2] = t$.

<!--en:cce96e62-->
2. Con $\theta = 3$ y $g^2 = 3$, la distribución estacionaria es $\mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right) = \mathcal{N}\!\left(0, \frac{1}{2}\right)$.

<!--en:22daccd1-->
3. El error fuerte (orden $1/2$) se reduce en un factor de $4^{1/2} = 2\times$; el error débil (orden $1$) se reduce en un factor de $4^1 = 4\times$.

<!--en:f2569b54-->
::: {.slide title="Resumen: movimiento browniano, cálculo de Itô y SDE"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:6b834c03-->
| Concepto | Fórmula matemática | Papel en difusión y modelado estocástico |

<!--en:da492180-->
| **Incremento browniano** | $\Delta W = W_{t+\Delta t} - W_t = \sqrt{\Delta t}\,\xi$, $\xi \sim \mathcal{N}(0, 1)$ | Único escalado con varianza finita y no nula $\operatorname{Var}(W_t) = t$ |

<!--en:1fc2436a-->
| **Variación cuadrática** | $\sum_i (\Delta W_i)^2 \to t$ en $L^2$ $\iff (dW)^2 = dt$ | Hace que los términos de Taylor de segundo orden sobrevivan en orden $dt$ |

<!--en:6c90996a-->
| **Integral de Itô e isometría** | $\mathbb{E}\!\left[\int_0^t H_s\,dW_s\right] = 0$, $\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^2\right] = \int_0^t \mathbb{E}[H_s^2]\,ds$ | La evaluación en el extremo izquierdo preserva la media cero y calcula varianzas |

<!--en:99352bae-->
| **Lema de Itô** | $d\phi = (\phi_t + f\phi_x + \frac{1}{2}g^2\phi_{xx})\,dt + g\phi_x\,dW$ | Regla de la cadena estocástica; genera el laplaciano $\frac{1}{2}g^2\Delta\phi$ en $\mathbb{R}^d$ |

<!--en:29b4953e-->
| **Núcleo OU / VP-SDE** | $X_t \mid X_0 \sim \mathcal{N}(\sqrt{\bar{\alpha}_t}X_0, (1-\bar{\alpha}_t)\mathbf{I})$ ($g^2 = 2\theta$) | Adición directa de ruido en forma cerrada hasta $\mathcal{N}(\mathbf{0}, \mathbf{I})$ en una sola realización aleatoria gaussiana |

<!--en:7d43962e-->
| **Euler-Maruyama** | $\hat{X}_{n+1} = \hat{X}_n + f\Delta t + g\sqrt{\Delta t}\,\xi_n$ | Orden fuerte $1$ (aditivo) o $1/2$ (multiplicativo); orden débil $1$ |
