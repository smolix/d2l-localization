<!--en:c8fb8f93-->
# Computación bayesiana

<!--en:dd8b4548-->
A lo largo de la parte de Fundamentos de este libro, entrenamos cada modelo para obtener un único vector de parámetros, ya sea mediante máxima verosimilitud o, con un regularizador, mediante la estimación de máximo a posteriori (MAP) en el pico de la distribución a posteriori. En la :numref:`sec_mdl-maximum_likelihood`, dimos un paso más y añadimos una barra de error a esa estimación. Aun así, las predicciones seguían procediendo de ese único vector, a pesar de que muchos otros vectores de parámetros explican los datos de entrenamiento casi igual de bien. ¿Cuánto discrepan esos modelos plausibles y qué debemos predecir cuando lo hacen?

<!--en:a5eeb3dc-->
Consideremos un ejemplo concreto: una regresión logística con un intercepto y una pendiente, ajustada a veinte puntos etiquetados cuyas entradas se encuentran entre $0$ y $4$. En una entrada de prueba de $-3$, muy por debajo de los datos de entrenamiento, la recta MAP ajustada asigna a la etiqueta $1$ una probabilidad de aproximadamente cuatro entre mil. Sin embargo, otros vectores de parámetros que se ajustan casi igual de bien a los veinte puntos discrepan allí en varios órdenes de magnitud. Si promediamos sus predicciones ponderando cada vector según lo plausible que resulta dados los datos, la probabilidad resultante es casi cinco veces mayor. En una entrada de $2$, justo dentro de los datos de entrenamiento, la predicción de un solo vector y la promediada coinciden con una diferencia menor de $0.01$. Para un suceso raro, como una alerta de fraude o un diagnóstico médico, un factor de cinco en la probabilidad predicha puede cambiar la decisión que tomamos.

<!--en:f8a496ba-->
Ese promedio ponderado es la predicción bayesiana, y calcularla es un problema tan antiguo como la propia regla de Bayes. La distribución a posteriori divide por la evidencia, una integral sobre todos los vectores de parámetros que rara vez tiene forma cerrada. En 1774, Laplace evitó la integral sustituyendo la distribución a posteriori de una proporción por la gaussiana que coincide con su pico. En 1953, Metropolis y sus colegas mostraron cómo hacer que un paseo aleatorio visite estados en proporción a una distribución cuya constante de normalización se desconoce :cite:`Metropolis.Rosenbluth.Rosenbluth.ea.1953`. Para la década de 1990, la comunidad investigadora ya había convertido también el problema de integración en uno de optimización. Todos estos métodos comparten un mismo recurso unificador: podemos promediar sobre una distribución conocida solo salvo una constante de normalización porque cada método se apoya únicamente en cocientes de densidades, donde la constante desconocida se cancela.

<!--en:dc8db4dd-->
En esta sección desarrollamos cuatro enfoques a partir de cuatro preguntas sucesivas. En primer lugar, ¿podemos aproximar la distribución a posteriori mediante la gaussiana que coincide con su pico? En segundo lugar, ¿podemos extraer muestras de una distribución más sencilla y corregir cada muestra? En tercer lugar, ¿puede un paseo aleatorio pasar tiempo en cada región en proporción a su masa a posteriori? En cuarto lugar, ¿podemos optimizar una distribución sencilla para que se acerque lo máximo posible a la distribución a posteriori? Cada uno de los tres primeros métodos remedia una limitación del anterior, mientras que el cuarto sustituye el muestreo por la optimización. Una distribución a posteriori de baja dimensión es el escenario más limpio para una distribución conocida solo salvo una constante, aunque las mismas ideas reaparecen a lo largo del libro; la :numref:`sec_mdl-bayes-decision-map` muestra dónde se retoma cada una. Los cuatro métodos buscan calcular la distribución **predictiva a posteriori** de una etiqueta $y_\star$ en una nueva entrada $\mathbf x_\star$,

<!--en:56d3a49b-->
que promedia las predicciones de cada vector de parámetros, ponderadas por su densidad a posteriori dados los datos $\mathcal D$.

<!--en:50b3a1d0-->
## La distribución a posteriori de la regresión logística bayesiana

<!--en:3c881b17-->
Para comparar los métodos de aproximación de manera justa, necesitamos una distribución a posteriori que no tenga forma cerrada pero que pueda comprobarse frente a la respuesta exacta. Recordemos que una distribución a priori es *conjugada* respecto a una verosimilitud cuando la distribución a posteriori permanece en la misma familia que la distribución a priori, igual que una distribución a priori Beta sobre una moneda sigue siendo Beta tras cualquier número de lanzamientos (:numref:`sec_mdl-exponential-family`). Una distribución a priori gaussiana no es conjugada respecto a la verosimilitud logística: podemos evaluar la distribución a posteriori no normalizada en cualquier vector de parámetros, pero no podemos integrarla analíticamente. Sin embargo, como nuestro ejemplo de esta sección tiene solo dos parámetros, una cuadrícula bidimensional fina sigue proporcionando una referencia exacta con la que evaluar cada aproximación.

<!--en:f4e69488-->
### El modelo y su distribución a posteriori no normalizada

<!--en:ec26581d-->
En la regresión logística unidimensional, cada etiqueta binaria $y_i\in\{0,1\}$ tiene una probabilidad determinada por una función lineal de la entrada $x_i$,

<!--en:782f71ac-->
donde $\mathbf z_i=(1,x_i)^\top$. La probabilidad predicha cruza $\tfrac12$ donde la función lineal cruza cero, en $x=-\theta_0/\theta_1$, mientras que la pendiente $\theta_1$ controla con qué rapidez asciende la curva allí. Asignamos distribuciones a priori gaussianas independientes $\theta_j\sim\mathcal N(0,\tau^2)$ al intercepto y a la pendiente, con desviación estándar a priori $\tau$. Por la regla de Bayes, la distribución a posteriori es proporcional al producto de la verosimilitud de las $n$ etiquetas por la distribución a priori:

<!--en:29d185d3-->
El producto entre corchetes es la verosimilitud y el factor exponencial es la distribución a priori. La constante de normalización que falta es la **evidencia** $p(\mathcal D)=\int p(\mathcal D,\boldsymbol\theta)\,d\boldsymbol\theta$, una integral sobre todos los vectores de parámetros que no tiene forma cerrada. Denotamos el miembro derecho por $\widetilde p(\boldsymbol\theta)=p(\mathcal D,\boldsymbol\theta)$, la *distribución a posteriori no normalizada*, de modo que la distribución a posteriori normalizada es $\widetilde p/p(\mathcal D)$.

<!--en:40dd6cec-->
Para nuestro conjunto de datos de referencia, tomamos $n=20$ entradas extraídas de manera uniforme de $[0,4]$ y generamos las etiquetas a partir del vector de parámetros verdadero $\boldsymbol\theta^\star=(-3,1.5)$, cuya curva de probabilidad cruza $\tfrac12$ en $x=2$ y sube desde $\operatorname{sigmoid}(-3)\approx0.05$ en $x=0$ hasta $\operatorname{sigmoid}(3)\approx0.95$ en $x=4$. Fijamos la varianza a priori en $\tau^2=4$. Con veinte puntos de datos, la distribución a posteriori sigue siendo lo bastante ancha para que cada efecto de aproximación de esta sección se aprecie con claridad. En lugar de generar un conjunto de datos nuevo en cada ejecución, fijamos una realización aleatoria representativa de veinte puntos (elegida como la más típica entre 1500 conjuntos de datos simulados según los resúmenes a posteriori que mediremos a continuación) para poder citar valores de referencia concretos. Cada muestreador que ejecutamos sigue utilizando números aleatorios nuevos, por lo que sus resultados se presentan como intervalos típicos. En código, `log_joint` evalúa $\log\widetilde p$ y utiliza `logaddexp(0, z)` para $\log(1+e^z)$ con el fin de evitar desbordamientos cuando los logits son grandes.

<!--en:2f12e9a6-->
### El gradiente y la hessiana

<!--en:6d4ca8a0-->
Varios de los métodos siguientes se apoyan en la pendiente y la curvatura de $\log\widetilde p$, por lo que conviene deducirlas una sola vez de antemano. Al derivar cada término de la log-verosimilitud $y_i\,\mathbf z_i^\top\boldsymbol\theta-\log(1+e^{\mathbf z_i^\top\boldsymbol\theta})$ obtenemos $(y_i-p_i)\,\mathbf z_i$, donde $p_i=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)$, mientras que la distribución a priori gaussiana aporta $-\boldsymbol\theta/\tau^2$. Al apilar las filas de entrada $\mathbf z_i^\top$ en la matriz $\mathbf Z$ de $n\times2$, obtenemos el gradiente $\nabla\log\widetilde p(\boldsymbol\theta)=\mathbf Z^\top(\mathbf y-\mathbf p)-\boldsymbol\theta/\tau^2$. Su geometría es transparente: cada punto de entrenamiento empuja a $\boldsymbol\theta$ en la dirección de $\mathbf z_i$ en proporción a su residuo de predicción $y_i-p_i$, y la distribución a priori atrae suavemente los parámetros de vuelta hacia el origen. Al derivar una segunda vez obtenemos la hessiana negativa

<!--en:cffc8b91-->
Aquí el término de los datos es una matriz de Gram ponderada de las entradas. Como cada peso $p_i(1-p_i)\le\tfrac14$ alcanza su máximo en $p_i=\tfrac12$, los puntos sobre los que el modelo tiene mayor incertidumbre son los que aportan más curvatura. Al sumar el término de la distribución a priori $\tau^{-2}\mathbf I$, cada valor propio aumenta al menos en $\tau^{-2}$, de modo que $\mathbf H(\boldsymbol\theta)$ es estrictamente definida positiva en todo punto. Por tanto, el logaritmo de la distribución a posteriori es estrictamente cóncavo y tiene un único máximo. Incluso cuando los datos de entrenamiento son linealmente separables, ese máximo sigue siendo finito, porque la log-verosimilitud nunca es positiva mientras que la penalización cuadrática a priori decrece sin cota en todas las direcciones.

<!--en:8c12720e-->
Con solo dos parámetros, escribir estas derivadas a mano resulta sencillo. Para modelos más grandes, implementaríamos únicamente $\log\widetilde p$ y dejaríamos que la diferenciación automática proporcione el gradiente y la hessiana.

<!--en:da52d37e-->
Observemos que todos los métodos de esta sección acceden a la distribución a posteriori únicamente a través de $\widetilde p$, ya sea mediante sus valores, su gradiente o su hessiana.

<!--en:7d140906-->
### La moda a posteriori y la aproximación de Laplace

<!--en:26e0f3c2-->
Nuestra primera aproximación, y la más económica, parte directamente de una optimización que ya sabemos ejecutar. El pico de la distribución a posteriori es la estimación MAP, el ajuste penalizado de la :numref:`sec_mdl-maximum_likelihood`, y el método de Newton, $\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf H(\boldsymbol\theta)^{-1}\nabla\log\widetilde p(\boldsymbol\theta)$, lo alcanza en apenas unas pocas iteraciones. Una evaluación adicional de la hessiana convierte entonces esa estimación puntual en una distribución gaussiana.

<!--en:39b55646-->
En concreto, ajustamos una gaussiana centrada en la moda $\boldsymbol\theta_{\mathrm{MAP}}$. Al desarrollar $\log\widetilde p$ hasta segundo orden alrededor de $\boldsymbol\theta_{\mathrm{MAP}}$, con $\mathbf H=\mathbf H(\boldsymbol\theta_{\mathrm{MAP}})$, obtenemos

<!--en:7036c38f-->
No hay término lineal porque el gradiente se anula en la moda. Salvo una constante aditiva, el miembro derecho es la log-densidad de una gaussiana con media $\boldsymbol\theta_{\mathrm{MAP}}$ y covarianza $\mathbf H^{-1}$. Al aplicar la exponencial obtenemos, por tanto, la **aproximación de Laplace**,

<!--en:3b37f64c-->
Para que esta aproximación esté bien definida, $\log\widetilde p$ debe ser dos veces diferenciable en una moda interior con una hessiana negativa $\mathbf H$ definida positiva, condiciones que aquí se cumplen. Intuitivamente, un pico pronunciado tiene gran curvatura y, por tanto, produce una gaussiana estrecha con poca varianza. La gaussiana coincide con la ubicación y la curvatura local del pico de la distribución a posteriori, y con nada más.

<!--en:faa0870f-->
Un ejemplo unidimensional hace visible este comportamiento de inmediato. Consideremos la distribución a posteriori asimétrica $\mathrm{Gamma}(4,1)$, cuya densidad no normalizada es $\theta^3e^{-\theta}$ para $\theta>0$. Su log-densidad, $3\log\theta-\theta$, tiene derivada $3/\theta-1$, que se anula en la moda $\theta=3$, y segunda derivada negativa igual a $3/\theta^2=\tfrac13$ en ese punto. La aproximación de Laplace es, por tanto, $\mathcal N(3,3)$, con desviación estándar $\sqrt{3}\approx1.73$. Como la distribución a posteriori exacta tiene media $4$ y varianza $4$, la gaussiana queda demasiado a la izquierda, es demasiado estrecha e incluso coloca $\Phi(-\sqrt3)\approx4.2\%$ de su masa por debajo de $\theta=0$, donde la densidad verdadera es cero (:numref:`fig_mdl-prob-bayes-laplace`).

<!--en:a1d53f64-->
Al aplicar el mismo cálculo a una moneda que cayó 9 veces cara y 4 veces cruz bajo una distribución a priori uniforme, recuperamos la estimación de máxima verosimilitud $9/13$ y su error estándar $0.128$ de la :numref:`subsec_mdl-coin-error-bar`. De hecho, bajo una distribución a priori plana, la aproximación de Laplace es solo el MLE acompañado de su barra de error asintótica (ejercicio :exref:`ex_mdl-bayesian-computation-laplace-parameterization`).

<!--en:414bf299-->
![Aproximación de Laplace para una distribución a posteriori unidimensional asimétrica, la densidad Gamma(4,1) con moda 3. Izquierda: el ajuste cuadrático a la log-densidad coincide con su valor, pendiente y curvatura en la moda y con nada más. Derecha: tras aplicar la exponencial, la gaussiana de Laplace $\mathcal{N}(3,3)$ coincide con el pico pero pasa por alto la asimetría; coloca un 4.2 % de su masa (sombreado en naranja) por debajo de la frontera del soporte $\theta=0$, donde la distribución a posteriori es cero, y subestima la cola derecha; la media verdadera es 4.](../img/mdl-prob-bayes-laplace.svg)

<!--en:1adf7a25-->
La evidencia desconocida nunca entra en el cálculo: $\log p(\mathcal D)$ es una constante aditiva en $\log p(\boldsymbol\theta\mid\mathcal D)$, por lo que desaparece al derivar. Mejor aún, al integrar la exponencial del miembro derecho de la :eqref:`eq_mdl-bayes-laplace-taylor` obtenemos incluso una estimación de la propia evidencia, $p(\mathcal D)\approx\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})(2\pi)^{d/2}\det(\mathbf H)^{-1/2}$ en $d$ dimensiones (ejercicio :exref:`ex_mdl-bayesian-computation-evidence`).

<!--en:7f32260d-->
Como la aproximación de Laplace utiliza únicamente derivadas locales en un solo pico, es ciega a la asimetría, las colas pesadas, las fronteras de los parámetros y las modas adicionales, y centra la distribución en la moda en lugar de la media. El escalado también es un problema: para una red neuronal con $d$ parámetros, $\mathbf H$ tiene $d^2$ elementos, por lo que las aplicaciones prácticas suelen conservar solo su diagonal o restringir la aproximación a la última capa.

<!--en:a706f670-->
En código, diez pasos de Newton a partir del origen localizan la moda, y una sola inversión matricial proporciona la covarianza de Laplace.

<!--en:0e9551ad-->
La moda a posteriori se encuentra en $(-2.14,\,1.12)$, una recta menos inclinada que la de los parámetros generadores $(-3,1.5)$. Las desviaciones estándar de Laplace son $1.00$ para el intercepto y $0.46$ para la pendiente, lo que sitúa los valores verdaderos a algo menos de una desviación estándar de distancia en cada coordenada. También destaca la fuerte correlación negativa, $-0.86$: una recta más inclinada debe comenzar más abajo para atravesar la misma nube de puntos.

<!--en:7dc2464a-->
### Una referencia en cuadrícula

<!--en:615237fb-->
Para comprobar cuán exacta es realmente la aproximación de Laplace, necesitamos la distribución a posteriori exacta como referencia. Con solo dos parámetros, podemos evaluar $\log\widetilde p$ en una cuadrícula fina de $m\times m$, restar el máximo para garantizar la estabilidad numérica, aplicar la exponencial y normalizar los pesos para que sumen uno. En $d$ dimensiones, una retícula así requiere $m^d$ evaluaciones, por lo que la integración en cuadrícula sirve únicamente como referencia en baja dimensión. Incluso en dos dimensiones debemos saber dónde situar la región: centramos la cuadrícula en $\boldsymbol\theta_{\mathrm{MAP}}$ y abarcamos siete desviaciones estándar de Laplace en cada dirección, con lo que solo queda fuera una cola despreciable.

<!--en:55ca50c1-->
La cuadrícula pone de manifiesto la asimetría que Laplace pasó por alto. La media a posteriori de la pendiente, $1.24$, se sitúa un cuarto de desviación estándar a posteriori por encima de la estimación MAP de $1.12$, mientras que la media del intercepto, $-2.35$, se sitúa un quinto de desviación estándar por debajo de su MAP. Las desviaciones estándar de Laplace son entre un $4$ y un $5\%$ demasiado estrechas, y la correlación coincide hasta dos cifras. Esos errores de anchura son modestos; la discrepancia más relevante es que la distribución a posteriori es asimétrica hacia rectas más inclinadas, por lo que su media y su moda no coinciden.

<!--en:30e37a9b-->
### La predicción por sustitución y la predictiva a posteriori

<!--en:b1e61987-->
Ahora podemos responder directamente a nuestra pregunta inicial. La predicción *por sustitución* (en inglés, plug-in) $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$ se apoya únicamente en la moda, mientras que la predictiva a posteriori de la :eqref:`eq_mdl-bayes-predictive` promedia $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)$ sobre la cuadrícula mediante los pesos a posteriori. Comparemos ambas predicciones en tres entradas de prueba, $x_\star\in\{-3,2,7\}$, situadas por debajo, dentro y por encima de los datos de entrenamiento, junto con el intervalo que contiene el 90 % central de las predicciones de los vectores de parámetros plausibles.

<!--en:93c6f9b2-->
Dentro del intervalo de entrenamiento, en $x_\star=2$, ambas predicciones ($0.524$ y $0.529$) coinciden con una diferencia menor de $0.01$, y los vectores de parámetros plausibles abarcan un intervalo moderado de $0.32$ a $0.74$. Muy lejos de los datos, en $x_\star=-3$, el 90 % central de las predicciones plausibles se extiende a lo largo de más de tres órdenes de magnitud, desde $4\times10^{-5}$ hasta $0.09$, y la predictiva a posteriori ($0.019$) es $4.6$ veces el valor por sustitución ($0.0041$). En $x_\star=7$ ocurre la misma amplificación para la probabilidad de la etiqueta $0$ ($0.017$ frente a $0.003$). Como las probabilidades tan cercanas a $0$ o a $1$ se comparan mejor en la escala del logaritmo del cociente de probabilidades (en inglés, log-odds), $\log\frac{P}{1-P}$, representamos ambas curvas en un intervalo más amplio con las entradas de entrenamiento marcadas en la parte inferior.

<!--en:f40090dd-->
En la escala del logaritmo del cociente de probabilidades, la predicción por sustitución es la recta $\theta_0+\theta_1x$. Dentro de $[0,4]$, la predictiva a posteriori se ciñe a esa recta; fuera de los datos de entrenamiento, se curva de vuelta hacia cero. Dos efectos contrapuestos generan esta brecha. En primer lugar, la media a posteriori tiene una pendiente mayor que la estimación MAP, lo que *aleja* de $\tfrac12$ las predicciones extremas. En segundo lugar, promediar la sigmoide sobre una dispersión de logits *acerca* las predicciones a $\tfrac12$: lejos de los datos, los vectores de parámetros plausibles con pendientes menores producen probabilidades mucho mayores que el vector típico, y esas probabilidades mayores dominan el promedio.

<!--en:aac97208-->
¿Qué efecto se impone y por cuánto? Un cálculo aproximado rápido permite estimar la magnitud del efecto de promediado. Donde la probabilidad es pequeña, $\operatorname{sigmoid}(a)\approx e^a$, por lo que la probabilidad predictiva es aproximadamente el promedio a posteriori de $e^a$ para el logit $a=\mathbf z_\star^\top\boldsymbol\theta$. Si $a$ fuera gaussiano con media $\mu$ y varianza $s^2$, su función generadora de momentos daría $\mathbb{E}[e^a]=e^{\mu+s^2/2}$, lo que elevaría la log-probabilidad en $s^2/2$ por encima del valor en el logit medio. En $x_\star=-3$, la cuadrícula da $s^2/2=2.87$, lo que predeciría un factor de $e^{2.87}\approx18$. Sin embargo, el factor real es $4.6$, un aumento de solo $1.51$ en la escala logarítmica. ¿Adónde fueron a parar los $1.36$ nats que faltan? Las dos últimas líneas del código anterior recorren paso a paso el camino desde la predicción por sustitución hasta la predictiva a posteriori:

<!--en:1d525b78-->
| paso en $x_\star=-3$ | log-probabilidad | cambio |

<!--en:cf528004-->
| sustitución: el logit en la moda | $-5.49$ | |

<!--en:5be0ec2c-->
| media a posteriori del logit | $-6.06$ | $-0.57$ |

<!--en:26d899a2-->
| sumar $s^2/2$, como en un logit gaussiano | $-3.19$ | $+2.87$ |

<!--en:333e3ef5-->
| promediar $e^a$ sobre la distribución real del logit | $-3.66$ | $-0.47$ |

<!--en:bbc246f9-->
| promediar $\operatorname{sigmoid}(a)$ en lugar de $e^a$: la predictiva | $-3.98$ | $-0.32$ |

<!--en:2fcbe33e-->
Tres correcciones a la baja explican toda la diferencia entre $2.87$ y $1.51$. Primero, el aumento de $s^2/2$ parte del logit medio y no del logit por sustitución, y la media a posteriori más inclinada queda $0.57$ por debajo. Segundo, el logit es asimétrico en lugar de gaussiano: tiene una cola larga hacia valores muy negativos y una cola más corta hacia cero, de donde el promedio de $e^a$ obtiene casi toda su masa, lo que recorta otros $0.47$. Tercero, los vectores que dominan el promedio tienen en $x_\star=-3$ probabilidades que ya no son minúsculas, por lo que la sigmoide se curva por debajo de $e^a$ y resta los últimos $0.32$. En total, $2.87-0.57-0.47-0.32=1.51$.

<!--en:cb044fdc-->
El cálculo gaussiano es, por tanto, una guía útil más que una ley exacta: acierta en la dirección, en la escala aproximada y en la dependencia asintótica respecto a $x_\star$. En concreto, la varianza del logit $\textrm{Var}(\theta_0)+2x_\star\textrm{Cov}(\theta_0,\theta_1)+x_\star^2\textrm{Var}(\theta_1)$ crece de forma cuadrática con la distancia a los datos, mientras que el desplazamiento de la media crece solo de forma lineal. Lejos de las entradas de entrenamiento, el término de varianza se impone inevitablemente, mientras que dentro de los datos ambos efectos resultan despreciables (ejercicio :exref:`ex_mdl-bayesian-computation-moderated-predictions`).

<!--en:1013a8a4-->
La mayor probabilidad predictiva no tiene por qué estar más cerca de la verdad que generó los datos. La recta verdadera da $\operatorname{sigmoid}(-3-1.5\cdot3)=\operatorname{sigmoid}(-7.5)\approx0.0006$ en $x_\star=-3$, un valor inferior tanto a la predicción por sustitución como a la predictiva a posteriori porque veinte puntos no bastan para fijar la pendiente y la distribución a priori la contrae hacia cero. Esa probabilidad verdadera sí cae holgadamente dentro del intervalo a posteriori del 90 %, como cabe esperar en un conjunto de datos típico. La predictiva a posteriori no pretende conocer el parámetro verdadero; más bien, proporciona la probabilidad exacta de $y_\star=1$ promediada sobre todos los vectores de parámetros acordes con la distribución a priori y las veinte observaciones. El resto de esta sección aborda cómo calcular estos promedios cuando el espacio de parámetros es demasiado grande para una cuadrícula.

<!--en:92689905-->
## Muestreo por rechazo y muestreo por importancia

<!--en:3279fdef-->
La aproximación de Laplace es rápida, pero se centra en la moda e ignora la asimetría. Si pudiéramos extraer muestras directamente de la distribución a posteriori exacta, su promedio empírico estimaría con limpieza cualquier esperanza a posteriori y captaría de forma automática la asimetría y las colas. Los dos métodos de esta sección transforman muestras de una distribución de *propuesta* $q$ manejable en muestras exactas o ponderadas de la distribución a posteriori a partir únicamente del cociente $\widetilde p/q$.

<!--en:3095c9b8-->
### Muestreo por rechazo

<!--en:f8945dc5-->
El muestreador exacto más sencillo extrae candidatos de $q$, conserva algunos y descarta el resto. Elegimos una propuesta $q$ fácil de muestrear y evaluar, junto con una constante $M$ tal que $Mq(\boldsymbol\theta)\ge\widetilde p(\boldsymbol\theta)$ para todo $\boldsymbol\theta$, de modo que forme una envolvente por encima de la distribución a posteriori sin normalizar. Para cada muestra $\boldsymbol\theta\sim q$, la conservamos con probabilidad

<!--en:df2d12f8-->
Geométricamente, la probabilidad de aceptación es el cociente entre la altura de la distribución objetivo y la altura de la envolvente en el punto propuesto. Cada extracción aceptada es una muestra exacta de $p(\boldsymbol\theta\mid\mathcal D)$, y la tasa global de aceptación es $p(\mathcal D)/M$. La comprobación ocupa dos líneas: una propuesta cae en una región infinitesimal $d\boldsymbol\theta$ en torno a $\boldsymbol\theta$ con probabilidad $q(\boldsymbol\theta)\,d\boldsymbol\theta$ y se acepta con probabilidad $a(\boldsymbol\theta)$, por lo que la probabilidad conjunta de caer allí y conservarse es $\widetilde p(\boldsymbol\theta)\,d\boldsymbol\theta/M$. Al integrar sobre todo $\boldsymbol\theta$ obtenemos la probabilidad marginal de aceptación $\int\widetilde p/M=p(\mathcal D)/M$, y al dividir la densidad conjunta por esta marginal resulta la densidad condicional de una muestra conservada, $\widetilde p(\boldsymbol\theta)/p(\mathcal D)=p(\boldsymbol\theta\mid\mathcal D)$.

<!--en:267bcbee-->
Un punto fundamental es que la evidencia desconocida aparece solo en la tasa de aceptación, nunca en la propia regla de aceptación o rechazo. Si elegimos la distribución a priori como propuesta $q$, entonces $\widetilde p/q$ coincide con la verosimilitud y $M$ es su valor máximo: extraemos vectores de parámetros de la distribución a priori y conservamos cada uno con probabilidad igual a su verosimilitud dividida por la máxima verosimilitud.

<!--en:27b1ee9c-->
Para ver con qué rapidez se degrada el muestreo por rechazo a medida que se acumulan los datos, consideremos la moneda con 9 caras y 4 cruces bajo una distribución a priori uniforme. La verosimilitud $\theta^9(1-\theta)^4$ alcanza su pico en $\theta=9/13$ con altura $M=(9/13)^9(4/13)^4\approx3.3\times10^{-4}$, mientras que la evidencia es $p(\mathcal D)=\int_0^1\theta^9(1-\theta)^4\,d\theta=9!\,4!/14!\approx1.0\times10^{-4}$, lo que da una tasa de aceptación de $0.305$. Si multiplicamos los datos por diez (90 caras y 40 cruces), la tasa de aceptación cae a $0.10$; si los multiplicamos por cien, desciende a $0.03$. Como la anchura de la distribución a posteriori se estrecha a razón de $1/\sqrt n$ mientras la distribución a priori permanece fija, la tasa de aceptación decae como $1/\sqrt n$ en una dimensión y como $n^{-d/2}$ en $d$ dimensiones. Una simulación rápida con 100 000 muestras de la distribución a priori uniforme confirma el cálculo.

<!--en:fe49fcb2-->
Dos obstáculos graves limitan el muestreo por rechazo en la práctica. En primer lugar, debemos conocer una cota superior válida $M$, algo rara vez disponible fuera de modelos sencillos. En segundo lugar, incluso con un número fijo de observaciones por parámetro, la tasa de aceptación decae al menos exponencialmente con la dimensión $d$.

<!--en:2dbf84a4-->
### Pesos de importancia

<!--en:46c8db7a-->
El muestreo por rechazo desperdicia la mayoría de las muestras que genera. En lugar de usar el cociente $w=\widetilde p/q$ para lanzar una moneda y descartar candidatos, podemos conservar todas las muestras y ponderar cada una con $w$. Para ver por qué funciona, expresamos cualquier esperanza a posteriori como un cociente de dos integrales y multiplicamos y dividimos por $q$ en ambas:

<!--en:dd7c4a0b-->
El denominador $\mathbb{E}_q[w]$ coincide con la evidencia desconocida $p(\mathcal D)=\int\widetilde p$, y nunca necesitamos calcularlo de forma explícita porque la misma constante de normalización escala tanto el numerador como el denominador. Al sustituir las dos esperanzas por promedios muestrales sobre las extracciones $\boldsymbol\theta_1,\ldots,\boldsymbol\theta_N\sim q$, obtenemos el **muestreo por importancia autonormalizado**, $\sum_sw_sh(\boldsymbol\theta_s)/\sum_sw_s$. Por la ley de los grandes números, este cociente converge a la esperanza a posteriori exacta cuando $N\to\infty$, aunque para $N$ finito presenta un pequeño sesgo por ser el cociente de dos promedios aleatorios. Dado que los productos de muchos términos de verosimilitud sufren rápidamente subdesbordamiento (en inglés, underflow) en punto flotante, siempre calculamos los logaritmos de los pesos y restamos el mayor antes de aplicar la exponencial, igual que en el truco log-sum-exp. Cuando $q$ es la distribución a priori, el peso de importancia se reduce a la verosimilitud: cada muestra de la distribución a priori se pondera según lo bien que explica los datos observados.

<!--en:cd1210d6-->
### El tamaño efectivo de la muestra

<!--en:b1c35442-->
Conservar todas las muestras no significa que todas contribuyan por igual. Una muestra ponderada en la que una sola extracción acapara casi todo el peso equivale en la práctica a una única muestra, por grande que sea $N$. Para cuantificarlo, definimos el **tamaño efectivo de la muestra** (en inglés, effective sample size, ESS) a partir de los pesos normalizados $\bar w_s=w_s/\sum_rw_r$:

<!--en:fb7dab73-->
Cuando todos los pesos son iguales ($\bar w_s=1/N$), $N_{\mathrm{eff}}=N$; cuando una sola extracción acapara todo el peso, $N_{\mathrm{eff}}=1$. A grandes rasgos, el ESS estima a cuántas muestras independientes de la distribución a posteriori exacta equivale la muestra ponderada. Sin embargo, como veremos enseguida, todavía puede inducir a error de dos maneras importantes.

<!--en:3e1b4251-->
**Proposición.** Cuando $N\to\infty$,

<!--en:ac0a96ed-->
donde $p$ es la distribución a posteriori normalizada. Para una misma propuesta $q$, esta eficiencia límite es siempre al menos tan grande como la tasa de aceptación $p(\mathcal D)/M$ del muestreo por rechazo.

<!--en:0a0c04d1-->
**Demostración.** Al dividir el numerador y el denominador de la :eqref:`eq_mdl-bayes-is-ess` por $N^2$, se obtiene $N_{\mathrm{eff}}/N=(\frac1N\sum_sw_s)^2/(\frac1N\sum_sw_s^2)$, y la ley de los grandes números se aplica a ambos promedios. Al sustituir $w=p(\mathcal D)\,p/q$ resultan $\mathbb{E}_q[w^2]=p(\mathcal D)^2\int p^2/q$ y $\mathbb{E}_q[w]=p(\mathcal D)$, lo que da la expresión con la divergencia $\chi^2$. Por último, como $w\le M$, tenemos $\mathbb{E}_q[w^2]\le M\,\mathbb{E}_q[w]$, de modo que el límite es al menos $\mathbb{E}_q[w]/M=p(\mathcal D)/M$. $\blacksquare$

<!--en:837ca066-->
El ESS es, por tanto, una medida empírica de cuánto se asemeja $q$ a $p$. En el límite de $N$ grande, el muestreo por importancia conserva al menos tantas muestras efectivas como acepta el muestreo por rechazo, sin necesitar nunca una cota envolvente $M$. En el ejemplo de la moneda con una distribución a priori uniforme como propuesta, tenemos $\mathbb{E}_q[w^2]=\int_0^1\theta^{18}(1-\theta)^8\,d\theta$, lo que da una fracción límite de ESS de $0.42$ frente a la tasa de aceptación por rechazo de $0.305$. Podemos reutilizar exactamente las mismas muestras de la celda de rechazo y reponderarlas en lugar de descartar dos tercios de ellas.

<!--en:e11f396c-->
La fórmula límite también pone de manifiesto con qué brusquedad puede fallar una propuesta mal escalada. Para una distribución objetivo gaussiana unidimensional con desviación estándar $s_p$ y una propuesta gaussiana centrada con desviación estándar $s_q=rs_p$, la fracción límite de ESS es $\sqrt{2r^2-1}/r^2$ (ejercicio :exref:`ex_mdl-bayesian-computation-weight-ess`). Esa curva vale $0.83$ en $r=0.8$, alcanza su máximo de $1$ en $r=1$ y desciende suavemente hasta $0.66$ en $r=2$ y $0.46$ en $r=3$. Sin embargo, para $r\le1/\sqrt2$ se desploma bruscamente a cero porque $\mathbb{E}_q[w^2]=\infty$. Una propuesta demasiado estrecha falla de forma mucho más catastrófica que una demasiado ancha.

<!--en:8647e334-->
Dos condiciones garantizan que se cumpla la identidad de importancia de la :eqref:`eq_mdl-bayes-importance`: $q(\boldsymbol\theta)>0$ en todo punto donde $\widetilde p(\boldsymbol\theta)>0$, y $\mathbb{E}_q|wh|<\infty$. Para contar con un teorema del límite central y, por tanto, con barras de error de orden $O(1/\sqrt N)$, necesitamos además que $\mathbb{E}_q[w^2]$ y $\mathbb{E}_q[w^2h^2]$ sean finitas. Incluso cuando se cumplen estas condiciones, el ESS en muestra finita puede resultar peligrosamente optimista, como ilustra la :numref:`fig_mdl-prob-bayes-importance`.

<!--en:351a090f-->
![Muestreo por importancia de una distribución objetivo bimodal con dos propuestas distintas; las líneas verticales muestran los pesos normalizados de 24 muestras. Izquierda: una propuesta estrecha nunca visita la moda derecha, por lo que sus pesos parecen casi uniformes (ESS de 23 sobre 24) aunque su estimación sea muy errónea. Derecha: una propuesta más ancha cubre ambas modas; sus pesos son menos uniformes (ESS de 17 sobre 24), pero su estimación es mucho más exacta. El ESS mide la desigualdad de los pesos, no si la propuesta encontró toda la masa a posteriori.](../img/mdl-prob-bayes-importance.svg)

<!--en:0936512a-->
### Propuestas para la distribución a posteriori logística

<!--en:2fec1000-->
¿Cómo elegir una propuesta para la distribución a posteriori de regresión logística? Comparemos dos gaussianas, la distribución a priori con 20 000 muestras y la aproximación de Laplace con 5000 muestras; para ello registramos el ESS como fracción de las muestras, el mayor peso normalizado y el error de la media a posteriori estimada respecto a la referencia de cuadrícula, medido en unidades de desviaciones estándar a posteriori.

<!--en:44f1d12f-->
Usar la distribución a priori como propuesta produce un ESS de apenas un 4 % de las muestras, porque la mayoría de las muestras de la distribución a priori caen donde la verosimilitud es despreciable. Si enfocamos la propuesta hacia la distribución a posteriori mediante la gaussiana de Laplace, el ESS aumenta de forma drástica: por lo general, entre el 80 % y el 90 % de las muestras son efectivas, aunque alguna ejecución ocasional cae mucho más abajo. Ambas propuestas suelen estimar la media a posteriori a unas pocas centésimas de desviación estándar a posteriori de la referencia de cuadrícula, y rara vez yerran en más de $0.15$.

<!--en:0b19c230-->
Sin embargo, la propuesta de Laplace oculta un defecto sutil que una salida habitual del ESS nunca revela. Lejos del origen, las colas de la distribución a posteriori están regidas por la distribución a priori: a lo largo de cualquier semirrecta $\boldsymbol\theta=t\mathbf v$, la log-verosimilitud decae a lo sumo linealmente en $t$ (ejercicio :exref:`ex_mdl-bayesian-computation-posterior-tails`), mientras que el logaritmo de la distribución a priori decae cuadráticamente como $-t^2/(2\tau^2)$. En consecuencia, para una propuesta gaussiana $\mathcal N(\mathbf m,\mathbf S)$, la integral $\mathbb{E}_q[w^2]=\int\widetilde p^2/q$ diverge siempre que algún valor propio de $\mathbf S$ sea menor que $\tau^2/2=2$. Aquí ambos valores propios de la covarianza de Laplace (aproximadamente $1.17$ y $0.05$) quedan muy por debajo de $2$, por lo que los pesos de importancia tienen varianza infinita en *todas* las direcciones, no solo a lo largo de un único eje estrecho.

<!--en:d406ff38-->
¿Por qué pareció tan saludable nuestra ejecución de 5000 muestras? Porque la región donde los pesos se disparan se encuentra a muchas desviaciones estándar de Laplace de distancia, de modo que la mayoría de las ejecuciones de 5000 muestras nunca llegan hasta allí. Sin embargo, en unas pocas ejecuciones de cada cien, una sola muestra lejana acapara una enorme parte del peso total y el ESS se desploma. Una única ejecución no puede poner de manifiesto esta inestabilidad; solo las ejecuciones repetidas o un análisis de colas pueden hacerlo. Dos soluciones sencillas restauran la varianza finita de los pesos: sustituir la gaussiana por una propuesta $t$ de Student de colas más pesadas (ejercicio :exref:`ex_mdl-bayesian-computation-posterior-tails`), o emplear una *mezcla defensiva* como $q=0.9\,\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1})+0.1\,\text{prior}$. Como la densidad de la mezcla es siempre al menos una décima parte de la densidad a priori, cada peso queda acotado superiormente por diez veces la verosimilitud, que nunca supera $1$.

<!--en:5b7007f1-->
El muestreo por importancia cancela automáticamente la evidencia desconocida, pero sigue exigiendo una única propuesta global $q$ que cubra toda la distribución a posteriori. En altas dimensiones, ninguna distribución global sencilla logra hacerlo.

<!--en:7b8ebcaf-->
## Monte Carlo por cadenas de Markov

<!--en:c12186a0-->
En lugar de buscar una única propuesta global que cubra toda la distribución a
posteriori, podemos explorar el espacio de parámetros mediante movimientos
locales y diseñar un paseo aleatorio que pase en cada región un tiempo
proporcional a su masa a posteriori. Un paseo así es una *cadena de Markov*: su
estado siguiente depende únicamente del estado actual mediante una *regla de
transición* $T(\boldsymbol\theta'\mid\boldsymbol\theta)$, la probabilidad de
pasar de $\boldsymbol\theta$ a $\boldsymbol\theta'$. Una distribución $\pi$ es
*estacionaria* para la cadena si, al extraer el estado actual de $\pi$, el
estado siguiente también sigue la distribución $\pi$:

<!--en:dbc86a4f-->
donde la suma se convierte en una integral para parámetros continuos. Nuestro
objetivo es construir una regla de transición sencilla cuya distribución
estacionaria sea la distribución a posteriori.

<!--en:0c305597-->
### La regla de Metropolis

<!--en:124a16e9-->
El algoritmo de Metropolis construye una cadena de este tipo a partir de
cualquier propuesta simétrica
$g(\boldsymbol\theta'\mid\boldsymbol\theta)=g(\boldsymbol\theta\mid\boldsymbol\theta')$,
como un paso gaussiano local
$\boldsymbol\theta'=\boldsymbol\theta+\mathbf L\boldsymbol\epsilon$. Desde el
estado actual $\boldsymbol\theta$, proponemos un candidato
$\boldsymbol\theta'\sim g(\cdot\mid\boldsymbol\theta)$. Si el candidato tiene
una densidad a posteriori mayor o igual,
$\widetilde p(\boldsymbol\theta')\ge\widetilde p(\boldsymbol\theta)$, nos
desplazamos siempre a $\boldsymbol\theta'$. Si el movimiento es descendente, lo
aceptamos con probabilidad
$\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ y, en caso
contrario, permanecemos en $\boldsymbol\theta$. Un aspecto esencial es que una
propuesta rechazada repite el estado actual, y esa repetición cuenta como el
siguiente estado de la cadena (:numref:`fig_mdl-prob-bayes-metropolis`).

<!--en:2429edc3-->
![Paseo aleatorio de Metropolis sobre las curvas de nivel de la distribución a posteriori. Desde el cuadrado inicial, en cada paso se propone un movimiento local: los movimientos ascendentes se aceptan siempre (camino), los descendentes se aceptan de forma probabilística y las propuestas rechazadas (cruces) dejan la cadena en el mismo lugar durante otro paso. A largo plazo, la fracción de tiempo que pasa en cualquier región coincide con su masa a posteriori.](../img/mdl-prob-bayes-metropolis.svg)

<!--en:13fe41c9-->
Hastings :cite:`Hastings.1970` generalizó la regla a propuestas asimétricas al
multiplicar la razón de densidades por un factor de corrección,
$g(\boldsymbol\theta\mid\boldsymbol\theta')/g(\boldsymbol\theta'\mid\boldsymbol\theta)$,
que compensa cualquier sesgo direccional de la propuesta. Así, un candidato se
acepta con probabilidad

<!--en:667a55e3-->
Los movimientos hacia estados que la propuesta visita pocas veces se aceptan con
mayor facilidad y, cuando $g$ es simétrica, el factor de corrección es igual a
$1$. Una vez más, la evidencia desconocida se cancela en el cociente de los
valores de $\widetilde p$.

<!--en:ccde05db-->
La cadena más pequeña posible ilustra por qué resulta esencial contar los
rechazos. Consideremos dos estados con distribución objetivo
$\pi=(\tfrac14,\tfrac34)$ y una propuesta simétrica que siempre sugiere el
*otro* estado. Desde el estado $1$, el cociente objetivo es $3$, por lo que la
cadena salta siempre al estado $2$. Desde el estado $2$, el cociente es
$\tfrac13$, así que salta al estado $1$ con probabilidad $\tfrac13$ y permanece
en el estado $2$ con probabilidad $\tfrac23$. Si escribimos la matriz de
transición con una fila por cada estado actual, podemos comprobar la
estacionariedad directamente:

<!--en:c4b83b45-->
Si descartáramos los rechazos y registráramos solo los movimientos aceptados, la
secuencia se limitaría a alternar $2, 1, 2, 1$, lo que produciría
$(\tfrac12,\tfrac12)$ en lugar de $(\tfrac14,\tfrac34)$. Son precisamente las
visitas repetidas al estado $2$ tras los rechazos las que otorgan al estado $2$
el peso que le corresponde (:numref:`fig_mdl-prob-bayes-two-state`).

<!--en:bf95b399-->
![Cadena de Metropolis de dos estados con distribución objetivo $\pi=(1/4,3/4)$. El flujo de probabilidad del estado 1 al estado 2 es $\frac14\cdot1$ y el flujo de vuelta es $\frac34\cdot\frac13$; ambos valen $1/4$, de modo que la ocupación $(1/4,3/4)$ se conserva en cada paso. El autobucle representa los movimientos rechazados desde el estado 2; si solo se registraran los movimientos aceptados, se obtendría $(1/2,1/2)$.](../img/mdl-prob-bayes-two-state.svg)

<!--en:73c56569-->
### Balance detallado y estacionariedad

<!--en:0b78695d-->
La :numref:`fig_mdl-prob-bayes-two-state` recoge el mecanismo central de
Metropolis-Hastings: en un paso, la masa de probabilidad que fluye del estado
$1$ al estado $2$ es igual a la masa de probabilidad que fluye en sentido
contrario, por lo que ningún estado gana ni pierde probabilidad. Cuando este
equilibrio por pares se cumple para todo par de estados, la estacionariedad de
la distribución objetivo queda garantizada. Si recuerda un único resultado
teórico de esta sección, que sea este.

<!--en:973278d7-->
**Proposición.** Si una regla de transición satisface el *balance detallado*,

<!--en:7acaadf4-->
entonces $\pi$ es estacionaria para la cadena. Además, la cadena de
Metropolis-Hastings satisface el balance detallado con $\pi\propto\widetilde p$.

<!--en:961c1997-->
**Demostración.** Al sumar ambos lados de la :eqref:`eq_mdl-bayes-detailed-balance`
sobre $\boldsymbol\theta$ se obtiene el lado izquierdo de la
:eqref:`eq_mdl-bayes-stationary`, mientras que el lado derecho se simplifica a
$\pi(\boldsymbol\theta')\sum_{\boldsymbol\theta}T(\boldsymbol\theta\mid\boldsymbol\theta')=\pi(\boldsymbol\theta')$,
porque las probabilidades de transición desde $\boldsymbol\theta'$ suman $1$.
En cuanto a la segunda afirmación, el balance detallado se cumple
automáticamente cuando $\boldsymbol\theta'=\boldsymbol\theta$. Cuando
$\boldsymbol\theta'\ne\boldsymbol\theta$, se produce un movimiento si y solo si
$\boldsymbol\theta'$ se propone y se acepta, de modo que

<!--en:46fba1f1-->
expresión que es visiblemente simétrica en $\boldsymbol\theta$ y
$\boldsymbol\theta'$. Como la constante de normalización de $\pi$ se cancela
dentro de $\alpha$, podemos usar $\widetilde p$ en lugar de $\pi$. $\blacksquare$

<!--en:efd6d385-->
El paso algebraico clave consiste en introducir $\pi g$ dentro del mínimo, lo
que deja ver la simetría a simple vista. En un espacio de estados continuo, la
masa puntual de los movimientos rechazados requiere algo más de cuidado
(ejercicio :exref:`ex_mdl-bayesian-computation-mh-acceptance`).

<!--en:17537c07-->
La estacionariedad por sí sola no garantiza que una cadena converja a $\pi$
desde un punto inicial arbitrario. La cadena también debe poder alcanzar
cualquier región con masa a posteriori positiva y no debe oscilar de forma
determinista entre regiones. Bajo estas dos condiciones suaves, la fracción de
tiempo que la cadena pasa a largo plazo en cualquier región converge a su
probabilidad a posteriori.

<!--en:d23f8352-->
Implementar el algoritmo de Metropolis solo requiere unas pocas líneas. A
continuación damos forma a la propuesta gaussiana mediante el factor de Cholesky
de la covarianza de Laplace, $\mathbf L\mathbf L^\top=\mathbf H^{-1}$.

<!--en:3f21c814-->
Lanzamos cuatro cadenas independientes de 12 000 pasos cada una desde puntos
iniciales sobredispersos, distribuidos con el doble de amplitud que la gaussiana
de Laplace, $\boldsymbol\theta_{\mathrm{MAP}}+2\mathbf L\boldsymbol\epsilon$, y
proponemos pasos de tamaño $1.1\,\mathbf L\boldsymbol\epsilon$. Como los
primeros estados aún conservan la memoria del punto de partida de cada cadena,
descartamos las primeras 2000 iteraciones de cada una, el periodo de
*calentamiento* (en inglés, warm-up), antes de calcular los promedios.

<!--en:6caf92ff-->
En todas las cadenas se acepta aproximadamente la mitad de las propuestas.
Recordemos que es la regla de aceptación de Metropolis, y no la propuesta
gaussiana, la que determina la distribución estacionaria; por tanto, una
propuesta mal ajustada ralentizaría la cadena sin introducir sesgo.

<!--en:b096b003-->
### Diagnósticos de mezcla para cadenas de Markov

<!--en:c308e2ac-->
A diferencia de las muestras independientes, los estados consecutivos de una
cadena de Markov están correlacionados, y cada cadena comienza en el punto donde
la inicializamos. Antes de confiar en cualquier promedio calculado a partir de
una cadena, planteamos tres preguntas de diagnóstico y respondemos cada una con
una métrica concreta.

<!--en:fda0e09e-->
*¿Han olvidado las cadenas sus puntos de partida y han convergido a la misma
distribución?* Visualmente, un gráfico de traza (en inglés, trace plot) de cada
cadena pone de manifiesto bloqueos o derivas, mientras que $\widehat R$
cuantifica el desacuerdo entre cadenas. Dadas varias cadenas de $N$ estados cada
una, sea $W$ la varianza promedio dentro de cada cadena y sea $B$ igual a $N$
veces la varianza de las medias de las cadenas. Entonces,

<!--en:69baab83-->
El numerador estima la varianza a posteriori total y tiende a sobreestimarla
mientras las cadenas siguen separadas, mientras que $W$ la subestima mientras
cada cadena haya explorado solo una parte de la distribución a posteriori. Así,
$\widehat R$ compara dos estimaciones de la varianza y se aproxima a $1$ a
medida que las cadenas se mezclan. En la práctica, calculamos el **$\widehat R$
dividido** (en inglés, split R-hat) partiendo primero cada cadena en dos
mitades, de modo que incluso una sola cadena a la deriva aparece como dos
cadenas en desacuerdo. Mantenerse a menos de $0.01$ de $1$ es una condición
necesaria antes de confiar en la salida, aunque nunca suficiente por sí sola:
varias cadenas que omitan todas la misma moda lejana coincidirán sin problema
entre sí.

<!--en:6f702770-->
*¿A cuántas realizaciones independientes equivalen realmente estos estados
correlacionados?* Sea $\rho_k$ la autocorrelación entre estados separados por
$k$ pasos. El tiempo integrado de autocorrelación
$\kappa=1+2\sum_{k\ge1}\rho_k$ mide cuántos pasos de la cadena aportan la misma
información que una única realización independiente. En consecuencia, $c$
cadenas de $N$ estados cada una proporcionan un tamaño efectivo de la muestra de
$N_{\mathrm{eff}}=cN/\kappa$, con el mismo significado y el mismo símbolo que
en el muestreo por importancia.

<!--en:a3055de2-->
El modelo más sencillo de correlación serial es el proceso autorregresivo de
primer orden, AR(1), dado por $x_t=\phi x_{t-1}+\varepsilon_t$ con ruido
independiente $\varepsilon_t$ y $|\phi|<1$: en cada paso, la cadena conserva una
fracción $\phi$ de su valor anterior. Su autocorrelación con retardo $k$ es
$\rho_k=\phi^k$, lo que da

<!--en:528dfd5e-->
Con $\phi=0.9$ obtenemos $\kappa=19$, es decir, 10 000 estados equivalen solo
a unas 530 realizaciones independientes; con $\phi=0.99$, $\kappa=199$, lo que
deja apenas 50 realizaciones independientes.

<!--en:e8f26ee2-->
Como las autocorrelaciones estimadas para retardos muy grandes están dominadas
por el ruido, nuestra implementación las agrupa en pares consecutivos
$\rho_{2k}+\rho_{2k+1}$ y trunca la suma en el primer par negativo. Los paquetes
de inferencia usados en producción refinan aún más ambos diagnósticos mediante
un $\widehat R$ normalizado por rangos y tamaños efectivos de la muestra
separados para el grueso y las colas de la distribución.

<!--en:96064404-->
*¿Hasta qué punto es exacta la media a posteriori estimada?* Por el teorema del límite
central para cadenas de Markov, el **error estándar de Monte Carlo** (en inglés,
Monte Carlo standard error, MCSE) de una media a posteriori estimada es la
desviación estándar a posteriori dividida por $\sqrt{N_{\mathrm{eff}}}$.

<!--en:e6ba25a8-->
Pongamos a prueba estos diagnósticos. Si la barra de error está bien calibrada,
la media de MCMC obtenida con las cuatro cadenas debería situarse a
aproximadamente un MCSE de la media exacta de la cuadrícula. También comprobamos
en qué medida el tiempo de autocorrelación medido $\kappa$ de la pendiente
coincide con la fórmula AR(1) evaluada en la autocorrelación de retardo 1,
$\rho_1$.

<!--en:caddfb1c-->
Un gráfico de traza de las primeras 600 iteraciones posteriores al calentamiento
para la pendiente completa nuestras comprobaciones de diagnóstico.

<!--en:f9785364-->
Los diagnósticos son satisfactorios: el $\widehat R$ dividido se sitúa a menos
de $0.01$ de $1$, y los cuatro gráficos de traza se entrelazan estrechamente. El
ESS es aproximadamente una décima parte de los 40 000 estados conservados, lo
que da $\kappa\approx10$, en línea con la predicción AR(1) a partir de la
autocorrelación de retardo 1, $\rho_1\approx0.8$. Lo más tranquilizador es que
la media de MCMC difiere de la media exacta de la cuadrícula en aproximadamente
un MCSE, lo que confirma que la estimación de incertidumbre coincide en la
práctica con el error de estimación real.

<!--en:6954678e-->
### Escala de la propuesta y fallos de mezcla

<!--en:9760e788-->
La tasa de aceptación es la cifra más fácil de imprimir en una ejecución de
Metropolis, pero por sí sola dice muy poco. Volvamos a ejecutar las cuatro
cadenas con la escala de la propuesta fijada en $0.05$ y en $10$ en lugar de
$1.1$. Antes de mirar los resultados, deténgase un momento e intente adivinar
cuál de los dos extremos produce menos realizaciones efectivas.

<!--en:29da28e0-->
Con pasos diminutos (escala $0.05$), se acepta aproximadamente el 97 % de las
propuestas, pero $\widehat R$ sube muy por encima de $1.01$ y 40 000 iteraciones
solo producen unas pocas decenas de realizaciones efectivas, porque cada paso
apenas se desplaza. Con pasos enormes (escala $10$), solo se acepta alrededor
del 2 % de las propuestas y la cadena queda atascada repitiendo estados durante
largos tramos, aunque aun así consigue unos cientos de realizaciones efectivas.
El tamaño de paso óptimo se encuentra holgadamente entre estos dos extremos
(ejercicio :exref:`ex_mdl-bayesian-computation-proposal-scale`). En un plano más
fundamental, un paseo aleatorio a ciegas solo asciende por azar, mientras que
una propuesta guiada por el gradiente de $\log\widetilde p$ deriva cuesta arriba
por diseño. Estos movimientos guiados por el gradiente surgen de la dinámica de
Langevin (:numref:`sec_mdl-langevin-sampling`), y su versión ajustada por
Metropolis se desarrolla en el ejercicio
:exref:`ex_mdl-bayesian-computation-mala`.

<!--en:90c551e8-->
## Inferencia variacional

<!--en:c92e716d-->
Los métodos de muestreo vuelven a estimar cada esperanza a posteriori y siempre
conllevan ruido de Monte Carlo. La *inferencia variacional* toma un camino
fundamentalmente distinto y convierte la integración en optimización. Elegimos
una familia manejable de distribuciones $q_\psi$ indexada por parámetros
variacionales $\psi$, optimizamos $\psi$ para que $q_\psi$ aproxime la
distribución a posteriori lo mejor posible y, a continuación, calculamos las
esperanzas bajo $q_\psi$ en forma cerrada o mediante muestreo independiente
rápido.

<!--en:64feb52c-->
### La cota inferior de la evidencia

<!--en:daa3fcfc-->
Para optimizar $q_\psi$, necesitamos una función objetivo que mida la cercanía a
la distribución a posteriori sin requerir la constante de normalización
desconocida $p(\mathcal D)$. Por fortuna, ya dedujimos un objetivo así en la
:numref:`sec_mdl-latent-em-elbo`, donde una distribución aproximante $q$ sobre una
variable latente proporcionaba una cota inferior del logaritmo de la evidencia
cuya brecha era una divergencia KL. Si tratamos el vector de parámetros
$\boldsymbol\theta$ como la variable latente y el conjunto de datos
$\mathcal D$ como la observación, obtenemos exactamente la misma identidad:

<!--en:b34126f5-->
Como la divergencia KL es siempre no negativa, $\mathcal L(\psi)$ es la **cota
inferior de la evidencia** (en inglés, evidence lower bound, ELBO) de $q_\psi$,

<!--en:0bd810cb-->
Como los dos términos del lado derecho de la :eqref:`eq_mdl-bayes-elbo-gap`
suman la constante fija $\log p(\mathcal D)$, cada aumento de una unidad en
$\mathcal L(\psi)$ reduce
$D_{\textrm{KL}}(q_\psi\,\|\,p(\cdot\mid\mathcal D))$ exactamente en una
unidad. Por tanto, maximizar la ELBO respecto a $\psi$ equivale a minimizar la
divergencia KL, y la evidencia desconocida desaparece como una constante
aditiva. Cada término dentro de la esperanza se puede evaluar punto a punto, y
la propia esperanza se estima con facilidad mediante realizaciones aleatorias de
$q_\psi$.

<!--en:ecfac8d0-->
### La dirección de la divergencia KL

<!--en:4f863e79-->
Observemos el orden de los argumentos en la :eqref:`eq_mdl-bayes-elbo-gap`: la
inferencia variacional minimiza $D_{\textrm{KL}}(q\|p)=\int q\log(q/p)$, la
divergencia KL *inversa*, con $q$ en la primera posición. Como su integrando se
dispara donde $q>0$ mientras $p\approx0$, la KL inversa penaliza con fuerza a
$q$ si coloca masa donde la distribución a posteriori no tiene ninguna. Como
resultado, $q$ se retrae de las regiones de baja densidad y tiende a fijarse en
una única moda: la KL inversa *busca una moda* (en inglés, mode-seeking). En
cambio, la divergencia *directa* $D_{\textrm{KL}}(p\|q)=\int p\log(p/q)$
penaliza las regiones donde $p>0$ y $q\approx0$, lo que obliga a $q$ a
extenderse sobre toda la masa de la distribución a posteriori: la KL directa
*cubre la masa* (en inglés, mass-covering). En una familia gaussiana, minimizar
la KL directa iguala la media y la covarianza exactas de la distribución a
posteriori, pero calcularla exige esperanzas bajo la distribución a posteriori
intratable $p$, mientras que la KL inversa solo necesita esperanzas bajo $q$. La
:numref:`fig_mdl-prob-bayes-kl-modes` contrasta ambos comportamientos en una
distribución objetivo bimodal.

<!--en:c14a657c-->
![La dirección de la divergencia KL determina cómo falla una aproximación demasiado simple. En una distribución objetivo de dos modas, la gaussiana de KL inversa que encuentra la inferencia variacional se fija en una única moda y subestima la incertidumbre, mientras que la gaussiana de KL directa cubre ambas modas y sitúa su pico en el valle de baja densidad entre ellas.](../img/mdl-prob-bayes-kl-modes.svg)

<!--en:7c40c745-->
### Un ajuste gaussiano de campo medio

<!--en:67e31f22-->
La familia variacional más sencilla es la gaussiana de *campo medio* (en inglés,
mean-field) $q=\mathcal N(\mathbf m,\operatorname{diag}(\mathbf s^2))$, que
modela los parámetros como independientes. Para calcular los gradientes de la
ELBO respecto a $\mathbf m$ y $\log\mathbf s$, reparametrizamos una realización
aleatoria como $\boldsymbol\theta=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$
con $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$. Como la
distribución del ruido no depende de los parámetros variacionales, podemos
introducir el gradiente dentro de la esperanza
(:numref:`subsec_mdl-stochastic-gradient-estimators`). La entropía
$-\mathbb{E}_q[\log q]$ es igual a $\sum_j\log s_j$ salvo una constante
aditiva, lo que da las fórmulas insesgadas del gradiente

<!--en:382bc2fe-->
donde $\mathbf 1$ proviene de derivar la entropía $\sum_j\log s_j$ respecto a
$\log\mathbf s$. El primer gradiente desplaza la media cuesta arriba en
promedio; el segundo expande $q$ hasta que el empuje hacia afuera de la entropía
equilibre la curvatura descendente de la distribución a posteriori. Antes de
ejecutar el optimizador sobre la distribución a posteriori logística, podemos
predecir qué ocurrirá si resolvemos exactamente el caso de una distribución
objetivo gaussiana.

<!--en:14adc6fc-->
**Proposición.** Para una distribución objetivo gaussiana
$p=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$ con matriz de precisión
$\boldsymbol\Lambda$, la gaussiana de campo medio que minimiza
$D_{\textrm{KL}}(q\|p)$ tiene media $\boldsymbol\mu$ y varianzas
$s_j^2=1/\Lambda_{jj}$, que son las varianzas *condicionales* de la distribución
objetivo. En dos dimensiones con correlación $\rho$, cada $s_j$ es
$\sqrt{1-\rho^2}$ veces la desviación estándar marginal verdadera.

<!--en:8f33faeb-->
**Demostración.** Si omitimos las constantes independientes de $q$,
$D_{\textrm{KL}}(q\|p)=-\sum_j\log s_j+\tfrac12\mathbb{E}_q[(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Lambda(\boldsymbol\theta-\boldsymbol\mu)]$.
Como las coordenadas son independientes bajo $q$ con medias $m_j$ y varianzas
$s_j^2$, todos los términos cruzados de las fluctuaciones se anulan en
esperanza, por lo que queda
$\sum_j\Lambda_{jj}s_j^2+(\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf m-\boldsymbol\mu)$.
Dado que $\boldsymbol\Lambda$ es definida positiva, la forma cuadrática en
$\mathbf m$ alcanza su mínimo en $\mathbf m=\boldsymbol\mu$. Al igualar a cero
la derivada respecto a $s_j$, $-1/s_j+\Lambda_{jj}s_j=0$, obtenemos
$s_j^2=1/\Lambda_{jj}$. Para $d=2$, al invertir la matriz de covarianza de
$2\times2$ resulta $1/\Lambda_{jj}=\sigma_j^2(1-\rho^2)$, donde $\sigma_j$ es la
desviación estándar marginal. $\blacksquare$

<!--en:863a0819-->
Una gaussiana diagonal no puede rotar sus ejes para alinearse con una
distribución a posteriori correlacionada y, bajo la KL inversa, paga una fuerte
penalización si se extiende hacia esquinas de baja densidad. Por eso se contrae
hasta la anchura de un corte condicional de la distribución a posteriori en
lugar de abarcar toda la anchura marginal
(:numref:`fig_mdl-prob-bayes-mean-field`). Esta contracción es consecuencia
directa de combinar una familia factorizada con la KL inversa: una gaussiana de
covarianza completa ajustada exactamente con la misma función objetivo ELBO a
una distribución objetivo gaussiana la recupera sin error. En el ejemplo de
regresión logística, $\rho=-0.86$, por lo que la proposición predice que las
desviaciones estándar de campo medio serán aproximadamente
$\sqrt{1-0.86^2}=0.51$ veces las desviaciones estándar marginales verdaderas, es
decir, cerca de la mitad de anchas.

<!--en:6e36d1c7-->
![Gaussianas diagonales ajustadas a una distribución a posteriori gaussiana correlacionada con desviaciones estándar $(1,0.5)$ y correlación $\rho=-0.85$, mostradas como elipses de 2 desviaciones estándar. Como una familia factorizada no puede inclinarse, la KL inversa (naranja) se contrae hasta la anchura condicional, $\sqrt{1-\rho^2}\approx0.53$ veces la desviación estándar marginal, mientras que la KL directa (verde) conserva la anchura marginal aunque se extiende hacia regiones de baja densidad.](../img/mdl-prob-bayes-mean-field.svg)

<!--en:dc890e46-->
Comprobemos esta predicción numéricamente. Inicializamos en la aproximación de
Laplace y ejecutamos 3000 iteraciones de ascenso de gradiente estocástico
mediante la :eqref:`eq_mdl-bayes-vi-gradients`, con 256 realizaciones aleatorias
reparametrizadas por paso y una tasa de aprendizaje que decae como $1/\sqrt t$.
Promediar los últimos 1000 iterados suaviza el ruido de optimización y permite
comparar directamente las desviaciones estándar ajustadas con la predicción de
la proposición a partir de la correlación $\rho$ de la cuadrícula.

<!--en:d364ff39-->
La media de campo medio queda a aproximadamente una décima de desviación
estándar a posteriori de la media de la cuadrícula, mientras que sus
desviaciones estándar se reducen a cerca de la mitad de las anchuras verdaderas
y coinciden con las predicciones analíticas ($0.54$ y $0.25$) con un margen del
$2\%$. El optimizador ha convergido con limpieza, de modo que la discrepancia
restante proviene por completo de la familia variacional restrictiva. Familias
más ricas, como las gaussianas de covarianza completa, las mezclas o los flujos
normalizantes, cierran esa brecha a un mayor costo computacional. Recordemos que
una ELBO convergida solo confirma que la optimización ha terminado *dentro de la
familia elegida*; por sí sola, nunca certifica que la familia se ajuste
realmente a la distribución a posteriori.

<!--en:d6c685d9-->
## Comparación de los métodos

<!--en:b6570dc9-->
Ahora disponemos de cuatro aproximaciones distintas de exactamente la misma distribución a posteriori. Un único gráfico las reúne lado a lado sobre la densidad marginal de la pendiente $\theta_1$: la curva exacta de la cuadrícula, la gaussiana de Laplace, la gaussiana de campo medio y un histograma de las muestras de Metropolis.

<!--en:9720b015-->
El histograma de Metropolis sigue con fidelidad la distribución a posteriori exacta, incluida su asimetría. La curva de Laplace queda centrada en la moda, a la izquierda de la media verdadera, y es ligeramente demasiado estrecha. La gaussiana de campo medio tiene aproximadamente la mitad de anchura que la marginal exacta y, por construcción, produce una correlación nula frente al valor real $\rho=-0.86$.

<!--en:6d216921-->
| Método | Representación | Diagnóstico principal | Fallo característico |

<!--en:7df88fb5-->
| Cuadrícula | puntos ponderados en una malla | masa en el borde de la cuadrícula | costo $m^d$ en dimensión $d$ |

<!--en:0a3449ff-->
| Laplace | una gaussiana en la moda | comparación con muestras | asimetría, colas, fronteras, otras modas |

<!--en:ae394a3e-->
| Muestreo por rechazo | muestras exactas independientes | tasa de aceptación | la tasa cae como $n^{-d/2}$; requiere una cota $M$ |

<!--en:608328f8-->
| Muestreo por importancia | muestras ponderadas independientes | ESS de los pesos, peso máximo, repeticiones | propuesta de colas ligeras o mal centrada |

<!--en:4bcf8211-->
| MCMC | muestras correlacionadas de la distribución a posteriori | trazas, $\widehat R$ dividido, ESS, MCSE | mezcla lenta, modas no visitadas |

<!--en:d64da247-->
| Inferencia variacional | miembro optimizado de una familia | comparación con muestras | familia demasiado estrecha; $q$ factorizada con exceso de confianza |

<!--en:9ca29cf6-->
¿Qué método conviene elegir en la práctica? Con solo un puñado de parámetros, use una cuadrícula. Para una distribución a posteriori suave y unimodal, la aproximación de Laplace ofrece una primera respuesta rápida y una buena propuesta inicial. Cuando una esperanza requiera una barra de error fiable, recurra a MCMC junto con sus tres diagnósticos. La inferencia variacional destaca cuando la aproximación a posteriori debe integrarse en un bucle de optimización mayor, siempre que recuerde que las familias factorizadas subestiman la incertidumbre. Como ninguna de las dos aproximaciones gaussianas ofrece una comprobación autónoma de su exactitud, conviene validar ambas frente a un muestreador siempre que sea viable.

<!--en:0793fe94-->
Conviene ser francos respecto a la escala: ninguno de estos cuatro métodos escala bien a la distribución a posteriori completa de los parámetros de una red neuronal grande. Los pesos de importancia colapsan al crecer la dimensión, MCMC por paseo aleatorio necesita cada vez más pasos por muestra independiente, la hessiana completa tiene $d^2$ elementos y la distribución $q$ de campo medio subestima la incertidumbre según el factor de correlación que acabamos de deducir. Peor aún, las simetrías arquitectónicas de una red neuronal duplican cada moda a posteriori por cada permutación y cambio de signo de sus unidades ocultas (ejercicio :exref:`ex_mdl-bayesian-computation-two-modes`).

<!--en:2a594ba3-->
En redes grandes, la respuesta más utilizada a la pregunta que abrió esta sección es más sencilla que cualquiera de los cuatro métodos. Entrenamos la misma red varias veces desde distintas inicializaciones aleatorias y promediamos las probabilidades predichas. Este *ensamble profundo* (en inglés, deep ensemble) :cite:`Lakshminarayanan.Pritzel.Blundell.2017` constituye una estimación de Monte Carlo aproximada de la predictiva a posteriori de la :eqref:`eq_mdl-bayes-predictive`, en la que un puñado de redes entrenadas de forma independiente sustituye a las muestras de la distribución a posteriori. Cada ejecución se asienta en una moda distinta, de modo que el promedio abarca varias modas, algo que un único ajuste de Laplace o de campo medio no puede lograr. Donde los miembros discrepan, por lo general lejos de los datos de entrenamiento, la predicción promediada pierde confianza. Sin embargo, los miembros no son muestras a posteriori y nada garantiza que deban ponderarse por igual. Además, sus errores están correlacionados, por lo que añadir miembros solo ayuda hasta cierto punto: con una correlación por pares $\rho$, la varianza del promedio nunca baja de la fracción $\rho$ de la varianza de un solo miembro (ejercicio :exref:`ex_mdl-random-variables-using-textrmvar-x-y` en la :numref:`sec_mdl-joint-distributions`).

<!--en:b69318d0-->
No obstante, las ideas centrales de esta sección reaparecen a lo largo del aprendizaje profundo siempre que una distribución se conoce solo salvo una constante de normalización. La cota inferior de la evidencia entrena autocodificadores variacionales :cite:`Kingma.Welling.2014` (:numref:`sec_diffusion-latent`), donde una red codificadora produce $q$, así como modelos de difusión discretos (:numref:`sec_diffusion-discrete`). Los pesos de importancia y el tamaño efectivo de la muestra permiten que los métodos de gradiente de política reutilicen trayectorias pasadas (:numref:`sec_ppo`). Y las propuestas guiadas por gradiente, desprovistas de su paso de aceptación y rechazo, se convierten en los muestreadores de Langevin que impulsan los modelos generativos basados en el score (:numref:`sec_diffusion-denoising`). Por último, todo método de muestreo devuelve un promedio empírico sobre un número finito de muestras; la siguiente sección analiza con qué precisión se concentran esos promedios de muestra finita en torno a sus esperanzas cuando las muestras son independientes.

<!--en:30ac03ff-->
## Resumen

<!--en:8a485d4e-->
Entrenar un modelo hasta obtener un único vector de parámetros trata esa estimación puntual como si se conociera con certeza. Lejos de los datos de entrenamiento, los vectores de parámetros plausibles pueden discrepar en varios órdenes de magnitud, y promediar sobre ellos en la predictiva a posteriori puede multiplicar varias veces las probabilidades de sucesos raros. Calcular ese promedio exige integrar respecto a una distribución a posteriori conocida solo salvo su constante de normalización. Los cuatro métodos de esta sección sortean la constante desconocida trabajando únicamente con cocientes o diferencias en los que se cancela: la curvatura local en la moda (Laplace), las razones de densidades $\widetilde p/q$ (muestreo por rechazo y por importancia), los cocientes de aceptación $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$ (Metropolis-Hastings) y un objetivo de optimización que difiere de la divergencia KL inversa en una constante (inferencia variacional). Los muestreadores incorporan diagnósticos integrados (el ESS de los pesos en muestreo por importancia, y el $\widehat R$ dividido, el tiempo de autocorrelación $\kappa$ y el MCSE en MCMC), mientras que las aproximaciones gaussianas deben comprobarse frente a muestras. Aunque la inferencia bayesiana completa sigue siendo intratable para redes neuronales grandes, la cota inferior de la evidencia, los pesos de importancia y la dinámica de Langevin reaparecen a lo largo del libro siempre que trabajamos con distribuciones no normalizadas.

<!--en:2294243a-->
## Ejercicios

<!--en:5840c830-->
1. **Aceptación de Metropolis-Hastings.** La probabilidad de aceptación de la
   :eqref:`eq_mdl-bayes-mh` convierte cualquier propuesta en una cadena cuya
   distribución objetivo es la distribución a posteriori.
    1. En un espacio de estados continuo, el núcleo de transición tiene una
       parte de densidad
       $g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')$
       y un átomo en el estado actual $\boldsymbol\theta$ de masa
       $r(\boldsymbol\theta)=1-\int g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')\,d\boldsymbol\theta'$,
       la probabilidad de rechazo. Demuestre que la distribución a posteriori
       es estacionaria teniendo en cuenta el átomo. *Sugerencia:* el átomo
       aporta $\pi(\boldsymbol\theta')r(\boldsymbol\theta')$ a la densidad en
       $\boldsymbol\theta'$ tras un paso.
    1. Un muestreador de independencia propone $\boldsymbol\theta'\sim q$ sin
       importar el estado actual. Demuestre que su probabilidad de aceptación
       es $\min(1,w(\boldsymbol\theta')/w(\boldsymbol\theta))$ con el peso de
       importancia $w$ de la :eqref:`eq_mdl-bayes-importance`. ¿Qué hace la
       cadena después de alcanzar un estado cuyo peso es mucho mayor que los
       pesos de las propuestas habituales?
    1. La regla de Barker acepta una propuesta simétrica con probabilidad
       $\widetilde p(\boldsymbol\theta')/(\widetilde
       p(\boldsymbol\theta)+\widetilde p(\boldsymbol\theta'))$. Demuestre que
       satisface el balance detallado. Escriba su matriz de transición para la
       cadena de dos estados del texto y demuestre que la cadena de Metropolis
       se mueve con mayor frecuencia desde ambos estados. En una cadena de dos
       estados, la autocorrelación de cualquier función del estado es
       $\rho_k=\lambda^k$, donde $\lambda$ es el segundo valor propio de la
       matriz de transición. Calcule $\lambda$ y
       $\kappa=(1+\lambda)/(1-\lambda)$ para ambas reglas. ¿Cuál produce el
       menor error de Monte Carlo para el mismo número de pasos? *Sugerencia:*
       la regla de Barker da los elementos fuera de la diagonal $3/4$ y $1/4$,
       frente a $1$ y $1/3$ en Metropolis.
   :exlabel:`ex_mdl-bayesian-computation-mh-acceptance`

<!--en:dbfc9132-->
1. [code] **Escala de la propuesta.** La función `run_chains` multiplica el
   factor de Cholesky de `laplace_cov` por una escala, fijada en $1.1$ en el
   texto.
    1. Haga un barrido de valores de la escala en
       $\{0.05,0.2,0.5,1.1,1.7,2.4,3,10\}$, manteniendo los 12 000 pasos por
       cadena y el periodo de calentamiento. Para cada valor, registre la tasa
       de aceptación, el $\widehat R$ dividido y el menor ESS de `chain_ess`
       dividido entre las $48{,}000$ evaluaciones de la log-conjunta de las
       cuatro cadenas. Represente gráficamente el ESS por evaluación frente a
       la tasa de aceptación. ¿En qué intervalo de tasas de aceptación se
       mantiene el ESS por evaluación dentro de un factor de dos de su máximo?
    1. Para una distribución objetivo gaussiana estándar de dimensión $d$ y la
       propuesta $\mathcal N(\boldsymbol\theta,(\ell^2/d)\mathbf I)$,
       :citet:`Roberts.Gelman.Gilks.1997` demuestran que, cuando $d\to\infty$,
       la eficiencia es máxima en $\ell\approx2.38$, donde la tasa de
       aceptación es de aproximadamente $0.234$. La distribución a posteriori
       logística es cercana a su aproximación de Laplace, por lo que el factor
       de Cholesky la vuelve aproximadamente estándar. ¿Qué escala sugiere
       este resultado para $d=2$? ¿Cómo se comparan la mejor escala de su
       barrido de valores y su tasa de aceptación?
    1. ¿Cuáles de los diagnósticos del texto señalan un problema en la
       ejecución con escala $0.05$? ¿Es la tasa de aceptación uno de ellos?
       ¿A qué distancia está la media a posteriori de esa ejecución de la media
       de la cuadrícula, expresada en unidades de su propio MCSE?
   :exlabel:`ex_mdl-bayesian-computation-proposal-scale`

<!--en:b3a197bb-->
1. **Laplace y parametrización.** Una moneda muestra 9 caras y 4 cruces. Bajo
   una distribución a priori uniforme, la distribución a posteriori de su
   probabilidad de cara $\theta$ es $\mathrm{Beta}(10,5)$, con media $2/3$,
   desviación estándar $0.118$ e intervalo central del $95\%$ $[0.419,0.872]$.
    1. La aproximación de Laplace de la :eqref:`eq_mdl-bayes-laplace` en el
       parámetro $\theta$ tiene media $9/13$ y desviación estándar $0.128$,
       como se calculó en el texto. Indique su intervalo central del $95\%$ y
       la probabilidad que asigna fuera de $[0,1]$.
    1. En el logaritmo del cociente de probabilidades
       $\eta=\log(\theta/(1-\theta))$, la densidad a posteriori es proporcional
       a $\operatorname{sigmoid}(\eta)^{10}(1-\operatorname{sigmoid}(\eta))^5$,
       porque el jacobiano $d\theta/d\eta=\theta(1-\theta)$ añade un recuento a
       cada lado. Demuestre que su moda es $\eta=\log2$, calcule la curvatura
       de la log-densidad en ese punto y transforme el intervalo central del
       $95\%$ de la aproximación de Laplace de vuelta a $\theta$.
    1. ¿Cuál de las dos aproximaciones está más cerca de la distribución a
       posteriori exacta? ¿Por qué depende la aproximación de Laplace de la
       parametrización, mientras que la probabilidad a posteriori exacta de un
       suceso como $\theta>1/2$ no depende de ella?
   :exlabel:`ex_mdl-bayesian-computation-laplace-parameterization`

<!--en:66c19aae-->
1. [code] **Predicciones moderadas.** ● Bajo la aproximación de Laplace de la
   :eqref:`eq_mdl-bayes-laplace`, el logit
   $a=\mathbf z_\star^\top\boldsymbol\theta$ en una entrada de prueba con
   $\mathbf z_\star=(1,x_\star)^\top$ sigue una distribución gaussiana con
   media $\mu_a=\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}}$ y
   varianza $s_a^2=\mathbf z_\star^\top\mathbf H^{-1}\mathbf z_\star$. La
   aproximación probit $\operatorname{sigmoid}(a)\approx\Phi(\lambda a)$ con
   $\lambda^2=\pi/8$, donde $\Phi$ es la función de distribución acumulada de
   la normal estándar, convierte la integral predictiva de la
   :eqref:`eq_mdl-bayes-predictive` en una expresión en forma cerrada
   :cite:`MacKay.1992`.
    1. Demuestre que
       $\mathbb{E}[\Phi(\lambda a)]=\Phi\bigl(\lambda\mu_a/\sqrt{1+\lambda^2s_a^2}\bigr)$
       para $a\sim\mathcal N(\mu_a,s_a^2)$. *Sugerencia:* escriba
       $\Phi(\lambda a)$ como $P(U\le\lambda a)$ para una variable normal
       estándar independiente $U$. Concluya que la predicción moderada
       $\operatorname{sigmoid}\bigl(\mu_a/\sqrt{1+\pi s_a^2/8}\bigr)$ se sitúa
       entre $\operatorname{sigmoid}(\mu_a)$ y $1/2$.
    1. Calcule las predicciones moderadas en $x_\star\in\{-3,2,7\}$ a partir de
       `theta_map` y `laplace_cov`, y compárelas con los valores por
       sustitución y de la predictiva a posteriori que imprime su ejecución.
    1. Calcule tres cantidades en las mismas entradas: la predicción por
       sustitución
       $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$,
       la predicción en la media a posteriori
       $\operatorname{sigmoid}(\mathbf z_\star^\top\mathbb{E}[\boldsymbol\theta\mid\mathcal D])$
       y la predictiva a posteriori
       $\mathbb{E}[\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)\mid\mathcal D]$.
       ¿Cuál de los dos pasos, de la moda a la media o de la media al promedio,
       aleja la predicción de $1/2$, y cuál la acerca? ¿Por qué ambos pasos son
       pequeños en $x_\star=2$, pero no en $x_\star=-3$ ni en $x_\star=7$?
       ¿Qué implica esto sobre el uso de la aproximación de Laplace para
       moderar predicciones con exceso de confianza?
   :exlabel:`ex_mdl-bayesian-computation-moderated-predictions`

<!--en:c3417d5d-->
1. [code] **Predicción del ESS de los pesos.** ● Por la proposición del texto,
   $N_{\mathrm{eff}}/N$ tiende a $(\mathbb{E}_q[w])^2/\mathbb{E}_q[w^2]$ al
   crecer el número $N$ de muestras.
    1. Sea la distribución objetivo normalizada $\mathcal N(\mu,s_p^2)$ y la
       propuesta $\mathcal N(\nu,s_q^2)$ en una dimensión, y sea $r=s_q/s_p$.
       Demuestre que, para $s_q^2>s_p^2/2$,

       $$\frac{\mathbb{E}_q[w^2]}{(\mathbb{E}_q[w])^2}=\frac{r^2}{\sqrt{2r^2-1}}\exp\!\left(\frac{(\mu-\nu)^2}{2s_q^2-s_p^2}\right),$$

       y que el cociente es infinito para $s_q^2\le s_p^2/2$. ¿Qué valor de $r$
       minimiza el cociente cuando $\mu=\nu$?
    1. Aproxime la distribución a posteriori mediante gaussianas independientes
       con las medias y desviaciones estándar de la cuadrícula, ignorando la
       correlación, de modo que el cociente se factorice por coordenadas.
       Prediga el ESS de las 20 000 muestras con la distribución a priori como
       propuesta y compárelo con el valor impreso. Repita el cálculo para las
       propuestas a priori con $\tau=0.5$ y $\tau=10$: fije `prior_var`
       $=\tau^2$ en la celda del modelo, vuelva a ejecutar las celdas hasta la
       celda de muestreo por importancia y compare la predicción con la
       medición. ¿Qué factor de la fórmula hace que una distribución a priori
       estrecha sea una mala propuesta, y cuál hace que lo sea una distribución
       a priori ancha?
    1. Bajo la misma aproximación, ¿para qué coordenadas de su ejecución tiene
       varianza de pesos infinita la propuesta
       $\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},0.3\,\mathbf I)$?
       Ejecútela diez veces con 5000 muestras y registre el ESS, el mayor peso
       normalizado y la media a posteriori estimada. ¿Por qué una ejecución
       cuya estimación parece plausible no demuestra que la propuesta sea
       adecuada?
    1. El muestreo por rechazo desde la distribución a priori conserva una
       muestra con probabilidad $L(\boldsymbol\theta)/\max L$, donde $L$ es la
       verosimilitud y $\max L$ es su valor en el estimador de máxima
       verosimilitud (para datos separables, su supremo 1). Mida la tasa de
       aceptación en sus datos y en datos con diez veces más puntos. Explique
       el decaimiento con $n$ a partir del volumen de la distribución a
       posteriori y compare esa tasa con la fracción de ESS del muestreo por
       importancia desde la misma distribución a priori.
   :exlabel:`ex_mdl-bayesian-computation-weight-ess`

<!--en:36facba3-->
1. [code] **Estimación de la evidencia.** ● Sea $q$ una propuesta normalizada,
   sea $w=p(\mathcal D,\boldsymbol\theta)/q(\boldsymbol\theta)$ y sea
   $\hat Z_N=\frac1N\sum_{s=1}^Nw(\boldsymbol\theta_s)$ para muestras
   independientes $\boldsymbol\theta_s\sim q$.
    1. Demuestre que $\hat Z_N$ es una estimación insesgada de $p(\mathcal D)$
       y que $\mathbb{E}[\log\hat Z_N]\le\log p(\mathcal D)$. Demuestre que
       $\mathbb{E}[\log\hat Z_1]$ es la ELBO de la :eqref:`eq_mdl-bayes-vi-elbo`
       correspondiente a $q$ y que $\mathbb{E}[\log\hat Z_N]$ no decrece con
       $N$ :cite:`Burda.Grosse.Salakhutdinov.2016`.
    1. La función `log_joint` omite la constante de normalización
       $-\log(2\pi\tau^2)$ de la distribución a priori bidimensional. Añádala y
       calcule $\log p(\mathcal D)$ de tres maneras: sumando la densidad sobre
       la cuadrícula y multiplicando por el área de una celda de la cuadrícula,
       mediante $\hat Z_N$ con 5000 muestras de la propuesta de Laplace y
       mediante la evidencia de Laplace
       $\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})+\log2\pi-\tfrac12\log\det\mathbf H$.
       La estimación de Laplace de $p(\mathcal D)$ resulta un pequeño
       porcentaje por debajo, alrededor de $0.04$ en $\log p(\mathcal D)$.
       ¿Qué propiedad de la distribución a posteriori, vista en la celda de la
       cuadrícula, explica ese signo?
    1. Estime la ELBO de la aproximación de Laplace y del ajuste de campo medio
       con $10^5$ muestras de cada uno e indique el MCSE de cada estimación.
       Según la :eqref:`eq_mdl-bayes-elbo-gap`, la brecha entre
       $\log p(\mathcal D)$ y la ELBO de $q$ es
       $D_{\textrm{KL}}(q\|p(\cdot\mid\mathcal D))$. Compare las dos
       gaussianas mediante esta divergencia.
   :exlabel:`ex_mdl-bayesian-computation-evidence`

<!--en:7397c8b0-->
1. [code] **Una distribución a posteriori con dos modas.** ● Se extraen
   cincuenta observaciones como $y_i\sim\mathcal N(\theta^2,1)$ con valor
   verdadero $\theta=1$, y $\theta$ tiene la distribución a priori
   $\mathcal N(0,4)$. La verosimilitud depende de $\theta$ solo a través de
   $\theta^2$, del mismo modo que la pérdida de una red neuronal no cambia
   cuando los pesos de entrada, el sesgo y los pesos de salida de una unidad
   oculta $\tanh$ cambian de signo a la vez. Por tanto, la distribución a
   posteriori es simétrica bajo $\theta\mapsto-\theta$.
    1. Calcule la distribución a posteriori en una cuadrícula unidimensional.
       Indique $\mathbb{E}[\theta\mid\mathcal D]$,
       $\mathbb{E}[\theta^2\mid\mathcal D]$ y la razón entre la densidad a
       posteriori en $\theta=0$ y su valor en una moda.
    1. Demuestre que la gaussiana que minimiza la divergencia directa
       $D_{\textrm{KL}}(p\|q)$ iguala la media y la varianza de $p$. ¿Dónde
       sitúa esta gaussiana su moda para esta distribución a posteriori y hasta
       qué punto es plausible ese punto bajo $p$?
    1. Ajuste tres aproximaciones locales: la aproximación de Laplace en la
       moda positiva, una gaussiana unidimensional ajustada mediante el ascenso
       de la ELBO de la celda variacional iniciada en $m=0.5$ y cuatro cadenas
       de Metropolis con desviación estándar de propuesta $0.2$ iniciadas en
       $\theta\in\{0.5,1,1.5,2\}$. Luego vuelva a ejecutar las cadenas desde
       $\theta\in\{-2,-0.5,0.5,2\}$. ¿Qué métodos informan de una sola moda?
       Para cada ejecución, ¿cuáles de sus diagnósticos (el $\widehat R$
       dividido y el ESS en las cadenas, la ELBO en el ajuste variacional)
       revelan el problema?
    1. ¿Qué esperanzas a posteriori sigue estimando correctamente una
       aproximación de una sola moda? Una red con $h$ unidades ocultas $\tanh$
       presenta el cambio de signo de este problema en cada unidad y, además,
       las $h!$ permutaciones de sus unidades ocultas (ejercicio
       :exref:`ex_mdl-maximum-likelihood-relu-symmetries`). ¿Cuántas copias
       equivalentes de una moda tiene su distribución a posteriori bajo una
       distribución a priori gaussiana isótropa? ¿Qué sugiere esto acerca de
       aproximar la distribución a posteriori de una red neuronal con alguno de
       los métodos de esta sección?
   :exlabel:`ex_mdl-bayesian-computation-two-modes`

<!--en:c17f3a86-->
1. [code] **Colas de la distribución a posteriori logística.** ●● Un teorema del
   límite central para el muestreo por importancia requiere que los pesos
   tengan un segundo momento finito. La propuesta de Laplace de la celda de
   muestreo por importancia suele alcanzar un ESS elevado. En todo el
   ejercicio, $\tau^2=$ `prior_var` $=4$ es la varianza a priori en la
   distribución a posteriori de la :eqref:`eq_mdl-bayes-logistic-posterior`.
    1. Fije un vector unitario $\mathbf v$ y sea $\boldsymbol\theta=t\mathbf v$.
       Demuestre que la log-verosimilitud de la
       :eqref:`eq_mdl-bayes-logistic-posterior` es igual a
       $-c(\mathbf v)t+O(1)$ cuando $t\to\infty$, donde $c(\mathbf v)$ es la
       suma de $|\mathbf z_i^\top\mathbf v|$ sobre las observaciones con
       $y_i=1$ y $\mathbf z_i^\top\mathbf v<0$, o con $y_i=0$ y
       $\mathbf z_i^\top\mathbf v>0$. ¿Para qué conjuntos de datos se cumple
       $c(\mathbf v)>0$ para todo $\mathbf v$?
    1. Concluya que una propuesta gaussiana $\mathcal N(\mathbf m,\mathbf S)$
       tiene $\mathbb{E}_q[w^2]=\infty$ cuando algún valor propio de
       $\mathbf S$ es menor que $\tau^2/2$, y $\mathbb{E}_q[w^2]<\infty$ cuando
       todo valor propio de $\mathbf S$ supera $\tau^2/2$. ¿Cuál de las dos
       propuestas de la celda de muestreo por importancia tiene pesos con
       varianza finita? Compare esta respuesta con la que da la fórmula del
       ejercicio :exref:`ex_mdl-bayesian-computation-weight-ess`a para la
       propuesta de Laplace cuando la distribución a posteriori se aproxima por
       una gaussiana.
    1. A lo largo de cada vector propio de `laplace_cov`, en ambos sentidos,
       halle la distancia de Mahalanobis desde $\boldsymbol\theta_{\mathrm{MAP}}$
       a partir de la cual $\widetilde p^2/q$ supera su valor en
       $\boldsymbol\theta_{\mathrm{MAP}}$. ¿Qué probabilidad tiene una sola
       muestra de la propuesta de Laplace de caer tan lejos? Concilie su
       respuesta con el ESS que imprime su ejecución.
    1. :citet:`Geweke.1989` construye densidades de importancia a partir de
       aproximaciones $t$ de Student multivariantes en la moda a posteriori.
       Use una propuesta $t$ de Student con $3$ grados de libertad, ubicación
       $\boldsymbol\theta_{\mathrm{MAP}}$ y matriz de escala `laplace_cov`, y
       demuestre que sus pesos tienen varianza finita. Compárela con la
       propuesta de Laplace a lo largo de 20 ejecuciones en el ESS y en la
       estimación de la probabilidad de cola
       $P(\theta_1>\bar\theta_1+3s_1\mid\mathcal D)$, donde $\bar\theta_1$ y
       $s_1$ son la media y la desviación estándar de la pendiente en la
       cuadrícula; como valor de referencia, evalúe la distribución a
       posteriori en una cuadrícula el doble de ancha. Pruebe también la mezcla
       defensiva del texto y explique por qué sus pesos están acotados.
   :exlabel:`ex_mdl-bayesian-computation-posterior-tails`

<!--en:fcb38077-->
1. [code] **Propuestas de Langevin.** ●● El algoritmo de Langevin ajustado por
   Metropolis propone
   $\boldsymbol\theta'=\boldsymbol\theta+\tfrac{\epsilon^2}{2}\mathbf
   C\nabla\log\widetilde p(\boldsymbol\theta)+\epsilon\,\mathbf
   C^{1/2}\boldsymbol\xi$ con $\boldsymbol\xi\sim\mathcal N(\mathbf
   0,\mathbf I)$ y un precondicionador $\mathbf C$; tome $\mathbf C$ como la
   covarianza de Laplace $\mathbf H^{-1}$ y $\mathbf C^{1/2}$ como su factor de
   Cholesky.
    1. Escriba la densidad de la propuesta
       $g(\boldsymbol\theta'\mid\boldsymbol\theta)$ y el factor de Hastings de
       la regla de aceptación de la :eqref:`eq_mdl-bayes-mh`. ¿Por qué la
       propuesta no es simétrica?
    1. Implemente el muestreador con `grad_log_joint` y ejecute cuatro cadenas
       para $\epsilon\in\{0.5,1,1.5\}$. Indique la tasa de aceptación, el
       $\widehat R$ dividido y el ESS por evaluación del gradiente, y compárelo
       con el ESS por evaluación de la log-conjunta del paseo aleatorio.
    1. Sin el paso de aceptación, la cadena es el algoritmo de Langevin sin
       ajustar. Ejecútelo con $\epsilon=1$ y compare su media y sus
       desviaciones estándar con las de la cuadrícula. ¿Cuál de los dos
       errores, el sesgo de la discretización o el error de Monte Carlo,
       elimina el paso de Metropolis?
   :exlabel:`ex_mdl-bayesian-computation-mala`

<!--en:948b0387-->
[Discusiones](https://d2l.discourse.group/t/36833)

<!--en:814a7aa8-->
Computación bayesiana: Laplace, muestreo por importancia, MCMC y VI<br>**predictiva a posteriori · aproximación de Laplace · muestreo por importancia y ESS · Metropolis-Hastings · diagnósticos de mezcla · inferencia variacional**

<!--en:97f05614-->
::: {.slide title="Por qué fallan las estimaciones puntuales lejos de los datos de entrenamiento"}

<!--en:25d9aa8a-->
[Motivación y problema central]{.kicker}

<!--en:62ca0561-->
- **Regresión logística 1D con $n = 20$ puntos ($x_i \in [0, 4]$):** Dentro del intervalo de entrenamiento, en $x_\star = 2$, la predicción MAP por sustitución ($0.524$) y el promedio a posteriori ($0.529$) coinciden con una diferencia menor de $0.01$.

<!--en:977be4ff-->
- **Discrepancia de órdenes de magnitud fuera de los datos:** En $x_\star = -3$, los vectores de parámetros plausibles predicen valores desde $4 \times 10^{-5}$ hasta $0.09$.

<!--en:53f39350-->
- **Cambio de un factor de cinco en sucesos raros:** El promedio predictivo a posteriori es $0.019$ (aproximadamente **$4.6\times$ mayor** que la predicción MAP por sustitución, $0.0041$), lo que curva el logaritmo del cociente de probabilidades de vuelta hacia cero fuera de los datos.

<!--en:22c18a96-->
::: {.slide title="La predictiva a posteriori y el objetivo no normalizado"}

<!--en:e8756717-->
[El problema de integración]{.kicker}

<!--en:251fba46-->
- **Densidad conjunta no normalizada:** En la regresión logística bayesiana, $\widetilde{p}(\boldsymbol{\theta}) = p(\mathcal{D} \mid \boldsymbol{\theta})p(\boldsymbol{\theta})$ y sus derivadas $\nabla \log \widetilde{p}, \mathbf{H}(\boldsymbol{\theta})$ se evalúan en tiempo $O(n)$.

<!--en:bd975028-->
- **Cómo se cancela $p(\mathcal{D})$:** Como la evidencia $p(\mathcal{D}) = \int \widetilde{p}(\boldsymbol{\theta})\,d\boldsymbol{\theta}$ es intratable, Laplace, el muestreo por importancia, MCMC y VI trabajan con cocientes o diferencias en los que $p(\mathcal{D})$ desaparece.

<!--en:cd58bbd6-->
::: {.slide title="Pendiente y curvatura de la log-densidad a posteriori"}

<!--en:5d6bf713-->
[Gradiente y hessiana negativa]{.kicker}

<!--en:d1c04b43-->
Al derivar $\log \widetilde{p}(\boldsymbol{\theta})$ respecto a $\boldsymbol{\theta}$ se obtienen el gradiente y la matriz hessiana negativa que emplean la optimización, Laplace y los muestreadores guiados por gradiente:

<!--en:7ef297a2-->
- **Gradiente guiado por los residuos:** Cada observación $i$ desplaza $\boldsymbol{\theta}$ en la dirección de $\mathbf{z}_i$ en proporción a su error de predicción $y_i - p_i$, mientras que la distribución a priori atrae $\boldsymbol{\theta}$ radialmente hacia el origen.

<!--en:9a7d3ff3-->
- **Curvatura ponderada por la incertidumbre:** Como $p_i(1-p_i) \le 1/4$ alcanza su máximo en $p_i = 1/2$, los ejemplos cercanos a la frontera de decisión aportan la mayor curvatura a $\mathbf{H}(\boldsymbol{\theta})$.

<!--en:78511512-->
- **Log-concavidad estricta:** La distribución a priori suma $\tau^{-2}\mathbf{I}$, lo que eleva cada valor propio de $\mathbf{H}(\boldsymbol{\theta})$ al menos hasta $\tau^{-2} > 0$ para que la distribución a posteriori tenga una única moda global finita $\boldsymbol{\theta}_{\mathrm{MAP}}$ incluso con datos linealmente separables.

<!--en:1e3faa7b-->
::: {.slide title="Aproximación de Laplace: una gaussiana en la moda"}

<!--en:026901f8-->
[Método 1: ajuste cuadrático local]{.kicker}

<!--en:f7086e65-->
- **Desarrollo de Taylor de segundo orden en $\boldsymbol{\theta}_{\mathrm{MAP}}$:** Como $\nabla \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) = \mathbf{0}$, al desarrollar alrededor de la moda con $\mathbf{H} = \mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})$ se obtiene:
  $$\log \widetilde{p}(\boldsymbol{\theta}) \approx \log \widetilde{p}(\boldsymbol{\theta}_{\mathrm{MAP}}) - \frac{1}{2}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})^\top \mathbf{H}(\boldsymbol{\theta} - \boldsymbol{\theta}_{\mathrm{MAP}})$$

<!--en:b74c2367-->
- **Al aplicar la exponencial se obtiene una gaussiana:** $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx \mathcal{N}\bigl(\boldsymbol{\theta}_{\mathrm{MAP}},\, \mathbf{H}^{-1}\bigr)$.

<!--en:e2f8c750-->
- **Ciega a la asimetría y las fronteras:** En $\mathrm{Gamma}(4,1) \propto \theta^3 e^{-\theta}$ ($\theta > 0$), Laplace ajusta $\mathcal{N}(3, 3)$ en la moda $\theta = 3$, pasa por alto la media verdadera $4$ y vierte un $4.2\%$ de masa por debajo de $\theta = 0$.

<!--en:3aeb3658-->
::: {.slide title="Cálculo de la aproximación de Laplace mediante el método de Newton"}

<!--en:e94df919-->
[Moda y curvatura en código]{.kicker}

<!--en:7c718fac-->
Diez pasos de Newton $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{H}(\boldsymbol{\theta})^{-1}\nabla \log \widetilde{p}(\boldsymbol{\theta})$ desde el origen localizan $\boldsymbol{\theta}_{\mathrm{MAP}}$, y una inversión matricial $\mathbf{H}(\boldsymbol{\theta}_{\mathrm{MAP}})^{-1}$ proporciona la covarianza:

<!--en:5b033b47-->
- **Contracción hacia el origen:** La distribución a priori atrae la moda ajustada $\boldsymbol{\theta}_{\mathrm{MAP}} = (-2.14, 1.12)$ hacia cero respecto a los parámetros generadores verdaderos $\boldsymbol{\theta}^\star = (-3.0, 1.5)$.

<!--en:cad30328-->
- **Fuerte correlación negativa ($\rho = -0.86$):** Como todas las entradas de entrenamiento $x_i \in [0, 4]$ son positivas, aumentar la pendiente $\theta_1$ exige reducir el intercepto $\theta_0$ para que la frontera de decisión $-\theta_0/\theta_1 \approx 2$ permanezca dentro de la nube de datos.

<!--en:75d1c848-->
::: {.slide title="Referencia exacta en cuadrícula: la asimetría desplaza la media"}

<!--en:42213f8e-->
[Verdad de referencia en baja dimensión]{.kicker}

<!--en:c3981d84-->
Con $d = 2$ parámetros, evaluar $\widetilde{p}(\boldsymbol{\theta})$ en una retícula de $241 \times 241$ que abarca $\boldsymbol{\theta}_{\mathrm{MAP}} \pm 7$ desviaciones estándar de Laplace proporciona una referencia exacta:

<!--en:9cbe6d37-->
- **La asimetría separa la media de la moda:** Como las pendientes mayores siguen siendo plausibles una vez que todos los puntos lejanos a la frontera se clasifican con probabilidad cercana a $0$ o a $1$, la distribución a posteriori es asimétrica hacia pendientes mayores: la pendiente media verdadera ($1.24$) se sitúa $+0.25$ desviaciones estándar por encima de la pendiente MAP ($1.12$).

<!--en:a9c6f4d2-->
- **Maldición de la dimensionalidad:** Una retícula con $m$ puntos por eje requiere $m^d$ evaluaciones ($241^2 \approx 5.8 \times 10^4$ en $2\text{D}$, pero $241^{100} \approx 10^{238}$ en $100\text{D}$), por lo que la integración en cuadrícula sirve únicamente como referencia en baja dimensión.

<!--en:74ceb86c-->
::: {.slide title="Extrapolación: predicción por sustitución frente a predictiva a posteriori"}

<!--en:e35d94ad-->
[Moderación predictiva]{.kicker}

<!--en:7a59b12a-->
Comparar la predicción MAP por sustitución $\operatorname{sigmoid}(\mathbf{z}_\star^\top \boldsymbol{\theta}_{\mathrm{MAP}})$ con la predictiva a posteriori exacta en cuadrícula en $x_\star \in \{-3, 2, 7\}$ muestra cómo la incertidumbre de los parámetros modera las predicciones extremas:

<!--en:a90ce13e-->
- **Por qué la incertidumbre acerca las predicciones a $1/2$:** Para logits negativos $a = \mathbf{z}_\star^\top \boldsymbol{\theta} \ll 0$, $\operatorname{sigmoid}(a) \approx e^a$ es estrictamente convexa. Por la desigualdad de Jensen, $\mathbb{E}[e^a] > e^{\mathbb{E}[a]}$: los modelos con pendientes menores producen probabilidades mucho mayores en $x_\star = -3$ y dominan el promedio a posteriori.

<!--en:7ce15002-->
::: {.slide title="Desglose del desplazamiento predictivo de 1.51 nats en x = -3"}

<!--en:db89576e-->
[Descomposición de la log-probabilidad]{.kicker}

<!--en:5591c3d6-->
- **Impulso cuadrático de la varianza ($+2.87$ nats):** Un logit gaussiano $a \sim \mathcal{N}(\mu, s^2)$ tiene $\log \mathbb{E}[e^a] = \mu + s^2/2$, lo que eleva la log-probabilidad de $-6.06$ a $-3.19$.

<!--en:893b8e82-->
- **Tres desplazamientos contrarios ($-1.36$ nats en total):** La asimetría de la moda a la media ($-0.57$), una cola superior corta del logit ($-0.47$) y la saturación de la sigmoide $\operatorname{sigmoid}(a) < e^a$ ($-0.32$) producen el impulso neto de $+1.51$ nats ($4.6\times$).

<!--en:3dd40e9e-->
::: {.slide title="Muestreo por rechazo y colapso dimensional"}

<!--en:a3b4dd2b-->
[Método 2A: aceptación por envolvente]{.kicker}

<!--en:8022ba7c-->
Dada una propuesta manejable $q(\boldsymbol{\theta})$ y una constante envolvente superior $M$ tal que $M q(\boldsymbol{\theta}) \ge \widetilde{p}(\boldsymbol{\theta})$ en todo punto, el **muestreo por rechazo** acepta cada muestra $\boldsymbol{\theta} \sim q$ con probabilidad $a(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{M q(\boldsymbol{\theta})}$:

<!--en:7b4b33a5-->
- **Exactitud sin conocer $p(\mathcal{D})$:** Las muestras aceptadas siguen exactamente $\widetilde{p}(\boldsymbol{\theta})/p(\mathcal{D}) = p(\boldsymbol{\theta} \mid \mathcal{D})$, mientras que la evidencia desconocida solo determina la tasa marginal de aceptación $\int \frac{\widetilde{p}(\boldsymbol{\theta})}{M}\,d\boldsymbol{\theta} = \frac{p(\mathcal{D})}{M}$.

<!--en:cdd573bd-->
- **Colapso exponencial en $d$:** Como la distribución a posteriori se contrae en torno a $\boldsymbol{\theta}^\star$ a razón de $n^{-1/2}$ en cada una de las $d$ coordenadas, su volumen relativo a la distribución a priori se reduce como $n^{-d/2}$ ($30.5\%$ para $9\text{H}, 4\text{T}$ $\to$ $10\%$ para $90\text{H}, 40\text{T}$ $\to$ $3\%$ para $900\text{H}, 400\text{T}$).

<!--en:e028ef08-->
::: {.slide title="Muestreo por importancia autonormalizado"}

<!--en:f0912c34-->
[Método 2B: reponderación de todas las muestras]{.kicker}

<!--en:5e6ce204-->
En lugar de descartar propuestas, el **muestreo por importancia** conserva todas las muestras $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_N \sim q$ y las pondera mediante el cociente sin normalizar $w(\boldsymbol{\theta}) = \frac{\widetilde{p}(\boldsymbol{\theta})}{q(\boldsymbol{\theta})}$:

<!--en:3c3fd87d-->
donde $\bar{w}_s = \frac{w_s}{\sum_{r=1}^N w_r}$ son los pesos autonormalizados (calculados de forma estable mediante log-sum-exp) y $\mathbb{E}_q[w] = p(\mathcal{D})$ se cancela en el cociente:

<!--en:da80690f-->
::: {.slide title="Tamaño efectivo de la muestra y divergencia chi-cuadrado"}

<!--en:a19461e1-->
[Diagnóstico de la degeneración de los pesos]{.kicker}

<!--en:af76ffe2-->
- **Tamaño efectivo de la muestra (ESS):** Cuando una sola muestra acapara casi todo el peso, $N$ muestras ponderadas equivalen a una sola. El ESS lo cuantifica mediante los pesos normalizados $\bar{w}_s$:
  $$N_{\mathrm{eff}} = \frac{1}{\sum_{s=1}^N \bar{w}_s^2}$$

<!--en:e9f691e7-->
- **Límite de muestra grande:** Cuando $N \to \infty$, $\frac{N_{\mathrm{eff}}}{N} \to \frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]} = \frac{1}{1 + \chi^2(p \,\|\, q)} \ge \frac{p(\mathcal{D})}{M}$, lo que supera siempre al muestreo por rechazo ($42.0\%$ frente a $30.5\%$ en la moneda).

<!--en:cb2c40e0-->
- **El riesgo de la masa no visitada:** El ESS empírico mide la desigualdad de los pesos entre las muestras observadas, no si $q$ cubrió todas las modas de $p$.

<!--en:a37cafea-->
::: {.slide title="Problema: colas ligeras y varianza infinita de los pesos"}

<!--en:c609fb25-->
[Colas de la propuesta en regresión logística]{.kicker}

<!--en:caac2a71-->
Comparar la distribución a priori gaussiana ancha ($N = 20{,}000$) frente a la gaussiana de Laplace focalizada ($N = 5{,}000$) en la distribución a posteriori logística revela un riesgo crucial en las colas:

<!--en:6175c610-->
- **Por qué la propuesta de Laplace tiene varianza infinita de los pesos ($\mathbb{E}_q[w^2] = \infty$):** A lo largo de cualquier semirrecta $\boldsymbol{\theta} = t\mathbf{v}$, la log-verosimilitud logística decae solo linealmente en $t$, por lo que las colas de la distribución a posteriori son gaussianas con la varianza *de la distribución a priori* $\tau^2 = 4$. En consecuencia, $\int (\widetilde{p}^2 / q)\,d\boldsymbol{\theta} = \infty$ siempre que algún valor propio de la covarianza de la propuesta $\mathbf{S}$ cumpla $\lambda_{\min}(\mathbf{S}) \le \tau^2/2 = 2$.

<!--en:5e3560f9-->
- **Soluciones defensivas:** Ambos valores propios de Laplace ($1.17$ y $0.05$) quedan por debajo de $2$, lo que provoca colapsos catastróficos poco frecuentes del ESS en ejecuciones repetidas. Usar una **propuesta $t$ de Student** de colas más pesadas o una **mezcla defensiva** $q = 0.9\,\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1}) + 0.1\,\text{prior}$ garantiza pesos acotados $w \le 10$.

<!--en:0068e53c-->
::: {.slide title="Monte Carlo por cadenas de Markov y la regla de Metropolis"}

<!--en:c229cc50-->
[Método 3: paseos aleatorios locales]{.kicker}

<!--en:dcfb7a04-->
- **Cadena de Markov estacionaria:** En lugar de una única propuesta global $q$, MCMC construye un núcleo de transición $T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})$ que deja invariante la distribución a posteriori: $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}' \mid \boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$.

<!--en:a5f7adb9-->
- **Probabilidad de aceptación de Metropolis-Hastings:** Desde el estado $\boldsymbol{\theta}$, proponer $\boldsymbol{\theta}' \sim g(\cdot \mid \boldsymbol{\theta})$ y aceptar con probabilidad:
  $$\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\!\left(1,\, \frac{\widetilde{p}(\boldsymbol{\theta}')\,g(\boldsymbol{\theta} \mid \boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})\,g(\boldsymbol{\theta}' \mid \boldsymbol{\theta})}\right)$$

<!--en:f10761b5-->
- **La evidencia se cancela en el cociente:** Para propuestas simétricas $g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$, los movimientos ascendentes ($\widetilde{p}' \ge \widetilde{p}$) se aceptan siempre y los descendentes se aceptan con probabilidad $\widetilde{p}'/\widetilde{p}$.

<!--en:a8090c4d-->
::: {.slide title="Por qué las propuestas rechazadas deben repetir el estado actual"}

<!--en:35279e42-->
[Ejemplo resuelto de Metropolis de dos estados]{.kicker}

<!--en:a61d3d6e-->
- **Objetivo $\pi = (1/4, 3/4)$ con propuesta de intercambio:** Cuando la propuesta sugiere siempre el *otro* estado, pasar $1 \to 2$ es ascendente ($\widetilde{p}_2/\widetilde{p}_1 = 3 \implies \alpha = 1$), mientras que pasar $2 \to 1$ es descendente ($\alpha = 1/3$).

<!--en:b3238733-->
- **Comprobación de estacionariedad:** La matriz de transición $\mathbf{T} = \begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix}$ conserva $\pi$:
  $$\bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)\begin{pmatrix}0 & 1 \\ 1/3 & 2/3\end{pmatrix} = \bigl(\tfrac{1}{4},\, \tfrac{3}{4}\bigr)$$

<!--en:fc257f5c-->
- **Por qué importan las repeticiones:** El autobucle $T_{22} = 2/3$ registra los movimientos rechazados desde el estado $2$. Descartar los rechazos alternaría $2, 1, 2, 1$ y convergería a $(1/2, 1/2)$.

<!--en:b95ceddc-->
::: {.slide title="El balance detallado garantiza la estacionariedad a posteriori"}

<!--en:06ec9fa2-->
[El teorema fundamental de MCMC]{.kicker}

<!--en:07795ef0-->
- **Flujo simétrico en Metropolis-Hastings:** Para $\boldsymbol{\theta}' \ne \boldsymbol{\theta}$, $\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\alpha(\boldsymbol{\theta}, \boldsymbol{\theta}') = \min\bigl\{\pi(\boldsymbol{\theta})g(\boldsymbol{\theta}'\mid\boldsymbol{\theta}),\, \pi(\boldsymbol{\theta}')g(\boldsymbol{\theta}\mid\boldsymbol{\theta}')\bigr\}$.

<!--en:116f41e8-->
- **Balance detallado $\implies$ estacionariedad:** Al integrar ambos lados sobre $\boldsymbol{\theta}$ se obtiene $\int \pi(\boldsymbol{\theta})T(\boldsymbol{\theta}'\mid\boldsymbol{\theta})\,d\boldsymbol{\theta} = \pi(\boldsymbol{\theta}')$.

<!--en:46959de6-->
::: {.slide title="Implementación de Metropolis precondicionado en NumPy"}

<!--en:8c47a1bc-->
[Paseo aleatorio escalado por Cholesky]{.kicker}

<!--en:cf3d44b6-->
Dar forma a propuestas gaussianas locales $\boldsymbol{\theta}' = \boldsymbol{\theta} + s\mathbf{L}\boldsymbol{\epsilon}$ con el factor de Cholesky $\mathbf{L}\mathbf{L}^\top = \mathbf{H}^{-1}$ de la covarianza de Laplace alinea el paseo aleatorio con la correlación $-0.86$ de la distribución a posteriori:

<!--en:38f91ca2-->
Lanzar $4$ cadenas desde puntos iniciales sobredispersos $\boldsymbol{\theta}_{\mathrm{MAP}} + 2\mathbf{L}\boldsymbol{\epsilon}$ con escala $s = 1.1$ y descartar $2{,}000$ pasos de calentamiento produce una aceptación aproximada del $50\%$:

<!--en:94435a23-->
::: {.slide title="Tres diagnósticos de mezcla y exactitud en MCMC"}

<!--en:3df29087-->
[R-hat dividido, tiempo de autocorrelación y MCSE]{.kicker}

<!--en:7062ad56-->
Como los estados de una cadena de Markov presentan correlación serial y parten lejos del equilibrio, toda ejecución de MCMC requiere tres comprobaciones cuantitativas:

<!--en:da5e69cc-->
- **1. $\widehat{R}$ dividido (factor potencial de reducción de escala):** Dividir $c$ cadenas de longitud $N$ en $2c$ semicadenas de longitud $N/2$ y comparar la varianza entre cadenas $B$ con la varianza promedio dentro de cada cadena $W$:
  $$\widehat{R} = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}} \qquad (\text{require } \widehat{R} < 1.01)$$

<!--en:ff766be4-->
- **2. Tiempo integrado de autocorrelación $\kappa$ y $N_{\mathrm{eff}}$:** Con la autocorrelación de retardo $k$, $\rho_k$, $\kappa = 1 + 2\sum_{k \ge 1} \rho_k$ cuenta cuántos pasos correlacionados equivalen a una realización independiente, lo que da $N_{\mathrm{eff}} = \frac{cN}{\kappa}$. Para una cadena AR(1) $x_t = \phi x_{t-1} + \varepsilon_t$, $\rho_k = \phi^k \implies \kappa = \frac{1+\phi}{1-\phi}$ ($\phi = 0.9 \implies \kappa = 19$; $\phi = 0.99 \implies \kappa = 199$).

<!--en:4cbf736e-->
- **3. Error estándar de Monte Carlo (MCSE):** Por el teorema del límite central para cadenas de Markov, el error estándar de la media de la cadena es $\mathrm{MCSE} = \frac{\hat{\sigma}_{\mathrm{post}}}{\sqrt{N_{\mathrm{eff}}}}$.

<!--en:c9233858-->
::: {.slide title="Verificación de la convergencia de MCMC en la distribución a posteriori logística"}

<!--en:961ad551-->
[Diagnósticos y gráficos de traza en acción]{.kicker}

<!--en:8723366f-->
- **Buena mezcla:** $\widehat{R} \le 1.002$ (dividido), y las $4$ cadenas se entrelazan estrechamente en el gráfico de traza.

<!--en:b8e5d5fc-->
- **Incertidumbre calibrada:** Con $\rho_1 \approx 0.80$, se obtiene $\kappa \approx 10$ ($N_{\mathrm{eff}} \approx 4{,}000$ de $40{,}000$ pasos), y la media de MCMC queda a menos de $\sim 1\ \mathrm{MCSE}$ de la media exacta de la cuadrícula.

<!--en:d8b5a917-->
::: {.slide title="Escala intermedia de la propuesta y guía por gradiente"}

<!--en:42d26c77-->
[Compromisos del tamaño de paso]{.kicker}

<!--en:e1137f85-->
¿Por qué la tasa de aceptación por sí sola nunca certifica la convergencia? Volver a ejecutar las $4$ cadenas con escalas extremas de la propuesta, $s = 0.05$ y $s = 10$, expone ambos modos de fallo:

<!--en:048c27f1-->
- **Pasos diminutos ($s = 0.05$, aceptación del $97\%$):** Se acepta casi cualquier paso, pero el paseo aleatorio se difunde tan despacio que $\widehat{R} > 1.04$ y $40{,}000$ pasos solo producen $\sim 40$ realizaciones efectivas.

<!--en:0070a280-->
- **Pasos enormes ($s = 10$, aceptación del $2\%$):** Las propuestas saltan casi siempre a colas de baja densidad y se rechazan, lo que deja la cadena atascada en el mismo estado durante decenas de pasos.

<!--en:90fa679c-->
- **Escalamiento en alta dimensión y dinámica de Langevin:** El método de Metropolis de paseo aleatorio exige una varianza de la propuesta $O(1/d)$ (con una aceptación objetivo del $23.4\%$), mientras que las **propuestas de Langevin** $\boldsymbol{\theta}' = \boldsymbol{\theta} + \frac{\epsilon^2}{2}\mathbf{C}\nabla\log\widetilde{p}(\boldsymbol{\theta}) + \epsilon\mathbf{C}^{1/2}\boldsymbol{\xi}$ emplean la deriva del gradiente para ascender de forma dirigida.

<!--en:23b839cc-->
::: {.slide title="Inferencia variacional: integración mediante optimización"}

<!--en:166a35ac-->
[Método 4: maximización paramétrica de la ELBO]{.kicker}

<!--en:540c1792-->
En lugar de extraer muestras correlacionadas, la **inferencia variacional (VI)** plantea una familia manejable de densidades $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ y optimiza $\boldsymbol{\psi}$ para minimizar la divergencia KL respecto a la distribución a posteriori. Al tratar $\boldsymbol{\theta}$ como la variable latente en la identidad de la ELBO de §{sec_mdl-latent-em-elbo} se obtiene:

<!--en:ff6de8bc-->
- **La evidencia desconocida desaparece:** Como $\log p(\mathcal{D})$ no depende de $\boldsymbol{\psi}$, cada aumento de $1$ nat en la ELBO calculable $\mathcal{L}(\boldsymbol{\psi})$ reduce $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\cdot \mid \mathcal{D}))$ en $1$ nat.

<!--en:6652d74c-->
- **Gradientes por reparametrización:** Escribir $\boldsymbol{\theta} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\epsilon}$ con $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ traslada $\boldsymbol{\psi} = (\mathbf{m}, \log\mathbf{s})$ al interior de $\log \widetilde{p}$, lo que proporciona gradientes estocásticos insesgados de baja varianza: $\nabla_{\mathbf{m}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p}]$ y $\nabla_{\log\mathbf{s}}\mathcal{L} = \mathbb{E}[\nabla_{\boldsymbol{\theta}}\log \widetilde{p} \odot \mathbf{s} \odot \boldsymbol{\epsilon}] + \mathbf{1}$.

<!--en:f9404cd1-->
::: {.slide title="KL inversa (búsqueda de moda) frente a KL directa"}

<!--en:5ee82e8f-->
[Asimetría de la divergencia KL]{.kicker}

<!--en:e3ada351-->
- **KL inversa ($D_{\mathrm{KL}}(q \,\|\, p) = \int q \log\frac{q}{p}$, usada en VI):** Diverge a $+\infty$ donde $p(\boldsymbol{\theta} \mid \mathcal{D}) \approx 0$ y $q(\boldsymbol{\theta}) > 0$. Esta penalización de **forzado a cero** (búsqueda de moda) obliga a $q$ a concentrarse en una sola moda y a subestimar la anchura del soporte.

<!--en:3615bacf-->
- **KL directa ($D_{\mathrm{KL}}(p \,\|\, q) = \int p \log\frac{p}{q}$):** Diverge donde $p > 0$ y $q \approx 0$. Esta penalización de **cobertura de masa** obliga a $q$ a abarcar todas las modas (situando su pico en un valle vacío) y requiere esperanzas bajo la distribución intratable $p$.

<!--en:038c5e34-->
::: {.slide title="Por qué la VI de campo medio subestima la incertidumbre a posteriori"}

<!--en:577f4f42-->
[Varianza condicional frente a varianza marginal]{.kicker}

<!--en:7cecf3a6-->
- **Teorema de campo medio en una gaussiana correlacionada:** Cuando $p = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Lambda}^{-1})$ tiene matriz de precisión $\boldsymbol{\Lambda}$ y correlación $\rho$, minimizar $D_{\mathrm{KL}}(q \,\|\, p)$ sobre gaussianas factorizadas $q = \mathcal{N}(\mathbf{m}, \operatorname{diag}(\mathbf{s}^2))$ produce $\mathbf{m} = \boldsymbol{\mu}$ y:
  $$s_j^2 = \frac{1}{\Lambda_{jj}} = \sigma_j^2(1 - \rho^2)$$

<!--en:28f54ae1-->
- **Anchura del corte frente a anchura de la proyección:** Como una elipse alineada con los ejes no puede inclinarse, la KL inversa reduce cada $s_j$ en un factor de $\sqrt{1 - \rho^2}$ ($0.51\times$ para $\rho = -0.86$) para evitar las esquinas de baja densidad:

<!--en:69546134-->
::: {.slide title="Comparación de aproximaciones en la marginal de la pendiente"}

<!--en:ffafbd96-->
[Síntesis comparativa]{.kicker}

<!--en:28a3740b-->
- **Metropolis (histograma):** Recupera con fidelidad la marginal exacta de la cuadrícula, incluidas su asimetría a la derecha y su anchura real.

<!--en:2cfd0af2-->
- **Laplace (naranja):** Centrada en la moda MAP ($1.12$), a la izquierda de la media a posteriori ($1.24$), y un $4\%$ demasiado estrecha.

<!--en:6c1b5082-->
- **VI de campo medio (verde):** Capta con exactitud la media a posteriori ($1.22$), pero se contrae a la mitad de la anchura marginal real ($s_1 = 0.25$ frente a $0.48$) y supone $\rho = 0$.

<!--en:d2a43501-->
::: {.slide title="Repaso de conceptos: computación bayesiana"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:1359b166-->
1. **Autocorrelación y tamaño efectivo de la muestra:** Una cadena de MCMC de $N = 19{,}000$ pasos posteriores al calentamiento se comporta como un proceso AR(1) con autocorrelación de retardo 1 igual a $\phi = 0.90$. ¿Cuál es su tiempo de autocorrelación integrado $\kappa$ y a cuántas muestras independientes equivale la cadena?

<!--en:d6f28c6e-->
2. **Diagnóstico de una tasa de aceptación del $97\%$:** ¿Por qué es casi seguro que un paseo aleatorio de Metropolis con una tasa de aceptación del $97\%$ no explora bien la distribución a posteriori, y qué diagnóstico revela el fallo?

<!--en:b5c9e527-->
3. **Contracción de la varianza en campo medio:** Una distribución a posteriori gaussiana en $2\text{D}$ tiene desviaciones estándar marginales $(\sigma_1, \sigma_2) = (2.0, 1.0)$ y correlación $\rho = -0.80$. ¿A qué desviaciones estándar $(s_1, s_2)$ convergerá la inferencia variacional de campo medio?

<!--en:557b98b6-->
**Respuestas:**

<!--en:5fc2f7e8-->
1. $\kappa = \frac{1 + \phi}{1 - \phi} = \frac{1.90}{0.10} = 19$, por lo que $N_{\mathrm{eff}} = \frac{19{,}000}{19} = 1{,}000$ muestras independientes (lo que reduce el error estándar de Monte Carlo en un factor de $\sqrt{1000} \approx 31.6$, no de $\sqrt{19000} \approx 137.8$).

<!--en:c947eb0e-->
2. Una tasa de aceptación del $97\%$ indica que el tamaño de paso de la propuesta es diminuto ($s \ll 1$), de modo que la cadena avanza lentamente por difusión; un **$\widehat{R} \gg 1.01$** (dividido) y un **$N_{\mathrm{eff}}$** diminuto exponen de inmediato la mezcla lenta.

<!--en:14803730-->
3. Por $s_j = \sigma_j\sqrt{1 - \rho^2}$ con $\sqrt{1 - (-0.80)^2} = \sqrt{0.36} = 0.60$, la VI de campo medio converge a $(s_1, s_2) = (1.20, 0.60)$, lo que subestima la incertidumbre marginal en un $40\%$.

<!--en:9e36a305-->
::: {.slide title="Resumen: métodos de computación bayesiana"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:bbc2f3a5-->
| Método | Representación a posteriori | Cómo se cancela el normalizador $p(\mathcal{D})$ | Diagnóstico principal | Modo de fallo característico |

<!--en:4222d812-->
| **Aproximación de Laplace** | $\mathcal{N}(\boldsymbol{\theta}_{\mathrm{MAP}}, \mathbf{H}^{-1})$ en la moda | La constante aditiva $\log p(\mathcal{D})$ desaparece en $\nabla, \nabla^2$ | Comparar con muestras de MCMC | Ignora asimetría, colas pesadas, fronteras y multimodalidad |

<!--en:bb29db69-->
| **Muestreo por rechazo** | Muestras exactas independientes | Solo aparece en la tasa de aceptación $p(\mathcal{D})/M$ | Tasa de aceptación empírica | La tasa colapsa como $n^{-d/2}$; requiere cota global $M$ |

<!--en:ca3ca017-->
| **Muestreo por importancia** | Muestras ponderadas $(\boldsymbol{\theta}_s, \bar{w}_s)$ | Se cancela en el cociente autonormalizado $\frac{\sum w_s h_s}{\sum w_s}$ | ESS de pesos $1/\sum \bar{w}_s^2$ y peso máximo | Varianza de pesos infinita si $q$ tiene colas más ligeras que $p$ |

<!--en:3f9cbf21-->
| **Metropolis-Hastings** | Estados correlacionados de cadena de Markov | Se cancela en el cociente de aceptación $\frac{\widetilde{p}(\boldsymbol{\theta}')}{\widetilde{p}(\boldsymbol{\theta})}$ | $\widehat{R} < 1.01$ (dividido), ESS $cN/\kappa$, MCSE | Mezcla lenta del paseo aleatorio en alta $d$; atrapado en una sola moda |

<!--en:11f74953-->
| **Inferencia variacional** | $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ paramétrica optimizada | Desplaza la ELBO $\mathcal{L}(\boldsymbol{\psi})$ en una constante fija | Comparar con MCMC / NLL en datos reservados | KL inversa centrada en una moda; campo medio contrae la desviación estándar en $\sqrt{1-\rho^2}$ |
