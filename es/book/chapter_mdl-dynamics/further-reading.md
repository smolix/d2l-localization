<!--en:7902ddfd-->
# Lecturas complementarias

<!--en:e3a1d72f-->
Siete secciones nos llevaron desde la trayectoria de un punto hasta un flujo
que transforma ruido en datos, y dejaron atrás bastantes preguntas sin
detenerse. ¿Qué integral estocástica describe el ruido en un sistema físico?
¿Qué ocurre con el adjunto cuando el propio modelo es una SDE? Cada uno de los
apartados siguientes aborda una de esas preguntas e indica dónde encontrar su
respuesta.

<!--en:25736441-->
La práctica de los modelos de difusión corresponde al :numref:`chap_diffusion`
y a sus lecturas complementarias (:numref:`sec_diffusion-further-reading`), por lo
que cualquier método tratado allí solo recibe una referencia. Lo que queda
son matemáticas. Leeríamos primero tres apartados: los integradores
exponenciales, una de las razones por las que un muestreador de difusión
funciona con pocos pasos; los flujos de gradiente de Wasserstein, que indican
por qué magnitud desciende una densidad en difusión; y los puentes de
Schrödinger, el equivalente estocástico de un emparejamiento óptimo. El resto
responde a preguntas que pueden surgir o no. Quien se detenga en la
:numref:`sec_mdl-flow-matching-transport` no se pierde nada de lo que utiliza
el resto del libro.

<!--en:86e5b87a-->
## Solucionadores

<!--en:96f8e5b4-->
### Integradores exponenciales

<!--en:85c914c1-->
La ecuación diferencial ordinaria de flujo de probabilidad del proceso VP con
un score aprendido (:numref:`sec_mdl-score-based-generative-modeling`),
$\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$,
es semilineal: combina un término lineal conocido en forma cerrada con una
parte aprendida. Un paso de Runge-Kutta discretiza ambos, de modo que el
término lineal aumenta el error y, debido al límite de estabilidad de la
:numref:`sec_mdl-stiffness-implicit`, acota el tamaño de paso, por muy suave
que sea la parte aprendida. Eso es un desperdicio, ya que el término lineal se
puede resolver de forma exacta. Un integrador exponencial trata la parte
aprendida como la entrada de una ecuación lineal forzada
(:numref:`subsec_mdl-ode-driven-linear`): la fórmula de variación de constantes
hace avanzar el estado a través del término lineal de manera exacta, y solo se
aproxima la integral de la parte aprendida.

<!--en:a0ad20ba-->
Si mantenemos fija la parte aprendida durante el paso, el resultado es la
retención de orden cero (zero-order hold) de esa subsección, con la
salida de la red como entrada. El paso sería exacto si esa salida no cambiara,
y es de primer orden precisamente porque sí cambia. Ya dimos este paso una vez
en el capítulo sin darle nombre: dividir por $\sqrt{\bar\alpha_t}$ en la
:numref:`sec_mdl-ddim-guidance` eliminó el término lineal, y DDIM mantiene fija
la predicción del ruido durante cada salto. DDIM es el integrador exponencial
de primer orden.

<!--en:6ddb12f6-->
Los muestreadores de esta familia se diferencian en qué salida mantienen fija
(el score, la predicción del ruido o la predicción del punto limpio) y en qué
reloj temporal utilizan. Los métodos de orden superior sustituyen la constante
por un polinomio que pasa por varias predicciones.
:citet:`Hochbruck.Ostermann.2010` revisan la teoría. Entre los muestreadores de
difusión construidos sobre ella figuran DEIS :cite:`Zhang.Chen.2023` y
DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022`. El segundo es el tema del ejercicio
:exref:`ex_samplers-dpm-solver` de la :numref:`sec_diffusion-samplers`, y sus
sucesores se enumeran en la :numref:`sec_diffusion-further-reading`. Para una
SDE, la misma idea produce el paso exponencial de Euler-Maruyama del ejercicio
:exref:`ex_mdl-sdes-exact-vp-discretization` de la :numref:`sec_mdl-sdes`.

<!--en:c8d19ae2-->
### Integración geométrica y método leapfrog

<!--en:a097bea8-->
En un oscilador sin fricción, el método de Euler hacia adelante gana energía en
cada paso y el de Euler hacia atrás la pierde, por lo que a largo plazo el
primero diverge y el segundo se detiene. Un método de orden superior solo
pospone este comportamiento. La *integración geométrica* exige otra propiedad a
un método: que conserve una estructura del flujo exacto, siga o no de cerca a
dicho flujo. Un método *simpléctico*, como Euler simpléctico o leapfrog,
conserva el área en el plano de posición y momento, tal como hace el flujo
exacto (con más coordenadas, el área pasa a ser un volumen).

<!--en:3c680ab6-->
El análisis del error hacia atrás muestra entonces que un método de este tipo
sigue, salvo un error exponencialmente pequeño en $1/h$, el flujo exacto de una
energía ligeramente distinta. Por tanto, su error respecto a la energía real
permanece acotado durante tiempos muy largos en lugar de crecer con el
horizonte. El ejercicio :exref:`ex_mdl-odes-solvers-symplectic-euler` de la
:numref:`sec_mdl-euler-runge-kutta` calcula esa energía modificada para Euler
simpléctico en el oscilador: sus conjuntos de nivel son elipses próximas a las
circunferencias de la energía real. El descenso de gradiente admite el mismo
análisis con una pérdida en lugar de la energía, y el término que añade a la
pérdida es el regularizador implícito del gradiente de
:citet:`Barrett.Dherin.2021` (ejercicio
:exref:`ex_mdl-odes-solvers-implicit-gradient-regularization` de la misma
sección). :citet:`Hairer.Lubich.Wanner.2006` desarrollan la teoría.

<!--en:88e5e63d-->
El método leapfrog es también el integrador que emplea Monte Carlo hamiltoniano
:cite:`Duane.Kennedy.Pendleton.ea.1987,Neal.2011`. Este muestreador propone un
desplazamiento lejano al simular una partícula sin fricción cuya energía
potencial es menos la log-densidad de la distribución objetivo, y lo acepta o
rechaza según la regla de Metropolis (:numref:`sec_mdl-bayes-mcmc`). El
movimiento se puede aceptar porque el error de energía de leapfrog permanece
acotado. Además, como un paso de leapfrog es reversible y conserva el volumen,
la regla se limita a comparar dos energías y no necesita ninguna matriz
jacobiana.

<!--en:77bb31eb-->
## Modelos en tiempo continuo

<!--en:1902d89b-->
### Flujos con determinantes de bajo costo

<!--en:0bb35516-->
Los flujos normalizantes discretos restringen cada capa para que el determinante
de su matriz jacobiana sea fácil de calcular, y la
:numref:`sec_mdl-continuous-normalizing-flows` mencionó la restricción habitual,
una matriz jacobiana triangular, sin explicar cómo la consigue una capa. Una
capa de acoplamiento :cite:`dinh2014nice,dinh2017density` deja inalterada la
mitad de las coordenadas y desplaza y escala la otra mitad mediante funciones de
la primera. Su matriz jacobiana es triangular y la capa se invierte con una resta
y una división. Como una sola capa modifica únicamente la mitad del estado, se
apilan muchas y las dos mitades intercambian sus papeles de una capa a otra.

<!--en:dbec08fc-->
Una red residual invertible :cite:`Behrmann.Grathwohl.Chen.ea.2019` impone una
restricción distinta. Un bloque residual equivale a un paso de Euler
(:numref:`sec_mdl-neural-odes`), y una rama cuya constante de Lipschitz sea
menor que uno hace invertible ese paso, igual que ocurre con el flujo de un
campo de Lipschitz (:numref:`subsec_mdl-ode-flow-map`). La matriz jacobiana
conserva su forma general y su log-determinante se estima mediante la serie de
potencias del ejercicio :exref:`ex_mdl-odes-solvers-residual-logdet` de la
:numref:`sec_mdl-neural-odes-cnf`.
:citet:`Papamakarios.Nalisnick.Rezende.ea.2021` revisan estas familias y qué
sacrifica cada una.

<!--en:7b17430b-->
### Solucionadores reversibles y flujos regularizados

<!--en:c4a80ee0-->
El método adjunto de la :numref:`sec_mdl-adjoint-method` ahorra memoria al
reconstruir los estados de la pasada hacia adelante en el recorrido de vuelta,
pero un flujo contractivo amplifica el error de redondeo de esa reconstrucción.
Reconstruir los estados introduce además un segundo error que no requiere
contracción. Un paso hacia atrás del solucionador se aproxima al inverso de un
paso hacia adelante, pero no lo es exactamente. Por tanto, los estados que se
recuperan no coinciden con los originales, y el gradiente tampoco corresponde al
cálculo que se ejecutó. Un solucionador reversible se diseña para que cada paso
se pueda deshacer algebraicamente, lo que elimina este segundo error. El error
de redondeo sigue amplificándose, de modo que para un campo rígido el guardado
de checkpoints continúa siendo la opción más segura; :citet:`Kidger.2022`
(cap. 5) compara ambas opciones.

<!--en:6153f544-->
Un flujo entrenado por verosimilitud no tiene ningún motivo para ser barato de
integrar: la verosimilitud depende de dónde termina cada punto, no de la ruta
que siguió. Por ello, :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` penalizan la
energía cinética $\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$ durante
el entrenamiento. Entre dos extremos fijos, la trayectoria recta a velocidad
constante es la de menor energía cinética, de modo que la penalización endereza
las trayectorias y un solucionador recorre una trayectoria recta en pocos pasos.
El flow matching persigue el mismo fin mediante sus objetivos de regresión
rectos y el emparejamiento entre ruido y datos (:numref:`sec_mdl-ot-connection`).

<!--en:b9a0c8c8-->
### Ecuaciones diferenciales latentes y controladas

<!--en:2a366507-->
Los modelos de este capítulo llevan un estado inicial a un estado final. Una
serie temporal, como el historial clínico de un paciente, llega en instantes
irregulares, y un modelo adecuado debería incorporar cada observación a medida
que se recibe. Una ODE latente :cite:`Rubanova.Chen.Duvenaud.2019` hace solo la mitad de
esto: codifica las observaciones en un único estado inicial y decodifica la
trayectoria en cualquier conjunto de instantes, de modo que una observación
posterior no puede cambiar el rumbo.

<!--en:91cbfb6c-->
Una ecuación diferencial controlada neuronal
:cite:`Kidger.Morrill.Foster.ea.2020` permite que cada observación actúe.
Impulsa el estado directamente mediante la trayectoria interpolada de los datos
$\mathbf X_t$,
$d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$, donde
$\mathbf f_{\boldsymbol\theta}$ toma valores matriciales. La ecuación tiene la
forma de una SDE con los datos en lugar de la trayectoria browniana, pero como
la trayectoria interpolada es suave, la integral es la ordinaria. Su paso de
Euler,
$\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$,
constituye una red recurrente que lee los incrementos de los datos.

<!--en:5a42a7b9-->
### Los Transformers como partículas en interacción

<!--en:80d6cc3a-->
Una red residual desplaza un único estado mediante pasos de Euler
(:numref:`sec_mdl-neural-odes`). Un Transformer desplaza a la vez todos los
tokens de una secuencia, y la atención hace que la velocidad de cada token
dependa de dónde se encuentran los demás: los tokens son partículas que
interactúan. :citet:`Geshkovski.Letrouit.Polyanskiy.ea.2023` estudian este
sistema en un modelo idealizado en el que la normalización por capas mantiene
cada token sobre la esfera unitaria, y demuestran que los tokens se agrupan en
clústeres a medida que crece la profundidad. La única diferencia respecto al
capítulo es que el campo depende de la densidad que transporta, por lo que la
ecuación de continuidad deja de ser lineal en la densidad.

<!--en:1842496b-->
## Ruido

<!--en:30de2a42-->
### Flujos de gradiente de Wasserstein

<!--en:e36d2003-->
Un punto en un flujo de gradiente desciende por su pérdida
(:numref:`sec_mdl-gd-as-solver`). La densidad de una difusión también evoluciona
de forma determinista, según la ecuación de Fokker-Planck. ¿Desciende por alguna
magnitud? Sí, cuando la deriva es un gradiente, $\mathbf f=-\nabla V$, y $g$ es
constante. En ese caso, la densidad desciende por la energía libre
$\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$. El
primer término es la energía potencial media, que alcanza su mínimo cuando toda
la masa se concentra en el fondo de $V$. El segundo es la entropía negativa, que
es mínima cuando la masa está dispersa. La deriva favorece al primero y el ruido
al segundo, y ambos se equilibran en la densidad estacionaria, proporcional a
$e^{-2V/g^2}$.

<!--en:ae635dea-->
El descenso más pronunciado depende de cómo se mida la distancia y, en este
caso, la distancia entre dos densidades debe ser la distancia de Wasserstein-2,
que mide el costo de transportar una hacia la otra. El paso de Euler hacia atrás de
la :numref:`sec_mdl-gd-as-solver` muestra dónde interviene la distancia: para
una pérdida convexa minimiza
$\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$. El esquema
JKO :cite:`Jordan.Kinderlehrer.Otto.1998` reproduce ese mismo paso con
densidades en lugar de puntos y el costo de transporte en lugar de la distancia
al cuadrado: $p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$.
Cuando $\eta\to0$, sus pasos convergen a la solución de la ecuación de
Fokker-Planck.

<!--en:b007d2c8-->
La dinámica de Langevin es el caso que conviene recordar. Su deriva es la mitad
del score de su distribución objetivo y su ruido tiene $g=1$
(:numref:`sec_mdl-langevin-sampling`). Escribamos $p_\infty$ para la
distribución objetivo, a fin de reservar $p$ para la densidad de la nube.
Entonces $V=-\tfrac12\log p_\infty$, y la energía libre es
$\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$. Una nube de partículas de Langevin
aplica descenso de gradiente sobre su divergencia KL respecto a la distribución
objetivo, con la distancia medida por transporte. Por eso el transporte, desde
la ecuación de continuidad hasta Benamou-Brenier :cite:`Benamou.Brenier.2000`,
reaparece una y otra vez en el capítulo.

<!--en:00509409-->
### Ruido físico y el teorema de Wong-Zakai

<!--en:ce3236a7-->
La :numref:`sec_mdl-ito-integral` define la integral de Itô mediante el extremo
izquierdo y señala que la regla del punto medio, que define la integral de
Stratonovich, conserva la regla de la cadena ordinaria. ¿Cuál de las dos
describe un sistema físico? El ruido en un sistema físico no es una trayectoria
browniana: tiene memoria corta y una trayectoria suave, y para una trayectoria
suave solo existe una integral, la ordinaria. :citet:`Wong.Zakai.1965`
demostraron que, a medida que esas trayectorias se aproximan a una trayectoria
browniana, las soluciones de las ecuaciones ordinarias convergen a la solución
de Stratonovich. En una dimensión, la interpretación de Stratonovich de
$dX=f\,dt+g\,dW$ equivale a la ecuación de Itô con deriva
$f+\tfrac12g\,\partial_xg$.

<!--en:c76997b9-->
Ambas interpretaciones coinciden para el ruido aditivo de los modelos de
difusión. Para el ruido multiplicativo difieren, y el teorema indica cómo
elegir. Una ecuación que idealiza ruido físico suave se interpreta en el sentido
de Stratonovich. Un modelo construido en tiempo discreto, cuyo coeficiente no
puede ver el incremento al que multiplica, se interpreta en el sentido de Itô, y
un paso de descenso de gradiente estocástico pertenece a esta clase.

<!--en:5ec6a72e-->
### El descenso de gradiente estocástico como una SDE

<!--en:980ad8bf-->
El descenso de gradiente es el método de Euler hacia adelante aplicado al flujo
de gradiente (:numref:`sec_mdl-gd-as-solver`). ¿De qué es discretización el
descenso de gradiente estocástico? Un gradiente de minilote es el gradiente
completo más ruido, con una covarianza $\boldsymbol\Sigma$ que decrece como
$1/B$ con el tamaño del lote $B$. :citet:`Li.Tai.E.2017` proponen la SDE
$d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$.
Tomemos un paso de Euler-Maruyama de longitud $\eta$: multiplica el coeficiente
de ruido por otro factor $\sqrt\eta$, y el resultado es un paso de descenso de
gradiente estocástico con tasa de aprendizaje $\eta$.

<!--en:8af7bb48-->
La tasa de aprendizaje aparece, por tanto, dos veces: como longitud del paso y
dentro del ruido. Cuando $\boldsymbol\Sigma$ es en todo punto el mismo múltiplo
$c\,\mathbf I$ de la identidad, se aplica la energía libre anterior con
$V=\mathcal L$ y $g^2=\eta c$, lo que pondera la entropía frente a la pérdida.
En este sentido, la tasa de aprendizaje actúa como una temperatura. En una
pérdida cuadrática, los iterados se estabilizan en la distribución gaussiana
estacionaria de un proceso OU (:numref:`sec_mdl-ornstein-uhlenbeck`), cuya
varianza crece con el cociente $\eta/B$. :citet:`Mandt.Hoffman.Blei.2017`
aprovechan este resultado para emplear el descenso de gradiente estocástico como
un muestreador aproximado de la distribución a posteriori. El modelo requiere
tasas de aprendizaje pequeñas y un ruido del gradiente casi gaussiano, y ambos
supuestos pueden fallar en la práctica.

<!--en:a5f93a21-->
### SDE neuronales

<!--en:e056f93e-->
¿Qué ocurre con el adjunto cuando el modelo aprendido es en sí mismo una SDE,
con una deriva aprendida y una amplitud de ruido aprendida $g$? Se convierte en
una SDE hacia atrás impulsada por la misma trayectoria browniana, que debe
almacenarse o regenerarse a partir de su semilla aleatoria
:cite:`Li.Wong.Chen.ea.2020`. La pérdida también cambia. La salida de un modelo
así es aleatoria, de modo que no puede compararse un único punto final con un
único valor objetivo. La señal de entrenamiento es una divergencia entre las
leyes de trayectorias completas, o un discriminador que las compara
:cite:`Kidger.2022`.

<!--en:b376600f-->
El teorema de Girsanov :cite:`Oksendal.2003` proporciona esta divergencia en
forma cerrada para dos procesos con el mismo $g$ y derivas $\mathbf f$ y
$\mathbf f'$. La divergencia KL entre sus leyes de trayectorias es la
divergencia KL entre sus leyes iniciales más
$\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$, con la esperanza
tomada sobre trayectorias del primer proceso. La condición sobre $g$ no puede
eliminarse: dos procesos con distinto $g$ pueden distinguirse a partir de una
sola trayectoria, por su variación cuadrática
(:numref:`sec_mdl-quadratic-variation`), y la divergencia KL entre sus leyes de
trayectorias es infinita.

<!--en:68bbb405-->
Las leyes de los puntos finales no pueden diferir más que las leyes de las
trayectorias, por la desigualdad de procesamiento de datos de la
:numref:`subsec_mdl-f-div-data-processing`. Aplicada a la deriva inversa exacta
y a la aprendida de un modelo de difusión, la fórmula de Girsanov proporciona,
por tanto, la cota de verosimilitud que el ejercicio
:exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` de la
:numref:`sec_mdl-score-matching-diffusion-flow` deduce sin recurrir a leyes de
trayectorias.

<!--en:88b03294-->
## Generadores aprendidos

<!--en:08b536d0-->
La mayor parte de lo que continúa este capítulo en esta dirección se estudia en el
:numref:`chap_diffusion`. Los objetivos de predicción, las ponderaciones de la
pérdida y las programaciones del ruido se encuentran en la
:numref:`sec_diffusion-design-space`, donde el logaritmo de la relación
señal-ruido, $-2\log\bar\sigma_t$ en la notación de la
:numref:`sec_mdl-ddim-guidance`, ordena las distintas opciones
:cite:`Kingma.Salimans.Poole.ea.2021`. La generación en uno o pocos pasos se
trata en la :numref:`sec_diffusion-few-step`. Cuatro temas quedan fuera de ambos
capítulos.

<!--en:941c0c9a-->
### Sliced score matching

<!--en:b796e83f-->
La :numref:`sec_mdl-score-matching` dejó de lado el score matching implícito por
el costo de su traza y mencionó una salida que no llegó a seguir: el estimador
de Hutchinson, que requiere un producto vector-jacobiana por dirección
aleatoria. Cuando se entrena con ese estimador, el método recibe el nombre de
sliced score matching :cite:`Song.Garg.Shi.ea.2019`. Aprende el score de los
propios datos, sin ningún nivel de ruido que elegir. Un modelo de difusión no
aprovecha esta ventaja: necesita los scores de los datos con ruido en todos los
niveles, y el denoising score matching los proporciona sin calcular ninguna
traza, razón por la cual la eliminación de ruido se convirtió en el estándar.

<!--en:dd71487c-->
### Error del score y error de muestreo

<!--en:c5634f2d-->
Casi todos los muestreadores del capítulo utilizaron un score exacto, mientras
que un score entrenado no es exacto en ningún punto. ¿Cuán bueno debe ser? Bueno
en promedio, y nada más. :citet:`Chen.Chewi.Li.ea.2023` acotan la variación
total entre los datos y la salida de la SDE inversa discretizada mediante una
suma de tres términos, cada uno de los cuales ya apareció por separado en el
capítulo. La distancia entre $p_T$ y la gaussiana en la que arranca el
muestreador decae como $e^{-T}$, y el error de discretización crece con la
dimensión y disminuye con el paso; la :numref:`sec_mdl-time-reversal` midió
ambos. El tercer término es la raíz del error cuadrático medio del score bajo
los datos con ruido, que es precisamente lo que mide una pérdida de eliminación
de ruido por encima de su pérdida mínima. El teorema establece que no interviene nada
más y exige muy poco: un segundo momento finito de los datos y scores
lipschitzianos de las densidades con ruido. No se requiere una única moda, por lo
que las dos modas que derrotaron a la dinámica de Langevin en la
:numref:`sec_mdl-langevin-sampling` quedan cubiertos.

<!--en:77190567-->
### Puentes de Schrödinger y transporte entrópico

<!--en:14cbdb7b-->
En 1931 Schrödinger planteó una pregunta sobre partículas. Una nube que se
difunde libremente se observa con una forma ahora y con otra, improbable, más
tarde: ¿cuál es la manera más probable en que llegó allí? Para una nube grande
de partículas independientes, la probabilidad de observar que la nube sigue otra
ley de trayectorias decae exponencialmente, a una tasa dada por la divergencia
KL de esa ley respecto a la difusión libre. La respuesta es, por tanto, la ley de
trayectorias más cercana en divergencia KL a la difusión libre entre todas las
que tienen las dos marginales dadas. Se denomina *puente de Schrödinger*.

<!--en:636411c2-->
Comparemos el puente con el emparejamiento por minilotes de la
:numref:`sec_mdl-ot-connection`. Ese emparejamiento es una asignación exacta en
cada lote, y el generador que entrena es una ODE. El puente empareja sus dos
extremos mediante el plan de transporte óptimo regularizado por entropía,
calculado con las iteraciones de Sinkhorn de la :numref:`subsec_mdl-sinkhorn`
:cite:`Cuturi.2013,Peyre.Cuturi.2019`, y su generador es una SDE. A medida que
disminuye el ruido de la difusión libre, el plan tiende a uno óptimo.

<!--en:309ef511-->
Comparado con un modelo de difusión, el puente es un problema más difícil. Un
modelo de difusión fija su proceso directo, aprende únicamente el inverso y alcanza su
distribución a priori solo de forma aproximada. El puente une dos leyes dadas en
tiempo finito, de modo que deben aprenderse ambas direcciones.
:citet:`DeBortoli.Thornton.Heng.ea.2021` ajustan alternativamente difusiones
hacia adelante y hacia atrás, y la primera ronda de esa alternancia es el
entrenamiento de un modelo de difusión. :citet:`Albergo.Boffi.VandenEijnden.2023`
obtienen ambos tipos de generador, ODE y SDE, sin resolver un problema de
puente. Tomemos muestras $\mathbf x_0$ y $\mathbf x_1$ de dos distribuciones
cualesquiera y una variable gaussiana independiente $\mathbf w$. La trayectoria
$a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$, con $c_t$ nulo en ambos extremos,
tiene marginales que una ODE o una familia de SDE pueden generar (ejercicio
:exref:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants` de la
:numref:`sec_mdl-flow-matching-transport`).

<!--en:ea666aec-->
### Acoplamientos rectos y acoplamientos óptimos

<!--en:c1e1db73-->
Un emparejamiento que el reflow deja invariante tiene trayectorias rectas que no se
cruzan, pero en más de una dimensión no tiene por qué ser óptimo. El ejemplo de
la :numref:`sec_mdl-ot-connection` empareja cada punto de una nube gaussiana con
su giro de un cuarto de vuelta. Los segmentos nunca se cruzan, y su costo es $4$
donde $W_2^2=0$. Lo que tiene ese emparejamiento y le falta a uno óptimo es
rotación. El campo de velocidades de un flujo óptimo es un gradiente
:cite:`Benamou.Brenier.2000`, y un campo que hace girar una nube alrededor del
origen no lo es.

<!--en:9c6d535b-->
Por ello, :citet:`Liu.2022` restringe el campo de velocidades a un gradiente
$\nabla\phi_t$ y argumenta que los emparejamientos que este reflow restringido
deja invariantes son los óptimos. La afirmación necesita más de lo que supone.
:citet:`Hertrich.Chambolle.Delon.2025` la demuestran cuando la nube en tránsito
cubre todo el espacio en todo instante, y dan contraejemplos en los que la nube
consta de piezas separadas. Así pues, la restricción no resuelve la pregunta que
dejó la :numref:`sec_mdl-ot-connection`: cómo encontrar un emparejamiento óptimo
únicamente mediante entrenamiento.

<!--en:77fc72da-->
## Recursos generales sobre dinámica y flujos generativos

<!--en:d87a6a53-->
Una advertencia antes de abrir las referencias siguientes: las notas y el curso del MIT, la Flow Matching Guide y los dos artículos sobre flow matching hacen avanzar el tiempo desde el ruido en $0$ hasta los datos en $1$, mientras que en este capítulo va en sentido contrario (:numref:`fig_mdl-dyn-time-conventions`).

<!--en:cd0bff15-->
**Libros y notas de clase**

<!--en:89d51682-->
- [Nonlinear Dynamics and Chaos — Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering): una introducción geométrica a los flujos, los puntos fijos y su estabilidad, el material de la :numref:`sec_mdl-odes-solvers`.

<!--en:a70411fb-->
- [On Neural Differential Equations — Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435): el tratado en formato de libro sobre ecuaciones diferenciales ordinarias neuronales, así como ecuaciones diferenciales controladas y estocásticas, con todo el desarrollo del método adjunto de la :numref:`sec_mdl-neural-odes-cnf` y consejos para elegir entre los solucionadores de la :numref:`sec_mdl-euler-runge-kutta`.

<!--en:5157c74d-->
- [Applied Stochastic Differential Equations — Särkkä & Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf): un tratamiento orientado a las aplicaciones del cálculo de Itô, las SDE y la ecuación de Fokker-Planck para la :numref:`sec_mdl-sdes` y la :numref:`sec_mdl-fokker-planck-probability-flow`; los autores ofrecen el PDF completo.

<!--en:bdd1055b-->
- [Stochastic Differential Equations: An Introduction with Applications — Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6): una referencia rigurosa sobre el movimiento browniano, la integral de Itô y la teoría de existencia que sustenta la :numref:`sec_mdl-sdes`.

<!--en:cc2b7925-->
- [Numerical Solution of Stochastic Differential Equations — Kloeden & Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5): la referencia sobre el método de Euler-Maruyama, el de Milstein y los esquemas de orden superior, junto con sus órdenes fuerte y débil, para la parte de simulación de la :numref:`sec_mdl-sdes`.

<!--en:21d945a4-->
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) — Holderrieth & Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf): notas autocontenidas que deducen la difusión y el flow matching a partir de las SDE y la ecuación de continuidad, como complemento de la :numref:`sec_mdl-score-matching-diffusion-flow` y la :numref:`sec_mdl-flow-matching-transport`.

<!--en:e59c5bd6-->
**Cursos y tutoriales**

<!--en:296e4fea-->
- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/): clases, diapositivas y prácticas de laboratorio que construyen un modelo de difusión desde los primeros principios, en el recorrido de la :numref:`sec_mdl-fokker-planck-probability-flow` a la :numref:`sec_mdl-flow-matching-transport`; con licencia abierta.

<!--en:d927865f-->
- [Understanding Diffusion Models: A Unified Perspective — Calvin Luo (2022)](https://arxiv.org/abs/2208.11970): deduce en paralelo los enfoques variacional y basado en el score de la difusión, para la :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:594ec7b6-->
- [Flow Matching Guide and Code — Lipman et al. (2024)](https://arxiv.org/abs/2412.06264): una referencia detallada sobre el flow matching para la :numref:`sec_mdl-flow-matching-transport`, acompañada de la biblioteca de PyTorch [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching).

<!--en:d63f4e40-->
**Artículos fundacionales**

<!--en:c066a683-->
- [Neural Ordinary Differential Equations — Chen et al. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366): parametriza la dinámica de una red como una ODE y la entrena con el método adjunto, como en la :numref:`sec_mdl-neural-odes-cnf`.

<!--en:813c7ef8-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Song & Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600): generación basada en el score con denoising score matching y muestreo de Langevin con recocido, para la :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:2265ceb8-->
- [Denoising Diffusion Probabilistic Models — Ho, Jain & Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239): la formulación de DDPM en tiempo discreto que la :numref:`sec_mdl-score-matching-diffusion-flow` interpreta como una SDE discretizada.

<!--en:cdc87fc5-->
- [Score-Based Generative Modeling through SDEs — Song et al. (ICLR 2021)](https://arxiv.org/abs/2011.13456): unifica el score matching y la difusión mediante SDE directas e inversas y presenta la ecuación diferencial ordinaria de flujo de probabilidad de la :numref:`sec_mdl-fokker-planck-probability-flow`.

<!--en:30f50e8f-->
- [Denoising Diffusion Implicit Models — Song, Meng & Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502): el muestreador determinista de la :numref:`sec_mdl-score-matching-diffusion-flow`, que reutiliza un DDPM entrenado con menos pasos.

<!--en:4f139db9-->
- [Flow Matching for Generative Modeling — Lipman et al. (ICLR 2023)](https://arxiv.org/abs/2210.02747): entrenamiento sin simulación de flujos continuos mediante la regresión de campos vectoriales condicionales, el método de la :numref:`sec_mdl-flow-matching-transport`.

<!--en:b2ee27b6-->
- [Flow Straight and Fast: Rectified Flow — Liu, Gong & Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003): trayectorias rectas de interpolación y reflow para el muestreo en pocos pasos, para la :numref:`sec_mdl-flow-matching-transport`.

<!--en:959bee44-->
**Blogs y explicaciones visuales**

<!--en:47132f47-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): recorrido guiado del autor que conecta el score matching, la dinámica de Langevin y la formulación mediante SDE de la :numref:`sec_mdl-score-matching-diffusion-flow`, con figuras.

<!--en:15e13d3e-->
- [What are Diffusion Models? — Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): un repaso de la difusión desde DDPM hasta las SDE basadas en el score y el guiado, actualizado hasta 2024, para la :numref:`sec_mdl-score-matching-diffusion-flow`.

<!--en:de445ead-->
- [Perspectives on Diffusion — Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html): muestra cómo un modelo de difusión es a la vez un modelo de eliminación de ruido, un estimador del score, un solucionador de la SDE inversa y un flujo, el diccionario de la :numref:`sec_mdl-score-velocity-dictionary`.

<!--en:b5b5d4a7-->
- [The Annotated Diffusion Model — Hugging Face](https://huggingface.co/blog/annotated-diffusion): una implementación de DDPM línea por línea en PyTorch que conecta las matemáticas de la :numref:`sec_mdl-score-matching-diffusion-flow` con código ejecutable.

<!--en:48a210aa-->
[Discusiones](https://d2l.discourse.group/t/36870)
