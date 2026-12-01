<!--en:19cb6299-->
# Estabilidad numérica y condicionamiento

<!--en:93276587-->
Todos los cálculos realizados hasta ahora en este capítulo se ejecutaron en
punto flotante, y leímos sus resultados como si fueran números reales exactos.
Casi siempre, esa ficción conveniente se sostiene. Sin embargo, en ocasiones
una pérdida de entrenamiento se convierte en `NaN`, o un solucionador de
sistemas lineales devuelve una respuesta que parece completamente plausible
pero es gravemente errónea. En esta sección nos preguntamos cuándo es la
aritmética de precisión finita, y no el algoritmo de optimización, la que
decide el resultado, y qué podemos hacer al respecto.

<!--en:a75f84f1-->
Dos pequeños ejemplos muestran las dos formas en que surgen los problemas
numéricos. En primer lugar, los tres logits $(1000, 1001, 1002)$ definen una
función softmax completamente ordinaria, con probabilidades
$(0.09, 0.24, 0.67)$. Sin embargo, si evaluamos la fórmula de libro de texto
tal como está escrita, devuelve `NaN` tres veces, incluso en precisión doble
(fp64). En segundo lugar, `np.linalg.solve` aplicado a un sistema lineal de
$12\times12$ devuelve una respuesta con un error del 30 %, aunque es la
solución exacta de un sistema que difiere del planteado solo en el
decimoséptimo dígito decimal. El primer fallo detiene el entrenamiento con una
pérdida `NaN`; el segundo pasa inadvertido.

<!--en:0a0b2a1b-->
Estos dos fallos tienen causas fundamentalmente distintas. La fórmula directa
de softmax pasa por $e^{1000}$, un número demasiado grande para cualquier
formato de punto flotante estándar, mientras que una reescritura
algebraicamente equivalente que nunca forma $e^{1000}$ resulta exacta hasta
unas pocas unidades en el último lugar. En cambio, el sistema lineal de
$12\times12$ es tan sensible que un error de redondeo en el decimosexto dígito
de sus datos desplaza la solución en el primer dígito, y ninguna reescritura
del solucionador puede eliminar esa sensibilidad.

<!--en:c6fc45f0-->
Para distinguir ambas situaciones, comenzamos examinando cómo almacenan los
números reales las computadoras y cuánto error introduce cada redondeo. A
continuación, reescribimos la función softmax y la entropía cruzada para que
nunca pasen por números que el formato no puede almacenar, y reescribimos la
varianza para que nunca reste números grandes casi iguales. Después
introducimos una medida de sensibilidad (el número de condición de una
función) que separa un mal algoritmo de un problema intrínsecamente difícil.
Por último, vemos cómo el número de condición de un sistema lineal gobierna
tanto los dígitos que puede conservar una resolución por mínimos cuadrados
como, al igual que en la :numref:`sec_mdl-gradient-based-optimization`, el
número de pasos que requiere el descenso de gradiente. Mientras que la
:numref:`sec_numerics` muestra cómo utiliza el entrenamiento moderno los
formatos de baja precisión en la práctica, aquí deducimos por qué los cálculos
en ellos funcionan o fallan.

<!--en:f908a5f0-->
Tres ideas importan más que cualquier fórmula aislada: el modelo de redondeo
relativo para la aritmética de punto flotante, el principio de que un
algoritmo inestable conduce un problema bien condicionado a través de un paso
intermedio mal condicionado, y la cota que vincula el error en la solución que
produce un solucionador con la sensibilidad del problema. Las subsecciones
sobre el orden de suma y la regularización ridge pueden omitirse en una primera
lectura.

<!--en:57f84458-->
## Aritmética de punto flotante

<!--en:b0a7f44b-->
### Representación y espaciado

<!--en:d58287d2-->
¿Qué almacena en realidad una computadora cuando le pedimos que guarde $1.1$?
El mecanismo resulta más fácil de ver en un formato binario de juguete que
conserva solo dos bits después del punto binario. Entre $1$ y $2$, este
formato solo puede almacenar cuatro valores: $(1.00)_2=1$, $(1.01)_2=1.25$,
$(1.10)_2=1.5$ y $(1.11)_2=1.75$. Al multiplicar estos cuatro valores por
potencias de dos se completan los demás intervalos: $2, 2.5, 3, 3.5$ entre $2$
y $4$, y $0.5, 0.625, 0.75, 0.875$ entre $0.5$ y $1$. Cada *octava* (un
intervalo $[2^e, 2^{e+1})$ entre potencias consecutivas de dos) contiene
exactamente cuatro valores, de modo que la separación absoluta entre números
adyacentes se duplica cada vez que se duplica la magnitud.

<!--en:5990a4c7-->
Todo número real que cae entre dos puntos de la cuadrícula se redondea al más
cercano: $1.1\mapsto1$ (un error relativo de $-0.091$), $1.3\mapsto1.25$ (un
error de $-0.038$) y $3.3\mapsto3.5$ (un error de $+0.061$). Los puntos
intermedios exactos son empates, y la aritmética estándar los resuelve hacia
el vecino cuyo último bit es $0$: por tanto, el punto medio $1.125$ se
redondea a $1$, con un error de $-0.111$. Observemos que ningún error relativo
supera $1/8$. El redondeo desplaza un número como máximo media separación, y
en cada octava media separación equivale a $1/8$ del menor valor de la octava.
La :numref:`fig_mdl-opt-fp-number-line` esboza esta cuadrícula en la recta
real.

<!--en:920b2144-->
![Números de punto flotante en la recta real para un formato de juguete con dos bits de mantisa (cuatro valores por octava, $\varepsilon_{\mathrm{mach}}=1/4$, menor número normal $0.25$). La separación absoluta entre vecinos se duplica en cada potencia de dos, mientras que la separación relativa se mantiene cerca de $\varepsilon_{\mathrm{mach}}$. Por debajo del menor número normal, los números subnormales continúan con el mismo espaciado hasta cero; tras la interrupción del eje, los formatos reales terminan en sus umbrales de desbordamiento (fp16 en $65504$, fp32 en aproximadamente $3.4\times10^{38}$).](../img/mdl-opt-fp-number-line.svg)

<!--en:963c18da-->
Los formatos reales de punto flotante funcionan del mismo modo, solo que con
más bits. Un número de punto flotante es una notación científica en base dos
con un presupuesto fijo de $p$ dígitos binarios después del punto binario,

<!--en:3312f236-->
especificado mediante un bit de signo $s$, unos bits de *mantisa* (o
significando) $b_1,\ldots,b_p$ y un exponente entero $e$ tomado de un
intervalo fijo. El exponente determina el intervalo de magnitudes que el
formato puede representar, mientras que la mantisa fija su precisión relativa.
Dentro de la octava $[2^e, 2^{e+1})$, los valores adyacentes están separados
por $2^{e-p}$. La separación entre $1$ y el siguiente número representable,
$\varepsilon_{\mathrm{mach}}=2^{-p}$, se denomina *épsilon de máquina*;
nuestro formato de juguete tiene $p=2$ y $\varepsilon_{\mathrm{mach}}=1/4$.

<!--en:946ccf0c-->
Redondear un número real $x$ al valor representable más cercano lo desplaza
como máximo media separación, $2^{e-p-1}$. Como $|x|\ge2^e$ en toda la octava,
el error relativo es como máximo $2^{-p-1}$. Si llamamos *normal* a un valor
que tiene la forma de la :eqref:`eq_mdl-opt-float-format` con un exponente
dentro del intervalo permitido, todo número real $x$ que se redondea a un
número normal satisface

<!--en:31669e4b-->
En palabras, cada redondeo perturba un número en como máximo una parte de cada
$2^{p+1}$: una de cada $8$ para nuestro formato de juguete, aproximadamente una
de cada 17 millones para fp32 ($p=23$) y una de cada $256$ para bf16 ($p=7$).
La cota $u$ se llama *unidad de redondeo* (en inglés, unit roundoff).
La aritmética estándar IEEE redondea el resultado de cada operación básica al
valor representable más cercano, de modo que la suma calculada $x\oplus y$ es
igual a $(x+y)(1+\delta)$ con $|\delta|\le u$, y la misma garantía se cumple
para $-$, $\times$ y $/$ :cite:`IEEE.754.2019,Goldberg.1991`.

<!--en:b6e3c76c-->
Este modelo relativo tan claro tiene tres excepciones. Los resultados mayores de
lo que el formato puede almacenar *se desbordan* (en inglés, overflow) a
$\infty$. Los resultados menores que el menor número normal sufren
*subdesbordamiento* (en inglés, underflow) y descienden gradualmente a través
de números *subnormales* que llenan el espacio restante hasta cero. Las
operaciones indefinidas, como $0/0$ o $\infty/\infty$, producen `NaN`. Las
tres son efectos de escala absoluta y no relativa, y volveremos sobre ellas
justo después de revisar los formatos estándar.

<!--en:85b851a3-->
### Formatos

<!--en:b71f496e-->
El aprendizaje profundo se apoya en cinco formatos más estrechos que la
precisión doble (fp64). Inspeccionemos directamente desde la biblioteca el
épsilon de máquina $\varepsilon_{\mathrm{mach}}$, el menor número normal y el
mayor valor finito de cada formato:

<!--en:012e7947-->
**fp32** conserva $p=23$ bits de mantisa (unos siete dígitos decimales) y
llega hasta $3.4\times10^{38}$. **fp16** conserva $p=10$ bits (unos tres
dígitos decimales), pero tiene un intervalo de exponentes estrecho: se
desborda por encima de $65504$, y por debajo de
$2^{-14}\approx6.1\times10^{-5}$ sus valores pasan a ser subnormales. **bf16**
(`bfloat16` en las bibliotecas) adopta el compromiso opuesto. Mantiene los
ocho bits de exponente de fp32, con lo que conserva su enorme rango dinámico,
a costa de guardar solo $p=7$ bits de mantisa
($\varepsilon_{\mathrm{mach}}=2^{-7}\approx 0.0078$, aproximadamente entre dos
y tres dígitos decimales). Observemos que el valor $2^{-8}$ que suele citarse
para bf16 es su unidad de redondeo $u=\varepsilon_{\mathrm{mach}}/2$. Los dos
formatos fp8 llevan esta contrapartida aún más lejos: E4M3 conserva tres bits
de mantisa (aproximadamente un dígito decimal) y alcanza un máximo de $448$,
mientras que E5M2 conserva dos bits de mantisa con el intervalo de exponentes
de fp16. Con un rango dinámico tan reducido, fp8 solo resulta práctico cuando
se combina con un factor de escala independiente por tensor o por bloque de
valores.

<!--en:61a367c8-->
Como bf16 consiste únicamente en los 16 bits superiores de un número fp32 (el
mismo bit de signo, los mismos ocho bits de exponente y los primeros siete
bits de mantisa), convertir fp32 a bf16 equivale a redondear los 16 bits
inferiores. Podemos implementar ese redondeo directamente mediante aritmética
entera sobre el patrón de bits en bruto. El punto medio de los 16 bits
descartados es `0x8000`, de modo que sumamos `0x7FFF` (uno por debajo del
punto medio), más uno adicional si el bit inferior conservado es $1$, y
después ponemos a cero los 16 bits inferiores. Esta suma produce un acarreo
hacia los bits conservados si y solo si la parte descartada se sitúa
estrictamente por encima del punto medio, o justo en el punto medio con un bit
conservado impar. Esto constituye el redondeo al más cercano con desempate al
par en una sola línea de manipulación de bits; el ejercicio
:exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding` construye
el redondeo estocástico a partir de aquí. Comprobémoslo con una entrada por
encima de un punto medio y dos empates exactos:

<!--en:9abf08b0-->
Como era de esperar, la primera entrada queda por encima del punto medio entre
$1$ y $1+2^{-7}$ y se redondea hacia arriba. La segunda se sitúa justo en ese
punto medio y se redondea hacia abajo al vecino par $1$, mientras que la
tercera cae en el punto medio entre $1+2^{-7}$ y $1+2^{-6}$ y se redondea
hacia arriba al vecino par $1+2^{-6}$. A continuación, comprobemos la misma
regla de desempate en fp32, observemos cómo crece el espaciado con la magnitud
y hallemos el mayor logit que cada formato puede exponenciar sin
desbordamiento:

<!--en:51acfb70-->
Aquí $1+\varepsilon_{\mathrm{mach}}/2$ es el punto medio entre $1$ y su vecino
superior, por lo que el desempate al par lo devuelve a $1$. El error de
redondeo del peor caso, de media separación, realmente ocurre, lo que produce
un error relativo de $u/(1+u)$, justo dentro de la cota $|\delta|\le u$.
Mientras tanto, la separación en $2^{20}$ es $2^{20}$ veces (aproximadamente
un millón de veces) la separación en $1$. Por último, las tres últimas líneas
precisan dónde se desborda $e^x$: por encima de $11.09$ en fp16, $88.72$ en
fp32 y $709.78$ en fp64.

<!--en:1ee0eae1-->
### Desbordamiento, subdesbordamiento y actualizaciones pequeñas

<!--en:eb8be9e2-->
Dado que la exponencial transforma una escala aditiva en una multiplicativa,
incluso logits modestos pueden desbordarse. En fp16, el techo
$\log 65504\approx11.09$ queda holgadamente dentro del intervalo habitual de
puntuaciones no normalizadas de un clasificador.

<!--en:5ea23b76-->
En el extremo opuesto, $e^{-x}$ sufre subdesbordamiento. Por debajo del menor
número normal, un formato desciende por los números subnormales, que mantienen
el mismo espaciado absoluto pero van perdiendo bits significativos uno a uno,
hasta que los valores se redondean por completo a $0$. Calcular $\log 0$
después produce $-\infty$, y la pasada hacia atrás se llena de `inf` o `NaN`.
En fp16, los números subnormales comienzan por debajo de
$2^{-14}\approx6.1\times10^{-5}$, el menor subnormal es
$2^{-24}\approx6\times10^{-8}$, y cualquier valor inferior a
$2^{-25}\approx3\times10^{-8}$ se redondea directamente a cero.

<!--en:0f82036a-->
La suma introduce un segundo umbral absoluto que afecta directamente al
entrenamiento. Un paso de gradiente sustituye un peso $w$ por $w-\eta g$. Si
la actualización $\eta g$ es pequeña en comparación con el espaciado alrededor
de $w$, la suma se redondea de nuevo a $w$ y el paso se desvanece sin dejar
rastro.

<!--en:3fb63396-->
**Proposición (las actualizaciones pequeñas desaparecen).** *Sea $w>0$ un
número de punto flotante con $2^e\le w<2^{e+1}$ en un formato con $p$ bits de
mantisa, y sea $\Delta$ un número real. Si $|\Delta|<2^{e-p-1}$, entonces
$\mathrm{fl}(w+\Delta)=w$, excepto cuando $w=2^e$ y $\Delta<0$; en ese caso
ocurre lo mismo para $|\Delta|<2^{e-p-2}$.*

<!--en:6aae5b88-->
**Demostración.** En $[2^e, 2^{e+1}]$ los números representables están
separados por $2^{e-p}$, de modo que los vecinos de $w$ son $w\pm2^{e-p}$,
salvo que por debajo de $w=2^e$ comienza la octava inferior $[2^{e-1},2^e)$ y
el espaciado se reduce a la mitad, $2^{e-p-1}$. El redondeo al número más
cercano devuelve $w$ siempre que $w+\Delta$ esté más cerca de $w$ que del
punto adyacente de la cuadrícula de ese lado, es decir, siempre que $|\Delta|$
sea estrictamente menor que la mitad de esa separación. $\blacksquare$

<!--en:3c50f933-->
Para una actualización de peso $\Delta=-\eta g$ con $2^e<w<2^{e+1}$, la
proposición se expresa como

<!--en:6d4aca2a-->
En resumen, cualquier actualización menor que aproximadamente $u|w|$ se
pierde. El modelo relativo de la :eqref:`eq_mdl-opt-rounding-model` describe
bien los productos y los cocientes, pero cuando sumamos dos números de
magnitudes muy distintas oculta este corte absoluto abrupto.

<!--en:4cb6d3c5-->
Un peso situado justo en una potencia de dos, como $w=1$, cae en el caso
excepcional de la proposición: dado que el espaciado se reduce a la mitad por
debajo de $1$, un incremento desaparece por debajo de $u$ (como comprueba la
:numref:`sec_numerics`), mientras que una disminución ya desaparece por debajo
de $u/2$. En bf16, un peso igual a $1$ ignora por tanto cualquier disminución
menor que $2^{-9}\approx0.002$, de modo que una tasa de aprendizaje de
$10^{-3}$ con un gradiente de orden $1$ deja el peso completamente congelado.
El umbral correspondiente es $2^{-12}\approx2.4\times10^{-4}$ en fp16 y
$2^{-25}\approx3\times10^{-8}$ en fp32, razón por la cual el entrenamiento en
precisión mixta mantiene una copia principal de los pesos en fp32. Probemos
pasos a ambos lados de estos umbrales (calculando las actualizaciones de bf16
en fp32 y redondeando con `to_bf16`):

<!--en:5cdce19b-->
En efecto, un paso de $10^{-3}$ deja el peso en bf16 atascado en $1$, mientras
que $2\times10^{-3}$ supera el umbral de $0.00195$ y salta al vecino
$1-2^{-8}=0.99609375$. De manera similar, fp16 absorbe $10^{-4}$ y responde a
$3\times10^{-4}$ avanzando hasta $1-2^{-11}\approx0.9995$, mientras que fp32
conserva la actualización completa.

<!--en:04cbc3df-->
Los gradientes, en cambio, topan con el umbral de subdesbordamiento. En fp16,
los gradientes inferiores a $6.1\times10^{-5}$ pierden precisión y los
inferiores a $3\times10^{-8}$ se anulan por completo. Multiplicar la pérdida
por un factor constante $S$ antes de la pasada hacia atrás escala todos los
gradientes por $S$ y los devuelve al intervalo normal; dividir después por $S$
en fp32 restablece la escala real (la :numref:`subsec_loss_scaling` cubre el
flujo de trabajo práctico, y el ejercicio
:exref:`ex_mdl-numerical-stability-conditioning-loss-scale-window` determina la
ventana admisible para $S$).

<!--en:71c6493a-->
El *redondeo estocástico* :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` elimina
el corte de actualizaciones perdidas de otra manera. En lugar de redondear
siempre al punto más cercano de la cuadrícula, redondea hacia arriba o hacia
abajo al azar con probabilidades elegidas de modo que el valor esperado
almacenado coincida con el resultado exacto. Así, las actualizaciones
demasiado pequeñas para el redondeo al más cercano siguen acumulándose en
esperanza a lo largo de muchos pasos (ejercicio
:exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`).

<!--en:3e18a123-->
## Softmax estable y entropía cruzada

<!--en:bfc0b8aa-->
Tanto la función softmax como log-sum-exp y la entropía cruzada aplican la exponencial a los logits, de modo que las tres chocan de frente con los umbrales de desbordamiento y subdesbordamiento que acabamos de calcular. Para concretar, mantendremos un mismo ejemplo a lo largo de esta subsección: un clasificador de dos clases con logits $\mathbf z=(0,t)$ cuya etiqueta verdadera es la clase poco probable $0$. Sus probabilidades son $\mathrm{softmax}(\mathbf z)=\bigl(1/(1+e^t),\, e^t/(1+e^t)\bigr)$, su log-sum-exp es $\log(1+e^t)$ y la pérdida de entropía cruzada para la clase $0$ es $\log(1+e^t)\approx t$ cuando $t$ es grande. Ninguna de estas salidas es extrema: incluso en $t=100$, las probabilidades son $3.7\times10^{-44}$ y $1$, y la pérdida vale $100$.

<!--en:63c7097f-->
### El desplazamiento por el máximo

<!--en:04c1aa93-->
Dados unos logits $\mathbf z\in\mathbb R^n$, el vector softmax se define como

<!--en:693f8d27-->
En $t=100$, evaluar esta fórmula directamente calcula $e^{100}$, lo que supera el límite de desbordamiento de fp32, situado en $88.72$. El segundo elemento se convierte en `inf/inf` (`NaN`), y el primero colapsa a $1/\infty=0$. Observemos que las probabilidades verdaderas caben sin problemas en fp32; solo la exponencial intermedia queda fuera del intervalo representable.

<!--en:a67ec9f0-->
Por suerte, multiplicar el numerador y el denominador por la misma constante positiva $e^{-c}$ deja intacto el cociente, por lo que la función softmax es *invariante ante desplazamientos* (en inglés, shift-invariant):

<!--en:9386abc8-->
Sacar $e^c$ como factor común de la suma dentro del logaritmo produce la identidad análoga para **log-sum-exp**, $\mathrm{lse}(\mathbf{z}) = \log \sum_j e^{z_j}$, que es el logaritmo del denominador de la función softmax:

<!--en:4722c154-->
Ambas identidades se cumplen para cualquier $c\in\mathbb{R}$, y elegir $c=\max_j z_j$ vuelve seguros ambos cálculos. Cada exponente desplazado $z_j-c$ es entonces como máximo $0$, por lo que ninguna exponencial puede sufrir desbordamiento. Al mismo tiempo, el término mayor vale $e^0=1$, de modo que la suma queda garantizada en $[1,n]$ y su logaritmo no puede sufrir subdesbordamiento hasta $-\infty$. Probemos esto con $(0, 100)$ en fp32, con los logits iniciales $(1000, 1001, 1002)$ en fp64 y con $(0, 10)$, donde ambas versiones permanecen finitas: ¿devuelven allí exactamente los mismos bits?

<!--en:c69f462c-->
En $t=100$, la función softmax desplazada devuelve $(3.8\times10^{-44}, 1)$ (el valor verdadero $3.7\times10^{-44}$ redondeado sobre la cuadrícula de subnormales con cinco bits significativos restantes), mientras que la fórmula directa devuelve $0$ y `NaN`. Pasar a una precisión mayor no resuelve el problema: los logits iniciales $(1000, 1001, 1002)$ provocan el desbordamiento de $e^{1000}$ incluso en fp64, y la fórmula directa produce tres valores `NaN`, mientras que la versión desplazada devuelve sin dificultad $(0.09, 0.24, 0.67)$. En $t=10$, ambas fórmulas coinciden hasta el último bit o difieren en una o dos unidades en el último lugar (*ulps*), porque las identidades sobre números reales no garantizan el mismo orden de redondeo. Queda un caso límite: el desplazamiento por el máximo no puede salvar logits no finitos; si toda una fila vale $-\infty$, entonces $c=-\infty$ y $z_j-c$ queda indefinido.

<!--en:a4fdf6c5-->
### Cotas para log-sum-exp

<!--en:dc518a84-->
La función log-sum-exp es el log-normalizador de todo modelo de la familia exponencial (:numref:`sec_mdl-exponential-family`) y, salvo una única resta, coincide con la pérdida de entropía cruzada. El desplazamiento de la :eqref:`eq_mdl-opt-stable-lse` muestra de inmediato cuán cerca se sitúa del mayor logit:

<!--en:54859883-->
**Proposición (acotación doble de log-sum-exp).** *Para todo
$\mathbf{z} \in \mathbb{R}^n$,*

<!--en:02a523bb-->
**Demostración.** Tomemos $c = \max_j z_j$ en la :eqref:`eq_mdl-opt-stable-lse`. Cada exponencial $e^{z_j - c}$ pertenece a $(0, 1]$ y el término que alcanza el máximo vale $1$, por lo que la suma pertenece a $[1, n]$ y su logaritmo a $[0, \log n]$. Al sumar $c$ se obtienen ambas cotas. $\blacksquare$

<!--en:28d87fc7-->
Por tanto, log-sum-exp es un *máximo suavizado* (en inglés, soft maximum). En nuestro ejemplo de dos clases, $\mathrm{lse}(0,t)=\log(1+e^t)$ se mantiene a una distancia máxima de $\log 2\approx0.69$ respecto a $\max(0,t)$: alcanza toda esa diferencia en $t=0$, donde los dos logits empatan, y se ciñe al máximo a medida que crece $|t|$ (:numref:`fig_mdl-opt-softplus-max`).

<!--en:5d4fa22b-->
![Log-sum-exp como máximo suavizado: $\mathrm{lse}(0,t)=\log(1+e^t)$ se mantiene a una distancia máxima de $\log 2$ respecto a $\max(0,t)$, de acuerdo con la acotación doble para $n=2$. La diferencia alcanza su máximo en $t=0$, donde los dos logits empatan, y desaparece a medida que crece $|t|$.](../img/mdl-opt-softplus-max.svg)

<!--en:3a908ff0-->
Además, su gradiente es la propia función softmax, $\partial\,\mathrm{lse}(\mathbf z)/\partial z_i=e^{z_i}/\sum_j e^{z_j}=\mathrm{softmax}(\mathbf z)_i$. Por eso, el gradiente de la entropía cruzada respecto a los logits, para la etiqueta $y$, se simplifica a $\mathrm{softmax}(\mathbf z)-\mathbf e_y$; la :numref:`sec_mdl-convexity` muestra también que log-sum-exp es convexa.

<!--en:8a0f0472-->
Restar el valor desplazado de log-sum-exp al logit desplazado produce **log-softmax**, que calcula las log-probabilidades directamente sin llegar a formar las probabilidades:

<!--en:6ec1c224-->
Como nunca aplicamos la exponencial al resultado final, una probabilidad diminuta no puede sufrir subdesbordamiento a cero antes de tomar su logaritmo. Conviene reparar en un detalle sutil de la :eqref:`eq_mdl-opt-log-softmax`: la forma algebraicamente equivalente $z_i-\mathrm{lse}(\mathbf z)$ es notablemente peor en punto flotante, porque primero forma el número grande $\mathrm{lse}=c+\log\sum_j e^{z_j-c}$ y luego lo resta del número grande $z_i$. ¿Cuánta diferencia supone esa agrupación con paréntesis? Comparemos ambas formas en fp32 con los logits $(1000, 1001, 1002)$:

<!--en:092b2f36-->
El cálculo directo sufre desbordamiento hasta `inf`, como ocurriría incluso en fp64 porque $1000>709.78$, que es lo que convirtió `inf/inf` en tres valores `NaN` al comienzo de la sección. El valor desplazado $\mathrm{lse}=1002.4076$ se sitúa holgadamente dentro del intervalo $[1002, 1002+\log 3]$. Más interesante aún es que las dos formas de log-softmax discrepan: aplicar la exponencial a $z_i-\mathrm{lse}$ produce probabilidades que suman $1.0000132$, mientras que la :eqref:`eq_mdl-opt-log-softmax` suma $1.0000000$.

<!--en:4f332160-->
¿Por qué perdió exactitud $z_i-\mathrm{lse}$? Sorprendentemente, la resta en sí no cometió ningún error. Siempre que dos números de punto flotante estén dentro de un factor de dos entre sí, su diferencia se puede representar de forma exacta, porque ambos son múltiplos del espaciado del número menor y su diferencia no necesita bits adicionales (lema de Sterbenz, ejercicio :exref:`ex_mdl-numerical-stability-conditioning-exact-subtraction`).

<!--en:08da1cd3-->
El error entró antes, al almacenar $\mathrm{lse}$. Cerca de $1002$, los números en fp32 están separados por $2^{-14}\approx6.1\times10^{-5}$, de modo que el valor verdadero $1002.4076060$ se redondea hacia abajo en $1.32\times10^{-5}$. Por tanto, cada log-probabilidad calculada como $z_i-\mathrm{lse}$ queda $1.32\times10^{-5}$ por encima, cada probabilidad resultante se infla por el factor $e^{1.32\times10^{-5}}$ y su suma supera $1$ en $1.32\times10^{-5}$. Un error absoluto en un exponente se convierte en un error relativo del mismo tamaño tras aplicar la exponencial, y la resta solo dejó al descubierto un error que ya estaba presente en su entrada: el tema central de la :numref:`subsec_mdl-catastrophic-cancellation`.

<!--en:e14528f0-->
### Entropía cruzada a partir de logits

<!--en:e26906d7-->
La pérdida de entropía cruzada para la etiqueta $y$ es el opuesto de log-softmax, de modo que la :eqref:`eq_mdl-opt-log-softmax` permite obtenerla directamente a partir de los logits:

<!--en:8478d5c1-->
Calcular la pérdida de este modo requiere una evaluación estable de log-sum-exp y una resta, sin llegar a formar ninguna probabilidad. En nuestro ejemplo, la pérdida para la clase $0$ es $\mathrm{lse}(0,t)-0=\log(1+e^t)$. Si en cambio calculamos primero las probabilidades, la probabilidad de la clase verdadera $e^{-t}/(1+e^{-t})\approx e^{-t}$ cae por debajo del intervalo normal de fp32 en cuanto $t>87.3$ y sufre un subdesbordamiento completo a cero cerca de $t=104$, lo que dispara su logaritmo negativo a $\infty$. Comparemos ambas vías mediante las funciones integradas de la biblioteca, con $t=103$ y $104$ a uno y otro lado de ese salto:

<!--en:9cc2a2e6-->
Calculada directamente a partir de los logits, la pérdida vale $t$ en todas las filas, y la vía de las probabilidades coincide con ella en $t=20$ y $60$. Sin embargo, en $t=103$ la probabilidad $e^{-103}$ cae en el intervalo de subnormales, y lo que ocurre a continuación depende de cómo trate la biblioteca los números subnormales.

<!--en:c4ef2297-->
La exponencial de MXNet fuerza a $0$ los resultados subnormales, por lo que la probabilidad pasa a ser $0$ y la pérdida salta a `inf` ya en $t=103$, al igual que en $104$.

<!--en:9e2a6759-->
PyTorch conserva los números subnormales: $e^{-103}\approx1.32\times2^{-149}$ se redondea al menor subnormal de fp32, $2^{-149}$. Solo sobrevive un bit significativo, de modo que la pérdida marca $149\log 2=103.2789$, errónea en la primera cifra decimal y sin previo aviso. En $t=104$, $e^{-104}<2^{-150}$ se redondea a $0$ y la pérdida pasa a ser `inf`.

<!--en:4767a835-->
La función softmax de TensorFlow fuerza a cero los números subnormales y produce `inf` tanto en $t=103$ como en $104$. La columna más a la derecha muestra que Keras oculta el mismo fallo en lugar de señalarlo: con `from_logits=False`, recorta las probabilidades a $[10^{-7}, 1-10^{-7}]$ antes de tomar el logaritmo y devuelve $16.1181=-\log 10^{-7}$ para todo $t$ superior a unos $16$, una pérdida plana (y, por tanto, un gradiente nulo) que ignora los logits del modelo.

<!--en:dccb67c2-->
XLA ejecuta las operaciones compiladas con los números subnormales forzados a cero, por lo que la probabilidad pasa a ser $0$ y la pérdida salta a `inf` tanto en $t=103$ como en $104$.

<!--en:11607b72-->
La lección práctica es clara: mantenga las pérdidas, las verosimilitudes y las distribuciones a posteriori en el espacio logarítmico hasta que necesite realmente una probabilidad. La pérdida fusionada de la :numref:`subsec_softmax-implementation-revisited` implementa la :eqref:`eq_mdl-opt-ce-from-logits` por este motivo; la :numref:`sec_mdl-information_theory` interpreta qué mide la entropía cruzada, y la :numref:`sec_mdl-naive_bayes` suma cientos de log-probabilidades por píxel para evitar el mismo subdesbordamiento.

<!--en:6ec8ec1c-->
## Cancelación catastrófica

<!--en:40cd247f-->
### El número de condición de una función

<!--en:773db722-->
En fp32, evaluar $\log(1+x)$ en $x=10^{-8}$ devuelve $0$ (un error relativo del
100 %), mientras que la función de biblioteca `log1p` devuelve $10^{-8}$. ¿Es
$\log(1+x)$ cerca de $x=0$ intrínsecamente difícil de calcular, o la culpa es de
la fórmula? Para responder a preguntas como esta de forma sistemática,
necesitamos una magnitud que mida con qué intensidad amplifica una función los
errores en su entrada, con independencia del algoritmo elegido.

<!--en:64352b8f-->
El **número de condición relativo** de una función derivable $f$ en un punto
$x$ con $f(x)\ne0$ es el factor por el cual una pequeña perturbación relativa
en $x$ se convierte en una perturbación relativa en $f(x)$. Al perturbar $x$
hasta $x(1+\delta)$, la salida cambia, a primer orden, a
$f(x(1+\delta))\approx f(x)+xf'(x)\,\delta$. Si dividimos ese cambio por
$f(x)$, obtenemos el factor de amplificación

<!--en:51306372-->
Por ejemplo, la exponencial tiene $\kappa_f(x)=|x|$: en $x=88$, un error de
entrada de una unidad de redondeo se convierte en $88$ unidades en la salida.
Ese es exactamente el mecanismo que acabamos de ver en la celda de log-softmax,
donde un error absoluto en un exponente se transformó en un error relativo del
mismo tamaño en la probabilidad. Observemos que $\kappa_f$ es una propiedad de
primer orden de la función matemática exacta: no dice nada sobre cómo se evalúa
$f$ y deja de aplicarse donde $f(x)=0$, ya que allí el error relativo no está
definido.

<!--en:eb7dcffa-->
La resta toma dos entradas, y el mismo razonamiento de primer orden se aplica a
ambas. Supongamos que $\hat a=a(1+\delta_a)$ y $\hat b=b(1+\delta_b)$ arrastran
errores relativos $|\delta_a|,|\delta_b|\le u$, y que la resta en sí es exacta.
Entonces $\hat a-\hat b=(a-b)+(a\delta_a-b\delta_b)$, por lo que la desigualdad
triangular acota el error relativo de la diferencia mediante

<!--en:5a88b0b9-->
El factor $(|a|+|b|)/|a-b|$ es el número de condición de la resta y se dispara
siempre que $a\approx b$. Restar dos números casi iguales que ya contienen
errores de redondeo recibe el nombre de **cancelación catastrófica**: los
dígitos iniciales exactos se cancelan entre sí y el ruido de los últimos
dígitos pasa a ocupar las primeras posiciones del resultado. Como referencia,
la tabla siguiente reúne los números de condición de varios problemas
habituales:

<!--en:5f99fd35-->
| problema | $\kappa_f$ | régimen |

<!--en:1b0faddd-->
| $a-b$ | $(\lvert a\rvert+\lvert b\rvert)/\lvert a-b\rvert$ | grande cuando $a\approx b$ |

<!--en:59aef46c-->
| $\log(1+x)$ | $x/((1+x)\log(1+x))$ | $1.000$ en $x=10^{-8}$, $0.82$ en $x=0.5$ |

<!--en:450096ac-->
| $e^x$ | $\lvert x\rvert$ | grande para $\lvert x\rvert$ grande |

<!--en:5e63c704-->
| $1-\cos x$ | $x\sin x/(1-\cos x)$ | tiende a $2$ cuando $x\to0$ |

<!--en:649d0cbe-->
| $\sqrt x$ | $1/2$ | siempre |

<!--en:3615bfdb-->
| varianza de datos con media $m$ y dispersión $s$ | a lo sumo $2(1+\lvert m\rvert/s)$ | deducido más abajo |

<!--en:fca99b2d-->
La segunda fila resuelve nuestra pregunta inicial: $\log(1+x)$ cerca de $x=0$
está completamente bien condicionado ($\kappa_f\approx 1$). El algoritmo
ingenuo `log(1 + x)` falla porque toma un rodeo a través de un paso intermedio
mal condicionado. Primero forma $y=1+x$ y luego evalúa $\log y$ en $y\approx 1$,
donde el logaritmo tiene $\kappa_{\log}(y)=1/|\log y|\approx 1/x=10^8$.
Redondear $1+x$ introduce un error relativo de orden $u$ en $y$, que $\log$
amplifica por $10^8$ (más de un 100 % en fp32). En cambio, `log1p` está
diseñada para que el error de redondeo de $1+x$ nunca entre en el resultado;
para valores diminutos de $x$, devuelve directamente $x$.

<!--en:acca7b6a-->
De aquí surge el principio rector de toda la sección: *un algoritmo inestable
hace pasar un problema bien condicionado por un paso intermedio mal
condicionado*. Siempre que $\kappa_f$ sea pequeño y el resultado calculado sea
malo, la culpa es del algoritmo y debemos reescribirlo. Cuando el propio
$\kappa_f$ es grande, ningún algoritmo puede salvar el resultado: debemos
cambiar el problema, que es el tema de la
:numref:`subsec_mdl-conditioning-revisited`.

<!--en:ab05494f-->
### Resta de números casi iguales

<!--en:e7a6f330-->
Probémoslo en código. La celda siguiente repite el experimento de $\log(1+x)$ y
a continuación resta dos números en fp32 que coinciden en sus siete primeros
dígitos decimales, $1.0002344$ y $1.0002341$, cuya diferencia exacta es
$3.0\times10^{-7}$:

<!--en:726a9abc-->
Entre $1$ y $2$, toda diferencia en fp32 es un múltiplo entero de
$\varepsilon_{\mathrm{mach}}=1.19\times10^{-7}$, y la diferencia verdadera
$3.0\times10^{-7}$ no cae sobre esa cuadrícula. La resta devolvió dos ulps,
$2.38\times10^{-7}$ (un 20 % menor que el valor exacto), pero una vez más no
cometió ningún error propio. Las entradas se almacenaron como $1.0002343655$ y
$1.0002341270$, y lo que imprimió la celda es su diferencia exacta; el error ya
venía incorporado en las entradas almacenadas. Aquí el factor de cancelación de
la :eqref:`eq_mdl-opt-cancellation-factor` es
$2.0005/(3\times10^{-7})\approx7\times10^6$. Al multiplicarlo por
$u\approx6\times10^{-8}$, permite un error relativo de hasta $0.4$, y el valor
observado de $0.2$ cae de lleno dentro de la cota.

<!--en:d3db0741-->
La misma cancelación aparece en $\log(1+x)$ y $e^x-1$ cerca de $0$ (donde
`log1p` y `expm1` la evitan), en $1-\cos x$ cerca de $0$ (reescrito como
$2\sin^2(x/2)$) y en la fórmula cuadrática cuando $b^2\gg 4|ac|$ (ejercicio
:exref:`ex_mdl-numerical-stability-conditioning-blame`). En todos estos casos,
una reescritura algebraica elimina la resta problemática.

<!--en:6f93aff2-->
Las diferencias finitas son el único caso en el que no podemos eliminar la
resta y debemos aceptar un compromiso. Una comprobación numérica de gradientes
compara la diferenciación automática con la diferencia hacia adelante
$(f(x+h)-f(x))/h$. ¿Cuánto debemos reducir el paso $h$? Por el teorema de
Taylor, el error de truncamiento matemático es de aproximadamente
$\tfrac h2|f''(x)|$, que disminuye cuando $h\to 0$. Mientras tanto, cada
evaluación de la función arrastra un error de redondeo de aproximadamente
$u|f(x)|$, y dividir la diferencia por $h$ amplifica ese error hasta unos
$2u|f(x)|/h$, que se dispara cuando $h\to 0$. El error total se minimiza donde
ambos términos se equilibran, en

<!--en:27c8e225-->
Como el error óptimo escala como $\sqrt{u}$, la mejor diferencia hacia adelante
posible conserva solo alrededor de la mitad de los dígitos del formato. Para
$f=\sin$ en $x=1$, esto predice $h^\star\approx2\times10^{-8}$ (con un error de
$1.8\times10^{-8}$) en fp64 y $h^\star\approx5\times10^{-4}$ en fp32. Hagamos
un barrido de valores de $h$ desde $10^{-2}$ hasta $10^{-12}$ en ambos formatos
para ver el compromiso directamente:

<!--en:9c48668a-->
En fp64, el error cae linealmente con $h$ desde $4\times10^{-3}$ en $h=10^{-2}$
(donde domina el truncamiento) hasta aproximadamente $10^{-8}$ cerca de
$h=10^{-8}$ (el valor exacto para cada $h$ concreto fluctúa con el ruido de
redondeo), y luego vuelve a subir hasta $4\times10^{-5}$ en $h=10^{-12}$ al
imponerse la cancelación. En fp32, el punto óptimo entre $h=10^{-3}$ y
$10^{-4}$ deja solo unos tres dígitos correctos; de $h=10^{-8}$ hacia abajo,
$1+h$ se redondea directamente a $1$, lo que hace que el cociente de
diferencias valga $0$ y que el error sea igual a toda la derivada,
$\cos 1=0.54$. Por eso las comprobaciones numéricas de gradientes deben
ejecutarse siempre en fp64.

<!--en:9ba266c6-->
Observemos también que pasar a una mayor precisión nunca cura la cancelación:
solo desplaza el fallo hacia entradas más pequeñas. La última línea de la celda
anterior de `log1p` mostró que `log(1 + 1e-20)` devuelve $0$ en fp64, igual que
ocurría en fp32 en $10^{-8}$, mientras que `log1p` se mantuvo exacta en ambos
formatos. Reformular la expresión elimina el propio paso mal condicionado
:cite:`Higham.2002`.

<!--en:470e738f-->
### Varianza en una sola pasada

<!--en:c4da07cc-->
La cancelación catastrófica también se esconde en fórmulas que parecen
completamente inofensivas. El cálculo de una varianza muestral es el ejemplo
clásico, y tiene importancia directa en aprendizaje profundo, donde las capas
de normalización y los pipelines de preprocesamiento de datos calculan
varianzas continuamente.

<!--en:a2ca96f6-->
Para datos $x_1,\ldots,x_N$ con media $m$ y desviación estándar $s$, la
identidad de manual

<!--en:fa423436-->
invita a calcular la varianza en una sola pasada acumulando únicamente las
sumas de $x_i$ y de $x_i^2$. En aritmética exacta la identidad es impecable; en
punto flotante es una trampa. Siempre que $s\ll|m|$, ambos términos de la
derecha están cerca de $m^2$ mientras que su diferencia vale $s^2$, de modo que
el factor de cancelación de la :eqref:`eq_mdl-opt-cancellation-factor` es
aproximadamente $2m^2/s^2$. Para $m=10^9$ y $s=1$, ese factor alcanza
$2\times10^{18}$, dos órdenes de magnitud por encima del $10^{16}$ que fp64
puede absorber.

<!--en:3813abd9-->
¿Cuánta de esta pérdida impone el propio problema? Comprobemos el número de
condición de la varianza. Perturbemos cada entrada $x_i$ con un error relativo
$\delta_i$ tal que $|\delta_i|\le u$, reemplazando $x_i$ por
$x_i+x_i\delta_i$. La derivada de la varianza respecto a $x_i$ es
$\tfrac2N(x_i-m)$, porque el cambio inducido en $m$ multiplica a
$\sum_i(x_i-m)=0$. Al escribir $x_i=(x_i-m)+m$, el cambio de primer orden en la
varianza resulta ser

<!--en:1bdba575-->
La primera suma tiene magnitud a lo sumo $2s^2 u$. Por la desigualdad de
Cauchy-Schwarz, la segunda tiene magnitud a lo sumo
$2|m|u\cdot\frac1N\sum_i|x_i-m|\le 2|m|s\,u$. Al dividir por $s^2$, vemos que
el número de condición relativo de la varianza es como máximo
$2(1+|m|/s)\approx 2|m|/s$, es decir, alrededor de $2\times10^9$ aquí (elegir
$\delta_i=u\,\mathrm{sign}(x_i-m)$ da $1.6\,|m|/s$ para datos gaussianos). Por
tanto, el problema en sí solo permite un error de
$2\times10^9 u\approx 2\times10^{-7}$, unos siete dígitos exactos. La fórmula
ingenua en una sola pasada, en cambio, sufre un error de orden $(m/s)^2 u$:
*eleva al cuadrado* el número de condición, del mismo modo que las ecuaciones
normales elevarán al cuadrado el número de condición de una matriz en la
:numref:`subsec_mdl-conditioning-revisited`.

<!--en:4b4b5842-->
Un algoritmo estable en una sola pasada mantiene todas las desviaciones en la
escala de $s$ en lugar de $m^2$. :citet:`Welford.1962` mantiene una media
acumulada $m_k$ y una suma acumulada de cuadrados *centrados*
$M_k = \sum_{i \le k} (x_i - m_k)^2$, y actualiza ambas a partir de la
desviación $d_k=x_k-m_{k-1}$ de cada nueva muestra respecto a la media
anterior:

<!--en:5d9cb0a3-->
Observemos la asimetría en la actualización de $M_k$: multiplica la desviación
respecto a la media *anterior* por la desviación respecto a la media *nueva*.
Esa asimetría es precisamente lo que hace exacta la recurrencia:

<!--en:61e61a8c-->
**Proposición (recurrencia de Welford).** *Con $m_0 = M_0 = 0$, las recurrencias
de la :eqref:`eq_mdl-opt-welford` satisfacen, para todo $k \ge 1$ y en
aritmética exacta,*

<!--en:1bb85142-->
**Demostración.** La identidad de la media $k\, m_k = (k-1)\, m_{k-1} + x_k$ se
sigue de inmediato de la primera recurrencia. Para $M_k$, razonamos por
inducción sobre $k$. Con $m_k - m_{k-1} = d_k/k$ y
$x_k - m_k = d_k\,(k-1)/k$, separamos el $k$-ésimo término y recentramos los
primeros $k-1$ términos en torno a $m_{k-1}$:

<!--en:8b2bcf95-->
El término cruzado se anula porque $\sum_{i \le k-1} (x_i - m_{k-1}) = 0$, y la
hipótesis de inducción identifica la primera suma como $M_{k-1}$. Al combinar
los dos términos restantes obtenemos
$\frac{k-1}{k}\,d_k^2 = d_k \cdot d_k\frac{k-1}{k} = d_k(x_k - m_k)$, que es
exactamente lo que suma la recurrencia. $\blacksquare$

<!--en:d784671e-->
Demostrar que la recurrencia de Welford también se mantiene exacta en punto
flotante es el paso más difícil, y aquí solo esbozamos la intuición (véase
:citet:`Higham.2002` para el análisis completo). A primera vista, la
actualización de Welford sigue restando números grandes, ya que tanto $x_k$ como
$m_{k-1}$ están cerca de $10^9$. Sin embargo, por el lema de Sterbenz esa resta
es exacta y $x_k$ es un dato de entrada exacto, de modo que el único error en
$d_k$ proviene de la media acumulada: a lo sumo unas cuantas decenas de ulps en
la escala de $|m|$ a lo largo de $10^5$ pasos. Por consiguiente, cada cantidad
que se suma a $M_k$ es una desviación de escala $s$, y los errores de redondeo
en las actualizaciones entran de forma relativa a $s^2$ en lugar de $m^2$.
Incluso un desplazamiento constante $\varepsilon$ en la media altera una suma
centrada de cuadrados en solo $N\varepsilon^2$, porque el término de primer
orden multiplica a $\sum_i(x_i-m)=0$. En la práctica, el error de Welford iguala
la propia sensibilidad del problema, $u|m|/s\approx 1.1\times10^{-7}$, mientras
que la fórmula ingenua en una sola pasada sufre un error de
$(m/s)^2 u\approx 100$.

<!--en:9e758a61-->
Comparemos los tres métodos (la fórmula ingenua en una sola pasada, Welford y
una referencia en dos pasadas) sobre $10^5$ muestras en fp64 con media $10^9$ y
varianza $1$:

<!--en:fbc5c2b1-->
La estimación ingenua en una sola pasada resulta ser un múltiplo exacto de
$128$ (por lo general $0$, $\pm128$ o $\pm256$), muy lejos de la varianza
verdadera $1$, y con frecuencia negativa. ¿Por qué $128$? Tanto
$\frac1N\sum x_i^2$ como $m^2$ caen en $[2^{59}, 2^{60})$, donde los números
adyacentes en fp64 están separados por $2^{59-52}=128$, de modo que su
diferencia solo puede ser un múltiplo de $128$: nuestro error predicho de unos
$100$, cuantizado a la cuadrícula. La recurrencia de Welford, en cambio, coincide
con la referencia en dos pasadas en al menos siete dígitos, y a menudo en ocho
o nueve, porque los errores de redondeo de signos opuestos se compensan
parcialmente a lo largo de la suma.

<!--en:f6f531f6-->
La misma precaución se aplica siempre que se acumula una varianza en una sola
pasada, como al calcular estadísticas en flujo continuo sobre un conjunto de
datos. (Los momentos acumulados que mantiene la normalización por lotes para
inferencia son medias móviles exponenciales, véase la :numref:`sec_batch_norm`,
que no restan grandes sumas acumuladas).

<!--en:3442b58e-->
### Orden de suma

<!--en:235baa6a-->
Tanto la varianza ingenua como la referencia en dos pasadas suman $10^5$
números, y en punto flotante el orden de la suma importa. Cada suma introduce un
factor $(1+\delta_k)$, de modo que en una suma sencilla de izquierda a derecha
el primer término pasa por los $n-1$ redondeos. A primer orden en $u$, una suma
de izquierda a derecha satisface

<!--en:0f7b4446-->
Como los primeros términos acumulan el error de redondeo de todas las sumas
posteriores, el error en el peor caso crece linealmente con $n$. La suma *por
pares* evita esto sumando recursivamente las dos mitades del array, de modo que
cada término solo pasa por $\log_2 n$ sumas y la cota se reduce a
$u\log_2 n\sum_i|x_i|$; la función `sum` de NumPy emplea una versión por
bloques de esta idea. La suma compensada de Kahan va un paso más allá y
conserva el error de redondeo de cada suma en una variable de corrección
acumulada para lograr una cota de error independiente de $n$ (ejercicio
:exref:`ex_mdl-numerical-stability-conditioning-summation-error-growth`).
Sumemos $10^7$ copias del valor $0.1$ en fp32 (cuyo valor almacenado es
$0.100000001490\ldots$) tanto de izquierda a derecha como por pares, rellenando
el array de la suma por pares con ceros hasta $2^{24}$ elementos y sumando
repetidamente pares adyacentes:

<!--en:fb42a8b3-->
La suma de izquierda a derecha termina en $1{,}087{,}937$, casi un 9 % por
encima del valor exacto, aunque todavía dentro de su cota
$(n-1)u\sum_i|x_i|\approx6\times10^5$. La suma por pares llega a
$1{,}000{,}000$, a menos de $0.015$ de la suma exacta y muy por debajo de su
cota $u\log_2 n\sum_i|x_i|\approx1.4$.

<!--en:5daecbfb-->
La causa de la deriva de izquierda a derecha es el mismo efecto de cuadrícula
que borraba las actualizaciones pequeñas de los pesos: cada sumando se redondea
al espaciado de la suma acumulada actual. Cuando la suma supera
$2^{19}=524{,}288$, los números en fp32 están separados por $1/16$, de modo que
$0.1$ equivale a $1.6$ intervalos y cada suma se redondea al alza a dos
intervalos, $0.125$ (un 25 % de más). Por encima de $2^{20}$ el espaciado se
duplica a $1/8$, y cada sumando vuelve a redondearse a $0.125$; antes, entre
$2^{17}$ y $2^{19}$, se redondeaba a la baja a $0.09375$. Como la suma en punto
flotante no es asociativa, una reducción en paralelo entre hilos de GPU no
tiene por qué producir exactamente los mismos bits de un dispositivo o una
ejecución a otra. Por fortuna, la recurrencia de Welford también admite
reducción por pares: la regla de combinación del ejercicio
:exref:`ex_mdl-numerical-stability-conditioning-pairwise-merge` combina las
estadísticas de dos sumas parciales, que es la forma en que se fusionan los
momentos acumulados entre dispositivos en entrenamiento distribuido.

<!--en:38d6e966-->
## Condicionamiento

<!--en:032fc82d-->
El número de condición de una matriz y los factores de filtro de la regresión
ridge se desarrollan en la :numref:`sec_mdl-svd-low-rank`. Aquí introducimos
el error hacia adelante y el error hacia atrás, una fórmula para medir el error
hacia atrás y el precio en dígitos que imponen las ecuaciones normales.

<!--en:a4111e72-->
### Dos rectas casi paralelas

<!--en:cd772604-->
Hasta ahora el resultado de un cálculo era un número. En un sistema lineal es un
vector, y la :numref:`subsec_mdl-condition-number` mostró en el sistema

<!--en:b664cc5e-->
lo frágil que puede ser un resultado así. La solución es $(1,1)$, y aumentar en
$10^{-4}$ el segundo término independiente (un cambio relativo de
$3.5\times10^{-5}$ en los datos) la desplaza a $(0,2)$. Cada ecuación representa
una recta en el plano y la solución es el punto donde se cruzan. Estas dos
rectas tienen pendientes $-1$ y $-0.9999$ y se cortan con un ángulo de
$0.003^\circ$, de modo que desplazar ligeramente una de ellas desliza el punto
de intersección muy lejos a lo largo de la otra
(:numref:`fig_mdl-opt-two-lines`).

<!--en:f1cc3981-->
![Un sistema lineal es sensible cuando sus rectas son casi paralelas. (a) Dos rectas perpendiculares se cortan en $(1,1)$; desplazar la segunda en $0.1$ mueve el punto de corte un 5 %: amplificación $1$, $\kappa=1$. (b) Las rectas $x_1+x_2=2$ y $x_1+1.1x_2=2.1$ también se cortan en $(1,1)$, pero el mismo desplazamiento lleva el punto de corte a $(0,2)$, un cambio del 100 % a partir de un cambio del 3.4 % en $\mathbf{b}$: amplificación $29$, acotada por $\kappa\approx42$. El sistema del texto, con $1.0001$ en lugar de $1.1$, tiene la misma geometría con un ángulo de $0.003^\circ$ y $\kappa\approx4\times10^4$.](../img/mdl-opt-two-lines.svg)

<!--en:f1eb4ff3-->
Leamos las mismas cifras en sentido contrario. Supongamos que un algoritmo de
resolución devuelve $\hat{\mathbf x}=(0,2)$ para el sistema original. Su
**error hacia adelante** (en inglés, forward error), es decir, la distancia a
la solución verdadera, es del 100 %. Sin embargo, $(0,2)$ es la solución exacta
de un problema cercano: aquel en el que $b_2$ cambia en $10^{-4}$. El menor
cambio de los datos con esa propiedad es el **error hacia atrás** (en inglés,
backward error). Un algoritmo con un error hacia atrás diminuto ha resuelto con
exactitud un problema cercano, y aun así puede quedar lejos de la respuesta.

<!--en:80af0f46-->
Cuán lejos quede es una propiedad del problema, no del algoritmo de
resolución. Se trata una vez más del número de condición de la
:numref:`subsec_mdl-relative-condition-number`, ahora para la función
$\mathbf b\mapsto\mathbf A^{-1}\mathbf b$: el mayor factor por el que un cambio
relativo en la entrada puede traducirse en un cambio relativo en la salida,
considerando todos los términos independientes y todas las direcciones del
cambio. Para una matriz con valores singulares
$\sigma_1\ge\cdots\ge\sigma_d>0$, ese factor es
$\kappa(\mathbf A)=\sigma_1/\sigma_d$ (:numref:`subsec_mdl-condition-number`),
que vale aproximadamente $4\times10^4$ para las dos rectas. El desplazamiento
$(0,10^{-4})$ alcanza $2.8\times10^4$ de ese máximo, porque no apunta en la
dirección de mayor amplificación.

<!--en:87a0dc96-->
### Error hacia atrás y error hacia adelante

<!--en:eccc0dbf-->
Para un sistema lineal $\mathbf A\mathbf x=\mathbf b$ y una solución calculada
$\hat{\mathbf x}$, el error hacia adelante es
$\|\hat{\mathbf x}-\mathbf x\|/\|\mathbf x\|$, y el error hacia atrás es el
tamaño del menor cambio en los datos que hace exacta a $\hat{\mathbf x}$. Un
algoritmo es **estable hacia atrás** (en inglés, backward stable) si su error
hacia atrás es del orden de $u$, de modo que devuelve la respuesta exacta de un
problema que difiere del dado en aproximadamente un redondeo de los datos. La
SVD y la descomposición QR son estables hacia atrás, y en la práctica también
lo es la descomposición LU con pivoteo que usa `np.linalg.solve`. La varianza
en una sola pasada no lo es: la varianza de cualquier conjunto de datos es no
negativa, por lo que una salida negativa no corresponde a la varianza exacta de
ningún conjunto de datos.

<!--en:cc361c56-->
La definición exige minimizar sobre todos los cambios posibles en los datos.
Por suerte, para perturbaciones en la matriz tiene forma cerrada y se puede
calcular a partir del residuo.

<!--en:ff31aac7-->
**Proposición (error hacia atrás a partir del residuo).** *Sean
$\hat{\mathbf x}\ne\mathbf 0$ y $\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$.
El menor valor de $\|\Delta\mathbf A\|_2$ tal que
$(\mathbf A+\Delta\mathbf A)\hat{\mathbf x}=\mathbf b$ es
$\|\mathbf r\|/\|\hat{\mathbf x}\|$, y se alcanza con
$\Delta\mathbf A=\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$.*

<!--en:74d7a271-->
**Demostración.** Cualquier matriz $\Delta\mathbf A$ que cumpla esa condición
satisface
$\Delta\mathbf A\hat{\mathbf x}=\mathbf b-\mathbf A\hat{\mathbf x}=\mathbf r$,
por lo que $\|\mathbf r\|\le\|\Delta\mathbf A\|\,\|\hat{\mathbf x}\|$. La
matriz de rango uno $\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ lleva
$\hat{\mathbf x}$ a $\mathbf r$, y su norma es
$\|\mathbf r\|\,\|\hat{\mathbf x}\|/\|\hat{\mathbf x}\|^2=\|\mathbf r\|/\|\hat{\mathbf x}\|$.
$\blacksquare$

<!--en:84c565ec-->
En relación con el tamaño de $\mathbf A$, el error hacia atrás es

<!--en:90c920f0-->
Un residuo pequeño garantiza un error hacia atrás pequeño, sea cual sea el
condicionamiento del problema. Para $\hat{\mathbf x}=(0,2)$ en el sistema de
las dos rectas, $\mathbf r=(0,-10^{-4})$ y
$\omega=10^{-4}/(2.00005\cdot2)=2.5\times10^{-5}$. La versión que perturba
también $\mathbf b$ se debe a Rigal y Gaches (véase :citet:`Higham.2002`). En
punto flotante, el propio residuo se calcula con errores de redondeo, por lo
que los valores mostrados de $\omega$ por debajo de aproximadamente $u$ son
ruido.

<!--en:3101d10e-->
El número de condición convierte el error hacia atrás en error hacia adelante.
Este es el resultado que conviene recordar, y su demostración solo requiere las
dos normas $\|\mathbf A\|=\sigma_1$ y $\|\mathbf A^{-1}\|=1/\sigma_d$
(:numref:`sec_mdl-svd-low-rank`).

<!--en:a36ca097-->
**Proposición (error hacia adelante $\le$ número de condición $\times$ error
hacia atrás).** *Sea $\mathbf{A}$ invertible, sea
$\mathbf{A}\mathbf{x} = \mathbf{b}$ y supongamos que la solución calculada
$\hat{\mathbf{x}}$ resuelve con exactitud un sistema cercano,
$(\mathbf{A} + \Delta\mathbf{A})\,\hat{\mathbf{x}} = \mathbf{b}$ con
$\|\Delta\mathbf{A}\| \le \omega \|\mathbf{A}\|$. Entonces*

<!--en:a024330e-->
**Demostración.** Al restar $\mathbf{A}\mathbf{x} = \mathbf{b}$ de
$(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ se obtiene
$\mathbf{A}(\hat{\mathbf{x}} - \mathbf{x}) = -\Delta\mathbf{A}\,\hat{\mathbf{x}}$,
de donde $\hat{\mathbf{x}} - \mathbf{x} = -\mathbf{A}^{-1}\Delta\mathbf{A}\,\hat{\mathbf{x}}$
y

<!--en:c58a8be2-->
Aquí el error se mide respecto a $\hat{\mathbf x}$, que es el vector del que
disponemos. Respecto al vector verdadero $\mathbf x$, sustituir
$\|\hat{\mathbf x}\|\le\|\mathbf x\|+\|\hat{\mathbf x}-\mathbf x\|$ y despejar
$\|\hat{\mathbf x}-\mathbf x\|$ produce la cota
$\kappa\omega/(1-\kappa\omega)$ cuando $\kappa\omega<1$, que coincide con la
anterior a primer orden. En el sistema de las dos rectas,
$\kappa\omega=4\times10^4\cdot 2.5\times10^{-5}=1.0$, y el error relativo a
$\hat{\mathbf x}$ es $\|(-1,1)\|/\|(0,2)\|=0.71$, dentro de la cota. Para un
error en el término independiente en lugar de la matriz, la cota
correspondiente aparece en la :numref:`subsec_mdl-condition-number`.

<!--en:7df9ad92-->
Un algoritmo de resolución estable hacia atrás tiene $\omega\approx u$, y al
tomar $\log_{10}$ de la cota se obtiene la regla práctica

<!--en:e62bc217-->
Esta regla corresponde al peor caso. Una matriz con $\kappa=10^3$ puede perder
tres de los siete dígitos de fp32. El ejemplo a lo largo del capítulo
$\tfrac12(x_1^2+1000x_2^2)$ tiene ese mismo $\kappa$ y no pierde ninguno: su
matriz es diagonal y cada incógnita requiere una sola división correctamente
redondeada.

<!--en:110825a9-->
### Ejemplo: la matriz de Hilbert

<!--en:d25a6d9b-->
La **matriz de Hilbert** $\mathbf H_{ij}=1/(i+j-1)$, $i,j=1,\ldots,n$, tiene un
número de condición que crece exponencialmente con $n$: sus filas se vuelven
casi paralelas del mismo modo que las dos rectas anteriores. Resolvemos
$\mathbf H\mathbf x=\mathbf b$ con $\mathbf b=\mathbf H\mathbf 1$, cuya
solución exacta es $\mathbf 1$, y comparamos el error hacia adelante con la
regla práctica y con el error hacia atrás de la
:eqref:`eq_mdl-opt-residual-backward-error`. Conviene hacer una salvedad antes
de juzgar el algoritmo de resolución. Calcular $\mathbf b=\mathbf H\mathbf 1$
en fp64 redondea cada elemento de $\mathbf b$, lo que introduce un cambio en
los datos de tamaño relativo $u$ antes de que empiece el algoritmo. (Redondear
los elementos $1/3$, $1/7$, … aquí no perjudica, porque $\mathbf b$ se
construye a partir de la matriz tal como está almacenada). ¿Cuánto cuesta eso
por sí solo? Todo número fp64 es un número racional, así que el sistema
almacenado también puede resolverse sin ningún redondeo mediante eliminación de
Gauss-Jordan sobre elementos `Fraction`. La tabla muestra el error de esa
resolución exacta junto al error de `np.linalg.solve`.

<!--en:4f47b596-->
Para dimensiones $n \in \{4, 6, 8, 10, 12\}$, construimos ahora la matriz de
Hilbert `H` de $n \times n$ y el término independiente `b = H @ x_true`, y
comparamos el algoritmo de resolución en punto flotante
`np.linalg.solve(H, b)` con `solve_exact(H, b)` en cuanto a número de
condición, error hacia adelante, dígitos conservados y error hacia atrás:

<!--en:256bf733-->
Los dígitos conservados caen de unos $13$ en $n=4$ a mucho menos de uno en
$n=12$, mientras que el error hacia atrás se mantiene en torno a $10^{-16}$ o
por debajo: cada vector calculado resuelve un sistema que difiere del
almacenado en el decimosexto o decimoséptimo dígito. ¿Tiene entonces la culpa
el algoritmo de resolución por los dígitos perdidos? La última columna lo
exculpa. La resolución exacta del sistema almacenado, que no comete ningún
error de redondeo, se desvía de $\mathbf 1$ en una magnitud del mismo orden en
todas las filas: alrededor de $10^{-7}$, $10^{-4}$ y $10^{-1}$ para $n=8$,
$10$ y $12$. Los dígitos se perdieron al almacenar $\mathbf b$, antes de que se
ejecutara ningún algoritmo de resolución. La regla práctica peca de pesimista
en aproximadamente un dígito (entre medio dígito y uno y medio, según la fila),
porque el error no está alineado con la dirección de mayor amplificación. En
$n=12$, $\kappa u\approx2$ y la cota ya no restringe nada. Los últimos
decimales varían según la versión compilada de LAPACK; la tendencia no.

<!--en:15aeb25f-->
### Condicionamiento de las ecuaciones normales

<!--en:1975569c-->
El problema de mínimos cuadrados
$\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2$, con
$\mathbf A\in\mathbb R^{n\times d}$ de rango columna completo, se resuelve
mediante las ecuaciones normales
$\mathbf{A}^\top\mathbf{A}\mathbf{w}=\mathbf{A}^\top\mathbf{b}$. Este es un
camino algebraicamente equivalente que pasa por una matriz peor condicionada
(:numref:`subsec_mdl-condition-number`):

<!--en:01dee8d8-->
Ya vimos esto antes en la varianza en una sola pasada: la fórmula cómoda eleva
al cuadrado el número de condición del problema. Según la regla práctica, las
ecuaciones normales pueden perder unos $2\log_{10}\kappa$ dígitos. Resolver
mediante QR ($\mathbf A=\mathbf Q\mathbf R$, con $\mathbf Q$ ortonormal y
$\mathbf R$ triangular) o mediante la SVD trabaja directamente sobre
$\mathbf A$ y pierde unos $\log_{10}\kappa$ dígitos, *cuando el residuo
$\mathbf b-\mathbf A\mathbf w$ es pequeño*. Con un residuo grande, el propio
problema de mínimos cuadrados es más sensible: su número de condición es
aproximadamente $\kappa+\kappa^2\tan\theta$, donde $\theta$ es el ángulo entre
$\mathbf b$ y el espacio columna de $\mathbf A$. En ese caso, QR y la SVD
también pierden cerca de $2\log_{10}\kappa$ dígitos, pero nunca más de los que
impone el problema; las ecuaciones normales pierden esa cantidad sea cual sea
el residuo.

<!--en:88ed4838-->
El ejemplo a lo largo del capítulo está demasiado bien condicionado para
mostrar la diferencia: su matriz de diseño cumple
$\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$, por lo que
$\kappa(\mathbf A)=\sqrt{1000}\approx32$. Por eso la celda construye matrices
de diseño más difíciles, con $\kappa(\mathbf A)=10^3$ y $10^6$, a partir de
factores ortonormales aleatorios y un término independiente en el espacio
columna (residuo nulo). Esperamos diferencias de tres y de seis dígitos:

<!--en:9764538f-->
Con $\kappa(\mathbf A)=10^3$, las ecuaciones normales conservan entre $10$ y
$12$ dígitos aproximadamente, frente a unos $14$ de `lstsq`; con $10^6$,
conservan entre $4$ y $6$, frente a entre $11$ y $13$. Los dígitos exactos
varían en uno o dos de una ejecución a otra; las diferencias se agrupan en
torno a $\log_{10}\kappa$, casi siempre a menos de un dígito de ese valor. Por
eso `lstsq` y la pseudoinversa de la :numref:`subsec_mdl-pseudoinverse` se
calculan a partir de la SVD y no a partir de
$(\mathbf A^\top\mathbf A)^{-1}\mathbf A^\top$.

<!--en:be001942-->
### Regularización ridge y condicionamiento

<!--en:0264bb49-->
Cuando el propio $\kappa(\mathbf A)$ es grande (porque las características son
casi colineales o la matriz de diseño es de rango deficiente), ningún algoritmo
basta: hay que modificar el problema. Existe un cambio que conserva la
respuesta. Un **precondicionador** cambia de variables para que el nuevo
problema esté mejor condicionado y su solución se transforme de vuelta en la
original. Dividir cada columna de $\mathbf A$ por su norma es un ejemplo
(ejercicio :exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`), y
los tamaños de paso por coordenada de la
:numref:`sec_mdl-adaptive-stochastic-methods` hacen lo mismo dentro de un
optimizador.

<!--en:67ffd154-->
La regularización ridge también modifica la respuesta. Minimiza
$\tfrac12\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2+\tfrac\lambda2\|\mathbf{w}\|^2$,
cuyo minimizador es

<!--en:4da7b455-->
la solución ridge de la :numref:`subsec_mdl-pseudoinverse`. Sean
$\sigma_1\ge\cdots\ge\sigma_d\ge0$ los valores singulares de
$\mathbf A\in\mathbb R^{n\times d}$, con $\sigma_i=0$ más allá de su rango. La
matriz $\mathbf A^\top\mathbf A+\lambda\mathbf I$ tiene los mismos vectores
propios que $\mathbf A^\top\mathbf A$ y los valores propios
$\sigma_i^2+\lambda\ge\lambda>0$. Por tanto, es definida positiva y, en
consecuencia, invertible incluso cuando $\mathbf A$ es de rango deficiente, y

<!--en:93033a34-->
Siempre que $\sigma_1>\sigma_d$, este cociente decrece estrictamente con
$\lambda$ (su derivada es $(\sigma_d^2-\sigma_1^2)/(\sigma_d^2+\lambda)^2<0$) y
tiende a $1$ cuando $\lambda\to\infty$. Sumar $\lambda$ eleva el suelo del
espectro. Mientras $\lambda\ll\sigma_1^2$ apenas mueve el techo, de modo que
$\kappa$ cae aproximadamente en proporción a $1/\lambda$ en cuanto
$\lambda\gg\sigma_d^2$. El término de amortiguamiento de los optimizadores de
segundo orden y el jitter que se añade a una matriz de núcleo en la regresión
por procesos gaussianos (:numref:`chap_gp`) son este mismo $\lambda\mathbf I$
bajo otros nombres.

<!--en:85d189e6-->
El precio es un minimizador distinto. En la notación actual, con $\mathbf v_i$
como los vectores singulares derechos de $\mathbf A$ y
$\mathbf w_0=\mathbf A^+\mathbf b$ como la solución de mínimos cuadrados de
norma mínima, los factores de filtro de la :numref:`subsec_mdl-pseudoinverse`
toman la forma

<!--en:77623d71-->
La regresión ridge amortigua sobre todo las direcciones con $\sigma_i$ pequeño,
que son precisamente aquellas en las que la resolución sin regularizar
amplifica los errores de los datos en un factor $1/\sigma_i$. La
:numref:`fig_mdl-opt-conditioning-ellipse` muestra el efecto sobre los
conjuntos de nivel; cada panel está centrado en su propio minimizador, por lo
que el desplazamiento del minimizador hacia el origen no aparece dibujado.

<!--en:7782d3d5-->
![Conjuntos de nivel del objetivo de mínimos cuadrados antes y después de añadir el término ridge $\tfrac\lambda2\|\mathbf{w}\|^2$, trazados para $\kappa=16$ de modo que ambos paneles sean legibles (el $\kappa=1000$ del ejemplo a lo largo del capítulo se vería como una línea). La penalización eleva cada valor propio de $\mathbf{A}^\top\mathbf{A}$ en $\lambda$; los semiejes, proporcionales a $1/\sqrt{\sigma_i^2+\lambda}$, son largos donde la curvatura es pequeña, y el valle se redondea hasta formar un cuenco. Naranja: iterados del descenso de gradiente desde el mismo punto inicial con el mejor tamaño de paso fijo de cada panel; flechas verdes: los ejes principales, etiquetados con sus curvaturas.](../img/mdl-opt-conditioning-ellipse.svg)

<!--en:d195e7b3-->
El mismo $\kappa$ determina el número de pasos del descenso de gradiente sobre
el objetivo ridge. Con el mejor tamaño de paso fijo, el descenso de gradiente
sobre una cuadrática con número de condición $\kappa>1$ contrae el error en un
factor $\rho=(\kappa-1)/(\kappa+1)$ por paso
(:numref:`sec_mdl-gradient-based-optimization`). Si parte del origen, donde el
error es $-\mathbf w^\star$, tras $k$ pasos tiene un error relativo
$\|\mathbf w_k-\mathbf w^\star\|/\|\mathbf w^\star\|\le\rho^k$, por lo que se
alcanza una tolerancia $0<\mathrm{tol}<1$ en como máximo

<!--en:29cd6653-->
La segunda desigualdad se cumple porque
$\log\frac{\kappa+1}{\kappa-1}=2\,\mathrm{artanh}(1/\kappa)\ge2/\kappa$. Para
seis dígitos admite $\tfrac12\log10^6=6.9$ pasos por unidad de $\kappa$; en más
de dos dimensiones, una ejecución puede terminar antes (ejercicio
:exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`).

<!--en:6070516e-->
¿Cuántos pasos ahorra un valor dado de $\lambda$ y cuál es su costo? Medimos
ambas cosas en el ejemplo a lo largo del capítulo. Su objetivo
$\tfrac12(w_1^2+1000w_2^2)-w_1-1000w_2$ corresponde a mínimos cuadrados con
$\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$ y
$\mathbf A^\top\mathbf b=(1,1000)$. Su minimizador es $(1,1)$, de modo que el
minimizador ridge muestra directamente los dos factores de filtro. La función
`gd_iterations` ejecuta descenso de gradiente con el mejor tamaño de paso fijo
y devuelve el recuento de pasos y el minimizador ridge:

<!--en:b01eb3fd-->
El número de condición baja de $1000$ a $2$ al pasar $\lambda$ de $0$ a $1000$,
y el recuento de pasos cae con él, de $6{,}908$ a $13$. El cociente entre pasos
y $\kappa$ se mantiene cerca de $6.9$ (para $\kappa$ pequeño, la aproximación
$2/\kappa$ es holgada y el redondeo al entero superior importa). La última
columna muestra el costo de los pasos ahorrados. En $\lambda=1$, la dirección
lenta, con $\sigma^2=1$, se reduce a la mitad hasta $0.5$, mientras que la
dirección rígida, con $\sigma^2=1000$, se desplaza un $0.1\%$. En
$\lambda=1000$, la dirección rígida también se reduce a la mitad. Un barrido de
valores sobre $\lambda$ muestra juntos $\kappa$ y el recuento de pasos:

<!--en:b0662800-->
En ejes log-log las dos curvas son paralelas, separadas por un factor de $6.9$,
con pendiente cercana a $-1$ mientras $\lambda$ se sitúa claramente entre los
valores propios $1$ y $1000$. Así, la regularización ridge condiciona por igual
la resolución lineal y el descenso de gradiente, y paga por ambos beneficios
contrayendo la solución. La :numref:`subsec_mdl-weight-decay-duality` muestra
que la penalización $\tfrac\lambda2\|\mathbf w\|^2$ equivale a una restricción
sobre $\|\mathbf w\|$, de modo que un valor de $\lambda$ elegido por motivos
estadísticos fija también el condicionamiento del cálculo.

<!--en:3ce0d1d9-->
Ninguna de estas herramientas cubre los errores que crecen a lo largo de muchos
pasos de una iteración, como un gradiente que atraviesa cien capas; la
:numref:`sec_numerical_stability` aborda ese problema.

<!--en:30ac03ff-->
## Resumen

<!--en:0a12b873-->
Un formato de punto flotante almacena los números con unos $p$ bits de
precisión relativa y un intervalo finito de exponentes. Cada redondeo introduce
un error relativo de como máximo $u=2^{-p-1}$, mientras que el desbordamiento,
el subdesbordamiento y la pérdida de actualizaciones pequeñas son efectos
absolutos que el modelo relativo no muestra. La función softmax y la entropía
cruzada fallan porque pasan por valores que el formato no puede almacenar, y la
varianza en una sola pasada porque resta números grandes casi iguales; ninguno
de sus resultados es extremo. El desplazamiento por el máximo, la entropía
cruzada calculada a partir de los logits y la recurrencia de Welford evitan ese
rodeo. El número de condición relativo $\kappa_f=|xf'/f|$ distingue un mal
algoritmo de un problema difícil: cuando es pequeño y el resultado calculado es
malo, la culpa es del algoritmo. Para un sistema lineal, $\kappa(\mathbf A)$
acota el error hacia adelante por $\kappa$ veces el error hacia atrás, que el
residuo certifica, de modo que se pierden aproximadamente $\log_{10}\kappa$
dígitos, y el doble mediante las ecuaciones normales. La regresión ridge suma
$\lambda$ al cuadrado de cada valor singular, lo que reduce $\kappa$ tanto para
la resolución del sistema como para el descenso de gradiente, a costa de
contraer la solución mediante los factores de filtro
$\sigma_i^2/(\sigma_i^2+\lambda)$.

<!--en:2294243a-->
## Ejercicios

<!--en:54106c70-->
1. **Ventana de escalado de la pérdida.** El escalado de la pérdida multiplica
   la pérdida por un factor $S$, lo que multiplica cada gradiente por $S$, y
   divide los gradientes por $S$ después de convertirlos a fp32. En fp16, el
   menor número normal es $2^{-14} \approx 6.1 \times 10^{-5}$, el menor número
   subnormal es $2^{-24} \approx 6.0 \times 10^{-8}$ (los valores menores que
   $2^{-25}$ se redondean a cero) y el mayor número finito es $65504$. Suponga
   que los elementos no nulos exactos del gradiente de una red tienen
   magnitudes entre $10^{-9}$ y $10^{-1}$, y que la pasada hacia atrás calcula
   los gradientes escalados en fp16.
    1. Encuentre todas las potencias de dos $S$ para las cuales todo gradiente
       escalado es un número normal en fp16.
    1. Los gradientes de una red más profunda tienen magnitudes entre
       $10^{-12}$ y $10^{-1}$. Demuestre que ninguna escala los mantiene todos
       normales. Tome la mayor potencia de dos $S$ que evita el desbordamiento.
       ¿Cuántos bits significativos conserva un gradiente escalado de magnitud
       $10^{-12}$ y cuál es su error de redondeo relativo?
    1. El escalado dinámico de la pérdida (:numref:`subsec_loss_scaling`) elige
       la mayor escala que evita el desbordamiento y sacrifica así los
       gradientes más pequeños. ¿Por qué es ese el extremo preferible para
       sacrificar?
    1. ¿Cómo cambian las respuestas de los dos primeros apartados cuando los
       gradientes se calculan en bf16?
   :exlabel:`ex_mdl-numerical-stability-conditioning-loss-scale-window`

<!--en:622686bd-->
1. [code] **Culpar al problema o al algoritmo.** Cada una de las expresiones
   siguientes se evalúa en fp32. Para cada una, calcule el número de condición
   relativo (:eqref:`eq_mdl-opt-kappa-f`) de la *función* en el régimen
   indicado y el factor de cancelación (:eqref:`eq_mdl-opt-cancellation-factor`)
   de la *fórmula tal como está escrita*. Decida si la culpa es del problema o
   del algoritmo y reescriba la fórmula para que su error coincida con el del
   problema. Compruebe ambas formas frente a fp64.
    1. La raíz de menor magnitud de $ax^2 + bx + c = 0$ para $b > 0$ y
       $b^2 \gg 4|ac|$, como función de $c$, por ejemplo $a = c = 1$ y
       $b = 10^4$ (indicación: multiplique por el conjugado).
    1. La función $\log(1 - e^{-x})$ para $x > 0$, que calcula $\log(1 - q)$ a
       partir de $\log q = -x$, en $x \in \{10^{-6}, 10^{-3}, 1, 20\}$.
       Encuentre una formulación precisa para $x$ pequeños y otra para $x$
       grandes, y elija un punto de cambio.
    1. La entropía cruzada binaria de un logit $t$ con etiqueta $1$,
       $\log(1+e^{-t})$, en $t\in\{-800,-50,0,50\}$. ¿En cuáles de estos valores
       produce desbordamiento la fórmula tal como está escrita y en cuáles
       devuelve $0$? Demuestre que $\max(-t,0)+\mathrm{log1p}(e^{-|t|})$ es
       igual a ella, nunca produce desbordamiento y no pierde dígitos. ¿Qué
       parte de la acotación doble de log-sum-exp es?
    1. $\sqrt{x+1}-\sqrt x$ en $x=10^8$.
   :exlabel:`ex_mdl-numerical-stability-conditioning-blame`

    *El apartado 2 está adaptado de Martin Mächler, [Accurately Computing log(1 − exp(−|a|))](https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf), sección 2.*

<!--en:47f4de5d-->
1. [code] **Ecuaciones normales en punto flotante.** Las ecuaciones normales
   elevan al cuadrado el número de condición (:eqref:`eq_mdl-opt-kappa-squared`).
    1. Para $\tau > 0$, la matriz $\mathbf{A}$ de $(m + 1) \times m$ de
       :citet:`Lauchli.1961` tiene una primera fila de unos y $\tau\mathbf{I}$
       debajo. Calcule $\mathbf{A}^\top\mathbf{A}$, los valores singulares de
       $\mathbf{A}$ y $\kappa(\mathbf{A})$. Demuestre que, para
       $\tau = 10^{-8}$, la matriz $\mathbf{A}^\top\mathbf{A}$ se redondea a una
       matriz singular en fp64. ¿Cuántos dígitos correctos predice la regla
       práctica de la :numref:`subsec_mdl-conditioning-revisited` para una
       resolución por mínimos cuadrados basada en QR con esta $\mathbf{A}$
       cuando $\mathbf b$ pertenece a la imagen de $\mathbf A$? ¿Qué cambia en
       la predicción cuando el residuo es grande?
    1. Modifique la celda `#numerical-stability-conditioning-normal-equations`
       para hacer un barrido de valores de $\kappa(\mathbf{A}) = 10^k$ con
       $k = 2, \ldots, 10$. Represente los dígitos correctos de las ecuaciones
       normales y de `lstsq` frente a $k$, junto con las dos rectas de la regla
       práctica $16-2k$ y $16-k$. ¿Para qué $k$ predice la regla que las
       ecuaciones normales no conservan ningún dígito correcto y qué observa
       allí?

<!--en:8cfb82fe-->
1. [code] **Escalado de características como precondicionamiento.** Las
   características medidas en distintas unidades hacen que las columnas de una
   matriz de diseño tengan normas muy diferentes. Sea $\mathbf{X}$ una matriz
   de $200 \times 5$ con elementos de distribución normal estándar, sea
   $\mathbf{A} = \mathbf{X}\,\mathrm{diag}(1, 3, 10, 30, 100)$ y sea
   $\mathbf{b} = \mathbf{A}\mathbf{w}^\star$ para un $\mathbf{w}^\star$
   aleatorio.
    1. Aplique `gd_iterations` de la celda
       `#numerical-stability-conditioning-ridge`, que toma
       $\mathbf A^\top\mathbf A$ y $\mathbf A^\top\mathbf b$, a este diseño con
       $\lambda = 0$. Calcule $\kappa(\mathbf{A}^\top\mathbf{A})$ y compare el
       recuento de pasos con la cota de la
       :eqref:`eq_mdl-opt-gd-iteration-bound`. Explique la diferencia a partir
       de las componentes del error inicial a lo largo de los dos vectores
       propios extremos de $\mathbf A^\top\mathbf A$.
    1. Divida cada columna de $\mathbf{A}$ por su norma y repita la medición.
       ¿Cómo se transforma de vuelta a $\mathbf{w}^\star$ el minimizador del
       problema reescalado?
    1. El apartado 2 del ejercicio
       :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any` de la
       :numref:`sec_mdl-curvature-methods` expresa el descenso de gradiente en
       nuevas coordenadas $\mathbf{u}$ con $\mathbf{w} = \mathbf T\mathbf{u}$
       como descenso de gradiente en el problema original precondicionado por
       una matriz definida positiva $\mathbf P$, con actualización
       $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{P}^{-1}\nabla f(\mathbf{w})$.
       ¿Qué $\mathbf T$ y qué $\mathbf P$ corresponden al cambio de escala de
       las columnas? ¿Cómo se relaciona $\mathbf P$ con la diagonal de
       $\mathbf{A}^\top\mathbf{A}$?
   :exlabel:`ex_mdl-numerical-stability-conditioning-feature-scaling`

<!--en:4f1001d2-->
1. [code] **Redondeo estocástico.** ● El redondeo estocástico
   :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` redondea un número real $x$
   situado entre dos valores representables adyacentes $x_- < x_+$ a $x_+$ con
   probabilidad $q = (x - x_-)/(x_+ - x_-)$ y a $x_-$ en caso contrario.
    1. Demuestre que el valor redondeado tiene esperanza $x$ y varianza
       $q(1 - q)\Delta^2 \le \Delta^2/4$, donde $\Delta = x_+ - x_-$.
    1. Un peso en bf16 parte de $w = 1$ y recibe $K = 1000$ actualizaciones de
       $-10^{-4}$, cada una seguida de redondeo estocástico. El peso permanece
       en $[0.5, 1]$, donde el espaciado de bf16 es $\Delta = 2^{-8}$.
       Demuestre que los errores de redondeo de pasos distintos no están
       correlacionados y prediga la media y la desviación estándar del peso
       final. ¿Qué peso final produce el redondeo al más cercano?
    1. Para un número positivo en fp32, sumar un entero elegido uniformemente
       al azar en $\{0, \ldots, 2^{16} - 1\}$ a su patrón de bits y poner luego
       a cero los 16 bits inferiores lo redondea estocásticamente a bf16.
       Explique por qué. Implemente este redondeo junto a la función `to_bf16`
       de la :numref:`subsec_mdl-floating-point` y compruebe las predicciones
       del apartado anterior con 1000 ejecuciones independientes. Compare el
       resultado con el de una copia principal en fp32 que reciba las mismas
       actualizaciones.
   :exlabel:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`

<!--en:a75cd6c3-->
1. **Resta exacta.** ● Una resta puede ser exacta y, aun así, devolver una
   diferencia inexacta.
    1. Demuestre que la cota de la :eqref:`eq_mdl-opt-cancellation-factor` se
       alcanza para valores adecuados de $\delta_a$ y $\delta_b$ con
       $|\delta_a|,|\delta_b|\le u$.
    1. Demuestre el lema de Sterbenz :cite:`Sterbenz.1974`: si $a$ y $b$ son
       números de punto flotante en el formato de la
       :eqref:`eq_mdl-opt-float-format` con $b/2 \le a \le 2b$, entonces
       $a - b$ es un número de punto flotante, por lo que la diferencia
       calculada es exacta. Suponga que el formato incluye números subnormales.
    1. En la celda `#numerical-stability-conditioning-log1p`, la diferencia en
       fp32 $a - b$ se desvía del valor verdadero $3.0 \times 10^{-7}$ en
       aproximadamente un 20 %. Use el lema de Sterbenz y el número de ulps
       impreso para verificar que la resta fue exacta, calcule los errores
       relativos de los valores almacenados de $a$ y $b$, y compruebe que la
       cota del primer apartado cubre el error.
   :exlabel:`ex_mdl-numerical-stability-conditioning-exact-subtraction`

<!--en:7565325a-->
1. [code] **Fusión de momentos acumulados.** ● El entrenamiento con paralelismo
   de datos calcula estadísticas por fragmentos y luego las combina. Sea el
   fragmento $A$ un conjunto de $k_A$ valores con media $m_A$ y suma centrada
   de cuadrados $M_A$, y sea el fragmento $B$ un conjunto de $k_B$ valores con
   $m_B$ y $M_B$.
    1. Deduzca fórmulas exactas para la media $m$ y la suma centrada de
       cuadrados $M$ de la unión de ambos fragmentos en función de $k_A$,
       $m_A$, $M_A$, $k_B$, $m_B$ y $M_B$.
    1. Demuestre que el caso $k_B = 1$ coincide con la recurrencia de Welford
       (:eqref:`eq_mdl-opt-welford`).
    1. Divida las $10^5$ muestras de la celda
       `#numerical-stability-conditioning-welford` en $2^j$ fragmentos de
       tamaño casi igual (`np.array_split`) para $j \in \{1, 4, 8\}$. Calcule
       las estadísticas de cada fragmento con la recurrencia de Welford,
       fusiónelos por pares en un árbol binario y compare la varianza con la
       referencia en dos pasadas. Fusione los fragmentos una segunda vez
       sumando sus sumas $\sum_i x_i$ y $\sum_i x_i^2$ y aplicando la fórmula
       de una sola pasada. Explique la diferencia.
   :exlabel:`ex_mdl-numerical-stability-conditioning-pairwise-merge`

<!--en:a1bf28f2-->
1. [code] **Crecimiento del error en la suma.** ● Sea $S_n = \sum_{i=1}^n x_i$
   y sea $\hat S_n$ su valor calculado. La suma en orden tiene la cota en el
   peor caso $|\hat S_n - S_n| \le (n - 1)\,u \sum_i |x_i| + O(u^2)$.
    1. Para $n = 2^k$, la suma recursiva por pares divide los términos en dos
       mitades, suma cada mitad de forma recursiva y suma los dos resultados.
       Demuestre que satisface
       $|\hat S_n - S_n| \le u \log_2(n) \sum_i |x_i| + O(u^2)$.
    1. Para $n \in \{2^4, 2^8, 2^{12}, 2^{16}, 2^{20}\}$ números aleatorios
       uniformes en $[0, 1)$ almacenados en fp32, mida los errores relativos de
       la suma en orden (`np.cumsum(x)[-1]`), de `np.sum` (una suma por pares
       en bloques) y de la suma compensada de Kahan :cite:`Kahan.1965` frente a
       una referencia en float64. El método de Kahan mantiene una corrección
       $c$: tras cada suma $t = s + y$, asigna $c = (t - s) - y$ y resta $c$ al
       término siguiente. Represente los tres errores frente a $n$ junto con las
       dos cotas.
    1. ¿Cómo crece con $n$ el error medido de la suma en orden en comparación
       con su cota en el peor caso y por qué? ¿Por qué la suma del texto de
       $10^7$ copias de $0.1$ se acerca tanto más al peor caso?
    1. ¿Qué limita el error de los dos métodos precisos cuando $n$ es grande?
   :exlabel:`ex_mdl-numerical-stability-conditioning-summation-error-growth`

    *Adaptado de Steven G. Johnson, [MIT 18.335 Introduction to Numerical Methods, Problem Set 1](https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/6e6730885b20bd046cbde805d15a4835_MIT18_335JS19_pset1.pdf), problema 4.*

<!--en:67278b54-->
1. [code] **Refinamiento iterativo con precisión mixta.** ●● El entrenamiento
   con precisión mixta ejecuta la mayor parte de su aritmética en baja
   precisión y mantiene en alta precisión las cantidades que acumulan pequeñas
   correcciones. El refinamiento iterativo :cite:`Moler.1967,Carson.Higham.2018`
   aplica la misma división a $\mathbf{A}\mathbf{x} = \mathbf{b}$: la
   factorización $O(n^3)$ se ejecuta en baja precisión y solo el trabajo
   $O(n^2)$ del residuo se ejecuta en alta precisión. Partiendo de una solución
   $\mathbf{x}_0$ en fp32, repite
   $$
   \mathbf{r}_k = \mathbf{b} - \mathbf{A}\mathbf{x}_k, \qquad
   (\mathbf{A} + \Delta\mathbf{A}_k)\,\mathbf{d}_k = \mathbf{r}_k, \qquad
   \mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{d}_k,
   $$
   donde el residuo y la actualización se calculan en fp64 y la corrección
   $\mathbf{d}_k$ proviene de una resolución en fp32.
    1. Modele la resolución en fp32 como estable hacia atrás,
       $\|\Delta\mathbf{A}_k\| \le c\,u_{32}\,\|\mathbf{A}\|$ con
       $u_{32} = 2^{-24}$ y una constante moderada $c$, y desprecie los errores
       de redondeo en fp64. Demuestre que el error
       $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$ satisface
       $\mathbf{e}_{k+1} = (\mathbf{A} + \Delta\mathbf{A}_k)^{-1}
       \Delta\mathbf{A}_k\,\mathbf{e}_k$. Deduzca un factor de contracción en
       función de $c\,\kappa(\mathbf{A})\,u_{32}$ e indique cuándo es menor que
       $1$.
    1. Implemente la iteración para las matrices de Hilbert de la celda
       `#numerical-stability-conditioning-hilbert` con $n = 3, \ldots, 10$,
       usando `np.linalg.solve` sobre copias en fp32 de $\mathbf{H}$ y
       $\mathbf{r}_k$ para la corrección. Registre el error hacia adelante a lo
       largo de diez iteraciones y compare su valor final con el de una
       resolución en fp64. ¿Para qué valores de $n$ alcanza el refinamiento la
       exactitud de la resolución en fp64? ¿Para qué valores de $n$ sigue
       convergiendo, pero demasiado despacio para alcanzar esa exactitud en
       diez iteraciones? ¿Para qué valores de $n$ crece el error?
    1. Estime la contracción medida por iteración para cada $n$ y compárela con
       $\kappa(\mathbf{H})\,u_{32}$ y con el radio espectral de
       $\mathbf{I} - \hat{\mathbf{H}}^{-1}\mathbf{H}$, donde $\hat{\mathbf{H}}$
       es la copia en fp32 de $\mathbf{H}$ y la inversa se aplica en fp64. ¿Qué
       perturbación domina $\Delta\mathbf{A}_k$ en este experimento y cuán
       pesimista es la cota del primer apartado?

<!--en:351e4bc4-->
[Discusiones](https://d2l.discourse.group/t/36832)

<!--en:c2095750-->
Estabilidad numérica y condicionamiento<br>**Punto flotante IEEE · softmax con desplazamiento por el máximo · cancelación catastrófica · varianza de Welford · condicionamiento matricial y ridge**

<!--en:0b96827f-->
::: {.slide title="Dos caras del fallo numérico: NaN frente a deriva silenciosa"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:18fe607c-->
- **Algoritmo inestable en un problema fácil:** La función softmax directa sobre $\mathbf{z} = (1000, 1001, 1002)$ se desborda con $e^{1000} = \infty \implies \text{NaN}$, lo cual se resuelve por completo al desplazar por el máximo, $\mathbf{z} - \max(\mathbf{z})$.

<!--en:128cf7f9-->
- **Solucionador estable en un problema mal condicionado:** En un sistema de Hilbert de $12 \times 12$ ($\kappa \approx 1.7 \times 10^{16}$), `np.linalg.solve` tiene un error hacia atrás $\omega \approx 10^{-16}$, pero devuelve una respuesta con un error del $30\%$, lo que exige regularizar el problema.

<!--en:d9df6427-->
::: {.slide title="Cuadrícula binaria de punto flotante y espaciado relativo"}

<!--en:591b2f21-->
[Aritmética de punto flotante]{.kicker}

<!--en:8d1abec1-->
Un número normal de punto flotante es notación científica en base 2 con $p$ bits de mantisa (significando) tras el punto binario y un exponente entero $e$:

<!--en:9a59973f-->
- **Espaciado relativo constante:** Cada octava $[2^e, 2^{e+1})$ contiene $2^p$ puntos de la cuadrícula igualmente espaciados y separados por $2^{e-p}$.

<!--en:3b6616cf-->
- **Épsilon de máquina y unidad de redondeo:** La separación por encima de $1$ es $\varepsilon_{\mathrm{mach}} = 2^{-p}$. Redondear cualquier número real $x$ al punto más cercano de la cuadrícula lo desplaza como máximo media separación, de modo que $\mathrm{fl}(x) = x(1 + \delta)$ con error relativo acotado por la unidad de redondeo $u$:
  $$|\delta| \le u = \tfrac12\varepsilon_{\mathrm{mach}} = 2^{-p-1}$$

<!--en:366c8863-->
::: {.slide title="Formatos de aprendizaje profundo: rango dinámico frente a precisión"}

<!--en:591b2f21-2-->
[Aritmética de punto flotante]{.kicker}

<!--en:9b14c73c-->
El aprendizaje profundo moderno equilibra la precisión de la mantisa ($p$) con el rango dinámico del exponente en cinco formatos más estrechos que `fp64` ($p = 52$, $u \approx 1.1 \times 10^{-16}$):

<!--en:6ff83557-->
- **`fp16` frente a `bfloat16`:** `fp16` conserva $p = 10$ bits de mantisa ($\sim 3$ dígitos decimales) pero solo $5$ bits de exponente, y se desborda en $65{,}504$. `bfloat16` conserva los $8$ bits de exponente de `fp32` (alcanza $3.4 \times 10^{38}$) y trunca la mantisa a $p = 7$ bits ($\varepsilon_{\mathrm{mach}} = 2^{-7} \approx 7.8 \times 10^{-3}$, $u = 2^{-8} \approx 3.9 \times 10^{-3}$).

<!--en:2033f2d9-->
::: {.slide title="Redondeo con desempate al par y techos de desbordamiento"}

<!--en:591b2f21-3-->
[Aritmética de punto flotante]{.kicker}

<!--en:d335d38b-->
Como `bfloat16` corresponde a los 16 bits superiores de una palabra `fp32`, la conversión de `fp32` a `bfloat16` redondea los 16 bits inferiores y resuelve los empates exactos en el punto medio (`0x8000`) hacia el vecino cuyo bit inferior conservado es par ($0$):

<!--en:35443918-->
::: {.slide title="Cuando las actualizaciones pequeñas de gradiente desaparecen"}

<!--en:591b2f21-4-->
[Aritmética de punto flotante]{.kicker}

<!--en:695c6b71-->
Mientras que la multiplicación y la división obedecen el modelo relativo $\mathrm{fl}(x \odot y) = (x \odot y)(1 + \delta)$, sumar una actualización pequeña $\Delta = -\eta g$ a un peso $w \in (2^e, 2^{e+1})$ encuentra un corte absoluto abrupto siempre que $|\eta g|$ sea menor que la mitad del espaciado de la cuadrícula $2^{e-p}$ alrededor de $w$:

<!--en:c6d24978-->
En `bfloat16` ($p = 7$), un peso en $w = 1$ ignora cualquier disminución menor que $2^{-9} \approx 0.00195$ y queda completamente congelado con $\eta g = 10^{-3}$. Por ello, el entrenamiento en precisión mixta acumula las actualizaciones en una **copia principal de los pesos en `fp32`** (o emplea **redondeo estocástico** insesgado).

<!--en:b90f940c-->
::: {.slide title="Invariancia ante desplazamientos y softmax desplazada por el máximo"}

<!--en:72b516e2-->
[Softmax estable]{.kicker}

<!--en:76d9a7e6-->
Evaluar $\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$ directamente provoca desbordamiento en cuanto algún logit supera $\log(\text{max float})$ ($11.09$ en `fp16`, $88.72$ en `fp32`, $709.78$ en `fp64`). Multiplicar numerador y denominador por $e^{-c}$ deja invariante la función softmax para cualquier $c \in \mathbb{R}$:

<!--en:1604dad1-->
- **Por qué es óptimo $c = \max_j z_j$:** Cada exponente desplazado cumple $z_j - c \le 0$ (sin posibilidad de desbordamiento), mientras que el término mayor vale $e^0 = 1$ y mantiene la suma del denominador en $[1, n]$ (sin posibilidad de subdesbordamiento a $0$).

<!--en:3eac45ac-->
::: {.slide title="Acotación doble de log-sum-exp como máximo suavizado"}

<!--en:72b516e2-2-->
[Softmax estable]{.kicker}

<!--en:61daf60d-->
Tomar $c = \max_j z_j$ en $\mathrm{lse}(\mathbf{z}) = c + \log\sum_{j=1}^n e^{z_j - c}$ demuestra que $\mathrm{lse}(\mathbf{z})$ es una envolvente superior suave del máximo exacto:

<!--en:8266eafe-->
- **Demostración:** Como cada $e^{z_j - c} \in (0, 1]$ y el término que alcanza el máximo vale $1$, la suma pertenece a $[1, n]$ y su logaritmo a $[0, \log n]$.

<!--en:6b5b663a-->
- **Gradiente y entropía cruzada:** $\nabla\mathrm{lse}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z})$, y para $n = 2$ con $\mathbf{z} = (0, t)$, $\mathrm{lse}(0, t) = \log(1 + e^t)$ es la activación **softplus** (a una distancia máxima de $\log 2 \approx 0.693$ de $\mathrm{ReLU}(t) = \max(0, t)$).

<!--en:c942f1e2-->
::: {.slide title="Agrupación de log-softmax para evitar pérdidas por redondeo"}

<!--en:72b516e2-3-->
[Softmax estable]{.kicker}

<!--en:53a24fa2-->
Para calcular las log-probabilidades $\log\mathrm{softmax}(\mathbf{z})_i$ sin subdesbordamiento en probabilidades pequeñas, comparar dos fórmulas algebraicamente idénticas con $c = \max_j z_j$ y $s = \log\sum_{j=1}^n e^{z_j - c} \in [0, \log n]$:

<!--en:76a28ee6-->
- **¿Dónde perdió precisión $z_i - \mathrm{lse}(\mathbf{z})$?** Cerca de $c = 1002$, los puntos de la cuadrícula en `fp32` están separados por $2^{-14} \approx 6.1 \times 10^{-5}$. Formar $c + s = 1002.4076$ redondea $s$ a la cuadrícula gruesa de $1002$ y pierde $1.32 \times 10^{-5}$ antes de restar $z_i$.

<!--en:a5a110bf-->
::: {.slide title="Entropía cruzada a partir de logits frente al subdesbordamiento de probabilidades" only="pytorch"}

<!--en:72b516e2-4-->
[Softmax estable]{.kicker}

<!--en:9e4dbcaf-->
La pérdida de entropía cruzada para la clase verdadera $y$ es $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Con $\mathbf{z} = (0, t)$ y etiqueta verdadera $y = 0$, la pérdida exacta es $\log(1 + e^t) \approx t$. Si se calculan primero las probabilidades con `softmax`, $p_0 \approx e^{-t}$ sufre subdesbordamiento hacia los subnormales por encima de $t = 87.3$ y llega a $0$ en $t = 104$:

<!--en:a3b4d8de-->
En $t = 103$, PyTorch redondea $e^{-103} \approx 1.32 \times 2^{-149}$ al menor subnormal de `fp32`, $2^{-149}$ (con solo 1 bit), y devuelve $149\log 2 = 103.2789$. En $t = 104$, $p_0 = 0$ y $-\log p_0 = \infty$, mientras que `F.cross_entropy` sobre los logits es exacta.

<!--en:559bdcd6-->
::: {.slide title="Entropía cruzada a partir de logits frente al subdesbordamiento de probabilidades" only="mxnet"}

<!--en:72b516e2-5-->
[Softmax estable]{.kicker}

<!--en:26d1b3ac-->
La pérdida de entropía cruzada para la clase verdadera $y$ es $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Con $\mathbf{z} = (0, t)$ y etiqueta verdadera $y = 0$, la pérdida exacta es $\log(1 + e^t) \approx t$. Si se calculan primero las probabilidades con `softmax`, $p_0 \approx e^{-t}$ sufre subdesbordamiento por debajo del límite normal de `fp32` para $t > 87.3$:

<!--en:771d0a75-->
Como MXNet fuerza a $0$ las exponenciales subnormales, la probabilidad intermedia $p_0$ se anula y $-\log p_0$ se dispara a `inf` ya en $t = 103$, mientras que `-npx.log_softmax(logits)` sigue siendo exacta.

<!--en:dae12fc6-->
::: {.slide title="Entropía cruzada a partir de logits frente al subdesbordamiento de probabilidades" only="tensorflow"}

<!--en:72b516e2-6-->
[Softmax estable]{.kicker}

<!--en:0c523279-->
La pérdida de entropía cruzada para la clase verdadera $y$ es $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Con $\mathbf{z} = (0, t)$ y etiqueta verdadera $y = 0$, la pérdida exacta es $\log(1 + e^t) \approx t$. Comparar la entropía cruzada directa a partir de logits con la calculada mediante probabilidades:

<!--en:3a58adf3-->
TensorFlow fuerza a $0$ las probabilidades subnormales (`inf` en $t = 103$). Peor aún, Keras con `from_logits=False` recorta las probabilidades a $10^{-7}$ y congela la pérdida en $-\log 10^{-7} = 16.1181$, con **gradiente nulo** para todo $t > 16$.

<!--en:31cbe8e9-->
::: {.slide title="Entropía cruzada a partir de logits frente al subdesbordamiento de probabilidades" only="jax"}

<!--en:72b516e2-7-->
[Softmax estable]{.kicker}

<!--en:04b69c67-->
La pérdida de entropía cruzada para la clase verdadera $y$ es $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$. Con $\mathbf{z} = (0, t)$ y etiqueta verdadera $y = 0$, la pérdida exacta es $\log(1 + e^t) \approx t$. Si se calculan primero las probabilidades con `softmax`, $p_0 \approx e^{-t}$ sufre subdesbordamiento por debajo del intervalo normal de `fp32` para $t > 87.3$:

<!--en:02fedcd4-->
Como XLA fuerza a cero los valores subnormales de punto flotante, `jax.nn.softmax` devuelve $p_0 = 0$ y $-\log p_0 = \infty$ ya en $t = 103$, mientras que `optax.softmax_cross_entropy_with_integer_labels` sobre logits sin normalizar es exacta.

<!--en:6a8cbd16-->
::: {.slide title="Número de condición relativo de una función matemática"}

<!--en:551086e2-->
[Cancelación catastrófica]{.kicker}

<!--en:75debe66-->
Para distinguir un mal algoritmo de un problema matemático intrínsecamente sensible, el **número de condición relativo** $\kappa_f(x)$ mide el factor por el cual una pequeña perturbación relativa $\delta$ en la entrada se amplifica en la salida relativa $\frac{f(x(1+\delta)) - f(x)}{f(x)} \approx \frac{x f'(x)}{f(x)}\delta$:

<!--en:034a9f70-->
| Problema matemático $f$ | Número de condición relativo $\kappa_f$ | Régimen sensible |

<!--en:e87ef20d-->
| **Resta** $a - b$ | $(|a| + |b|) / |a - b|$ | Mal condicionado cuando $a \approx b$ (**cancelación catastrófica**) |

<!--en:df57ba83-->
| **Logaritmo desplazado** $\log(1 + x)$ | $\left|\frac{x}{(1+x)\log(1+x)}\right|$ | Bien condicionado cerca de $x = 0$ ($\kappa_f \to 1$ cuando $x \to 0$) |

<!--en:03deb5c8-->
| **Exponencial** $e^x$ | $|x|$ | Mal condicionado para $|x|$ grande (error absoluto en $x$ $\to$ error relativo) |

<!--en:a593e7e3-->
| **Varianza muestral** (media $m$, desv. est. $s$) | $\le 2(1 + |m|/s)$ | Pierde $\approx \log_{10}(|m|/s)$ dígitos cuando $s \ll |m|$ |

<!--en:c95c1374-->
::: {.slide title="Separación entre un algoritmo inestable y un problema difícil"}

<!--en:551086e2-2-->
[Cancelación catastrófica]{.kicker}

<!--en:0dca5efc-->
- **Problema bien condicionado:** $f(x) = \log(1 + x)$ cerca de $x = 0$ tiene $\kappa_f(x) = \left|\frac{x}{(1+x)\log(1+x)}\right| \to 1$.

<!--en:858d0631-->
- **Desvío intermedio inestable:** Evaluar `log(1.0 + x)` en $x = 10^{-8}$ en `fp32` redondea $y = \mathrm{fl}(1 + 10^{-8}) = 1.0$, y $\log(y)$ cerca de $y = 1$ tiene $\kappa_{\log}(y) = 1/|\log y| = 10^8$, lo que amplifica el error de redondeo de $10^{-8}$ hasta un error del $100\%$.

<!--en:6505bb90-->
- **Serie directa (`log1p`):** Evalúa $x - x^2/2 + \cdots$ directamente con toda la precisión de máquina.

<!--en:0baf3579-->
::: {.slide title="Lema de Sterbenz y cancelación en entradas almacenadas"}

<!--en:551086e2-3-->
[Cancelación catastrófica]{.kicker}

<!--en:b0609ddc-->
Restar dos números en `fp32` casi iguales, $a = 1.0002344$ y $b = 1.0002341$ (diferencia exacta $3.0 \times 10^{-7}$), devuelve $2.384 \times 10^{-7}$, un error del $20\%$:

<!--en:bec4deb2-->
- **Lema de Sterbenz (1974):** Siempre que dos números de punto flotante satisfacen $b/2 \le a \le 2b$, su diferencia $a - b$ es *exactamente representable* sin error de redondeo.

<!--en:a7388e42-->
- **Por qué el resultado sigue fallando en un $20\%$:** La resta en sí no cometió ningún error; solo canceló los bits iniciales comunes y dejó al descubierto los errores de redondeo previos al almacenar $a$ y $b$ en la cuadrícula de $2^{-23} \approx 1.19 \times 10^{-7}$.

<!--en:90492529-->
::: {.slide title="Truncamiento frente a cancelación en diferencias finitas" layout="tall-output"}

<!--en:551086e2-4-->
[Cancelación catastrófica]{.kicker}

<!--en:059b19c9-->
En las comprobaciones numéricas de gradientes mediante la diferencia hacia adelante $\frac{f(x + h) - f(x)}{h}$, no se puede eliminar algebraicamente la resta de números casi iguales:

<!--en:5c938723-->
- **Paso óptimo $h^\star = 2\sqrt{\frac{u|f(x)|}{|f''(x)|}}$:** Minimizar la suma produce un error mínimo $\approx 2\sqrt{u|f(x)f''(x)|} \propto \sqrt{u}$ y conserva solo **la mitad de los dígitos** del formato ($\sim 8$ dígitos en $h^\star \approx 10^{-8}$ en `fp64`, frente a $\sim 3.5$ dígitos en $h^\star \approx 5 \times 10^{-4}$ en `fp32`).

<!--en:d8b0ba63-->
::: {.slide title="Por qué la varianza ingenua en una pasada eleva al cuadrado el condicionamiento"}

<!--en:551086e2-5-->
[Cancelación catastrófica]{.kicker}

<!--en:5d8a02c6-->
Las capas de normalización y los pipelines de datos calculan continuamente varianzas muestrales $s^2 = \frac{1}{N}\sum_{i=1}^N (x_i - m)^2$. Cuando la dispersión $s$ es pequeña frente a la media $|m|$, comparar la sensibilidad intrínseca del problema con la fórmula de manual en una pasada:

<!--en:7e1f2f73-->
- **Número de condición del problema de la varianza:** Perturbar cada entrada $x_i \mapsto x_i(1 + \delta_i)$ con $|\delta_i| \le u$ cambia la varianza en $\frac{2}{N}\sum_i (x_i - m)x_i\delta_i$, lo que da un número de condición relativo $\kappa_{\mathrm{var}} \le 2(1 + |m|/s) \approx 2|m|/s$. Para $m = 10^9, s = 1$ en `fp64` ($u \approx 1.1 \times 10^{-16}$), el problema permite $\approx 7$ dígitos exactos ($\kappa_{\mathrm{var}} u \approx 2 \times 10^{-7}$).

<!--en:ec042b93-->
- **Cancelación catastrófica en $\frac{1}{N}\sum x_i^2 - m^2$:** Ambos términos tienen magnitud $\approx m^2 = 10^{18}$ mientras su diferencia es $s^2 = 1$, por lo que el número de condición de la resta es $\frac{2m^2}{s^2} = 2 \times 10^{18} > 1/u$; esto **eleva al cuadrado el número de condición** y destruye todos los dígitos.

<!--en:91d77491-->
::: {.slide title="Recurrencia estable de Welford para la varianza en una pasada"}

<!--en:551086e2-6-->
[Cancelación catastrófica]{.kicker}

<!--en:125ddb9f-->
El **algoritmo de Welford (1962)** actualiza la media acumulada $m_k$ y la suma centrada de cuadrados $M_k = \sum_{i=1}^k(x_i - m_k)^2$ en una sola pasada en flujo continuo:

<!--en:a2c70e62-->
- **Sin cancelación:** Cada incremento $d_k(x_k - m_k)$ es una desviación centrada de escala $s^2 = O(1)$ en lugar de $m^2 = 10^{18}$ y alcanza el error óptimo $O(u|m|/s)$.

<!--en:7488d29d-->
::: {.slide title="Varianza ingenua frente a Welford con media 10⁹"}

<!--en:551086e2-7-->
[Cancelación catastrófica]{.kicker}

<!--en:e8c2d166-->
En $N = 10^5$ muestras en `fp64` extraídas de $\mathcal{N}(10^9, 1)$, comparar la fórmula ingenua en una pasada $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$, la recurrencia de Welford en una pasada y la referencia en dos pasadas:

<!--en:89ba5b2a-->
- Como $10^{18} \in [2^{59}, 2^{60})$, los números adyacentes en `fp64` están separados por $2^{59-52} = 128$, de modo que la fórmula ingenua solo puede devolver múltiplos enteros de $128$ (a menudo $0$ o negativos), mientras que Welford coincide con la referencia en dos pasadas en $7+$ dígitos.

<!--en:0fc65029-->
::: {.slide title="Orden de suma: izquierda a derecha frente a árboles por pares"}

<!--en:c9e670ba-->
[Estabilidad de la suma]{.kicker}

<!--en:78f4d6b4-->
En punto flotante la suma no es asociativa: al sumar $n$ números, el árbol de acumulación determina por cuántos redondeos pasa cada término:

<!--en:14671154-->
- **Por qué la suma de izquierda a derecha sufre una deriva de $+8.8\%$ en $10^7$ copias de $0.1$:** Cuando la suma acumulada en `fp32` supera $2^{19} = 524{,}288$, el espaciado de la cuadrícula es $1/16 = 0.0625$, por lo que cada $+0.1$ se redondea al alza a dos pasos de cuadrícula ($+0.125$). La suma por pares mantiene sumas parciales de igual escala y reduce la cota de error en un factor $O(n / \log_2 n)$.

<!--en:1edcf4ae-->
::: {.slide title="Condicionamiento geométrico de sistemas lineales"}

<!--en:3243a144-->
[Condicionamiento de matrices]{.kicker}

<!--en:c2e6d914-->
Sea un sistema lineal $\mathbf{A}\mathbf{x} = \mathbf{b}$ donde las dos ecuaciones $x_1 + x_2 = 2$ y $x_1 + 1.0001\,x_2 = 2.0001$ representan dos rectas casi paralelas que se cortan en $\mathbf{x} = (1, 1)$:

<!--en:46f1c087-->
- **Sensibilidad extrema:** Perturbar $b_2$ en $+10^{-4}$ (un cambio relativo de $3.5 \times 10^{-5}$ en los datos) desplaza la intersección a $\hat{\mathbf{x}} = (0, 2)$, un **error hacia adelante del $100\%$**.

<!--en:1e8ee805-->
- **Error hacia adelante frente a error hacia atrás:** Para el sistema original, $\hat{\mathbf{x}} = (0, 2)$ tiene un **error hacia adelante** del $100\%$, pero su **error hacia atrás** (la menor perturbación relativa de los datos para la cual $\hat{\mathbf{x}}$ es exacta) es de solo $3.5 \times 10^{-5}$.

<!--en:8c973a5d-->
::: {.slide title="Error hacia atrás, residuos y estabilidad hacia atrás"}

<!--en:3243a144-2-->
[Condicionamiento de matrices]{.kicker}

<!--en:0cf9bcf7-->
Un algoritmo para $\mathbf{A}\mathbf{x} = \mathbf{b}$ es **estable hacia atrás** si su solución calculada $\hat{\mathbf{x}}$ es la solución exacta de un sistema cercano $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ con error relativo hacia atrás $\omega = \|\Delta\mathbf{A}\|_2 / \|\mathbf{A}\|_2 = O(u)$:

<!--en:b0e85cb9-->
- **Fórmula exacta del error hacia atrás a partir del residuo $\mathbf{r} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}}$:**
  - Toda perturbación que satisfaga $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ debe cumplir $\Delta\mathbf{A}\hat{\mathbf{x}} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} = \mathbf{r}$, por lo que $\|\mathbf{r}\|_2 \le \|\Delta\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2$.
  - La perturbación de rango uno $\Delta\mathbf{A}^\star = \frac{\mathbf{r}\hat{\mathbf{x}}^\top}{\|\hat{\mathbf{x}}\|_2^2}$ alcanza la igualdad con norma espectral $\|\Delta\mathbf{A}^\star\|_2 = \frac{\|\mathbf{r}\|_2}{\|\hat{\mathbf{x}}\|_2}$, lo que da el error relativo hacia atrás exacto:
    $$\omega = \min_{(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}} \frac{\|\Delta\mathbf{A}\|_2}{\|\mathbf{A}\|_2} = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2}$$

<!--en:95e29308-->
- **Certificado de calidad del solucionador:** Un residuo relativo pequeño $\omega \approx u$ demuestra que el solucionador cumplió su cometido con precisión de máquina, por grande que resulte el error hacia adelante.

<!--en:5f2e81ea-->
::: {.slide title="Cota del error hacia adelante y regla de los dígitos perdidos"}

<!--en:3243a144-3-->
[Condicionamiento de matrices]{.kicker}

<!--en:05b09151-->
Con error relativo hacia atrás $\omega = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\|\hat{\mathbf{x}}\|_2}$ y $\kappa(\mathbf{A}) = \sigma_1/\sigma_d$:

<!--en:91de36b3-->
- **Regla práctica de los dígitos perdidos:** Para cualquier solucionador estable hacia atrás ($\omega \approx u$), $\hat{\mathbf{x}}$ conserva aproximadamente $\log_{10}(1/u) - \log_{10}\kappa(\mathbf{A})$ dígitos decimales exactos.

<!--en:2f446046-->
::: {.slide title="Exculpación del algoritmo en la matriz de Hilbert"}

<!--en:3243a144-4-->
[Condicionamiento de matrices]{.kicker}

<!--en:0c43be50-->
La matriz de Hilbert $H_{ij} = \frac{1}{i + j - 1}$ tiene un $\kappa(\mathbf{H})$ que crece como $O\big((1 + \sqrt{2})^{4n}/\sqrt{n}\big)$. Resolver $\mathbf{H}\mathbf{x} = \mathbf{b}$ ($\mathbf{b} = \mathbf{H}\mathbf{1}$, solución verdadera $\mathbf{1}$) en `fp64` frente a aritmética racional exacta (`Fraction`) revela dónde se pierden realmente los dígitos:

<!--en:2f88cc97-->
- En $n = 12$ ($\kappa \approx 1.7 \times 10^{16}$), `np.linalg.solve` tiene un error hacia atrás $\omega \approx 10^{-16}$, y una resolución racional *exacta* del sistema `fp64` almacenado sigue desviándose de $\mathbf{1}$ en un $14\%$, del mismo orden que el error hacia adelante del $30\%$: los dígitos ya se habían perdido al redondear $\mathbf{b} = \mathbf{H}\mathbf{1}$ a `fp64`.

<!--en:a3b5fe35-->
::: {.slide title="Por qué las ecuaciones normales elevan al cuadrado κ(A)"}

<!--en:db5e899a-->
[Condicionamiento en mínimos cuadrados]{.kicker}

<!--en:8f0b087a-->
Para resolver mínimos cuadrados lineales $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ ($\mathbf{A} \in \mathbb{R}^{n \times d}$ de rango columna completo), formar las ecuaciones normales $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ eleva al cuadrado los valores singulares $\sigma_i(\mathbf{A}^\top\mathbf{A}) = \sigma_i(\mathbf{A})^2$ y **eleva al cuadrado el número de condición**:

<!--en:294e5b76-->
- Con $\kappa(\mathbf{A}) = 10^6$ en `fp64`, resolver $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ tiene $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$ y conserva solo $\sim 5$ dígitos, mientras que SVD/QR (`np.linalg.lstsq`) trabaja directamente sobre $\mathbf{A}$ y conserva $\sim 11$-$12$ dígitos.

<!--en:11551a76-->
::: {.slide title="La regularización ridge eleva el suelo del espectro"}

<!--en:55a5d972-->
[Regularización y condicionamiento]{.kicker}

<!--en:a4d05eeb-->
Cuando el propio $\kappa(\mathbf{A})$ es enorme, ningún algoritmo de resolución evita la amplificación del ruido en los datos; hay que regularizar el problema. Añadir $\tfrac{\lambda}{2}\|\mathbf{w}\|_2^2$ desplaza hacia arriba cada valor propio de $\mathbf{A}^\top\mathbf{A}$ en $\lambda > 0$:

<!--en:254ef1e2-->
- **Factores de filtro de la SVD:** Con $\mathbf{w}_0 = \mathbf{A}^+\mathbf{b}$,
  $$\mathbf{w}_\lambda = \sum_{i=1}^d \frac{\sigma_i^2}{\sigma_i^2 + \lambda}\,(\mathbf{v}_i^\top\mathbf{w}_0)\,\mathbf{v}_i$$
  La regularización ridge amortigua las direcciones ruidosas ($\sigma_i^2 \ll \lambda$) y preserva las direcciones fuertes ($\sigma_i^2 \gg \lambda$).

<!--en:8880a73f-->
::: {.slide title="Cómo la regularización ridge acelera también el descenso de gradiente"}

<!--en:55a5d972-2-->
[Regularización y condicionamiento]{.kicker}

<!--en:52db86eb-->
El número de condición $\kappa(\lambda) = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ gobierna *tanto* la sensibilidad numérica de la resolución lineal como el recuento de iteraciones $k \le \big\lceil\frac{\kappa(\lambda)}{2}\log\frac{1}{\mathrm{tol}}\big\rceil$ del descenso de gradiente con $\eta^\star = \frac{2}{L + \mu}$:

<!--en:74d63f4c-->
- En el ejemplo de referencia del capítulo $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ con minimizador verdadero sin regularizar $\mathbf{w}_0 = (1, 1)$, fijar $\lambda = 100$ reduce $\kappa$ de $1000$ a $10.9$ y baja los pasos de GD de $6{,}908$ a $76$, al costo en sesgo de encoger la coordenada plana por el factor de filtro $\frac{1}{1 + 100} \approx 0.0099$.

<!--en:3b09d6e8-->
::: {.slide title="Escala log-log del número de condición y los pasos de GD"}

<!--en:55a5d972-3-->
[Regularización y condicionamiento]{.kicker}

<!--en:3f15247e-->
Un barrido de $\lambda$ desde $10^{-2}$ hasta $10^3$ en $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ muestra que el recuento de iteraciones de GD para alcanzar un error relativo de $10^{-6}$ sigue a $\kappa(\lambda) = \frac{1000 + \lambda}{1 + \lambda}$ a lo largo de tres órdenes de magnitud:

<!--en:2144e451-->
- Las dos curvas se mantienen paralelas en ejes log-log, separadas por el factor constante $\tfrac12\ln(10^6) \approx 6.9$ pasos por unidad de $\kappa$.

<!--en:c7bfaa81-->
::: {.slide title="Repaso de conceptos: precisión, cancelación y κ"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:0a026afb-->
Comprobar la comprensión de la aritmética de punto flotante, la cancelación y el condicionamiento:

<!--en:a6d48ecb-->
1. Un parámetro vale $w = 1.0$ y el descenso de gradiente aplica una actualización $\eta g = 10^{-3}$. ¿Cambia el parámetro almacenado en `bfloat16` ($p = 7$)? ¿Y en `fp16` ($p = 10$)?

<!--en:7ecff7c9-->
2. En `fp64` ($u \approx 1.1 \times 10^{-16}$), ¿por qué falla por completo la fórmula de varianza en una sola pasada $\frac{1}{N}\sum x_i^2 - m^2$ para datos con media $m = 10^9$ y desviación estándar $s = 1$, mientras que el algoritmo de Welford en una sola pasada conserva $\sim 7$ dígitos?

<!--en:4fc68537-->
3. Si una matriz de diseño $\mathbf{A}$ tiene número de condición $\kappa(\mathbf{A}) = 10^6$ y residuo nulo, ¿cuántos dígitos decimales correctos aproximadamente conservan las ecuaciones normales $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ frente a QR/SVD en `fp64` ($\sim 16$ dígitos)?

<!--en:334b7de8-->
**Respuestas:** **(1) `bfloat16`: No.** Disminuir desde $w = 1$ requiere $|\eta g| > 2^{-p-2} = 2^{-9} \approx 0.00195 > 10^{-3}$, así que $\mathrm{fl}(1 - 10^{-3}) = 1$. **`fp16`: Sí.** Su umbral por debajo de $1$ es $2^{-12} \approx 2.44 \times 10^{-4} < 10^{-3}$, por lo que avanza hasta $0.99902$. **(2)** El problema de la varianza tiene $\kappa_{\mathrm{var}} \approx 2|m|/s = 2 \times 10^9$, lo que hace perder $9$ de los $16$ dígitos de `fp64` (Welford conserva $\sim 7$ dígitos). La fórmula ingenua resta dos números de tamaño $m^2 = 10^{18}$ y eleva al cuadrado el factor de condición hasta $2m^2/s^2 = 2 \times 10^{18} > 1/u$ (espaciado de cuadrícula $128$). **(3) Las ecuaciones normales** elevan $\kappa$ al cuadrado hasta $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$ y conservan aprox. $16 - 12 = \mathbf{4\text{ digits}}$. **QR/SVD** trabaja directamente sobre $\mathbf{A}$ ($\kappa = 10^6$) y conserva aprox. $16 - 6 = \mathbf{10\text{ digits}}$.

<!--en:8090bf9d-->
::: {.slide title="Resumen: estabilidad numérica y condicionamiento"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:556b738b-->
| Fenómeno / Tarea | Vía ingenua / inestable | Modo de fallo numérico | Algoritmo estable / Solución |

<!--en:8a100c9b-->
| **Actualizaciones en baja precisión** | Actualización directa de pesos en `bf16`/`fp16` | $\mathrm{fl}(w - \eta g) = w$ cuando $|\eta g| < u\,2^e$ | Pesos principales en `fp32` + escalado de la pérdida / redondeo estocástico |

<!--en:099e2547-->
| **Softmax y log-sum-exp** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ y $\log\sum_j e^{z_j}$ | $e^{z_i} \to \infty$ (`NaN`) para $z_i > 88.7$ (`fp32`) | Desplazamiento por el máximo $c = \max_j z_j$: $\mathrm{lse}(\mathbf{z}) = c + \log\sum_j e^{z_j - c}$ |

<!--en:b76a3998-->
| **Pérdida de entropía cruzada** | $-\log(\mathrm{softmax}(\mathbf{z})_y)$ | $p_y \to 0 \implies -\log p_y = \infty$ | Pérdida fusionada desde logits $(c - z_y) + \log\sum_j e^{z_j - c}$ |

<!--en:ef615e2b-->
| **Cerca de cero y varianza** | $\log(1 + x)$ y $\frac{1}{N}\sum x_i^2 - m^2$ | Cancelación catastrófica ($\kappa \to \kappa^2$) | `log1p(x)` y recurrencia centrada de Welford $M_k = M_{k-1} + d_k(x_k - m_k)$ |

<!--en:9b6958c0-->
| **Sumas de arrays grandes** | Bucle de izquierda a derecha $\sum_{i=1}^n x_i$ | El error crece linealmente: $(n-1)u\sum |x_i|$ | Suma en árbol por pares ($u\log_2 n\sum|x_i|$) o compensación de Kahan |

<!--en:8e5ede0c-->
| **Mínimos cuadrados y ridge** | Ecuaciones normales $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ | Eleva al cuadrado el número de condición $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ | QR/SVD (`lstsq`) + amortiguamiento ridge $\kappa = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ |
