<!--en:db139de8-->
# Score matching y modelos de difusión

<!--en:9cebfb25-->
Ya sabemos cómo transformar ruido gaussiano en datos: basta con integrar la
SDE inversa en el tiempo o la ODE de flujo de probabilidad. Ambas exigen una
sola cosa a cambio: el score $\nabla\log p_t$ de los datos con ruido en cada
punto que recorren. Para la mezcla bimodal de la sección anterior disponíamos
de una fórmula. Las imágenes, en cambio, llegan como muestras sin fórmula. Aquí
las muestras son 4096 realizaciones aleatorias de esa mezcla, que hacen las
veces de un conjunto de entrenamiento de imágenes. Debemos aprender un campo
que no podemos evaluar ni siquiera en un solo punto.

<!--en:fe14b46a-->
Ajustar una densidad por máxima verosimilitud y derivarla no sirve, porque una
densidad flexible, definida como la exponencial de la salida de una red, exige
una constante de normalización que es una integral sobre todo el espacio. Aapo
Hyvärinen observó en 2005 que el score no necesita constante de normalización y
que una integración por partes elimina el score desconocido de los datos de la
función objetivo :cite:`Hyvarinen.2005`. Pascal Vincent advirtió algo aún más
sencillo :cite:`Vincent.2011`: el score de los datos con ruido es el promedio,
sobre los puntos limpios que pudieron producir un punto ruidoso, de la
dirección de regreso hacia el punto limpio. Esa dirección se conoce para cada
par de entrenamiento, de modo que los mínimos cuadrados ordinarios aprenden el
score únicamente a partir de muestras.

<!--en:70b63969-->
Los modelos de difusión se entrenan de este modo: su pérdida estándar,
«predecir el ruido añadido», es precisamente esta regresión con una ponderación
particular. Sus dos muestreadores más conocidos, DDPM y DDIM, tampoco
introducen ecuaciones nuevas, pues cada uno discretiza una que ya conocemos. Una
distribución gaussiana unidimensional convierte cada afirmación en un número
que podemos comprobar a mano antes de ponerlo a prueba en la mezcla.

<!--en:685ac24e-->
En esta sección no entrenamos ninguna red. Aprendemos el score en un solo nivel
de ruido mediante mínimos cuadrados, con un modelo lo bastante pequeño como
para resolverlo de forma exacta. A continuación analizamos los muestreadores
sobre el score exacto de la mezcla, de manera que cada error medido sea propio
del muestreador: primero en un único nivel de ruido, lo cual resulta
insuficiente, y después en todos los niveles a la vez. Una sola vez, cerca del
final, ejecutamos un muestreador sobre scores ajustados por mínimos cuadrados
en cada nivel. Las redes y sus errores corresponden al :numref:`chap_diffusion`,
que se apoya en tres resultados de aquí: el teorema de Vincent, la
identificación de DDPM con la SDE de preservación de varianza de la
:numref:`sec_mdl-sdes` y la de DDIM con el método de Euler. La demostración de
la identidad de Hyvärinen y la subsección sobre el guiado se pueden omitir en
una primera lectura.

<!--en:10879995-->
## Aprendizaje del score

<!--en:dfd823bd-->
Buscamos un campo vectorial $\mathbf{s}_{\boldsymbol{\theta}}$, en la práctica
una red con $d$ entradas y $d$ salidas, que aproxime el score de los datos,
disponiendo únicamente de muestras. La primera tarea consiste en construir una
función objetivo que compare el modelo con el campo verdadero y que se pueda
evaluar a partir de muestras.

<!--en:b73880d9-->
### Una función objetivo sin constante de normalización

<!--en:401c0cfd-->
La forma más flexible de definir una densidad con una red neuronal es mediante
una energía: un *modelo basado en energía* es
$p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$,
con una red $E_{\boldsymbol{\theta}}$ y la constante de normalización
$Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$
:cite:`LeCun.Chopra.Hadsell.ea.2006`. La máxima verosimilitud necesita
$\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$, una integral de
dimensión $d$ que cambia en cada actualización de $\boldsymbol{\theta}$. El
score respecto a $\mathbf{x}$ no la ve: $Z_{\boldsymbol{\theta}}$ es constante
en $\mathbf{x}$, de modo que
$\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$.

<!--en:f0c1265e-->
Por tanto, comparamos campos en lugar de densidades. Si $\nabla\log p$ es el
score de los datos, la función objetivo de **score matching explícito** es la
distancia cuadrática media entre ambos campos, ponderada según dónde se sitúan
los datos:

<!--en:04c6cab0-->
Esta función objetivo se anula exactamente cuando el campo del modelo coincide
con el score de los datos en toda región donde los datos tienen masa. Cuando
$\mathbf{s}_{\boldsymbol{\theta}}$ es el score de una densidad $q$, se trata de
la divergencia de Fisher de la :numref:`sec_mdl-fisher-divergence`, donde
también se analiza qué puede y qué no puede detectar una divergencia así. Aquí
$\mathbf{s}_{\boldsymbol{\theta}}$ puede ser cualquier campo vectorial, ya que
una red con $d$ salidas no tiene por qué ser el gradiente de ninguna función.
La función objetivo ha eliminado la constante de normalización, pero aún
contiene $\nabla \log p$, precisamente el campo desconocido. La integración por
partes de Hyvärinen lo elimina.

<!--en:8cf629a0-->
**Proposición (identidad de Hyvärinen).** *Sea $p$ una densidad positiva suave
y $\mathbf{s}_{\boldsymbol{\theta}}$ un campo vectorial suave, con
$p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$
cuando $\|\mathbf{x}\| \to \infty$ y todas las esperanzas siguientes finitas.
Entonces*

<!--en:65751b4b-->
*donde $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$
es la divergencia y $C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ no depende de
$\boldsymbol{\theta}$.*

<!--en:cf5f4716-->
**Demostración.** Desarrollamos el cuadrado en la :eqref:`eq_mdl-esm-objective`.
El término $\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ es la constante $C$, el
término $\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ aparece sin
cambios en la :eqref:`eq_mdl-hyvarinen`, y solo queda transformar el término
cruzado. En una dimensión,

<!--en:e5c63501-->
y al integrar por partes con el término de frontera
$\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$ queda
$+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$.
Esta es la identidad de Stein
$\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$
de la :numref:`sec_mdl-stein-discrepancy`: la derivada ha pasado de la densidad
desconocida al modelo. En $d$ dimensiones, aplicamos el mismo paso a cada
coordenada $i$, con $s_i$ en lugar de $s_{\boldsymbol{\theta}}$ y $\partial_i p$
en lugar de $p'$, integrando primero respecto a $x_i$; el teorema de Fubini lo
permite bajo la integrabilidad supuesta. Al sumar sobre $i$, el término cruzado
se convierte en
$\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$.
$\blacksquare$

<!--en:72ae5495-->
Cada término del lado derecho de la :eqref:`eq_mdl-hyvarinen` es la esperanza
bajo $p$ de una expresión que podemos evaluar para un modelo dado; por eso un
promedio muestral la estima sin necesidad de $Z_{\boldsymbol{\theta}}$ ni de
$\nabla \log p$. El lado derecho recibe el nombre de **score matching implícito**.

<!--en:2ca6f65d-->
Una distribución gaussiana muestra que la identidad funciona. Sean los datos
$x \sim \mathcal{N}(0, v)$, cuyo score es $-x/v$, y tomemos el modelo de un
parámetro $s_w(x) = -x/w$. Entonces
$\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$, por lo que la función objetivo
implícita es $J(w) = v/(2w^2) - 1/w$. Su derivada $-v/w^3 + 1/w^2$ se anula en
$w = v$: la función objetivo nunca vio el score de los datos y aun así devuelve
la varianza. La constante también concuerda. En el mínimo $J(v) = -1/(2v)$ y
$C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$, de modo que la función objetivo
explícita vale $J(v) + C = 0$ en ese punto, como corresponde cuando el modelo
coincide con los datos.

<!--en:6d182166-->
En la práctica, la esperanza se sustituye por un promedio muestral.
Reemplacemos $v$ en $J$ por la media de $x^2$ en 10 000 realizaciones
aleatorias de $\mathcal{N}(0, 2)$ y minimicemos sobre una cuadrícula de $w$. El
minimizador es entonces esa media muestral, cuyo error estándar es
$v\sqrt{2/10^4} \approx 0.03$, de modo que deberíamos obtener $2$ más o menos
unas centésimas.

<!--en:cad539c3-->
Así ocurre. Los dos términos de la :eqref:`eq_mdl-hyvarinen` tiran en sentidos
opuestos, y el caso gaussiano muestra cómo lo hacen. El término de divergencia
$-1/w$ premia un campo que apunte hacia adentro en las muestras, un sumidero
donde están los datos, y lo premia más cuanto más pronunciado sea ese sumidero.
La norma al cuadrado $x^2/(2w^2)$ impide que el campo crezca sin límite. El
equilibrio se alcanza en la varianza verdadera.

<!--en:5c2dacbc-->
El score matching implícito tiene dos limitaciones. La demostración exige que
el término de frontera se anule; en datos sobre un intervalo acotado eso no
ocurre, y entonces la función objetivo implícita elige el campo equivocado. La
segunda limitación es el costo. La divergencia es la traza de la matriz
jacobiana,
$\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$.
Calcularla de forma exacta requiere una pasada en modo inverso por cada fila de
la matriz jacobiana, es decir, $d$ pasadas en total, y en imágenes $d$ es del
orden de millones. El estimador de Hutchinson
(:numref:`sec_mdl-continuous-normalizing-flows`) sustituye la traza por un
producto vector-jacobiana por cada dirección aleatoria, pero introduce
varianza. El denoising score matching evita la traza por completo.

<!--en:18db6ce8-->
### Denoising score matching

<!--en:79f92d90-->
Queremos una función objetivo sin la traza y necesitamos el score donde un
muestreador vaya a consultarlo, lo que incluye puntos cercanos a los datos pero
no sobre ellos. Ajustar el score de datos *con ruido* cumple ambos requisitos.
Perturbamos cada muestra con ruido gaussiano de escala $\sigma$:

<!--en:8659b431-->
La marginal con ruido
$p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$
es la densidad de datos suavizada por una gaussiana y se aproxima a $p$ cuando
$\sigma$ disminuye. Su score es tan desconocido como el de los datos. El score
de la distribución *condicional*, sin embargo, se obtiene directamente del
logaritmo de una densidad gaussiana:

<!--en:03b7c231-->
Este vector apunta desde la observación ruidosa de vuelta hacia la muestra
limpia que la originó, y lo conocemos para cada par que generamos. El
**denoising score matching** (DSM) lo utiliza como objetivo de regresión:

<!--en:dbdca5c0-->
La pérdida pide a la red predecir, a partir únicamente del punto ruidoso, la
dirección de regreso hacia un punto limpio que no puede ver. El valor objetivo
depende del punto limpio, mientras que el score buscado depende solo del punto
ruidoso. Los mínimos cuadrados conectan ambos porque ajustan la media
condicional del valor objetivo. El lema siguiente enuncia ese hecho; es
elemental, y tanto esta sección como la siguiente se apoyan en él (la siguiente
lo aplica a una velocidad).

<!--en:fa16efec-->
**Lema (regresión a la media condicional).** *Sea $(X, Y)$ un par con
distribución conjunta tal que $\mathbb{E}\|Y\|^2 < \infty$, y sea
$\mathbf{m}(X) = \mathbb{E}[Y \mid X]$. Entonces, para toda función medible
$\mathbf{v}$ con $\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$,*

<!--en:ce9cbddd-->
*El segundo término no depende de $\mathbf{v}$: minimizar una pérdida de
mínimos cuadrados frente al valor objetivo ruidoso $Y$ equivale a minimizarla
frente a la media condicional $\mathbf{m}(X)$, salvo una constante aditiva.*

<!--en:5886cf1f-->
**Demostración.** Insertamos $\pm\mathbf{m}(X)$ y desarrollamos el
cuadrado. El término cruzado es
$2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$.
Por la regla de la torre $\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$
(:numref:`sec_mdl-joint-distributions`), podemos promediar primero sobre $Y$
con $X$ fijo, y $\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ anula el
término cruzado. $\blacksquare$

<!--en:78250d33-->
**Proposición (teorema de Vincent).** *Sea $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$
un núcleo de ruido diferenciable en $\tilde{\mathbf{x}}$ para el que puedan
intercambiarse el gradiente y la integral sobre $\mathbf{x}$ (ambas propiedades
se cumplen para el núcleo gaussiano), y supongamos que el valor objetivo del
DSM y $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ tienen segundos
momentos finitos. Entonces*

<!--en:b4fc0540-->
*donde $C$ no depende de $\boldsymbol{\theta}$. El lado derecho es la función
objetivo explícita :eqref:`eq_mdl-esm-objective` para $p_\sigma$, por lo que el
denoising score matching y el score matching explícito sobre los datos con
ruido tienen los mismos minimizadores y los mismos gradientes.*

<!--en:14934b7c-->
**Demostración.** Aplicamos el lema con $X = \tilde{\mathbf{x}}$ e
$Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$.
Queda identificar la media condicional de $Y$, y esa identificación constituye
el contenido del teorema: *el score marginal es la media a posteriori de los
scores condicionales*. Al escribir la distribución a posteriori
$p(\mathbf{x} \mid \tilde{\mathbf{x}})$ mediante el teorema de Bayes e
intercambiar después el gradiente y la integral,

<!--en:54573144-->
La demostración no usó ninguna propiedad de la gaussiana aparte de la
diferenciabilidad, ni ninguna propiedad de la distribución de datos: para un
conjunto de entrenamiento finito, la integral es una suma y el teorema devuelve
el score del conjunto de entrenamiento suavizado. Esto tiene una consecuencia
contundente. Una red que alcanzara el mínimo en cada nivel de ruido y un
muestreador que siguiera su score sin error devolverían los puntos de
entrenamiento y nada más (el ejercicio
:exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` analiza el
límite $\sigma\to0$). Por consiguiente, un modelo que genera muestras nuevas se
lo debe a una regresión que no alcanza su mínimo, no a la función objetivo; la
:numref:`sec_diffusion-further-reading` resume lo que se sabe sobre cuándo
ocurre esto. Se elige ruido gaussiano porque su score condicional
:eqref:`eq_mdl-dsm-target` es el propio ruido escalado por $-1/\sigma$.
Predecir el score y predecir el ruido $\boldsymbol{\epsilon}$ son, por tanto,
la misma tarea, y una red $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ que
predice el ruido define el modelo de score
$\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$.
Esta forma de *predicción del ruido* es la que emplean los modelos de difusión.

<!--en:ada92ade-->
**Ejemplo: la distribución gaussiana.** Sean de nuevo los datos
$x \sim \mathcal{N}(0, v)$, con ruido de nivel $\sigma$. La marginal con ruido
es $p_\sigma = \mathcal{N}(0, v + \sigma^2)$, con score
$-\tilde x/(v + \sigma^2)$. El teorema de Bayes para dos gaussianas da la
distribución a posteriori del punto limpio,

<!--en:c8653e1f-->
una contracción (en inglés, shrinkage) del punto ruidoso hacia la media de los
datos, con una dispersión que no depende de $\tilde x$. Cada afirmación de
esta subsección se convierte en una fórmula. La media condicional del valor
objetivo $Y = (x - \tilde x)/\sigma^2$ es
$\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$,
es decir, el score marginal, tal como afirma el teorema de Vincent. El mejor
error cuadrático medio posible, correspondiente al segundo término de la
:eqref:`eq_mdl-regression-lemma`, es la varianza a posteriori del valor
objetivo,
$\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$.
Con $v = 1$ y $\sigma = 0.5$, la pérdida mínima debida al ruido es
$4 - 0.8 = 3.2$, y la media a posteriori del punto limpio es $0.8\,\tilde x$.
Una simulación de Monte Carlo con 100 000 pares comprueba ambos números.

<!--en:684af425-->
La mejor función de regresión tiene un error cuadrático medio de $3.2$ sobre
los valores objetivo, no de $0$, porque muchos puntos limpios explican un mismo
punto ruidoso y la regresión solo puede devolver su promedio. Aquí una pérdida
de $3.2$ representa un ajuste perfecto, y una pérdida nula es imposible. La
pendiente $0.80$ es el factor de contracción $v/(v+\sigma^2)$. Ninguna de las
dos observaciones es exclusiva de la distribución gaussiana.

<!--en:5d6882e7-->
La pendiente es un caso particular de la *fórmula de Tweedie*, que Robbins
publicó atribuyéndosela a Tweedie :cite:`Robbins.1956,Efron.2011`. Al
reordenar la identidad de Vincent
$\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$
se obtiene

<!--en:38b03cfb-->
El mejor eliminador de ruido (en inglés, denoiser) bajo el error cuadrático
desplaza el punto ruidoso un paso de tamaño $\sigma^2$ en la dirección del
score de los datos con ruido (:numref:`fig_mdl-dyn-tweedie`). En el caso
gaussiano resulta
$\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$, la pendiente que
acabamos de medir.

<!--en:6628d1c0-->
![Fórmula de Tweedie para la mezcla $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ con ruido de escala $\sigma = 0.5$. Una observación ruidosa $\tilde{x}$ se sitúa en el valle de baja densidad de la densidad con ruido $p_\sigma$. La distribución a posteriori del punto limpio es bimodal pero asimétrica, y el paso $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ cae sobre su media $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$, el eliminador de ruido óptimo.](../img/mdl-dyn-tweedie.svg)

<!--en:d81e5331-->
Esa pérdida mínima debida al ruido también es general. En el óptimo, el error
cuadrático medio $2J_{\mathrm{DSM}}$ coincide con
$\mathbb{E}\|Y - \mathbf{m}(X)\|^2$, que es la varianza a posteriori promedio
del valor objetivo y el *riesgo de Bayes* de la regresión. Para calcularlo,
aplicamos el lema :eqref:`eq_mdl-regression-lemma` al campo
$\mathbf{v} = \mathbf{0}$, lo que da
$\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$.
El valor objetivo $Y = -\boldsymbol{\epsilon}/\sigma$ cumple
$\mathbb{E}\|Y\|^2 = d/\sigma^2$ en $d$ dimensiones, y su media condicional es
el score, de modo que

<!--en:999664a0-->
Para la distribución gaussiana vuelve a resultar
$\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$. Una pérdida observada incluye
además el error propio del ajuste, por lo que debe compararse con ese mínimo y
no con cero.

<!--en:1cb8de53-->
Ese mínimo también explica qué falla cuando el nivel de ruido es muy pequeño.
Para datos con una densidad suave, crece como $d/\sigma^2$ cuando
$\sigma \to 0$. El valor objetivo $-\boldsymbol{\epsilon}/\sigma$ se vuelve
grande, mientras que el score hacia el que promedia mantiene una media de los
cuadrados finita. Por eso un único nivel de ruido pequeño produce una regresión
mal condicionada, cuyos valores objetivo son casi todo ruido.

<!--en:69becc2c-->
La fórmula de Tweedie indica adónde envía un punto ruidoso el mejor eliminador
de ruido. Derivarla una vez más muestra con qué rapidez varía esa respuesta con
el punto ruidoso, y esto acota cuán bruscamente puede curvarse una densidad con
ruido. Solo necesitaremos esta cota una vez, en la última subsección, cuando
orientemos un muestreador hacia una clase, pero la demostración ocupa aquí unas
pocas líneas mientras tenemos delante la distribución a posteriori.

<!--en:42709db5-->
**Proposición (curvatura de una densidad con ruido).** *Para cualquier
distribución de datos y cualquier $\sigma > 0$,*

<!--en:586cf582-->
*de modo que ningún valor propio de $-\nabla^2 \log p_\sigma$ supera
$1/\sigma^2$.*

<!--en:17714a0d-->
**Demostración.** Por la fórmula de Tweedie :eqref:`eq_mdl-tweedie`,
$\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$,
así que basta con derivar la media a posteriori
$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$.
La distribución a posteriori depende de $\tilde{\mathbf{x}}$ a través del
teorema de Bayes, que da
$\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$.
Al derivar bajo el signo integral con $\nabla p = p\, \nabla \log p$, la matriz
jacobiana de la media a posteriori resulta ser

<!--en:f434c58a-->
Al restar la matriz jacobiana $\mathbf{I}$ de $\tilde{\mathbf{x}}$ y dividir por
$\sigma^2$ se obtiene la :eqref:`eq_mdl-noised-curvature`. Como toda covarianza es
semidefinida positiva, se sigue la cota. $\blacksquare$

<!--en:345fc9f6-->
Una densidad con ruido no puede curvarse más bruscamente que su propio ruido:
ninguno de sus picos es más estrecho que la gaussiana que la suavizó. Para
datos gaussianos, el lado derecho de la :eqref:`eq_mdl-noised-curvature` es
$-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$,
la curvatura de $\log \mathcal{N}(0, v + \sigma^2)$, como debe ser.

<!--en:e4407508-->
### Un score por mínimos cuadrados en una dimensión

<!--en:a1aa3900-->
La distribución gaussiana tiene un score lineal, que un modelo de un parámetro
puede representar. ¿Recuperan los mínimos cuadrados sobre pares ruidosos
también un score curvo? Los datos proceden de la mezcla de la sección anterior,
$p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$, con
ruido de escala $\sigma = 0.5$. Añadir ruido suma $\sigma^2$ a la varianza de
cada componente, de modo que $p_\sigma$ vuelve a ser una mezcla con varianza de
componente $0.25 + 0.25 = 0.5$. Como dedujimos en la
:numref:`sec_mdl-score-function`, una mezcla simétrica con medias $\pm\mu$ y
varianza común de componente $v$ tiene score $(\mu \tanh(\mu x/v) - x)/v$. Con
$\mu = 2$ y $v = 0.5$, la curva objetivo es

<!--en:048cd611-->
Cerca de cada moda se aproxima a $-(\tilde x \mp 2)/0.5$, el score lineal de
una sola componente. Entre ambas modas sube desde aproximadamente $-2.9$ en
$\tilde x = -0.45$ hasta $+2.9$ en $\tilde x = 0.45$, lo que empuja los puntos
fuera del valle.

<!--en:9499493c-->
El modelo no es una red, sino una combinación lineal de 17 características
fijas: dieciséis campanas gaussianas de anchura $0.6$ centradas en
$[-4.5, 4.5]$ más la identidad $x$. Lo elegimos porque ajustar la pérdida DSM
:eqref:`eq_mdl-dsm-loss` se reduce entonces a mínimos cuadrados ordinarios sobre
los pares $(\tilde x, -\epsilon/\sigma)$, que `np.linalg.lstsq` resuelve de
forma exacta; así, cualquier diferencia entre el ajuste y el score se debe al
error de muestreo, sin ningún optimizador al que culpar. Generar ruido no
cuesta nada, por lo que añadimos ruido cuatro veces a cada uno de los 4096
puntos limpios. Ajustamos el modelo sobre estos 16 384 pares, lo comparamos con
el score analítico y evaluamos ambos lejos de los datos, en $x = 8$. Los
errores cuadráticos medios impresos corresponden a $2J_{\mathrm{DSM}}$, la
magnitud que descompone el lema de regresión.

<!--en:11ca79b0-->
La gráfica muestra todo lo que ve la regresión: una nube de valores objetivo
$-\epsilon/\sigma$ que se extiende varias unidades en cada $\tilde x$. Por el
centro de la nube pasa su media condicional, el score de $p_\sigma$, y el
ajuste por mínimos cuadrados coincide con ella. Los resultados impresos siguen
el lema de regresión. La pérdida mínima poblacional debida al ruido
:eqref:`eq_mdl-dsm-floor`, aquí
$\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$ calculada
por cuadratura, es $2.11$, que corresponde a la dispersión cuadrática media
vertical de la nube alrededor de la curva. Tanto el ajuste como el score exacto
muestran un error cuadrático medio a menos de una décima de ese mínimo y
concuerdan entre sí hasta alrededor de una centésima. Ninguno tiene por qué
caer exactamente en $2.11$, ya que cada uno es un promedio sobre una sola
muestra de pares y ese promedio varía de una muestra a otra. Lo que separa el
ajuste del score es el *exceso de riesgo*, el primer término del lema: ronda
$0.01$, menos del uno por ciento de ese mínimo.

<!--en:7fab15e8-->
El último número muestra la limitación del método. Ningún par ruidoso cae más
allá de $|\tilde x| \approx 5$, de modo que en $x = 8$ el ajuste no es más que
la extrapolación de la base. El valor impreso puede quedar cerca del valor
exacto $-12$ o muy lejos de él, y un único ajuste no permite saber qué esperar.
Repitamos, pues, el experimento veinte veces, cada vez con datos nuevos y ruido
nuevo. Registramos el error cuadrático medio del score exacto, para ver cuánto
lo desplaza una muestra, y el ajuste en dos puntos: en $x = 1$, en el flanco
de la moda derecha, donde abundan los pares, y en $x = 8$, donde no hay ninguno.

<!--en:b3dc2877-->
En las veinte realizaciones aleatorias, el error cuadrático medio del score
exacto tiene una desviación estándar de $0.03$ a $0.05$. Una sola muestra de
pares determina, por tanto, ese mínimo con una precisión de unas pocas
centésimas y no más (el ejercicio
:exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` obtiene la misma
cifra a partir de una sola muestra). En $x = 1$, los veinte ajustes se
mantienen a menos de unas dos décimas del score exacto $+2.0$. En $x = 8$, se
dispersan a lo largo de decenas de unidades y adoptan ambos signos: en algunas
realizaciones el score ajustado es positivo y apunta en sentido contrario a los
datos. La regresión no tiene información sobre una región donde no vio ningún
par, pero devuelve un número allí igualmente. Los mínimos cuadrados solo
restringen el ajuste donde caen los pares, así que un muestreador que arranque
lejos de los datos encontrará allí un campo arbitrario.

<!--en:942f660d-->
## Muestreo con un score

<!--en:8428f227-->
Los muestreadores de la sección anterior necesitan el score en cada nivel de
ruido de un proceso directo. Si solo disponemos del score en un único nivel, o
del score exacto de la propia $p$, aún podemos extraer muestras mediante un
método que no necesita ningún proceso directo. Lleva el nombre de Paul
Langevin, quien en 1908 describió una partícula en un fluido mediante una
fuerza más impulsos aleatorios.

<!--en:9c98222f-->
### Dinámica de Langevin

<!--en:2f47ba16-->
Imaginemos una partícula que asciende por la log-densidad y recibe sacudidas
de ruido. La deriva la atrae hacia las zonas de alta densidad, mientras que el
ruido evita que colapse sobre una moda. La **dinámica de Langevin** es la SDE

<!--en:e3ebc585-->
cuya deriva es la mitad del score y cuyo ruido es un movimiento browniano
estándar $\mathbf{W}$. La afirmación es que $p$ es su distribución
estacionaria.

<!--en:057214b1-->
Para la gaussiana $p = \mathcal{N}(0, v)$, con score $-x/v$, ya sabemos que
esto se cumple. Entonces la :eqref:`eq_mdl-langevin` toma la forma
$dX = -\tfrac{X}{2v}\, dt + dW$, un proceso de Ornstein-Uhlenbeck. Un proceso
OU $dX = -\theta X\, dt + g\, dW$ tiene como distribución estacionaria
$\mathcal{N}(0, g^2/(2\theta))$ (:numref:`sec_mdl-ornstein-uhlenbeck`), y aquí
$\theta = 1/(2v)$ y $g = 1$ dan la varianza $v$. La proposición siguiente
extiende este resultado a distribuciones objetivo suaves cuyo score crece a lo
sumo linealmente.

<!--en:fb9bc8e8-->
**Proposición (estacionariedad).** *Sea $p$ una densidad positiva y suave cuyo
score $\nabla \log p$ es localmente Lipschitz y crece a lo sumo linealmente, de
modo que la :eqref:`eq_mdl-langevin` tiene una única solución que no explota y
su ecuación de Fokker-Planck tiene una única solución para cada densidad
inicial. Si $\mathbf{X}_0 \sim p$, entonces $\mathbf{X}_t \sim p$ para todo
$t \ge 0$.*

<!--en:ecb486c2-->
**Demostración.** Para una SDE $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$
con difusión unitaria, la densidad $q_t$ de $\mathbf{X}_t$ satisface la
ecuación de Fokker-Planck
$\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$
(:numref:`sec_mdl-fokker-planck`). Sustituimos
$\mathbf{b} = \tfrac12 \nabla \log p$ y $q = p$, y usamos
$p\, \nabla \log p = \nabla p$:

<!--en:dfd7d3d9-->
Por tanto, $q_t \equiv p$ resuelve la ecuación con la densidad inicial $p$. La
unicidad convierte «$p$ resuelve la ecuación» en «la distribución de
$\mathbf{X}_t$ es $p$». $\blacksquare$

<!--en:d1c0df54-->
La deriva transporta masa en sentido ascendente por la log-densidad al mismo
ritmo exacto al que el ruido la dispersa. Sin embargo, la estacionariedad aún
no dice nada sobre una cadena iniciada en otro punto, y un muestreador siempre
empieza en otro punto. Para distribuciones objetivo como las de la proposición
(suaves, positivas y con un score que crece a lo sumo linealmente), la
distribución de $\mathbf{X}_t$ converge efectivamente a $p$ desde cualquier
punto inicial :cite:`Roberts.Tweedie.1996`. No lo demostraremos aquí. Cuánto
tarda esa convergencia es otra cuestión, y el experimento siguiente la mide.

<!--en:0a7df5c6-->
Para muestrear, discretizamos. El paso de Euler-Maruyama de la
:eqref:`eq_mdl-langevin` con paso $h$ es el **muestreador de Langevin**

<!--en:4f35355f-->
que solo necesita un score $\mathbf{s}$, exacto o aprendido. La cadena
discretizada no hereda la estacionariedad de la SDE. Para la gaussiana, el
paso es la recurrencia lineal
$x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$, cuya varianza
estacionaria $V$ satisface $V = (1 - \tfrac{h}{2v})^2 V + h$. De aquí se
obtiene $V = v/(1 - h/(4v))$, de modo que el muestreador sobrestima la
varianza en aproximadamente $h/4$ (el ejercicio
:exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` mide
esto).

<!--en:eeefe5b4-->
Una gaussiana tiene una sola moda, y una sola moda oculta la dificultad.
Démosle al muestreador la mezcla asimétrica de la
:numref:`sec_mdl-time-reversal`,
$p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$, junto con el
score exacto de $p$, no un ajuste, para que cualquier fallo sea atribuible al
propio muestreador. Una quinta parte de la masa de $p$ está a la derecha de
cero, y $\mathbb{E}X^2 = 4 + 0.25 = 4.25$ cualesquiera que sean los pesos.
Ejecutamos 10 000 cadenas durante 2000 pasos de tamaño $h = 0.01$, tres veces:
desde un inicio amplio $\mathcal{N}(0, 3^2)$, desde la media izquierda y desde
la media derecha. Antes de leer la salida, intente adivinar qué fracción del
inicio amplio termina a la derecha de cero y cuántas cadenas iniciadas en una
moda terminan en la otra.

<!--en:e796afd2-->
De las 10 000 cadenas iniciadas en la moda pesada, aproximadamente una de cada
doscientas ha terminado al otro lado. De las iniciadas en la moda ligera, lo
ha hecho aproximadamente una de cada cuarenta o cincuenta. En el valle la
densidad es diminuta y la deriva apunta de vuelta hacia la moda de la que vino
la cadena. Cruzar exige una racha poco frecuente de ruido en una misma
dirección, y el tiempo de espera crece exponencialmente con la altura de la
barrera en $-\log p$.

<!--en:32ceb6e2-->
Las dos fracciones difieren, como corresponde. En equilibrio fluye tanta masa
de izquierda a derecha como de derecha a izquierda, así que la moda ligera,
con una cuarta parte de la masa de la moda pesada, debe ceder sus cadenas con
una facilidad cuatro veces mayor. El muestreador mantiene sus tasas en
aproximadamente la proporción correcta, pero son demasiado pequeñas. Un
sistema con dos estados olvida sus proporciones iniciales a un ritmo dado por
la suma de ambas tasas, y las dos fracciones impresas suman alrededor de $0.03$
por ejecución. Por tanto, un error en las proporciones se reduce en un factor
$e$ solo cada $2{,}000/0.03 \approx 67{,}000$ pasos, más de treinta veces la
duración de nuestra ejecución.

<!--en:e2c48d04-->
Esto cambia la forma en que debe leerse la primera línea. El segundo momento
coincide con $4.25$ hasta unas pocas centésimas, que es el error de muestreo
de 10 000 cadenas (el sesgo por tamaño de paso $h/4 \approx 0.0025$ está muy
por debajo). Cada cadena se ha equilibrado dentro de la moda en la que cayó.
Sin embargo, casi la mitad de las cadenas terminan a la derecha de cero, donde
$p$ tiene una quinta parte de su masa. El inicio es simétrico, cada cadena se
desliza hacia la moda de su lado del valle y casi ninguna sale de allí. Las
proporciones son las del inicio, no las de $p$ (la
:numref:`sec_diffusion-denoising` mide esta misma ceguera con un score
aprendido sobre tres modas).

<!--en:587a7600-->
El tiempo que una cadena necesita para olvidar dónde empezó es su *tiempo de
mezcla* (en inglés, mixing time). La lentitud de mezcla es una propiedad de la
propia SDE, así que un paso más pequeño no la corrige: solo elimina el sesgo
de discretización.

<!--en:9bdd861c-->
### Límites de un único nivel de ruido

<!--en:2d4b4db7-->
Un score en un único nivel de ruido ha fallado ya de tres maneras. Donde no
cayó ningún par con ruido, el score aprendido es arbitrario. Con el score
correcto, la dinámica de Langevin casi nunca cruza el valle entre las modas.
Y sus muestras conservan las proporciones del inicio: casi la mitad de la masa
en una moda que contiene una quinta parte. El tercer fallo no es exclusivo del
muestreador. Donde una mezcla de modas bien separadas tiene masa, su score es
casi igual al de la moda más cercana, cualesquiera que sean los pesos
(:numref:`sec_mdl-fisher-divergence`): con ruido bajo, el score apenas
registra las proporciones.

<!--en:9685c48e-->
El muestreador inverso de la :numref:`sec_mdl-time-reversal` se enfrentó a la
misma mezcla asimétrica desde un inicio igualmente simétrico y devolvió cuatro
quintas partes de la masa a la izquierda. Disponía de lo que le falta a la
dinámica de Langevin: el score en todos los niveles de ruido. Sus proporciones
quedaron fijadas a niveles de ruido intermedios, donde las dos componentes aún
se solapan y sus atracciones ya difieren, de modo que los pesos deciden hacia
dónde va cada partícula.

<!--en:f91203c6-->
Una secuencia decreciente de niveles de ruido resuelve los tres límites. Para
un $\sigma$ grande, la densidad con ruido carece de valle y los pares con
ruido cubren toda la región que recorre un muestreador. En la mezcla
simétrica, $p_\sigma$ tiene varianza por componente $0.25 + \sigma^2$ y es
unimodal en cuanto la desviación estándar de cada componente alcanza la
distancia $2$ entre el centro y cada media (ejercicio
:exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` de la sección
anterior), es decir, para $\sigma \ge 1.94$. Los pesos desiguales cierran el
valle antes. A medida que $\sigma$ disminuye, reaparece el detalle, y un
muestreador que ya ha repartido su masa entre ambas modas solo necesita
refinarla.

<!--en:ab960d69-->
La *dinámica de Langevin con recocido* (en inglés, annealed Langevin dynamics)
:cite:`song2019generative` ejecuta el muestreador a lo largo de una secuencia
así, cada nivel con su propio score. El ejercicio
:exref:`ex_mdl-score-matching-diffusion-flow-annealing` libera cadenas de una
sola moda de esta manera, y la :numref:`sec_diffusion-gaussian-paths` muestra
que una secuencia así recupera los pesos desiguales. Elegir los niveles uno a
uno deja dos preguntas abiertas: cómo espaciarlos y cómo pasar de uno al
siguiente. Un proceso directo resuelve ambas: proporciona un continuo de
niveles de ruido y su proceso inverso es el muestreador.

<!--en:56a53d9a-->
## Scores en distintos niveles de ruido

<!--en:eeb352c8-->
A partir de aquí, el modelo es un único campo
$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ que toma el nivel de ruido
como segunda entrada y se entrena en todos los niveles a la vez mediante la
pérdida de la subsección siguiente. Los muestreadores son los dos de partida:
la SDE inversa en el tiempo de la :numref:`sec_mdl-time-reversal` y la ODE de
flujo de probabilidad de la :numref:`sec_mdl-probability-flow-ode`.

<!--en:b561bbb5-->
### Procesos directos y pérdida condicionada al ruido

<!--en:48334e94-->
El DSM necesita la ley condicional del punto con ruido dado el punto limpio, y
necesita que esa ley sea gaussiana para que el valor objetivo sea explícito.
Toda SDE cuya deriva sea lineal en $\mathbf{x}$ y cuya amplitud de ruido no
dependa de $\mathbf{x}$ tiene núcleos de transición gaussianos, como se mostró
en la :numref:`sec_mdl-ornstein-uhlenbeck` para el proceso OU. Los dos procesos
directos estándar de la :numref:`sec_mdl-sdes` son de este tipo, y sus núcleos
se pueden escribir a la vez como

<!--en:6151b804-->
El coeficiente $\alpha_t$ atenúa la señal y $\sigma_t$ escala el ruido. Los dos
procesos solo difieren en estos dos números.

<!--en:b5a1a6b8-->
* La SDE de **explosión de varianza** (en inglés, variance-exploding, VE)
  $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$, con
  $\sigma^2(t)$ creciente y $\sigma(0) = 0$, añade ruido sin atenuar los datos:
  $\alpha_t = 1$ y $\sigma_t = \sigma(t)$. Es la versión continua de la
  secuencia de niveles de ruido que recorre en sentido descendente la dinámica
  de Langevin con recocido.

<!--en:550938de-->
* La SDE de **preservación de varianza (VP)** es un proceso de
  Ornstein-Uhlenbeck con tasa dependiente del tiempo,

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  con $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$ y
  $\sigma_t^2 = 1 - \alpha_t^2$, de modo que los datos de varianza unitaria
  conservan varianza unitaria en todo $t$ (:numref:`sec_mdl-sdes`).

<!--en:dacf9567-->
El resto de la sección trabaja con el proceso VP. El proceso VE reaparece una
vez, como el sistema de coordenadas en el que DDIM resulta sencillo.

<!--en:9328ca53-->
Con un núcleo gaussiano en cada $t$, el score condicional es
$-\boldsymbol{\epsilon}/\sigma_t$, y el DSM se aplica en cada nivel. Al
promediar sobre los niveles con un peso $w(t) > 0$ obtenemos la **pérdida DSM
condicionada al ruido**

<!--en:6d73fc52-->
donde $t$ se extrae uniformemente del intervalo de entrenamiento. Cada
realización aleatoria de $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ constituye
un par de regresión. Esta pérdida es la que se utiliza en el resto de la
sección. La elección del peso, que examinamos ahora, es un detalle en una
primera lectura.

<!--en:449328d0-->
El peso decide a qué niveles atiende mejor la red, no qué aprende. Para
cualquier $w$ positivo, el minimizador poblacional es
$\mathbf{s}(\cdot, t) = \nabla \log p_t$ en todo $t$, por el teorema de Vincent
en cada nivel, siempre que la red pueda representarlo. Lo que cambia el peso es
la magnitud de la contribución de cada nivel. Por la :eqref:`eq_mdl-dsm-floor`,
la cota inferior en el nivel $t$ es
$d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$, que crece como $d/\sigma_t^2$
cuando $\sigma_t$ es pequeño. Por tanto, los niveles menos ruidosos dominan una
pérdida sin ponderación.

<!--en:6dc1a85b-->
Dos pesos son estándar. El modelo en tiempo discreto de la subsección siguiente
usa $w(t) = \sigma_t^2$, lo que cancela ese crecimiento para que cada nivel
aporte una pérdida del mismo orden.

<!--en:c84501fa-->
La *ponderación de verosimilitud* $w = g^2$, el cuadrado del coeficiente de
difusión de la SDE directa, es el peso bajo el cual el error del score controla
una verosimilitud. El error cuadrático del score con este peso, integrado sobre
los niveles, acota la divergencia KL de los datos al modelo que define la SDE
inversa en el tiempo, salvo un término por la discrepancia entre $p_T$ y la
gaussiana desde la que parte el muestreador (ejercicio
:exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`). La pérdida que
podemos calcular incluye la cota inferior sumada a este error y, bajo la
ponderación de verosimilitud, dicha cota resulta problemática. En el proceso VP
se tiene $g^2 = \beta$, y la cota inferior ponderada crece como $d/t$ cuando
$t \to 0$, de modo que su integral hasta $t = 0$ es infinita. Por eso, el
entrenamiento comienza en un instante pequeño $\varepsilon > 0$ (ejercicio
:exref:`ex_mdl-score-matching-diffusion-flow-weightings`).

<!--en:561f34bf-->
La generación no requiere nada nuevo. Los dos muestreadores funcionan con el
campo aprendido en lugar del score exacto. Para una SDE directa
$d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$ en
$[0, T]$, partimos de la gaussiana que aproxima $p_T$ e integramos la SDE
inversa en el tiempo (:numref:`sec_mdl-time-reversal`) o la ODE de flujo de
probabilidad (:numref:`sec_mdl-probability-flow-ode`) desde $t = T$ hasta $0$:

<!--en:34cb312c-->
donde $\bar{\mathbf{W}}$ es un movimiento browniano que evoluciona en sentido
inverso en el tiempo. Para el proceso VP, $\mathbf{f} = -\tfrac12 \beta \mathbf{x}$
y $g^2 = \beta$.

<!--en:4a477ee6-->
Un modelo generativo es, así, una terna: un proceso directo, un score aprendido
y un muestreador. La :numref:`fig_mdl-dyn-noising-denoising` muestra los tres
en acción en dos dimensiones, como complemento a las densidades directa e
inversa de la :numref:`fig_mdl-dyn-forward-reverse`.

<!--en:ea695284-->
![Distribución de dos lunas bajo el proceso directo VP en $t/T = 0$, $0.02$ y $1$ (fila superior, de izquierda a derecha), acercándose a una gaussiana isotrópica. La fila inferior recorre las mismas marginales en sentido inverso, de derecha a izquierda; las flechas cortas muestran la dirección del score exacto $\nabla\log p_t$ de los datos con ruido. Con ruido alto, el score atrae hacia el origen; con ruido bajo, apunta hacia los datos.](../img/mdl-dyn-noising-denoising.svg)

<!--en:02d00894-->
### DDPM y la SDE de preservación de varianza

<!--en:a5c9afc2-->
El Denoising Diffusion Probabilistic Model (DDPM) :cite:`ho2020denoising` se
formula en tiempo discreto y al principio parece una construcción aparte.
Consta de tres partes (una cadena de adición de ruido, una pérdida y un
muestreador), y cada una resulta ser algo que ya tenemos. La cadena es una
cadena de Markov de $N = 1000$ pasos de adición de ruido con una programación
$\beta_1, \ldots, \beta_N \in (0, 1)$,

<!--en:9bd9454b-->
que atenúa ligeramente el estado y añade un poco de ruido en cada paso. En esta
subsección y en la siguiente, $t$ cuenta niveles, $t = 0, 1, \ldots, N$, y el
nivel $t$ corresponde al instante $t\, \Delta$ de la SDE, con $\Delta = T/N$.

<!--en:416208ec-->
¿Cómo se relaciona esta cadena con la VP-SDE? Con
$\beta_t = \beta((t-1)\Delta)\, \Delta$, el paso coincide a primer orden en
$\beta_t$ con el paso de Euler-Maruyama
$(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$
de la VP-SDE. Se cumple incluso algo más fuerte, como se mostró en la
:numref:`sec_mdl-euler-maruyama` para una tasa constante: el paso es una
transición *exacta* del proceso VP en un intervalo de longitud casi idéntica.
Entre dos instantes cualesquiera, el núcleo VP tiene la misma forma que
escribimos desde el instante $0$, con la integral de $\beta$ tomada entre ambos
instantes. Tomemos un intervalo en el que
$\int \beta(r)\, dr = -\log(1 - \beta_t)$. El coeficiente de la media de su
núcleo es $e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$ y la varianza es
$1 - (1 - \beta_t) = \beta_t$, que coincide con la ley de la
:eqref:`eq_mdl-ddpm-forward` dado $\mathbf{x}_{t-1}$. Para el paso más grande
de la programación estándar, $\beta_t = 0.02$, dicho intervalo tiene
$\int \beta = 0.0202$ en lugar de $0.02$. La cadena de DDPM es, por tanto, el
proceso VP observado en instantes discretos, y la ley de $\mathbf{x}_t$ dado
$\mathbf{x}_0$ es un núcleo VP desde el instante $0$. Este es el resultado
clave de la subsección; la pérdida de entrenamiento de DDPM se deduce de él en
dos líneas. En la notación propia de DDPM, la marginal también se puede
comprobar directamente sobre la cadena, sin recurrir a la SDE.

<!--en:e18c61b2-->
**Proposición (la marginal $\bar{\alpha}$).** *Sea
$\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$. Entonces, condicionalmente a
$\mathbf{x}_0$,*

<!--en:1d6a08de-->
**Demostración.** Por inducción sobre $t$; el caso $t = 0$ se cumple con
$\bar\alpha_0 = 1$. Supongamos la :eqref:`eq_mdl-ddpm-marginal` en $t - 1$ y
sustituyámosla en la :eqref:`eq_mdl-ddpm-forward`:

<!--en:b15edeeb-->
con $\boldsymbol{\epsilon}'$ y $\boldsymbol{\epsilon}_t$ gaussianas estándar
independientes. La suma de gaussianas independientes es gaussiana con varianza
igual a la suma de las varianzas,
$(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$,
y $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$. $\blacksquare$

<!--en:69cb532b-->
En la notación de núcleos de la subsección anterior, DDPM tiene
$\alpha_t = \sqrt{\bar{\alpha}_t}$ y $\sigma_t = \sqrt{1 - \bar{\alpha}_t}$.
Por consiguiente, durante el entrenamiento nunca se simula la cadena: se salta
a cualquier nivel en un solo paso mediante la :eqref:`eq_mdl-ddpm-marginal` y,
como el núcleo es gaussiano, el DSM se aplica directamente con score condicional
$-\boldsymbol{\epsilon}/\sigma_t$. Parametricemos el modelo de score mediante
una red de predicción del ruido,
$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$.
Entonces

<!--en:486594bc-->
de modo que la *pérdida simple* de DDPM,
$\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$,
es la pérdida DSM condicionada al ruido de la :eqref:`eq_mdl-ncsm-loss` con
peso $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$. «Predecir el ruido añadido» es
denoising score matching con un peso que cancela el crecimiento como
$1/\sigma_t^2$ de la cota inferior: cada nivel aporta una pérdida de orden $d$.
(Una advertencia para quienes lean :cite:`ho2020denoising`: el artículo usa
$\alpha_t$ para $1 - \beta_t$, mientras que nuestro $\alpha_t$ es el
coeficiente de señal $\sqrt{\bar\alpha_t}$, y su pérdida simple omite nuestro
factor $\tfrac12$.)

<!--en:ce3bfc89-->
La tercera parte es el muestreador. El *muestreo ancestral* recorre los niveles
desde $N$ hasta $1$,

<!--en:f135fc94-->
sin añadir ruido en el último paso. A primer orden en $\beta_t$, esto es
$\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$,
el paso de Euler-Maruyama de la SDE inversa de la :eqref:`eq_mdl-score-samplers`
para el proceso VP. El modelo se dedujo originalmente por otra vía
:cite:`sohl2015deep,ho2020denoising`, como una cota sobre la log-verosimilitud
de un modelo de variables latentes, el camino que sigue la
:numref:`sec_diffusion-design-space`; produce la misma regresión con un peso
distinto en cada nivel.

<!--en:c15f9050-->
Los muestreadores siguientes emplean la programación estándar, lineal en
$\beta_t$ de $10^{-4}$ a $0.02$ a lo largo de $N = 1000$ niveles. El proceso VP
está diseñado para datos de varianza unitaria, así que a partir de aquí la
mezcla está *estandarizada*: dividida por $\sqrt{4.25}$, con modas en
$\pm 2/\sqrt{4.25} = \pm 0.970$ y desviación estándar de cada componente igual
a $0.243$. Antes de muestrear, veamos la propia programación. Imprimimos
$\bar\alpha_t$ en tres niveles y, en el primer y el último nivel, la relación
ruido-señal $\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$, que la subsección
siguiente usa como variable temporal.

<!--en:61faaf07-->
La señal se desvanece lentamente al principio y por completo al final. En
$t = 100$, $\bar{\alpha} = 0.897$ y la ley con ruido sigue siendo bimodal, con
modas en $\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$ y desviación estándar de cada
componente $\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$. En $t = N$,
$\bar\alpha_N \approx 4 \times 10^{-5}$, y la muestra es una gaussiana estándar
sin importar cuáles fueran los datos. Del primer nivel al último, la relación
ruido-señal crece de $0.01$ a $157$, es decir, cuatro órdenes de magnitud.

<!--en:178a0882-->
## Muestreo determinista y guiado

<!--en:de3cc786-->
El muestreo ancestral invoca la red una vez por nivel, es decir, $N = 1000$ veces por muestra. ¿Puede la misma red generar muestras con muchas menos llamadas? DDIM lo logra, y el motivo radica en una propiedad de los solucionadores de ecuaciones diferenciales ordinarias (ODE). Lo demostramos primero con scores exactos, ejecutamos luego DDIM una vez con scores ajustados y, por último, analizamos qué distribución sigue un muestreador cuando se orienta hacia una clase.

<!--en:b633571d-->
### Modelos implícitos de difusión con eliminación de ruido

<!--en:92be2562-->
La ecuación diferencial ordinaria de flujo de probabilidad es determinista y suave, por lo que una cuadrícula gruesa de niveles debería bastar para integrarla. Los modelos implícitos de difusión con eliminación de ruido (en inglés, denoising diffusion implicit models, DDIM) :cite:`Song.Meng.Ermon.2020` aprovechan este hecho con una actualización que reutiliza la red de predicción del ruido entrenada y salta niveles. En el nivel $t$, la estimación de ruido de la red proporciona una estimación de la muestra limpia al invertir la distribución marginal de la :eqref:`eq_mdl-ddpm-marginal`,

<!--en:f56f70f6-->
Para pasar a cualquier nivel anterior $t' < t$, DDIM reconstruye la muestra a partir de esa estimación y de la *misma* estimación de ruido, con los coeficientes del nivel $t'$:

<!--en:e38095ca-->
La actualización es determinista: no entra ruido nuevo. Leída literalmente, desplaza una muestra a lo largo de la curva directa $\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$ del par $(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$. Sin embargo, una red entrenada por mínimos cuadrados devuelve la media condicional $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, no el ruido que originó esa muestra, y la estimación cambia de un nivel a otro. ¿Qué integra entonces DDIM y qué magnitud tiene el error de un salto largo?

<!--en:16aa4b71-->
Un cambio de coordenadas responde ambas preguntas. Dividimos por $\sqrt{\bar\alpha_t}$. El punto reescalado $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ es igual a $\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$, donde $\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$ es la relación ruido-señal que imprimimos con la programación del ruido. En estas coordenadas, el proceso VP es un proceso VE: datos limpios más ruido de escala $\bar\sigma$, que crece de $0.01$ en el primer nivel a $157$ en el último. La programación solo decide qué valores de $\bar\sigma$ visita la cuadrícula. En $\bar{\mathbf{x}}_t$ y $\bar\sigma_t$, la barra indica el punto reescalado y su nivel de ruido; la barra en $\bar\alpha_t$ proviene de DDPM y tiene otro significado.

<!--en:897a729c-->
**Proposición (DDIM es el método de Euler).** *En las coordenadas $(\bar\sigma, \bar{\mathbf{x}})$, la actualización de DDIM de la :eqref:`eq_mdl-ddim-update` se escribe*

<!--en:2544ed25-->
*un paso de Euler de la ODE $d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$. Si $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ es la predicción del ruido exacta $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, esta ODE coincide con la ODE de flujo de probabilidad del proceso VP escrita en las coordenadas $(\bar\sigma, \bar{\mathbf{x}})$.*

<!--en:907bf4ea-->
**Demostración.** El paso (i) es álgebra; lo esencial está en (ii) y (iii), que muestran que la ODE de flujo de probabilidad adopta esta forma en las nuevas coordenadas. En (ii), $t$ es el tiempo continuo de la ecuación diferencial estocástica (SDE).

<!--en:9db20bb9-->
(i) Dividimos la :eqref:`eq_mdl-ddim-update` por $\sqrt{\bar\alpha_{t'}}$ y sustituimos $\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$: $\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$.

<!--en:5f8a23af-->
(ii) Cambiamos de variables en la ODE de flujo de probabilidad VP $d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$ de la :eqref:`eq_mdl-score-samplers`, con $\alpha_t = \sqrt{\bar\alpha(t)}$ y $\bar\alpha(t) = e^{-\int_0^t\beta}$. Sea $\bar p_t$ la densidad de $\bar{\mathbf{x}}_t$; entonces $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$. Como $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$, los términos de contracción se cancelan y $d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$. Dado que $\bar\sigma^2 = 1/\bar\alpha - 1$, tenemos $d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$, y al dividir resulta $d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$.

<!--en:a6d8c079-->
(iii) La fórmula de Tweedie para el núcleo de transición $\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ establece $\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$, de modo que $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$, que es el segundo miembro de (ii). Condicionar sobre $\bar{\mathbf{x}}_t$ equivale a condicionar sobre $\mathbf{x}_t$. $\blacksquare$

<!--en:e4cceada-->
Por tanto, DDIM es un solucionador de primer orden para la ODE de flujo de probabilidad, en un reloj cuyo tiempo es el nivel de ruido. Su error es el de Euler: cada salto mantiene fijo $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ mientras la predicción exacta $\hat{\boldsymbol{\epsilon}}$ varía a lo largo de la trayectoria. Dos corolarios delimitan los extremos de este error.

<!--en:385f5529-->
**Corolario (una masa puntual se integra sin error).** *Si los datos consisten en un único punto $\mathbf{x}_0$, todo salto de DDIM con el valor exacto $\hat{\boldsymbol{\epsilon}}$ cae sobre la trayectoria de flujo de probabilidad, sea cual sea su longitud.* Aquí $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$, y a lo largo de una solución de $d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ el cociente $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ es constante. Un paso de Euler con segundo miembro constante es exacto.

<!--en:0c5be765-->
**Corolario (los datos gaussianos se contraen).** *Para datos $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, el flujo exacto es la identidad, pero un salto de DDIM con la predicción del ruido exacta multiplica cada muestra por*

<!--en:e9d3fda4-->
*que es menor que $1$ para todo salto de longitud positiva.* El proceso VP deja intactos esos datos: la marginal es $\mathcal{N}(\mathbf{0}, \mathbf{I})$ en todos los niveles, el score es $-\mathbf{x}$ y la deriva del flujo de probabilidad $-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ se anula, de modo que ninguna muestra del flujo exacto se mueve. Por la fórmula de Tweedie, $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$, y al sustituir en la :eqref:`eq_mdl-ddim-update` obtenemos ese factor. Escribir $\bar\alpha_t = \cos^2\phi_t$ lo convierte en el coseno del ángulo avanzado. En las coordenadas con barra, la solución exacta es $\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$, por lo que $\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$ varía a lo largo de ella. Mantenerlo fijo durante un salto elimina demasiada señal, precisamente según el factor anterior.

<!--en:b2f47474-->
El corolario proporciona el factor de un salto. A lo largo de una ejecución de muestreo los factores se multiplican, y calculamos el producto para 10, 50 y 999 saltos equiespaciados de la programación de DDPM; 999 saltos recorren sus 1000 niveles de uno en uno. ¿Cuánto de este error sobrevive en datos que no son gaussianos? Para comprobarlo, ejecutamos DDIM sobre la mezcla estandarizada con su predicción del ruido exacta $\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$, donde la ley con ruido en el nivel $t$ tiene modas $\pm\sqrt{\bar\alpha_t}\, m$ y varianza de componente $\bar\alpha_t v_0 + 1 - \bar\alpha_t$, siendo $m = 0.970$ y $v_0 = 0.243^2$ los valores limpios. Comparamos 10 y 50 saltos con 999 a partir de las mismas realizaciones iniciales de dos maneras: mediante la distancia media entre puntos finales emparejados y mediante el estadístico de Kolmogorov-Smirnov (KS) de las dos muestras, es decir, la mayor diferencia entre sus funciones de distribución empírica.

<!--en:77b278ab-->
Diez saltos contraen los datos gaussianos de varianza unitaria por un factor de $0.832$, cincuenta por $0.964$ y 999 por $0.998$. Estos factores son deterministas y miden únicamente el error de Euler, ya que la predicción del ruido es exacta. Multiplicar por cinco el número de saltos reduce la desviación respecto a la unidad de $0.17$ a $0.04$, como corresponde a un método de primer orden. La mezcla se comporta igual. Diez saltos terminan en promedio a $0.08$ del resultado con 999 saltos, en una escala donde las modas se sitúan en $\pm 0.97$, y el estadístico KS es también $0.08$. Cincuenta saltos reducen ambos valores a aproximadamente $0.02$. La :numref:`fig_mdl-dyn-ddim-strides` representa ambos experimentos.

<!--en:1f4cadbb-->
![(a) Cada par directo $(x_0,\epsilon)$ de la mezcla estandarizada define una curva; el par azul cruzó el valle. Desde el mismo extremo de ruido, DDIM con la predicción del ruido exacta sigue la ODE de flujo de probabilidad (10 saltos, puntos; 999 saltos, uno por nivel, línea discontinua) hacia la otra moda: nunca ve la curva propia de la muestra. (b) Para datos gaussianos de varianza unitaria el flujo exacto es la identidad (línea discontinua); diez saltos de DDIM con la predicción del ruido exacta contraen cada muestra en un factor de $0.83$, el error de Euler del corolario gaussiano.](../img/mdl-dyn-ddim-strides.svg)

<!--en:10554afc-->
El panel (a) responde a la lectura literal de la actualización. La muestra recorre la trayectoria de flujo de probabilidad que parte de su extremo de ruido, no la curva directa que la produjo. DDIM constituye el extremo determinista de la familia de procesos inversos (:numref:`sec_mdl-time-reversal`), cuyos miembros reinyectan una cantidad elegida de ruido y comparten las marginales en cada instante del proceso directo, de modo que una sola red entrenada sirve para todos ellos. En la :numref:`sec_diffusion-samplers` elegimos entre ellos.

<!--en:39894750-->
### DDIM con scores ajustados

<!--en:e5d281c8-->
Todos los muestreadores vistos hasta aquí recibieron el score exacto. Ahora aprendemos uno y muestreamos con él sobre los datos que derrotaron a la dinámica de Langevin: las dos modas estandarizadas en $-m$ y $+m$, reponderadas de modo que la izquierda concentra $0.8$ de la masa y la derecha $0.2$.

<!--en:90df1cc6-->
El modelo es el mismo que funcionó en un solo nivel, las 17 características fijas, ajustado ahora por separado en cada uno de los 50 niveles que visita una ejecución de DDIM de 50 saltos. En cada nivel añadimos ruido cuatro veces a 4096 muestras limpias y ajustamos por regresión el ruido $\epsilon$ sobre las características del punto ruidoso, evaluadas en $\sqrt{4.25}\, x_t$ para que las campanas cubran los datos estandarizados igual que cubrían los originales. Un pequeño decaimiento de pesos (:numref:`sec_weight_decay`) controla las campanas a las que ningún par llega en un nivel dado: los mínimos cuadrados dejarían sus pesos arbitrarios, como ocurrió con el ajuste en $x = 8$, mientras que la penalización los fija en cero. A continuación ejecutamos DDIM dos veces a partir del ruido de la celda anterior, primero con la predicción del ruido exacta de la mezcla asimétrica y luego con la ajustada. Si la regresión en todos los niveles aprende lo que un único nivel no pudo, ambas filas mostrarán una moda ligera de masa $0.2$.

<!--en:5dc41536-->
Así es. Ambas filas sitúan una quinta parte de las muestras en la moda ligera, con un margen de una o dos centésimas, allí donde la dinámica de Langevin con el score exacto de un solo nivel dejaba casi la mitad. El muestreador ajustado nunca vio una densidad, un score ni el número $0.2$; solo vio puntos con ruido y el ruido que los generó.

<!--en:30f1d632-->
Las dos filas parten del mismo ruido, de modo que lo que comparten es el error del muestreador y lo que las separa es el error del ajuste. Ambas presentan una moda ligera unas centésimas por debajo de $0.97$ y una moda pesada algo demasiado estrecha, en torno a $0.23$ frente a $0.243$. Con la predicción del ruido exacta el único error es el de Euler, así que este es el error de cincuenta saltos. Tiene la magnitud que anticipaba el corolario gaussiano, una contracción de unos pocos puntos porcentuales, acorde con el factor $0.964$ de cincuenta saltos sobre datos gaussianos. El ajuste añade un error propio visible: una moda ligera de anchura entre $0.25$ y $0.28$, donde la fila exacta marca alrededor de $0.24$. Las dos modas solo se diferencian en su proporción de datos, por lo que ese exceso procede de ahí. Los mínimos cuadrados dedican sus 17 pesos a las zonas donde hay pares, y solo una quinta parte de ellos cae en la moda ligera. Los estadísticos KS coinciden: cualquiera de las dos filas dista unas centésimas de nuevas realizaciones de los datos, y no distan más entre sí.

<!--en:6a1ccf6a-->
Un modelo de difusión no ajusta cada nivel por separado. Su red recibe el nivel como entrada y comparte los pesos entre niveles (ejercicio :exref:`ex_mdl-score-matching-diffusion-flow-learned-noise`). La regresión, el muestreador y los dos tipos de error siguen siendo los mismos.

<!--en:52a214ed-->
### Guiado con la regla de Bayes

<!--en:bf738c32-->
Un muestreador de $p$ devuelve muestras de todos los tipos que contiene $p$. A menudo queremos solo un tipo: imágenes de una clase concreta o que se ajusten a una descripción. El *guiado* (en inglés, guidance) orienta al muestreador hacia una clase $y$ modificando el score que sigue. En la :numref:`sec_diffusion-images` construimos muestreadores guiados y los evaluamos con imágenes. Aquí nos centramos en los dos hechos que la mezcla permite comprobar a mano: el guiado es la regla de Bayes aplicada a los scores y, con una escala superior a uno, el muestreador sigue densidades que ningún dato con ruido podría tener.

<!--en:bc1aded3-->
En la mezcla estandarizada con pesos iguales, sea $y$ «la moda derecha», de modo que buscamos muestras únicamente de la clase $\mathcal{N}(m, v_0)$, con $m = 0.970$ y $v_0 = 0.243^2$. La regla de Bayes en el nivel de ruido $t$, $p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$, se vuelve aditiva para los scores porque la evidencia $p(y)$ no depende de $\mathbf{x}$:

<!--en:1cd41e75-->
El score condicional es el score no condicional más el gradiente de la log-probabilidad de un clasificador, y todos los muestreadores de esta sección funcionan sin cambios con él. El **guiado por clasificador** (en inglés, classifier guidance) :cite:`Dhariwal.Nichol.2021` obtiene el segundo término de un clasificador $p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$ de entradas con ruido y lo multiplica por una **escala de guiado** $\gamma$:

<!--en:983d47be-->
Con $\gamma = 1$ recuperamos la regla de Bayes. Con $\gamma > 1$, el campo guiado es el score de una densidad *inclinada* (en inglés, tilted) que eleva a una potencia la probabilidad del clasificador. El **guiado sin clasificador** (en inglés, classifier-free guidance, CFG) :cite:`Ho.Salimans.2022` lee la :eqref:`eq_mdl-guidance-bayes` de derecha a izquierda, $\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$, y así prescinde de clasificador: solo necesita un modelo de score condicional $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$ y uno no condicional $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$, que una misma red puede proporcionar (:numref:`subsec_diffusion-images-guided`):

<!--en:0e102b10-->
o, de forma equivalente, $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$, que para $\gamma > 1$ extrapola más allá del score condicional.

<!--en:f38285fc-->
Un hecho limita la interpretación de $\gamma > 1$. En general, la densidad inclinada $\tilde p_t$ no es la marginal con ruido de *ninguna* distribución limpia. La marginal $p_t$ es la ley de $\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ con ruido de escala $\sigma_t$, por lo que, según la cota de curvatura de la :eqref:`eq_mdl-noised-curvature`, ningún valor propio de $-\nabla^2 \log p_t$ supera $1/\sigma_t^2$, sean cuales sean los datos. Elevar el clasificador a la potencia $\gamma$ añade curvatura, sobre todo a mitad de camino entre las clases. En la mezcla, la cota se incumple allí en cuanto $\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$, donde $v_t = \bar\alpha_t v_0 + \sigma_t^2$ es la varianza de una clase con ruido (ejercicio :exref:`ex_mdl-score-matching-diffusion-flow-guided-marginals`). Este umbral vale $1.0625$ en los niveles con más ruido y $1.09$ en $t = 100$. Con $\gamma = 3$, la cota solo se cumple en unos diez de los mil niveles, los de menor ruido, y con $\gamma = 10$ en aún menos.

<!--en:084b533d-->
¿Por qué debería importarnos? Si las densidades inclinadas fueran las marginales con ruido de una única distribución limpia, una cadena inversa ejecutada con sus scores terminaría en esa distribución, como ocurrió con $p$. Como no lo son, nada indica de antemano dónde acaba una cadena guiada. Veámoslo. Ejecutamos la cadena ancestral de la :numref:`sec_mdl-ddpm-discretized-sde` con scores exactos —el score no condicional de la mezcla y el score condicional a la clase, correspondiente a la única gaussiana $\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$— combinados mediante la :eqref:`eq_mdl-cfg` para $\gamma \in \{1, 3, 10\}$.

<!--en:5350a944-->
Con $\gamma = 1$, la cadena reproduce la clase: toda la masa queda a la derecha del cero, donde la mezcla no condicional solo sitúa la mitad, y la media y la desviación estándar distan alrededor de $0.01$ de los valores exactos $0.970$ y $0.243$. Con $\gamma = 3$ y $10$ ya no queda masa que trasladar entre modas, así que el guiado desplaza la propia moda hasta aproximadamente $1.03$ y luego entre $1.07$ y $1.08$, alejándola de la frontera entre clases. La anchura apenas varía y se mantiene dentro de aproximadamente un $5\%$ respecto a $0.24$.

<!--en:911bafa3-->
Aquí se manifiesta la ruptura de la cota. En el nivel limpio las clases están separadas por ocho desviaciones estándar y el clasificador no tiene incertidumbre, de modo que la densidad inclinada coincide allí con la propia clase, con media $0.970$ para todo $\gamma$. Una cadena que siguiera las marginales de un único proceso directo terminaría en ella. Con $\gamma = 3$ y $10$, la nuestra acaba alrededor de $0.06$ y $0.1$ a su derecha, porque las densidades cuyos scores sigue no pertenecen a un mismo proceso. El desplazamiento se produce en los niveles intermedios, donde las clases con ruido se solapan (ejercicio :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels`). El guiado con $\gamma > 1$ aleja así las muestras de la otra clase, más allá de donde se encuentra la propia clase. Una clase con una única moda gaussiana tiene poca diversidad que perder; en imágenes esa pérdida es medible (:numref:`subsec_diffusion-images-guided`).

<!--en:4baa454f-->
Con guiado o sin él, todos los muestreadores de esta sección evalúan el score muchas veces porque sus trayectorias se curvan. El corolario gaussiano mostró que incluso los datos más simples las curvan en el reloj de DDIM. Elegimos el proceso directo por sus núcleos gaussianos sin preguntarnos si sus trayectorias son fáciles de seguir. ¿Qué trayectorias del ruido a los datos son rectas?

<!--en:30ac03ff-->
## Resumen

<!--en:de6ef577-->
Un score no necesita constante de normalización y, para datos con ruido, es la
media condicional de un valor objetivo conocido para cada par de
entrenamiento: $-\boldsymbol{\epsilon}/\sigma$. Por tanto, los mínimos
cuadrados sobre pares con ruido permiten aprenderlo únicamente a partir de
muestras, y su pérdida se detiene en la cota inferior de la varianza a
posteriori, no en cero. Un solo nivel de ruido no basta: lejos de los datos el
ajuste es arbitrario, y la dinámica de Langevin conserva las proporciones
iniciales, con casi la mitad de sus muestras en una moda que concentra una
quinta parte de la masa. Con scores en todos los niveles de un proceso
directo, los dos muestreadores más conocidos discretizan ecuaciones que ya
teníamos. DDPM es la ecuación diferencial estocástica de preservación de
varianza observada en instantes discretos, cuya pérdida es el denoising score
matching ponderado por $\sigma_t^2$. DDIM es el método de Euler para la
ecuación diferencial ordinaria de flujo de probabilidad en las coordenadas
$(\bar\sigma, \bar{\mathbf{x}})$, exacto para una masa puntual y demasiado
contractivo para datos gaussianos. Al ejecutarse sobre scores ajustados por
mínimos cuadrados en cada nivel, DDIM recuperó los pesos $0.8$ y $0.2$ que un
único nivel no lograba reproducir. El guiado es la regla de Bayes aplicada a
los scores y, para $\gamma > 1$, sigue densidades con una curvatura más
pronunciada de la que puede tener cualquier densidad con ruido.

<!--en:2294243a-->
## Ejercicios

<!--en:ca210c8e-->
1. [code] **Sesgo de discretización de Langevin.** Para el objetivo gaussiano
   $p = \mathcal{N}(0, v)$, el muestreador de Langevin de la
   :eqref:`eq_mdl-langevin` con paso $h$ es la recursión lineal
   $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$.
    1. Halle los tamaños de paso para los cuales la recursión tiene una
       distribución estacionaria, calcule su varianza y desarrolle el sesgo a
       primer orden en $h$.
    1. Trate cada moda de la mezcla en la celda que define `langevin` como una
       gaussiana por separado con $v = 0.25$ y prediga el valor estacionario
       de $\mathbb{E}[X^2]$ para $h \in \{0.01, 0.1, 0.25, 0.5\}$. Compare
       cada sesgo predicho con el error estándar de Monte Carlo de una
       estimación con 10 000 cadenas. A continuación, ejecute `langevin`
       durante 2000 pasos con cada uno de estos tamaños de paso desde los
       puntos iniciales `rng.normal(0.0, 3.0, 10000)` de `warm`. ¿A partir de
       qué tamaño de paso logra el experimento distinguir el sesgo?
    1. El algoritmo de Langevin ajustado con Metropolis
       :cite:`Roberts.Tweedie.1996` elimina el sesgo mediante una prueba de
       aceptación y rechazo que requiere la razón de densidades
       $p(\mathbf{x}') / p(\mathbf{x})$. ¿Por qué un muestreador que solo
       dispone de una red de score entrenada $\mathbf{s}_{\boldsymbol{\theta}}$
       no puede aplicar directamente esta prueba?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`

<!--en:16a83b42-->
1. [code] **Recocido para salir de una moda.** En la celda que define
   `langevin`, las cadenas iniciadas en una moda de
   $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ permanecen
   allí, y el inicio amplio deja casi la mitad de la masa a la derecha. La
   dinámica de Langevin con recocido ejecuta primero el muestreador sobre
   densidades suavizadas $p_\sigma$ (aquí, la mezcla con varianza por
   componente $0.25 + \sigma^2$) a lo largo de la secuencia decreciente de
   niveles de ruido $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$.
    1. Con pesos iguales, $p_\sigma$ no presenta valle para $\sigma \ge 1.94$,
       como se vio en el texto. Con los pesos $0.8$ y $0.2$, el valle se
       cierra antes. Cuente los cambios de signo de `mixture_score` con
       `ws=(0.8, 0.2)` sobre una cuadrícula fina para hallar el menor $\sigma$
       sin valle. ¿Qué niveles de la secuencia no tienen valle?
    1. Ejecute $300$ pasos de `langevin` en cada nivel de la secuencia, con la
       varianza por componente $0.25 + \sigma^2$ como `var`, para 10 000
       cadenas iniciadas en $-2$ y de nuevo para 10 000 cadenas iniciadas en
       $+2$. Hágalo una vez con el paso fijo $h = 0.01$ y otra con
       $h = 0.04\, (0.25 + \sigma^2)$, que vale $0.01$ en $\sigma = 0$.
       Indique la fracción de cadenas con $X > 0$ al final de cada una de las
       cuatro ejecuciones. ¿Qué regla de paso olvida el inicio? Su fracción se
       acerca al valor objetivo $0.2$ sin alcanzarlo. Calcule la masa de
       $p_\sigma$ a la derecha de cero en cada nivel e indique en qué nivel
       quedaron fijadas las proporciones.
    1. :citet:`song2019generative` escalan el tamaño de paso de cada nivel con
       $\sigma^2$. Use el factor de contracción de la recursión lineal del
       ejercicio :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`
       para explicar por qué falla el paso fijo en los niveles de ruido altos.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-annealing`

<!--en:73e4404d-->
1. [code] **La cota inferior del riesgo de Bayes.** ● La celda que ajusta
   `w_ls` imprime el error cuadrático medio del ajuste y el del score exacto,
   ambos promediados sobre los mismos 16 384 pares con ruido, así como la cota
   inferior poblacional obtenida por cuadratura.
    1. El texto obtiene la cota inferior de la :eqref:`eq_mdl-dsm-floor`, que
       es el riesgo de Bayes de la regresión, a partir del lema con
       $\mathbf{v} = \mathbf{0}$. Use la fórmula de Tweedie
       (:eqref:`eq_mdl-tweedie`) para demostrar que también es igual a
       $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$,
       y compruebe que ambas expresiones coinciden para
       $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$. ¿Cómo se
       comporta la cota inferior cuando $\sigma \to 0$ para datos con una
       densidad suave, y cómo lo hace para un conjunto de entrenamiento de $n$
       puntos distintos? ¿Qué devuelve en ese límite el eliminador de ruido
       óptimo del conjunto de entrenamiento?
    1. El promedio impreso del score exacto no es la cota inferior. Calcule su
       error estándar dos veces: a partir de los 16 384 errores cuadráticos
       por par como si fueran independientes, y a partir de los 4096 promedios
       sobre las cuatro copias con ruido de cada punto limpio. ¿Por qué
       difieren ambos valores y cuál coincide con `errs.std()`, la desviación
       estándar sobre veinte nuevas realizaciones aleatorias que imprime el
       texto? ¿Es el valor impreso acorde con la cota inferior poblacional?
       Explique a continuación por qué el ajuste y el score exacto, evaluados
       en los mismos pares, difieren entre sí mucho menos que este error
       estándar.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`

<!--en:f6fde0c2-->
1. **Ponderaciones entre niveles de ruido.** ● Considere la VP-SDE con la
   programación lineal
   $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$ en $[0, 1]$,
   con $\beta_{\min} = 0.1$ y $\beta_{\max} = 20$, de modo que
   $\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$
   y $\sigma_t^2 = 1 - \bar{\alpha}(t)$. Suponga que los datos en
   $\mathbb{R}^d$ tienen una densidad suave y que
   $\mathbb{E} \| \nabla \log p_t \|^2$ permanece acotado cuando $t \to 0$.
   Denote por $R(t)$ el riesgo de Bayes de la pérdida DSM condicionada al ruido
   de la :eqref:`eq_mdl-ncsm-loss` en el nivel $t$, es decir, la cota inferior
   de la :eqref:`eq_mdl-dsm-floor` con $\sigma_t$ en lugar de $\sigma$.
    1. Demuestre que $R(t) \approx d / (\beta_{\min} t)$ cuando $t \to 0$.
    1. Halle el comportamiento de $w(t)\, R(t)$ cuando $t \to 0$ para $w = 1$,
       para la ponderación de DDPM $w = \sigma_t^2$ y para la ponderación de
       verosimilitud $w = g^2 = \beta(t)$. ¿Para qué ponderaciones es finita
       $\int_0^1 w(t)\, R(t)\, dt$, y qué niveles de ruido enfatiza cada
       ponderación?
    1. El entrenamiento extrae $t$ uniformemente de $[\varepsilon, 1]$. Para
       la ponderación de verosimilitud, demuestre que el segundo momento de
       $w(t)\, R(t)$ bajo esta extracción crece como $1/\varepsilon$. En su
       lugar, :citet:`Song.Durkan.Murray.ea.2021` (sección 5.1) extraen $t$ de
       la densidad proporcional a $\beta(t) / \sigma_t^2$ en
       $[\varepsilon, 1]$ y multiplican el término DSM en el nivel extraído
       por $c\, \sigma_t^2$, con la constante
       $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$.
       Demuestre que esta estimación es insesgada para la pérdida ponderada
       por verosimilitud y que su valor en el óptimo, $c\, \sigma_t^2\, R(t)$,
       permanece acotado cuando $t \to 0$.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-weightings`

<!--en:5a8efb9c-->
1. [code] **Guiado por nivel de ruido.** ● En la celda que define
   `cfg_sample`, aumentar $\gamma$ de $1$ a $10$ desplaza la media de las
   muestras guiadas de aproximadamente $0.97$ a un valor entre $1.07$ y
   $1.08$.
    1. El texto afirma que en el nivel limpio la densidad inclinada es la
       propia clase. Compruébelo. En el último nivel de la cadena, $t = 0$ en
       `cfg_sample`, la distribución a posteriori de clase de la moda derecha es
       una función logística de $x$. Escríbala y calcule por cuadratura la
       media de la densidad inclinada proporcional a
       $p_t(x)\, p_t(y \mid x)^{\gamma}$ en ese nivel para
       $\gamma \in \{1, 3, 10\}$. ¿A qué distancia de $m$ se encuentra cada
       media, y a qué distancia están las medias impresas?
    1. Modifique `cfg_sample` para que utilice $\gamma = 10$ solo en los pasos
       $t \ge 500$, solo en $200 \le t < 500$ o solo en $t < 200$, y
       $\gamma = 1$ en los demás. ¿Qué banda de niveles de ruido produce el
       desplazamiento? Relacione la respuesta con la separación
       $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ de las dos clases con ruido,
       donde $m$ y $v_0$ son las variables `m` y `v0`, y
       $v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ es la varianza por
       componente con ruido, la variable `v` de `cfg_sample`.
    1. :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` observan en modelos de
       imágenes que el guiado es perjudicial en niveles de ruido altos, en
       gran medida innecesario en niveles de ruido bajos y beneficioso en los
       intermedios. ¿Qué partes de este patrón reproduce el ejemplo
       unidimensional y cuáles no puede mostrar?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guidance-levels`

<!--en:ca7f414d-->
1. **Densidades guiadas y marginales con ruido.** ● El campo guiado de la
   :eqref:`eq_mdl-cfg` con $\gamma > 1$ es el score de la densidad inclinada
   $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$.
   Se denomina marginal con ruido en el nivel $t$ a toda densidad que sea la
   ley de
   $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$,
   con $\sigma_t^2 = 1 - \bar{\alpha}_t$, para alguna distribución limpia de
   $\mathbf{x}_0$.
    1. Aplique la :eqref:`eq_mdl-noised-curvature` a la variable limpia
       $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$ para demostrar que una marginal
       con ruido $p_t$ satisface

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       Concluya que ningún valor propio de $-\nabla^2 \log p_t$ supera
       $1 / \sigma_t^2$, cualquiera que sea la distribución limpia.
    1. En `cfg_sample`, las dos clases con ruido son
       $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$, donde $m$ y $v_0$
       son las variables `m` y `v0`, y
       $v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$ es la varianza por componente
       con ruido. La etiqueta $y$ designa la clase derecha. Demuestre que
       $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$,
       donde $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$ y
       $\varsigma(u) = 1 / (1 + e^{-u})$ es la función logística.
    1. Halle el menor $\gamma$ para el cual $\tilde{p}_t$ viola la cota de (a)
       en algún $x$. Evalúelo en los niveles $t = 0$, $100$ y $500$ de
       `alpha_bar` y halle su límite cuando $t \to N$. ¿Qué indican estos
       valores sobre las densidades que sigue la cadena de `cfg_sample` para
       $\gamma = 3$?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guided-marginals`

<!--en:3eeb069e-->
1. **Error del score y verosimilitud.** ●● Con la ponderación de verosimilitud
   $w = g^2$, la pérdida poblacional del score acota la divergencia de
   Kullback-Leibler de los datos al modelo, según el teorema 1 de
   :citet:`Song.Durkan.Murray.ea.2021`. El artículo demuestra la cota mediante
   medidas sobre trayectorias; este problema la deduce a partir de la ecuación
   de Fokker-Planck de la :numref:`sec_mdl-fokker-planck`, siguiendo a
   :citet:`Lu.Zheng.Bao.ea.2022`, quienes adoptan este enfoque para la SDE (su
   proposición C.1) y para la ecuación diferencial ordinaria de flujo de
   probabilidad (su teorema 3.1). Suponga que la SDE directa
   $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ tiene
   marginales $p_t$ en $[0, T]$. En tiempo inverso $\bar t = T - t$, la
   inversión exacta y el modelo son

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   evaluados en $t = T - \bar t$. La primera tiene marginales $p_t$; el
   segundo, iniciado desde una distribución a priori $\pi$ en $\bar t = 0$,
   tiene marginales $q_t$. Suponga que todas las densidades son suaves y
   positivas, y que decaen lo bastante rápido para cada integración por
   partes.
    1. Escriba ambas ecuaciones de Fokker-Planck en $\bar t$ en la forma
       $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$ e
       identifique las velocidades $\mathbf{u}_p$ y $\mathbf{u}_q$.
    1. Demuestre que
       $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$.
    1. Acote el miembro derecho por
       $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$,
       integre respecto a $\bar t$ y obtenga

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       ¿Bajo qué condición sobre $q_t$ se alcanza la igualdad en la cota de la
       derivada?
    1. Repita (a) y (b) para la ecuación diferencial ordinaria de flujo de
       probabilidad con $\mathbf{s}_{\boldsymbol{\theta}}$ en lugar del score.
       ¿Qué término que hizo posible (c) falta, y por qué la pérdida del score
       por sí sola ya no acota $D_{\textrm{KL}}(p_0 \,\|\, q_0)$?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`

<!--en:eef13283-->
1. [extended] **Predicción del ruido aprendida.** ●● La celda que define
   `fit_eps` aprende la predicción del ruido con 17 características fijas y un
   ajuste separado en cada uno de los $50$ niveles. Un modelo de difusión usa
   una sola red para todos los niveles. Constrúyalo para los mismos datos, las
   realizaciones aleatorias `draw(size)` de la mezcla estandarizada
   asimétrica, bajo la programación de DDPM `beta` y `alpha_bar`.
    1. En el framework de su pestaña, entrene una red de predicción del ruido
       $\epsilon_{\boldsymbol{\theta}}(x_t, t)$ con entrada $(x_t, t/1000)$ y
       dos capas ocultas de $64$ unidades tanh, con Adam y tasa de aprendizaje
       $3\times10^{-3}$ durante 4000 pasos sobre lotes de $256$ nuevas
       realizaciones aleatorias, minimizando la pérdida simple con $t$
       uniforme sobre los 1000 niveles. Calcule la raíz del error cuadrático
       medio respecto a la predicción del ruido exacta `eps_hat(xt, a, ws)` en
       muestras de $p_t$ para varios niveles $t$, y haga lo mismo con las
       características ajustadas del texto en los niveles en que se ajustaron.
       ¿Dónde es mayor cada error?
    1. Muestree con `ddim` a partir del ruido `z` con $K = 10$ y $K = 50$, así
       como con el paso ancestral de la
       :numref:`sec_mdl-ddpm-discretized-sde`, es decir, el bucle de
       `cfg_sample` con el score de la red en lugar del score guiado. Compare
       cada conjunto de muestras con `x_exact`, `x_fit` y `x_true` mediante la
       masa de la moda ligera, las anchuras de ambas modas y `ks`. ¿Qué
       muestreador es más sensible al error de (a), y en qué paso de ese
       muestreador entra dicho error?
    1. Reentrene con los pesos por nivel correspondientes a $w = 1$ y a la
       ponderación de verosimilitud $w = \beta$, es decir, con la pérdida del
       ruido en el nivel $t$ multiplicada por $w(t) / (1 - \bar{\alpha}_t)$, y
       repita (a) y (b). El ejercicio
       :exref:`ex_mdl-score-matching-diffusion-flow-weightings` predice a qué
       niveles favorece cada ponderación: ¿coinciden los errores?

   El entregable es una tabla con los estadísticos de (b) para cada
   ponderación y muestreador, junto con una gráfica del error de (a) frente a
   $t$.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-learned-noise`

<!--en:796c9793-->
[Discusiones](https://d2l.discourse.group/t/36840)

<!--en:4c36f03c-->
Denoising score matching y modelos de difusión basados en score<br>**Teoremas de Hyvärinen y Vincent · fórmula de Tweedie · mezcla de Langevin · DDPM y DDIM · guiado sin clasificador**

<!--en:85a36436-->
::: {.slide title="¿Cómo aprender un campo de score que no se puede evaluar?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:41e3fbf0-->
Ambos procesos generativos inversos, la SDE inversa en el tiempo de Anderson y la ODE de flujo de probabilidad, solo requieren una magnitud desconocida: el score $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$ de la distribución de datos con ruido.

<!--en:d193abc5-->
- **Por qué la máxima verosimilitud se bloquea en los modelos basados en energía:** Parametrizar una densidad flexible $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z_{\boldsymbol{\theta}}}$ requiere la constante de normalización $Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^d} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$, intratable en alta dimensión.

<!--en:d70a001b-->
- **Los scores eliminan la constante de normalización:** Al derivar $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ respecto al **estado $\mathbf{x}$**, $\log Z_{\boldsymbol{\theta}}$ desaparece:
  $$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}(\mathbf{x})$$

<!--en:7bcc9184-->
- **La paradoja del entrenamiento:** Se busca minimizar la función objetivo de **score matching explícito (ESM)** $J_{\text{ESM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}\sim p}\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla\log p(\mathbf{x})\|^2\big]$, pero solo se dispone de $n = 4{,}096$ muestras de datos $\mathbf{x}_i \sim p$ y no es posible evaluar $\nabla\log p(\mathbf{x}_i)$ ni siquiera en un solo punto.

<!--en:704030a0-->
::: {.slide title="Score matching implícito: integración por partes"}

<!--en:fefa6f64-->
[Identidad de Hyvärinen (2005)]{.kicker}

<!--en:c7792de2-->
Al desarrollar el cuadrado en $J_{\text{ESM}}(\boldsymbol{\theta})$ e integrar por partes el término cruzado $-\int \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \cdot (\nabla\log p(\mathbf{x}))\,p(\mathbf{x})\,d\mathbf{x} = -\int \mathbf{s}_{\boldsymbol{\theta}} \cdot \nabla p\,d\mathbf{x}$, la derivada pasa de la densidad de datos desconocida $p$ a la red $\mathbf{s}_{\boldsymbol{\theta}}$:

<!--en:9d533eba-->
- **Mecanismo geométrico:** Minimizar $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) < 0$ crea un **sumidero** hacia adentro ($\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ negativo) en las muestras observadas, mientras que la penalización cuadrática $\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ impide que el sumidero adquiera una pendiente infinita.

<!--en:6c9350e5-->
- **El cuello de botella computacional:** Evaluar la divergencia $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}(\partial\mathbf{s}_{\boldsymbol{\theta}}/\partial\mathbf{x})$ requiere $d$ pasadas hacia atrás por ejemplo de entrenamiento (millones de pasadas por imagen).

<!--en:8770c1e8-->
::: {.slide title="Verificación del score matching implícito en una gaussiana 1D"}

<!--en:a7f9a231-->
[Comprobación básica]{.kicker}

<!--en:702bf32a-->
Para datos $x \sim \mathcal{N}(0, v)$ y el modelo lineal de score $s_w(x) = -x/w$, la función objetivo implícita es $J(w) = \mathbb{E}[\frac{1}{2}s_w^2 + s_w'] = \frac{v}{2w^2} - \frac{1}{w}$, cuya derivada $-\frac{v}{w^3} + \frac{1}{w^2} = 0$ recupera $w = v$ únicamente a partir de muestras:

<!--en:d5c3d4c9-->
::: {.slide title="Lema de regresión: los mínimos cuadrados ajustan E[Y | X]"}

<!--en:509d03bc-->
[Identidad fundamental]{.kicker}

<!--en:08c77b39-->
Para cualquier par $(X, Y)$ con esperanza condicional $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$, la regla de la torre elimina el término cruzado:

<!--en:b989c76b-->
- **Consecuencia sin traza:** Ajustar $\mathbf{v}(X)$ por regresión sobre un valor objetivo ruidoso por muestra $Y$ tiene **exactamente los mismos gradientes y el mismo minimizador** que ajustar sobre la media condicional intratable $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$.

<!--en:1798ab3b-->
::: {.slide title="Denoising score matching y teorema de Vincent"}

<!--en:8efde7a9-->
[Aprendizaje del score sin traza]{.kicker}

<!--en:757be9c9-->
Perturbar cada muestra limpia $\mathbf{x} \sim p$ con ruido gaussiano de escala $\sigma$: $\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$), de modo que $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2\mathbf{I})$. Aunque el score marginal $\nabla\log p_\sigma(\tilde{\mathbf{x}})$ es desconocido, el **score condicional** se conoce en forma cerrada para cada par de entrenamiento:

<!--en:48df4255-->
- **Identidad de Vincent (score marginal = media a posteriori de los scores condicionales):** Por el teorema de Bayes,
  $$\mathbb{E}\!\left[\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \,\middle|\, \tilde{\mathbf{x}}\right] = \int \frac{\nabla_{\tilde{\mathbf{x}}}p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}\frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\,d\mathbf{x} = \frac{\nabla_{\tilde{\mathbf{x}}}\int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})\,d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})} = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:cfabf417-->
- **Teorema (Vincent, 2011):** Por el lema de regresión, la pérdida de **denoising score matching (DSM)**
  $$J_{\text{DSM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|^2\right] = \frac{1}{2}\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] + C$$
  aprende $\nabla\log p_\sigma$ mediante mínimos cuadrados ordinarios con **cero trazas jacobianas**.

<!--en:8dac1ee7-->
::: {.slide title="Fórmula de Tweedie y pérdida mínima no nula del DSM"}

<!--en:45f2af35-->
[Eliminación de ruido óptima]{.kicker}

<!--en:667f5262-->
Al reordenar la identidad de Vincent $\nabla\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}\!\left[\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} \,\middle|\, \tilde{\mathbf{x}}\right]$ se obtiene la **fórmula de Tweedie** para el estimador MMSE del punto limpio $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$:

<!--en:e817eb86-->
- **Fórmula de Tweedie:**
  $$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\,\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:29737b0b-->
- **Predicción del ruido ($\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$):** Parametrizar $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})/\sigma$ hace que el score matching equivalga a predecir el ruido añadido $\boldsymbol{\epsilon}$.

<!--en:868b1f4c-->
- **Pérdida mínima irreducible del DSM ($2J_{\text{DSM}}^\star$):** Al fijar $\mathbf{v} = \mathbf{0}$ en el lema de regresión se obtiene:
  $$\mathbb{E}\!\left[\left\|-\frac{\boldsymbol{\epsilon}}{\sigma} - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] = \frac{d}{\sigma^2} - \mathbb{E}_{p_\sigma}\|\nabla\log p_\sigma\|^2$$

<!--en:5b022c88-->
::: {.slide title="Verificación de la pérdida mínima del DSM y cota de curvatura"}

<!--en:66fbf18e-->
[Comprobación gaussiana y curvatura]{.kicker}

<!--en:d264d32b-->
Para datos gaussianos $x \sim \mathcal{N}(0, v)$ con $v = 1$ y ruido $\sigma = 0.5$, la marginal con ruido es $p_\sigma = \mathcal{N}(0, 1.25)$, el eliminador de ruido óptimo de Tweedie contrae según $\frac{v}{v+\sigma^2}\tilde{x} = 0.8\,\tilde{x}$, y la pérdida mínima irreducible en MSE es $\frac{1}{\sigma^2} - \frac{1}{v+\sigma^2} = 4 - 0.8 = 3.2 > 0$:

<!--en:b2e6ec1f-->
**Cota de curvatura de cualquier densidad con ruido:** Derivar la fórmula de Tweedie una vez más respecto a $\tilde{\mathbf{x}}$ demuestra que:
$$\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) = -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\operatorname{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] \quad \Longrightarrow \quad -\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) \preceq \frac{1}{\sigma^2}\mathbf{I}$$
Ningún pico de una densidad suavizada con escala $\sigma$ puede curvarse más bruscamente que el núcleo gaussiano $\mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ que la suavizó.

<!--en:952b36b0-->
::: {.slide title="Ajuste por mínimos cuadrados de un score bimodal curvo"}

<!--en:e18bfdaf-->
[Experimento de mezcla 1D]{.kicker}

<!--en:52594469-->
Con $4{,}096$ realizaciones aleatorias de $p = \frac{1}{2}\mathcal{N}(-2, 0.5^2) + \frac{1}{2}\mathcal{N}(2, 0.5^2)$, cada una con ruido añadido cuatro veces a $\sigma = 0.5$ ($16{,}384$ pares), ajustar 17 funciones base fijas mediante `np.linalg.lstsq` frente a $y = -\epsilon/\sigma$ recupera el score exacto $4\tanh(4\tilde{x}) - 2\tilde{x}$:

<!--en:9eb9eec6-->
::: {.slide title="Ajuste por mínimos cuadrados de un score bimodal curvo (cont.)"}

<!--en:e18bfdaf-2-->
[Experimento de mezcla 1D]{.kicker}

<!--en:61a64320-->
Aunque la nube de valores objetivo $-\epsilon/\sigma$ se dispersa verticalmente con varianza $\approx 2.11$ (la pérdida mínima poblacional debida al ruido), su media condicional es la curva exacta del score y el ajuste por mínimos cuadrados alcanza un exceso de riesgo de solo $0.01$.

<!--en:1cbd73c5-->
::: {.slide title="Riesgo de extrapolación donde no caen pares de entrenamiento"}

<!--en:ea196aad-->
[Varianza fuera del soporte]{.kicker}

<!--en:45131209-->
Repetir el ajuste por mínimos cuadrados en 20 realizaciones aleatorias independientes de datos y ruido revela una limitación fundamental del score matching a un solo nivel:

<!--en:90684651-->
- **Preciso dentro del soporte ($x = 1$):** Donde abundan los pares ruidosos, los 20 ajustes permanecen a menos de $\pm 0.2$ del score verdadero $+2.0$.

<!--en:4aabbecc-->
- **Arbitrario en las colas lejanas ($x = 8$):** Como ningún par de entrenamiento cae más allá de $|\tilde{x}| \approx 5$, la pérdida de regresión no ejerce ningún control en $x = 8$: el score ajustado oscila decenas de unidades e incluso invierte el signo (apuntando *en sentido contrario* a los datos).

<!--en:0eb40958-->
::: {.slide title="Muestreo con un solo score: dinámica de Langevin"}

<!--en:3d8de7e6-->
[MCMC mediante el score]{.kicker}

<!--en:b9dd1749-->
Dado un campo de score $\nabla\log p(\mathbf{x})$ en un único nivel de ruido, la **dinámica de Langevin** asciende por la log-densidad mientras inyecta ruido browniano unitario para evitar el colapso sobre una moda:

<!--en:343e4161-->
- **Proposición ($p$ es la distribución estacionaria):** Sustituir la deriva $\mathbf{b} = \frac{1}{2}\nabla\log p$, la difusión unitaria $g = 1$ y $q_t = p$ en la ecuación de Fokker-Planck produce:
  $$\partial_t q_t = -\nabla \cdot \left(\frac{1}{2}p\,\nabla\log p\right) + \frac{1}{2}\Delta p = -\frac{1}{2}\nabla\cdot(\nabla p) + \frac{1}{2}\Delta p = 0$$

<!--en:9989a89b-->
- **Sesgo de varianza por tamaño de paso:** En $p = \mathcal{N}(0, v)$, la recurrencia discreta $x_{k+1} = (1 - \frac{h}{2v})x_k + \sqrt{h}\xi_k$ tiene varianza estacionaria $V = \frac{v}{1 - h/(4v)} \approx v + \frac{h}{4}$, lo que sobrestima la varianza verdadera en $O(h)$.

<!--en:77ddc27c-->
::: {.slide title="Por qué falla Langevin de un solo nivel en datos multimodales"}

<!--en:7ea3c2a9-->
[El cuello de botella de la mezcla entre modas]{.kicker}

<!--en:60f90a36-->
¿Qué ocurre al ejecutar $10{,}000$ cadenas de Langevin durante $2{,}000$ pasos ($h = 0.01$) con el **score exacto** de la mezcla asimétrica $p = 0.8\,\mathcal{N}(-2, 0.5^2) + 0.2\,\mathcal{N}(2, 0.5^2)$?

<!--en:095426d4-->
- **Atrapamiento exponencial en el valle:** Cruzar el valle de baja densidad alrededor de $x = 0$ contra la fuerza restauradora exige una secuencia exponencialmente rara de impulsos de ruido (tasa de transición de $0.5\%$ desde la moda pesada y de $2$-$2.5\%$ desde la moda ligera; la relajación de mezcla tarda $\sim 67{,}000$ pasos).

<!--en:8f6c5281-->
- **Proporciones de modas erróneas ($0.48$ frente a $0.20$):** Las cadenas iniciadas desde la distribución simétrica $\mathcal{N}(0, 3^2)$ se deslizan hacia la moda más cercana, quedan atrapadas y conservan las proporciones $50/50$ de la inicialización en lugar de los pesos $80/20$ de los datos.

<!--en:5f9ddf53-->
::: {.slide title="Cómo el ruido multiescala resuelve los tres fallos"}

<!--en:2cbc2217-->
[Score matching condicionado al ruido]{.kicker}

<!--en:7248639d-->
Entrenar una única red de score condicionada al tiempo $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ en un continuo de niveles de ruido gaussiano $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ corrige los tres defectos del score matching de un solo nivel:

<!--en:5b61374d-->
1. **Sin regiones vacías con ruido alto:** Para $\sigma_t$ grande, la densidad con ruido llena todo el espacio donde empieza el muestreador.

<!--en:77f5f2bb-->
2. **Sin barrera de valle ($\sigma \ge 1.94$):** Cuando la varianza por componente cumple $0.25 + \sigma^2 \ge \mu^2 = 4$, el valle bimodal desaparece y da paso a una única campana unimodal.

<!--en:65af7374-->
3. **Proporciones de modas correctas:** Al disminuir el ruido durante el muestreo inverso, la divisoria del score a $\sigma_t$ intermedios reparte las partículas en proporción exacta a los pesos de la mezcla $(0.8, 0.2)$.

<!--en:295c4ca9-->
::: {.slide title="La pérdida DSM condicionada al ruido y las ponderaciones por nivel"}

<!--en:c73ccb7c-->
[Entrenamiento en todos los niveles]{.kicker}

<!--en:d6533f4c-->
Al promediar la pérdida DSM sobre los niveles de ruido $t \sim \mathcal{U}[\varepsilon, T]$ con una función de ponderación $w(t) > 0$:

<!--en:9c6ed8c2-->
- **Tres esquemas de ponderación:** Sin pesos, $w(t) = 1$ explota como $d/\sigma_t^2$; la **pérdida simple de DDPM** $w(t) = \sigma_t^2$ iguala la pérdida mínima a $d = O(1)$ en todos los niveles ($\tfrac12\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}\|^2$); la **ponderación de verosimilitud** $w(t) = g(t)^2$ acota la divergencia KL de la SDE inversa.

<!--en:5795d9e0-->
::: {.slide title="DDPM es la SDE de preservación de varianza en tiempo discreto"}

<!--en:94d4e0b3-->
[Conexión entre tiempo discreto y continuo]{.kicker}

<!--en:f1fb2243-->
El **Denoising Diffusion Probabilistic Model (DDPM)** ejecuta una cadena de Markov de $N = 1000$ pasos con la programación $\beta_1, \ldots, \beta_N \in [10^{-4}, 0.02]$:

<!--en:00a0dbb3-->
- **Transición exacta de la VP-SDE:** Cada paso de DDPM es una transición *exacta* de la VP-SDE $d\mathbf{X} = -\frac{1}{2}\beta(s)\mathbf{X}\,ds + \sqrt{\beta(s)}\,d\mathbf{W}$ en un intervalo con $\int \beta(s)\,ds = -\log(1 - \beta_t) \approx \beta_t$.

<!--en:deeeb2d8-->
- **Salto a cualquier nivel en una sola extracción:** El entrenamiento nunca simula la cadena de 1000 pasos; muestrea $\mathbf{x}_t$ directamente a partir de $\mathbf{x}_0$ en tiempo $O(1)$, mientras la relación ruido-señal $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ crece de $0.01$ a $157$.

<!--en:423f39bb-->
::: {.slide title="Pérdida simple de DDPM y muestreador ancestral de la SDE inversa"}

<!--en:14d08712-->
[Predicción del ruido y muestreo]{.kicker}

<!--en:015aed61-->
Parametrizar el modelo de score mediante una red de predicción del ruido $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$ ($\sigma_t = \sqrt{1 - \bar{\alpha}_t}$) unifica el entrenamiento y el muestreo de DDPM con las SDE basadas en score:

<!--en:49ce4262-->
- **Pérdida «predecir el ruido» de DDPM:** Al sustituir $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$ en la pérdida DSM condicionada al ruido con peso $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$, se cancela el factor $1/\sigma_t^2$:
  $$\frac{1}{2}\sigma_t^2\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2 = \frac{1}{2}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right\|^2$$

<!--en:4b3d0aff-->
- **Muestreo ancestral como Euler-Maruyama inverso:** Avanzar desde $t = N$ hasta $1$ mediante
  $$\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\,\boldsymbol{\xi}_t \approx \mathbf{x}_t + \left(\frac{1}{2}\beta_t\mathbf{x}_t + \beta_t\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\boldsymbol{\xi}_t$$
  equivale, a primer orden en $\beta_t$, a la discretización de Euler-Maruyama de la VP-SDE inversa de Anderson ($1{,}000$ evaluaciones de la red por muestra generada).

<!--en:59523ac5-->
::: {.slide title="DDIM: muestreo determinista rápido como Euler explícito"}

<!--en:cf502968-->
[Salto de niveles mediante la PF-ODE]{.kicker}

<!--en:1466e929-->
**DDIM** predice $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}})/\sqrt{\bar{\alpha}_t}$ y salta directamente a un nivel anterior $t' < t$. En las coordenadas reescaladas $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ y $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$:

<!--en:9e12dd92-->
- **Paso exacto de Euler explícito:** DDIM aplica el método de Euler explícito de primer orden a la ODE de flujo de probabilidad VP $\frac{d\bar{\mathbf{x}}}{d\bar{\sigma}} = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, lo que permite realizar 20-50 saltos deterministas.

<!--en:822e4d54-->
::: {.slide title="Error por salto en DDIM: masas puntuales frente a contracción gaussiana"}

<!--en:802972f9-->
[Análisis del error de truncamiento de DDIM]{.kicker}

<!--en:6f61b8af-->
Como DDIM es un método de Euler de primer orden en el reloj $\bar{\sigma}$, su error por salto depende de cuánto se curva $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ a lo largo de la trayectoria del flujo de probabilidad:

<!--en:ae187f07-->
- **Exacto para una sola masa puntual:** Cuando $p_0 = \delta_{\mathbf{x}_0}$, $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar{\sigma}$ es constante a lo largo del rayo exacto, de modo que **un único salto de DDIM de cualquier longitud es exacto**.

<!--en:3f9af5c2-->
- **Contractivo para datos $\mathcal{N}(\mathbf{0}, \mathbf{I})$:** El flujo exacto es la identidad, pero mantener fija $\hat{\boldsymbol{\epsilon}} = \sqrt{1-\bar{\alpha}_t}\mathbf{x}_t$ durante un salto contrae cada muestra por un factor de:
  $$\sqrt{\bar{\alpha}_t\bar{\alpha}_{t'}} + \sqrt{(1-\bar{\alpha}_t)(1-\bar{\alpha}_{t'})} = \cos(\phi_t - \phi_{t'}) < 1$$
  donde $\bar{\alpha}_t = \cos^2\phi_t$ ($0.832\times$ en 10 saltos, $0.964\times$ en 50 saltos).

<!--en:6af1bc06-->
::: {.slide title="Medición de la contracción y convergencia de los saltos de DDIM"}

<!--en:60ed9f76-->
[10 frente a 50 frente a 999 saltos]{.kicker}

<!--en:18501b5f-->
Comparación de 10, 50 y 999 (uno por nivel) saltos equiespaciados de DDIM con la predicción del ruido exacta $\hat{\epsilon} = -\sqrt{1-\bar{\alpha}_t}\nabla\log p_t$ en datos $\mathcal{N}(0, 1)$ y en la mezcla bimodal estandarizada:

<!--en:0a53831d-->
- **Convergencia de Euler de primer orden:** Pasar de $10$ a $50$ saltos (paso $5\times$ más fino) reduce el error de contracción gaussiana en un factor de $4.7\times$ ($1 - 0.832 = 0.168 \to 1 - 0.964 = 0.036$) y la diferencia final en la mezcla de aprox. $0.08$ a aprox. $0.015$.

<!--en:a6df0def-->
::: {.slide title="DDIM con scores de mínimos cuadrados recupera los pesos de las modas"}

<!--en:89b09f02-->
[Aprendizaje multinivel de extremo a extremo]{.kicker}

<!--en:f2e9fb3a-->
Ajuste del modelo lineal de 17 características mediante mínimos cuadrados ridge en cada uno de los $50$ niveles de ruido visitados por un muestreador DDIM de 50 saltos sobre la mezcla asimétrica $0.8 / 0.2$:

<!--en:d7086db5-->
**La regresión multinivel resuelve la ponderación de las modas:** Donde la dinámica de Langevin en un solo nivel con el score *exacto* dejaba un $48\%$ de las muestras en la moda ligera, DDIM de 50 saltos con scores *ajustados por mínimos cuadrados* recupera la masa real del $20\%$ de la moda ligera con un margen de una o dos centésimas y reproduce la trayectoria de DDIM con score exacto a una distancia KS de unas centésimas.

<!--en:0f3c9b85-->
::: {.slide title="Guiado por clasificador y sin clasificador mediante la regla de Bayes"}

<!--en:a4a59926-->
[Orientación condicional]{.kicker}

<!--en:79cc1b91-->
Por la regla de Bayes, $\nabla\log p_t(y \mid \mathbf{x}) = \mathbf{s}_y - \mathbf{s}_\varnothing$. El **guiado sin clasificador (CFG)** amplifica esta diferencia entre clases mediante la escala de guiado $\gamma \ge 1$:

<!--en:9aea8e3c-->
- **Ruptura de la cota de curvatura ($\gamma > 1$):** Cuando $\gamma$ es grande, $-\nabla^2\log\tilde{p}_t$ supera la cota universal $1/\sigma_t^2$ de cualquier densidad real con ruido, lo que agudiza y desplaza hacia fuera la moda final.

<!--en:3d9a63eb-->
::: {.slide title="Medición del desplazamiento de la moda con escalas de guiado altas"}

<!--en:dd02b6e1-->
[Experimento de guiado]{.kicker}

<!--en:29f62c69-->
Ejecución de la cadena ancestral inversa de 1000 pasos hacia la moda derecha ($y = \mathcal{N}(+0.970, 0.243^2)$) con escalas de guiado $\gamma \in \{1, 3, 10\}$:

<!--en:dc29e42e-->
Con $\gamma = 1$ (regla de Bayes exacta), la cadena recupera la media de la clase exacta $0.970$ y la desviación estándar $0.243$. Con $\gamma = 3$ y $\gamma = 10$, la extrapolación lineal *aleja* las muestras de la moda izquierda opuesta y desplaza la media final hacia fuera hasta $1.03$ y $1.08$.

<!--en:54fd97ba-->
::: {.slide title="Repaso de conceptos: score matching, DDIM y guiado"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:00903f92-->
Comprobar la comprensión del score matching y los muestreadores de difusión:

<!--en:8dfdd261-->
1. **Pérdida DSM distinta de cero:** Se entrena una red de score de gran capacidad con datos de dimensión $d = 100$ a un nivel de ruido $\sigma = 0.1$, y la pérdida DSM $2J_{\text{DSM}}$ se estabiliza en una meseta cerca de $9{,}800$. ¿Indica esta pérdida elevada un subajuste?

<!--en:c5957d32-->
2. **Eliminador de ruido de Tweedie:** Dada una observación ruidosa $\tilde{\mathbf{x}}$ con escala de ruido $\sigma = 0.5$ en la que el score aprendido vale $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = (+4, -2)$, ¿cuál es la estimación MMSE $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$?

<!--en:3a916364-->
3. **Combinación lineal de CFG:** En el guiado sin clasificador con escala $\gamma = 7.5$, ¿qué pesos se asignan al score condicional $\mathbf{s}_y$ y al score no condicional $\mathbf{s}_\varnothing$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:1b79ae84-->
1. **No.** Según el lema de regresión, el mínimo irreducible del riesgo de Bayes es $\frac{d}{\sigma^2} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = \frac{100}{0.01} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = 10{,}000 - \mathbb{E}\|\nabla\log p_\sigma\|^2$. Una pérdida de $9{,}800$ puede corresponder a un ajuste globalmente óptimo.

<!--en:e7974a6b-->
2. Por la fórmula de Tweedie, $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2 \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + 0.25\,(4, -2) = \tilde{\mathbf{x}} + (1, -0.5)$.

<!--en:dee76533-->
3. $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y = -6.5\,\mathbf{s}_\varnothing + 7.5\,\mathbf{s}_y$ (una extrapolación lineal más allá de $\mathbf{s}_y$ en dirección opuesta a $\mathbf{s}_\varnothing$).

<!--en:0e956392-->
::: {.slide title="Resumen: score matching y muestreadores de difusión"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:ac413e33-->
| Método / Teorema | Fórmula matemática | Función y características prácticas |

<!--en:274f0faa-->
| **Identidad de Hyvärinen (ISM)** | $\mathbb{E}_p\big[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2 + \nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}\big] + C$ | Elimina el término desconocido $\nabla\log p$, pero requiere $O(d)$ pasadas hacia atrás para $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ |

<!--en:a38de083-->
| **Teorema de Vincent (DSM)** | $\frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \boldsymbol{\epsilon}/\sigma_t\big\|^2$ | Regresión sin traza sobre $-\boldsymbol{\epsilon}/\sigma_t$; la pérdida mínima óptima es $\frac{d}{\sigma_t^2} - \mathbb{E}\|\nabla\log p_t\|^2$ |

<!--en:8979db5a-->
| **Fórmula de Tweedie** | $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\nabla\log p_\sigma(\tilde{\mathbf{x}})$ | Convierte cualquier predictor de score o de ruido en el eliminador de ruido MMSE de puntos limpios |

<!--en:f5b8f8ac-->
| **Proceso directo y pérdida de DDPM** | $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$, $w(t) = \sigma_t^2$ | Transiciones discretas exactas de la VP-SDE; el peso $\sigma_t^2$ cancela el mínimo $1/\sigma_t^2$ |

<!--en:47d4fb7d-->
| **Salto determinista de DDIM** | $\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ | Euler explícito sobre la ODE de flujo de probabilidad VP en coordenadas $(\bar{\sigma}, \bar{\mathbf{x}})$ |

<!--en:31944f5b-->
| **Guiado sin clasificador** | $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$ | Amplifica la dirección de la clase mediante la regla de Bayes; $\gamma > 1$ rompe la cota de curvatura $1/\sigma_t^2$ |
