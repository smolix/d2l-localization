<!--en:a8bb76ca-->
# Eliminación de ruido y score

<!--en:75d7c82e-->
Una red entrenada mediante error cuadrático aprende la esperanza condicional de su valor objetivo dada su entrada (:numref:`sec_gan_beyond`). Al corromper un punto de datos limpio $\mathbf{x}_0 \sim p$ con ruido gaussiano isotrópico $\sigma \boldsymbol\epsilon$ para formar $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$, el modelo de eliminación de ruido (en inglés, denoiser) óptimo por mínimos cuadrados es, por tanto, la media a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. Según la *fórmula de Tweedie* :cite:`Robbins.1956,Miyasawa.1961,Efron.2011`, esta media a posteriori queda determinada directamente por el gradiente de la log-densidad de los datos con ruido, $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, conocido como la función *score*. Además, :citet:`Vincent.2011` demostró que entrenar una red por regresión sobre el score del núcleo (en inglés, kernel) de perturbación gaussiana ajusta $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ sin necesidad de acceder a la densidad subyacente de los datos $p$.

<!--en:15fee751-->
Aprender el score en lugar de la densidad misma evita la constante de normalización intratable que requieren los modelos basados en energía, al tiempo que proporciona el campo vectorial necesario para generar muestras mediante MCMC basado en gradientes, como la dinámica de Langevin. En esta sección presentamos primero una mezcla de gaussianas bidimensional en la que la densidad, el score y la media a posteriori son exactos en todo nivel de ruido. Usamos este benchmark para verificar la fórmula de Tweedie, analizar por qué un modelo de score entrenado en un único nivel de ruido $\sigma$ no puede resolver al mismo tiempo la estructura local de los modos y sus pesos globales y, por último, aplicar la eliminación de ruido de un solo nivel a imágenes de Fashion-MNIST.

<!--en:5a419206-->
## El ejemplo a lo largo del capítulo

<!--en:d04fb858-->
Queremos una distribución en la que todas las magnitudes del capítulo sean exactas en cada nivel de ruido, de modo que cada campo aprendido y cada muestreador se puedan comprobar frente al valor exacto. Una mezcla de gaussianas en el plano sirve para ello. La nuestra tiene tres componentes con medias $(-2.5, -1.5)$, $(2.5, -1.5)$ y $(0, 2.5)$, pesos de la mezcla $\pi_k = 0.5, 0.3, 0.2$ y una desviación estándar común $s = 0.5$ por coordenada. Los modos están muy separados en comparación con su anchura, de modo que la densidad presenta valles profundos entre ellos, y los pesos desiguales dan al muestreador algo en lo que equivocarse.

<!--en:372928da-->
El *score* de una densidad $p$ es el gradiente de su logaritmo, $\nabla \log p(\mathbf{x})$, un campo vectorial que apunta en la dirección en la que la densidad crece más rápido. Para la mezcla $p(\mathbf{x}) = \sum_k \pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})$ tiene la forma

<!--en:f139bcdd-->
Cada componente atrae al punto hacia su propia media, y estas atracciones se promedian con las *responsabilidades* $r_k(\mathbf{x})$, las probabilidades a posteriori de que $\mathbf{x}$ proceda de la componente $k$ (:numref:`fig_diffusion-score-field`). Los pesos $\pi_k$ intervienen solo a través de las responsabilidades. Cerca de un modo, una responsabilidad se aproxima a uno sean cuales sean los pesos, por lo que estos solo modifican el score en los valles, donde hay pocos puntos. Esta observación parece inofensiva, pero determinará qué puede aprender un modelo de score.

<!--en:5cf19119-->
![El score es el gradiente de la log-densidad. Izquierda: una densidad bimodal en una dimensión (arriba) y su score (abajo), nulo en ambos modos y en el valle entre ellos. Derecha: el ejemplo a lo largo del capítulo, con su densidad representada mediante curvas de nivel sombreadas y su campo de score mediante flechas que apuntan hacia los modos (con la longitud de las flechas recortada).](../img/mdl-diffusion-score-field.svg)

<!--en:2642f573-->
Una mezcla de gaussianas con ruido sigue siendo una mezcla de gaussianas. Añadir ruido gaussiano de desviación estándar $\sigma$ a una realización aleatoria suma $\sigma^2$ a la varianza de cada componente, de modo que $s^2$ pasa a ser $s^2 + \sigma^2$, y la densidad, el score y la media a posteriori tienen forma cerrada en todo nivel de ruido. La clase siguiente evalúa las tres cantidades; su argumento `alpha`, un factor de escala sobre el punto limpio, permanece igual a uno hasta la próxima sección.

<!--en:deb00be0-->
A lo largo del capítulo, los muestreadores aplicados a esta mezcla se evalúan con los mismos criterios: la log-verosimilitud negativa media de sus puntos bajo la densidad verdadera y tres números que devuelve `summary`. Los *pesos de los modos* contabilizan cada punto en su media más cercana. Los *puntos alejados* (en inglés, strays) son la fracción de puntos situados a una distancia superior a $3s = 1.5$ de todas las medias. La *dispersión* (en inglés, spread) es la distancia cuadrática media de los puntos restantes a su media más cercana; como ignora los puntos alejados, nunca puede superar $(3s)^2 = 2.25$, y un muestreador demasiado ancho se refleja principalmente en los puntos alejados.

<!--en:9a67eaa1-->
Para comparar visualmente nubes de puntos 2D junto con estos resúmenes numéricos, `scatter_panels` representa uno o más conjuntos de muestras uno junto a otro en ejes compartidos (con la opción de superponer en gris claro un conjunto de datos de referencia `data`):

<!--en:b01a27a7-->
¿Qué debería imprimir un muestreador perfecto? Los pesos $0.5$, $0.3$ y $0.2$, salvo el ruido de muestreo. En dos dimensiones, la distancia al cuadrado de una realización aleatoria gaussiana respecto a su media sigue una distribución exponencial de media $2s^2 = 0.5$, por lo que una fracción $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\%$ de los puntos queda alejada y la dispersión del resto está ligeramente por debajo de $0.5$. Lo comprobamos con 2000 realizaciones aleatorias, el conjunto de entrenamiento de los experimentos bidimensionales de esta sección.

<!--en:866ab11a-->
La salida sobre estas realizaciones aleatorias coincide con lo que predijimos. Estos son los valores a los que aspira todo muestreador sobre la mezcla. La log-verosimilitud negativa requiere cierta cautela. La entropía de la mezcla es de unos $2.5$ nats por punto: ningún modelo de densidad obtiene en promedio un valor menor sobre datos nuevos, y los puntos de un muestreador correcto alcanzan aproximadamente ese valor bajo $p$. Para un muestreador se trata de un objetivo, no de una cota que deba superarse: los puntos concentrados en los modos obtienen valores menores y los situados en los valles, mayores.

<!--en:7c167b7d-->
## El modelo de eliminación de ruido óptimo

<!--en:97ee1d18-->
La regresión planteada al comienzo admite dos valores objetivo naturales: el punto limpio y un vector que apunta hacia él. La identidad que relaciona sus minimizadores es el resultado más importante de esta sección.

<!--en:c64fb05a-->
### El ruido y el objetivo de regresión

<!--en:8ceacdf9-->
Elijamos un nivel de ruido $\sigma > 0$, extraigamos un punto limpio $\mathbf{x}_0 \sim p$ y ruido gaussiano estándar $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, y formemos el punto ruidoso $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$. Su densidad $p_\sigma$ es la densidad de los datos suavizada por una gaussiana de anchura $\sigma$, positiva y suave en todo el espacio incluso cuando $p$ no lo es. Un modelo de eliminación de ruido $D$ se entrena para minimizar $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$. El error cuadrático se minimiza con la media condicional del valor objetivo dada la entrada, como recordamos al inicio de esta sección (:numref:`sec_gan_beyond`), por lo que el modelo de eliminación de ruido óptimo es la *media a posteriori* $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$: el promedio de los puntos limpios que podrían haber producido $\tilde{\mathbf{x}}$, ponderados según la probabilidad de haberlo generado.

<!--en:27ec3d73-->
La misma regresión puede apuntar a un objetivo distinto. Dado el punto limpio, el punto ruidoso sigue una distribución gaussiana a su alrededor, y el score de esta densidad condicional es

<!--en:01bd9008-->
un vector que apunta desde el punto ruidoso de vuelta al punto limpio. El *denoising score matching* ajusta un campo vectorial $\mathbf{s}_{\boldsymbol\theta}$ a este vector mediante regresión :cite:`Vincent.2011`:

<!--en:d6e52403-->
El minimizador vuelve a ser una media condicional, ahora del score condicional, y el teorema de Vincent lo identifica: *el score de los datos con ruido es la media a posteriori del score condicional*,

<!--en:55cd4860-->
La demostración se reduce a dos líneas aplicando la regla de Bayes. La densidad con ruido es la densidad limpia suavizada por el ruido, $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0$. Derivamos bajo el signo integral, escribimos el gradiente del núcleo como el núcleo multiplicado por el gradiente de su logaritmo y dividimos por $p_\sigma(\tilde{\mathbf{x}})$:

<!--en:88f14be5-->
La fracción corresponde a la regla de Bayes para la distribución a posteriori $p(\mathbf{x}_0 \mid \tilde{\mathbf{x}})$, de modo que el miembro derecho es la media a posteriori del score condicional, es decir, la :eqref:`eq_diffusion-posterior-mean-score`. Nada en esas dos líneas utiliza que el ruido sea gaussiano; las condiciones bajo las cuales el gradiente puede entrar en la integral se encuentran en la :numref:`sec_mdl-denoising-score-matching`.

<!--en:f74c7fc4-->
La regresión sobre objetivos por pares ajusta, por tanto, el score de $p_\sigma$, que nunca llegamos a escribir explícitamente. Esta es la razón por la que en este capítulo podemos entrenar generadores mediante regresión: no podemos evaluar el score de los datos, pero sí el del ruido que añadimos nosotros mismos.

<!--en:bc53a216-->
### Fórmula de Tweedie

<!--en:40d693bf-->
Las dos regresiones, sobre el punto limpio y sobre $-\boldsymbol\epsilon/\sigma$, tienen objetivos relacionados mediante la aplicación $\mathbf{x}_0 \mapsto (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$, que es afín una vez dado $\tilde{\mathbf{x}}$, por lo que sus minimizadores (dos medias condicionales) quedan relacionados por la misma aplicación. Al despejar la media a posteriori se obtiene la *fórmula de Tweedie* :cite:`Efron.2011`,

<!--en:701440a2-->
El mejor modelo de eliminación de ruido da un paso de tamaño $\sigma^2$ en la dirección ascendente del score de la densidad con ruido (:numref:`fig_mdl-dyn-tweedie`). Un modelo de eliminación de ruido, un score y un predictor de ruido son, por tanto, tres formas de escribir una misma media a posteriori:

<!--en:8f3284ac-->
Una red entrenada para producir cualquiera de las tres cantidades determina las otras dos.

<!--en:5bfb0b69-->
El caso más sencillo muestra qué hace este paso. Supongamos que los datos son gaussianos, $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$. Entonces $p_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ tiene score $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$, y la fórmula de Tweedie da

<!--en:b9a9329e-->
El modelo de eliminación de ruido contrae el desplazamiento ruidoso respecto a la media en un factor $v/(v + \sigma^2)$, y la varianza a posteriori por coordenada es $v\sigma^2/(v + \sigma^2)$. Con $v = s^2 = 0.25$ y $\sigma = 0.3$ el factor es $0.74$, y el error cuadrático por coordenada baja de $\sigma^2 = 0.09$ a $0.066$. Lejos de los valles, la media a posteriori del ejemplo a lo largo del capítulo es esta contracción (en inglés, shrinkage) hacia la media más cercana, por lo que en las dos coordenadas de un punto la eliminación de ruido debería reducir el error cuadrático de $0.18$ a aproximadamente $0.13$.

<!--en:c2060065-->
### Un score entrenado

<!--en:9935cb26-->
¿Iguala un score aprendido a este modelo óptimo de eliminación de ruido? Para averiguarlo necesitamos una red, y en este capítulo usamos un pequeño MLP para todos los experimentos bidimensionales. Además del punto, recibe senos y cosenos del nivel de ruido (a partir de la próxima sección, de un tiempo $t \in [0, 1]$ a lo largo de un camino desde los datos hasta el ruido). Aquí el nivel es fijo y estas características no tienen efecto. A partir de la próxima sección, una misma red sirve para todos los niveles y debe distinguir niveles próximos, por lo que las frecuencias van de 1 a 64 radianes por unidad de $t$, y las características más rápidas completan unos diez periodos en $[0, 1]$. Las codificaciones posicionales de la :numref:`sec_positional-information`, diseñadas para posiciones enteras de tokens del orden de miles, resultarían casi constantes o lineales en este intervalo. Los generadores en pocos pasos de la :numref:`sec_diffusion-few-step` vuelven a reducir las frecuencias, por un motivo que se explica allí.

<!--en:9ffdeccd-->
Un único bucle de entrenamiento sirve para todo el capítulo: Adam sobre un minilote nuevo con ruido nuevo en cada paso. También mantiene una media móvil exponencial (en inglés, exponential moving average, EMA) de los pesos, que cobra importancia a partir de la :numref:`sec_diffusion-images`; su cadena de documentación enumera el resto de las opciones.

<!--en:cc58a369-->
Para la mezcla, una red con dos capas ocultas de 128 unidades minimiza la :eqref:`eq_diffusion-dsm` durante 2000 pasos, cada uno sobre 256 de los 2000 puntos de entrenamiento con ruido nuevo, y conservamos el score entrenado como una función únicamente del punto.

<!--en:e4b2a173-->
Con $\sigma = 0.3$, añadimos ruido a 20 000 puntos nuevos y comparamos tres estimaciones del punto limpio: el propio punto ruidoso, la media a posteriori exacta y el paso de Tweedie con el score entrenado.

<!--en:42e51d7d-->
La media a posteriori exacta reduce el error cuadrático de $0.18$ a aproximadamente $0.13$, como predijo el caso gaussiano, y el paso de Tweedie con el score entrenado se queda a cerca de un uno por ciento de ella. Tras 2000 pasos sobre 2000 puntos, la red es un modelo de eliminación de ruido casi óptimo y, por tanto, un score utilizable.

<!--en:65c52458-->
Como score, resulta algo menos preciso de lo que parece. El score entra en el modelo de eliminación de ruido multiplicado por $\sigma^2 = 0.09$, y en esperanza el exceso de error del paso de Tweedie sobre la media a posteriori es exactamente $\sigma^4$ veces el error cuadrático medio del score; el término cruzado se anula porque el error de la media a posteriori tiene promedio cero dado $\tilde{\mathbf{x}}$. La diferencia de alrededor de $0.001$ corresponde así a un error del score $\tfrac12\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$ de aproximadamente $0.06$. Un modelo de eliminación de ruido puede parecer casi perfecto mientras su score se desvía de forma visible, y es el score lo que sigue un muestreador.

<!--en:24331c68-->
### Scores y constantes de normalización

<!--en:931ccc28-->
¿Por qué aprender un score en lugar de una densidad? Una red con una salida escalar $E_{\boldsymbol\theta}$, llamada *energía*, define una densidad mediante un *modelo basado en energía*,

<!--en:91603da5-->
La constante de normalización es lo que da sentido al aprendizaje: como la masa total es fija, aumentar la densidad en los puntos de entrenamiento la reduce en el resto del espacio. Por desgracia, $Z_{\boldsymbol\theta}$ es una integral sobre todo el espacio de entrada que cambia en cada actualización, y el gradiente de la log-verosimilitud contiene $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$, una esperanza que debe estimarse muestreando del modelo, en la práctica con una cadena de Markov. El score ni siquiera ve $Z_{\boldsymbol\theta}$, porque $Z_{\boldsymbol\theta}$ no depende de $\mathbf{x}$: $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta} = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}$.

<!--en:ea31d3ae-->
Un campo $\mathbf{s}$ se compara con los datos mediante la *divergencia de Fisher*, la distancia cuadrática media entre ambos campos donde se concentran los datos:

<!--en:5f365f80-->
Esta expresión contiene el score desconocido de los datos, que la *identidad de Hyvärinen* :cite:`Hyvarinen.2005` elimina mediante integración por partes: salvo una constante, $D_{\mathrm{F}}$ es igual a $\mathbb{E}_{p}[\tfrac12\|\mathbf{s}\|^2 + \nabla \cdot \mathbf{s}]$, un promedio sobre los datos sin constante de normalización y sin cadena (:numref:`sec_mdl-score-matching`). Su segundo término, $\nabla \cdot \mathbf{s}$, la traza de la matriz jacobiana de $\mathbf{s}$, cuesta una pasada hacia atrás por cada dimensión de entrada, demasiadas para imágenes. La eliminación de ruido suprime también ese costo: por el teorema de Vincent, la :eqref:`eq_diffusion-dsm` coincide con la divergencia de Fisher respecto a $p_\sigma$ salvo una constante.

<!--en:1dbdba49-->
## Límites de un único nivel de ruido

<!--en:9f81cb71-->
Un modelo de eliminación de ruido entrenado con un único nivel de ruido proporciona el score de una distribución suavizada, $p_\sigma$. Para muestrear de $p$ necesitamos el score de $p$, de modo que la primera cuestión es qué valor de $\sigma$ elegir.

<!--en:4c99c160-->
### Elección del nivel de ruido

<!--en:883be293-->
Un nivel de ruido pequeño presenta dos problemas. El primero es estadístico. En datos con una densidad suave, como el ejemplo a lo largo del capítulo, el valor objetivo $-\boldsymbol\epsilon/\sigma$ crece como $1/\sigma$ mientras que el score al que promedia permanece acotado; así, para $\sigma$ pequeño, el valor objetivo es casi todo ruido y la red lo ajusta mal. Incluso el score exacto deja en la pérdida la varianza del valor objetivo en torno a su media condicional, y en $d$ dimensiones este límite inferior crece como $d/\sigma^2$ a medida que $\sigma$ disminuye (:numref:`sec_mdl-denoising-score-matching`). Por tanto, que la pérdida de eliminación de ruido se estabilice muy por encima de cero no indica que la red sea mala.

<!--en:2db2f752-->
El segundo problema cobra mayor importancia en las imágenes, que, según se cree, se sitúan cerca de un conjunto de baja dimensión dentro del espacio de píxeles :cite:`Bengio.Courville.Vincent.2013`. Tomemos el caso extremo de datos situados sobre una recta en el plano. El ruido ensancha la recta hasta formar una banda a través de la cual $p_\sigma$ es una distribución gaussiana de varianza $\sigma^2$, de modo que el score transversal a la banda vale $-\tilde{x}_2/\sigma^2$ a una distancia $\tilde{x}_2$ de la recta (ejercicio :exref:`ex_denoising-data-on-a-line`). Su pendiente, $-1/\sigma^2$, crece sin cota cuando $\sigma \to 0$. En sentido transversal a la banda, el valor objetivo $-\epsilon_2/\sigma$ coincide exactamente con este score, por lo que allí el problema no es el ruido: la red debe representar un campo que se convierte en un precipicio al atravesar el conjunto de datos, mientras que a lo largo de este los valores objetivo son casi todo ruido.

<!--en:1b0d2c5e-->
Un nivel de ruido grande presenta el problema opuesto. La regresión está bien condicionada, pero su solución es el score de $p_\sigma$, no el de $p$. Para una componente gaussiana $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$ en $d$ dimensiones, los dos scores son $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ y $-(\mathbf{x} - \boldsymbol\mu)/s^2$, y al promediar la norma al cuadrado de su diferencia respecto a $p$ se obtiene el sesgo

<!--en:fddbf6a0-->
Al principio, el sesgo crece como $\sigma^4$. Para $s = 0.5$ y $d = 2$ vale $0.0004$ en $\sigma = 0.05$, $0.28$ en $\sigma = 0.3$ y $2.6$ en $\sigma = 1$, y la mezcla bien separada presenta casi los mismos valores. Al dividirlo por la magnitud del score limpio, $\tfrac12 \mathbb{E}_p\|\nabla \log p\|^2 = d/(2s^2)$, se obtiene $(\sigma^2/(s^2 + \sigma^2))^2$, que solo depende de $\sigma/s$. El score suavizado se mantiene dentro de un $10\%$ del limpio, en raíz cuadrática media, mientras $\sigma < s/3 \approx 0.17$, de modo que cabe esperar que el sesgo empiece a notarse cerca de ese valor.

<!--en:17233bb2-->
Entre ambos problemas debería existir un nivel óptimo. Entrenamos una red en cada uno de los siete niveles desde $0.05$ hasta $1$, con dos semillas, y estimamos la divergencia de Fisher (:eqref:`eq_diffusion-esm`) de cada una respecto al score limpio sobre 20 000 puntos de prueba, junto con el sesgo del score suavizado exacto.

<!--en:1bb1199e-->
El error aprendido describe una U. A la derecha sigue la curva del sesgo, con una diferencia de alrededor de $0.1$ a partir de $\sigma = 0.5$: las redes ajustan bien sus valores objetivo suavizados, pero esos valores objetivo son incorrectos. A la izquierda vuelve a subir aunque el sesgo desaparezca, porque los valores objetivo son casi todo ruido, y en esa región la segunda semilla cambia algunos errores en la mitad o más. El mejor nivel se sitúa entre $\sigma = 0.1$ y $0.2$, entre un quinto y dos quintos de la anchura de la componente y cerca del valor $s/3$ de la regla del sesgo, con un error de entre $0.15$ y $0.25$ aproximadamente. Esa es la regla para un único nivel: medir $\sigma$ en unidades de la escala de los datos y elegir el valor más pequeño que la red sea capaz de ajustar.

<!--en:787bf668-->
### Ceguera ante los pesos de los modos

<!--en:da5fd3bc-->
Un error de $0.2$ en la divergencia de Fisher parece pequeño, pero ¿pequeño en comparación con qué? Comparemos el ejemplo a lo largo del capítulo con su copia de pesos iguales. Un modelo con esos pesos incorrectos pierde $0.07$ nats de verosimilitud por punto, que es su divergencia de Kullback-Leibler. Sin embargo, su score solo difiere del verdadero a través de las responsabilidades de la :eqref:`eq_diffusion-mixture-score`, que únicamente cambian en los valles, donde $p$ es casi cero; por ello, la divergencia de Fisher, al ser un promedio bajo $p$, apenas percibe la diferencia.

<!--en:2e897aa0-->
Calculamos ambas divergencias mediante cuadratura en una cuadrícula de $721 \times 721$ en lugar de hacerlo por muestreo, porque el integrando de Fisher se concentra en los valles, donde caen pocas realizaciones aleatorias de Monte Carlo, y repetimos después la comparación suavizando ambas mezclas con el mismo ruido.

<!--en:2c45aac2-->
Entre las mezclas limpias, la divergencia de Fisher es de aproximadamente $10^{-5}$, cuatro órdenes de magnitud por debajo de los errores de las redes entrenadas, ninguna de las cuales bajó de $0.1$, mientras que la divergencia KL es de $0.07$ nats. Por tanto, un modelo de score entrenado cerca de los datos limpios no puede aprender los pesos: un campo con los pesos incorrectos se ajusta igual de bien que uno con los pesos correctos (:numref:`sec_mdl-fisher-divergence`; ejercicio :exref:`ex_mdl-divergences-distances-score-blindness` de la :numref:`sec_mdl-scores`). Un score puede ser excelente cerca de los datos y, sin embargo, no saber nada sobre la frecuencia con que aparece cada modo.

<!--en:70fc4225-->
El ruido hace visibles los pesos. A medida que $\sigma$ crece, las componentes se extienden hacia los valles (:numref:`fig_diffusion-noise-ladder`), las responsabilidades difieren allí donde $p_\sigma$ tiene masa y la divergencia de Fisher sube hasta aproximadamente $10^{-3}$ en $\sigma = 0.5$ y $10^{-2}$ en $\sigma = 1$, mientras que la divergencia KL apenas cambia. Incluso en $\sigma = 1$, esta divergencia de Fisher es más de diez veces menor que cualquier error del barrido de valores, por lo que el ruido por sí solo no facilita el aprendizaje de los pesos. Lo primero que cambia es que las cadenas pueden cruzar los valles.

<!--en:2e457a0d-->
![El ejemplo a lo largo del capítulo suavizado por ruido gaussiano de desviación estándar $\sigma$ creciente; las cruces marcan las medias de las componentes. A medida que $\sigma$ crece, los valles entre los modos se rellenan hasta que, en $\sigma = 2$, solo queda un único abultamiento ancho.](../img/mdl-diffusion-noise-ladder.svg)

<!--en:55a61c67-->
### Muestreo con un score

<!--en:e7291aa6-->
Un score basta para extraer muestras, y la forma más sencilla de hacerlo tiene más de un siglo. Paul Langevin formuló una ecuación de este tipo en 1908 para una partícula en un fluido, empujada por una fuerza y golpeada al azar por las moléculas que la rodean. En forma discreta, la *dinámica de Langevin* parte de cualquier punto y repite

<!--en:f0f7975e-->
con un tamaño de paso $h$ pequeño. La deriva desplaza el punto en la dirección creciente de la log-densidad y el ruido evita que colapse sobre un modo. En el límite de tiempo continuo, $p$ es la distribución estacionaria siempre que $\mathbf{s} = \nabla \log p$ (:numref:`sec_mdl-langevin-sampling`), y una cadena que se ejecute durante suficiente tiempo olvida su punto de partida. La actualización discreta es ligeramente inexacta: para una gaussiana de varianza $v$, su varianza estacionaria es $v/(1 - h/(4v))$, un exceso del cinco por ciento para las componentes del ejemplo con $h = 0.05$. Nada en la actualización hace referencia a una densidad, de modo que cualquier campo vectorial puede guiarla, incluido uno entrenado que no sea el gradiente de ninguna función.

<!--en:e6993ce0-->
Iniciamos 2000 cadenas desde $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$, de modo que cada modo recibe aproximadamente un tercio de ellas, y ejecutamos 2000 pasos con $h = 0.05$ usando cinco campos: el score exacto de $p$; los scores exactos de $p_\sigma$ en $\sigma = 1$ y en $\sigma = 0.3$, mostrados como `p_1` y `p_0.3`; y las dos redes del barrido de valores entrenadas con $\sigma = 0.3$, empleadas como si fueran el score de $p$. El campo exacto en $0.3$ es el que entrenamos a las redes para imitar, por lo que permite distinguir qué parte de su comportamiento se debe al nivel de ruido y qué parte les es propia.

<!--en:3b3a0aa3-->
Con el score exacto de $p$, ¿deberían terminar las cadenas con los pesos $0.5$, $0.3$ y $0.2$? Deberían hacerlo si 2000 pasos bastan para que una cadena olvide su punto de partida. Las cadenas con $\sigma = 1$ deberían muestrear $p_\sigma$, cuyas componentes tienen varianza $s^2 + \sigma^2 = 1.25$ por coordenada, cinco veces la de $p$. El cálculo para el muestreador perfecto, con $2 \cdot 1.25$ en lugar de $2s^2$, predice un $e^{-2.25/2.5} \approx 41\%$ de puntos alejados y una dispersión cercana a $1$, apenas el doble de la de los datos.

<!--en:c8a5226a-->
El score exacto de $p$ conduce cada cadena hacia un modo con la dispersión local adecuada, pero los pesos de los modos permanecen en sus valores iniciales ($\approx 1/3$ cada uno). Como los valles entre modos se sitúan de 10 a 12 nats por encima de los modos en $-\log p$, el tiempo de escape de Kramers esperado es del orden de $10^6$ pasos con $h = 0.05$ (ejercicio :exref:`ex_denoising-escaping-mode`); 2000 pasos no bastan para mezclar entre modos. Por el contrario, con $\sigma = 1$ el ruido rellena los valles, lo que permite que las cadenas se mezclen y recuperen los pesos verdaderos ($0.5, 0.3, 0.2$), aunque muestrean la distribución ancha $p_1$ (con varianza por componente $s^2 + \sigma^2 = 1.25$, lo que produce un $\approx 41\%$ de puntos alejados y una dispersión cercana a $1$).

<!--en:da97d00d-->
Las redes entrenadas con $\sigma = 0.3$ aproximan el score de $p_{0.3}$ (varianza por componente de $0.34$, un $\approx 4\%$ de puntos alejados y una dispersión $\approx 0.6$). Aunque el score exacto de $p_{0.3}$ apenas mezcla a través de sus barreras de 7 a 9 nats en 2000 pasos (desplaza el modo de mayor peso en $0.03$ como máximo), las redes aprendidas trasladan más masa entre modos porque sus errores de aproximación en los valles con pocos datos crean canales de deriva artificiales.

<!--en:f7f7c739-->
Así pues, un único nivel de ruido afronta un compromiso fundamental: un $\sigma$ pequeño conserva modos nítidos pero atrapa las cadenas y deja la divergencia de Fisher ciega ante los pesos de los modos, mientras que un $\sigma$ grande mezcla con rapidez entre modos pero muestrea una densidad muy suavizada. La :numref:`sec_diffusion-gaussian-paths` resuelve este dilema mediante un recocido a lo largo de todos los niveles de ruido, de grueso a fino.

<!--en:8b205eab-->
## Eliminación de ruido en imágenes

<!--en:204e861a-->
¿Funciona algo de esto fuera del plano? Nada en la pérdida de eliminación de ruido depende de la dimensión de los datos, de modo que se aplica a imágenes sin cambios. Lo que perdemos es la referencia exacta: no podemos calcular la media a posteriori de las imágenes, así que comparamos la red con el mejor modelo de eliminación de ruido que sí podemos calcular, uno lineal. Usamos Fashion-MNIST (:numref:`sec_fashion_mnist`) con valores de píxel escalados a $[-1, 1]$, que cargamos y mostramos con dos pequeñas funciones auxiliares, y ruido de desviación estándar $\sigma = 0.5$. La red consta de cuatro convoluciones de $3 \times 3$ con 32 canales y activaciones SiLU; la entrenamos con el mismo bucle que la red de score durante 600 pasos, con minilotes de 128 imágenes y ruido nuevo en cada paso. Repetimos el entrenamiento con dos semillas distintas para acompañar cualquier resultado con una segunda ejecución. Como predice el ruido $\boldsymbol\epsilon$, según la :eqref:`eq_diffusion-three-predictions` su salida dividida entre $-\sigma$ es un score de las imágenes ruidosas en $784$ dimensiones, obtenido sin escribir nunca una densidad, y $\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ es la imagen sin ruido.

<!--en:e276f188-->
Con esas funciones auxiliares listas, cargamos las imágenes de Fashion-MNIST en $[-1, 1]$, definimos la función objetivo de predicción del ruido `noise_loss` con $\sigma = 0.5$ y entrenamos con dos semillas el modelo convolucional de eliminación de ruido de cuatro capas durante 600 pasos mediante `d2l.train_regression`:

<!--en:54cf8736-->
La pérdida, es decir, el error cuadrático del ruido predicho por píxel, se estabiliza cerca de $0.12$ para ambas semillas, muy por encima de cero. Al multiplicarla por $\sigma^2 = 0.25$ obtenemos el error cuadrático de la imagen sin ruido, de unos $0.03$ por píxel; la prueba siguiente lo confirma en imágenes que la red no ha visto.

<!--en:5d429226-->
Pasemos ahora a la referencia, el mejor modelo *lineal* de eliminación de ruido. Si las imágenes fueran gaussianas con media $\boldsymbol\mu$ y covarianza $\boldsymbol\Sigma$, la fórmula de Tweedie produciría la contracción del caso gaussiano anterior, a lo largo de cada vector propio de $\boldsymbol\Sigma$ con su propio factor $\lambda/(\lambda + \sigma^2)$:

<!--en:c8bc8e0b-->
Este *filtro de Wiener* conserva las direcciones en las que las imágenes varían más que el ruido y suprime las demás; es el mejor modelo afín de eliminación de ruido para cualquier distribución con esta media y covarianza (ejercicio :exref:`ex_denoising-linear-denoiser`). Estimamos $\boldsymbol\mu$ y $\boldsymbol\Sigma$ a partir de las 60 000 imágenes de entrenamiento y comparamos el error cuadrático por píxel de la entrada ruidosa, el filtro de Wiener y ambas redes en 1000 imágenes de prueba; junto a cada promedio, la celda imprime su error estándar sobre las imágenes. Las filas de la figura muestran imágenes limpias, sus versiones con ruido, la salida del filtro y la de la primera red.

<!--en:2296cf05-->
La entrada ruidosa tiene un error cuadrático por píxel de $\sigma^2 = 0.25$, el filtro lineal óptimo (de Wiener) alcanza $\approx 0.045$ y ambas redes convolucionales de cuatro capas llegan a $\approx 0.031$ (un $30\%$ menos de error, una diferencia superior a 20 errores estándar). Mientras que el filtro de Wiener contrae cada imagen hacia un único subespacio lineal global y deja bordes borrosos y grano en el fondo, la red convolucional proyecta los puntos ruidosos hacia la variedad no lineal de las imágenes de prendas (compárese con el ejercicio :exref:`ex_denoising-data-on-a-line`). Sin embargo, como la media a posteriori promedia todas las imágenes limpias compatibles con $\tilde{\mathbf{x}}$, las texturas finas de alta frecuencia destruidas por el ruido siguen sustituyéndose por un promedio suave. Para convertir un modelo de eliminación de ruido en un generador que conserve la nitidez es necesario integrar a través de distintos niveles de ruido (:numref:`sec_diffusion-gaussian-paths` y :numref:`sec_diffusion-integration`).

<!--en:30ac03ff-->
## Resumen

<!--en:bc779829-->
Minimizar el error cuadrático de eliminación de ruido $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ para $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ recupera la media a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$. Por el teorema de Vincent y la fórmula de Tweedie, $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$, de modo que predecir el punto limpio $\hat{\mathbf{x}}_0$, el ruido $\hat{\boldsymbol\epsilon}$ y el score $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$ son reparametrizaciones afines de una misma esperanza condicional. Aprender el score evita tanto la constante de normalización intratable $Z_{\boldsymbol\theta}$ de los modelos basados en energía como la traza de la matriz jacobiana $\nabla \cdot \mathbf{s}$ del score matching explícito. Sin embargo, un único nivel de ruido $\sigma$ impone un fuerte compromiso: un $\sigma$ pequeño produce valores objetivo de alta varianza, gradientes muy pronunciados cerca de variedades de datos de baja dimensión, ceguera de la divergencia de Fisher respecto a los pesos de los modos y cadenas de Langevin que no mezclan; en cambio, un $\sigma$ grande mezcla con rapidez y recupera los pesos de los modos, pero solo muestrea la densidad fuertemente suavizada $p_\sigma$.

<!--en:2294243a-->
## Ejercicios

<!--en:1ad13b34-->
1. **Aprendizaje sin normalización.** Considere el modelo unidimensional
   $\tilde{p}(x) = \exp(-E(x))$ con $E(x) = (x - \mu)^2 / (2 \tau^2)$,
   ajustado a datos $x_1, \ldots, x_n$ que toman al menos dos valores distintos.
    1. Maximice $\sum_i \log \tilde{p}(x_i)$ respecto a $\mu$ y $\tau$ sin
       normalizar. ¿Qué aspecto tiene $\tilde{p}$ lejos de los datos a medida que la
       función objetivo se acerca a su supremo?
    1. Repita el cálculo con el modelo normalizado $\tilde{p} / Z$. ¿Qué término de la
       función objetivo impide el fallo del primer apartado y cuál es el
       maximizador?
    1. La energía de una red suele terminar en una capa lineal con un sesgo de salida
       $c$. Demuestre que la densidad normalizada de la :eqref:`eq_diffusion-ebm` no
       depende de $c$. ¿Qué le hace a $c$ el ascenso de gradiente aplicado solo sobre
       $-\sum_i E_{\boldsymbol{\theta}}(\mathbf{x}_i)$?
   :exlabel:`ex_denoising-learning-without-normalization`

<!--en:6e8f9333-->
1. [code] **Estimación de la constante de normalización.** Una forma directa de calcular la
   constante de normalización $Z = \int e^{-E(\mathbf{x})}\, d\mathbf{x}$ de una energía
   es el muestreo por importancia (:numref:`sec_mdl-bayes-importance`): extraiga
   $\mathbf{x}_1, \ldots, \mathbf{x}_n$ de una distribución propuesta $q$ y promedie los
   pesos $w_i = e^{-E(\mathbf{x}_i)} / q(\mathbf{x}_i)$, cuya media es
   $Z$. Tome $E(\mathbf{x}) = \|\mathbf{x} - \mathbf{m}\|^2 / 2$, de modo que
   la distribución objetivo sea $\mathcal{N}(\mathbf{m}, \mathbf{I})$ salvo normalización,
   y la propuesta $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Deduzca
       $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \|\mathbf{m}\|^2 / 2)$ y
       demuestre con la función generadora de momentos de una gaussiana que
       $\mathbb{E}_q[w / Z] = 1$ y
       $\mathbb{E}_q[(w / Z)^2] = \exp(\|\mathbf{m}\|^2)$. Concluya que el
       error estándar relativo de la estimación con $n$ muestras es
       $\sqrt{(e^{\|\mathbf{m}\|^2} - 1) / n}$. ¿Cuántas muestras proporcionan un
       error relativo de $0.1$ cuando $\|\mathbf{m}\|^2 = 20$?
    1. Sea $\mathbf{m}$ el vector formado solo por unos en $d$ dimensiones, de modo que
       la propuesta esté desplazada solo una desviación estándar en cada coordenada.
       Con $n = 10^5$, estime $Z$ para $d \in \{2, 4, 8, 16, 32\}$, calcule
       el cociente entre la estimación y el valor verdadero $Z = (2\pi)^{d/2}$, así como el
       *tamaño efectivo de la muestra* $(\sum_i w_i)^2 / \sum_i w_i^2$, y compare
       ambas cantidades con las predicciones del primer apartado (el tamaño efectivo de la muestra
       debería acercarse a $n\, e^{-\|\mathbf{m}\|^2}$). ¿Por qué supera su predicción cuando
       $d$ es grande y qué implica esto para su uso como diagnóstico?
    1. Una imagen tiene cientos de miles de coordenadas. ¿Qué indican sus
       resultados sobre la estimación de la constante de normalización de un modelo basado en energía
       para imágenes y sobre su entrenamiento por máxima verosimilitud?
   :exlabel:`ex_denoising-log-normal-weight`

<!--en:da1e0253-->
1. **Datos sobre una recta.** Suponga que los datos están sobre el primer eje de coordenadas de
   $\mathbb{R}^2$, $\mathbf{x}_0 = (u, 0)$ con $u \sim q$ para una densidad suave y positiva
   $q$ sobre $\mathbb{R}$, de modo que $p$ no tiene densidad en $\mathbb{R}^2$.
    1. Demuestre que
       $p_\sigma(\tilde{\mathbf{x}}) = q_\sigma(\tilde{x}_1)\, \mathcal{N}(\tilde{x}_2;\, 0, \sigma^2)$,
       donde $q_\sigma$ es $q$ suavizada por $\mathcal{N}(0, \sigma^2)$, y
       escriba el score $\nabla \log p_\sigma$.
    1. Demuestre que la segunda componente del score tiene media de los cuadrados
       $1 / \sigma^2$ bajo $p_\sigma$ y pendiente $-1 / \sigma^2$ en
       $\tilde{x}_2$. ¿Qué ocurre con ambas magnitudes cuando $\sigma \to 0$ y qué
       supone esto para una red que debe representar el score con un nivel de ruido pequeño?
    1. Aplique la fórmula de Tweedie (:eqref:`eq_diffusion-tweedie`). ¿Qué le hace el
       modelo óptimo de eliminación de ruido a cada coordenada de $\tilde{\mathbf{x}}$ y
       qué operación geométrica realiza?
    1. Suponga ahora que los datos están en un subespacio lineal de dimensión $k$ de
       $\mathbb{R}^d$. Calcule la media de los cuadrados de la componente del
       score ortogonal al subespacio.
   :exlabel:`ex_denoising-data-on-a-line`

<!--en:4a6fae78-->
1. **Datos en dos puntos y pérdida mínima debida al ruido.** Sea
   $p = \tfrac12 \delta_{-1} + \tfrac12 \delta_{+1}$ en una dimensión,
   con ruido de nivel $\sigma$.
    1. Calcule la media a posteriori $\mathbb{E}[x_0 \mid \tilde{x}]$ mediante la regla de
       Bayes y demuestre que es igual a
       $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p_\sigma(\tilde{x})$,
       como exige la fórmula de Tweedie (:eqref:`eq_diffusion-tweedie`).
    1. ¿Qué devuelve el modelo óptimo de eliminación de ruido para $\tilde{x} = 0$? ¿Por qué
       es esta la mejor respuesta bajo el error cuadrático aunque no sea un
       valor limpio posible?
    1. Escriba el mínimo de la :eqref:`eq_diffusion-dsm` como
       $\frac{1}{2 \sigma^4}\, \mathbb{E}\big[\operatorname{tr} \textrm{Cov}(\mathbf{x}_0 \mid \tilde{\mathbf{x}})\big]$
       y demuestre que es positivo para toda distribución de datos que no esté
       concentrada en un único punto.
    1. Para los datos en dos puntos, escriba el mínimo como una integral unidimensional
       respecto a $\tilde{x}$ y evalúela mediante cuadratura para
       $\sigma \in \{0.25, 0.5, 1, 2\}$. Multiplique cada valor por $2\sigma^2$ para
       expresarlo en las unidades de la pérdida de predicción del ruido. Explique por qué este
       mínimo reescalado tiende a cero cuando $\sigma \to 0$ y por qué también tiende a cero cuando
       $\sigma \to \infty$.
   :exlabel:`ex_denoising-regression-identity`

<!--en:440462d9-->
1. [code] **El mejor modelo lineal de eliminación de ruido.**
    1. Demuestre que el filtro de Wiener (:eqref:`eq_diffusion-wiener`) minimiza
       $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$ entre todas las aplicaciones
       afines $D$ para cualquier distribución de datos con media $\boldsymbol{\mu}$ y
       covarianza $\boldsymbol{\Sigma}$, y que su error cuadrático por píxel
       es $\frac{1}{d} \sum_i \sigma^2 \lambda_i / (\lambda_i + \sigma^2)$,
       donde $\lambda_1, \ldots, \lambda_d$ son los valores propios de
       $\boldsymbol{\Sigma}$.
    1. Calcule esta predicción para $\sigma = 0.5$ a partir de `Sigma` y compárela
       con el error impreso de `x_lin`.
    1. Cuente cuántos valores propios de `Sigma` superan $\sigma^2$ para
       $\sigma \in \{0.25, 0.5, 1\}$ y represente algunos de los
       vectores propios correspondientes como imágenes. ¿Qué conserva el filtro en cada nivel de ruido?
   :exlabel:`ex_denoising-linear-denoiser`

<!--en:10b2f440-->
1. [code] **Escapar de un modo.** ● Modele el valle entre los dos modos inferiores
   del ejemplo a lo largo del capítulo en una dimensión mediante la mezcla equiprobable de
   $\mathcal{N}(-2.5, 0.25)$ y $\mathcal{N}(2.5, 0.25)$, con potencial
   $U = -\log p$, pozos en $a = \pm 2.5$ y barrera en $b = 0$. Cuando
   la altura de la barrera $\Delta U = U(b) - U(a)$ es grande comparada con uno,
   la fórmula de Kramers :cite:`Kramers.1940` da el tiempo esperado para que la
   difusión $dX = -\tfrac12 U'(X)\, dt + dW$, el límite de tiempo continuo de
   la :eqref:`eq_diffusion-langevin`, pase de un pozo al otro:

   $$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\, |U''(b)|}}\, e^{\Delta U}.
   $$

    1. Calcule $\Delta U$, $U''(a)$ y $U''(b)$, y convierta $\tau$ en un
       número de pasos de Langevin con $h = 0.05$.
    1. El modo 3 del ejemplo a lo largo del capítulo está a unos $4.7$ del modo 1 (y del
       modo 2), más cerca que la distancia de $5$ entre los dos modos inferiores. Evalúe $U = -\log p$ del ejemplo a lo largo del capítulo sobre el
       segmento entre ambas medias, obtenga la altura de la barrera y
       estime el tiempo de cruce del mismo modo. ¿Cuántas de 2000 cadenas
       deberían cruzar del modo 1 al modo 3 en 2000 pasos?
    1. Repita el primer apartado para $p_\sigma$ con $\sigma = 0.3$ y
       $\sigma = 1$, tratando el resultado como un orden de magnitud cuando
       $\Delta U$ sea pequeño, y úselo para explicar los pesos de las
       cadenas con $\sigma = 1$. ¿Cuántas de 2000 cadenas deberían cruzar en 2000
       pasos con $\sigma = 0.3$? ¿Concuerda esto con la fila impresa de `p_0.3`?
       Las redes entrenadas con $\sigma = 0.3$ desplazan al menos el doble de
       masa. ¿Qué indica eso sobre el campo aprendido entre los modos?
   :exlabel:`ex_denoising-escaping-mode`

<!--en:772a15d3-->
[Discusiones](https://d2l.discourse.group/t/36818)

<!--en:71093565-->
Eliminación de ruido y función score<br>**media a posteriori · denoising score matching · fórmula de Tweedie · ceguera de la divergencia de Fisher · dinámica de Langevin**

<!--en:3ef19b18-->
::: {.slide title="Por qué la eliminación de ruido abre paso al modelado generativo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:1120a81f-->
Eliminar ruido gaussiano $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ por mínimos cuadrados enseña a una red la geometría local de los datos:

<!--en:e12220ce-->
- **Proyección sobre una variedad no lineal:** Con nivel de ruido $\sigma = 0.5$ ($\textrm{MSE} = 0.25$ por píxel), una red convolucional de 4 capas reduce el error de prueba en Fashion-MNIST a **$0.031$** y supera al filtro lineal óptimo de Wiener de $784 \times 784$ ($0.045$) en un $30\%$.

<!--en:78c0e6f9-->
- **Eliminación de ruido $\iff$ estimación del score:** Por la fórmula de Tweedie, el modelo óptimo de eliminación de ruido por mínimos cuadrados $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ es igual a $\tilde{\mathbf{x}} + \sigma^2\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$: la corrección sobre $\tilde{\mathbf{x}}$ es $\sigma^2$ veces el score.

<!--en:351dd1ce-->
- **La pregunta de un único nivel:** Si un modelo de eliminación de ruido aprende implícitamente el campo vectorial del score $\nabla \log p_\sigma$, ¿se pueden generar imágenes nuevas siguiendo ese campo en sentido ascendente desde el ruido?

<!--en:e6bc2db5-->
::: {.slide title="El campo vectorial del score apunta hacia mayor log-densidad"}

<!--en:6f665dee-->
[Benchmark del capítulo: mezcla gaussiana 2D]{.kicker}

<!--en:e9f668a6-->
Para evaluar modelos de eliminación de ruido y muestreadores aprendidos frente a los valores exactos de referencia, se utiliza una mezcla gaussiana de tres modos en $\mathbb{R}^2$ con medias $(-2.5, -1.5)$, $(2.5, -1.5)$ y $(0, 2.5)$, pesos $\pi_k = (0.5, 0.3, 0.2)$ y anchura $s = 0.5$:

<!--en:3dd2d4c6-->
- **Campo de score exacto:** El score $\nabla_{\mathbf{x}} \log p(\mathbf{x})$ pondera la atracción de cada modo por su responsabilidad a posteriori $r_k(\mathbf{x}) = \pi_k \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I}) / p(\mathbf{x})$:
  $$\nabla_{\mathbf{x}} \log p(\mathbf{x}) = \sum_{k=1}^3 r_k(\mathbf{x})\,\frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}$$

<!--en:286adea1-->
- **Convolución gaussiana en forma cerrada:** Añadir ruido isotrópico $\sigma\boldsymbol\epsilon$ aumenta la varianza de cada componente de $s^2$ a $s^2 + \sigma^2$.

<!--en:ed58121c-->
- **Dónde actúan los pesos de los modos:** Cerca del modo $k$, $r_k(\mathbf{x}) \approx 1$ independientemente de $\pi_k$; los pesos de la mezcla modifican el score *solo* en los valles de baja densidad entre modos.

<!--en:e9608744-->
::: {.slide title="Métricas cuantitativas en la mezcla de tres modos" layout="tight"}

<!--en:56ead355-->
[Evaluación de muestreadores 2D]{.kicker}

<!--en:1fa2f4e7-->
- **Pesos de los modos (`weights`):** Fracción de puntos asignados a cada modo según la media más cercana; un muestreador calibrado recupera $[0.500, 0.300, 0.200]$ dentro del error binomial ($\pm 0.011$).

<!--en:c632a9b6-->
- **Fracción de puntos alejados (`stray`):** Puntos situados a más de $3s = 1.5$ de todos los centros de modo; en una gaussiana 2D, la distancia radial al cuadrado sigue una exponencial con cola $e^{-4.5} \approx 1.1\%$.

<!--en:c42a7a46-->
- **Dispersión dentro de cada modo (`spread`):** Distancia cuadrática media de los puntos no alejados a su media más cercana ($\approx 2s^2 = 0.50$, acotada en $2.25$).

<!--en:fac4bb31-->
- **Log-verosimilitud negativa (`NLL`):** La entropía verdadera de la mezcla es $\approx 2.47$ nats/punto (un valor objetivo que igualar, pues colapsar sobre los centros de modo reduce la NLL artificialmente).

<!--en:7c8fa86d-->
Cada experimento 2D de este capítulo evalúa los conjuntos de puntos generados frente a cuatro valores de referencia exactos sobre $2{,}000$ realizaciones aleatorias:

<!--en:728256bb-->
::: {.slide title="La eliminación de ruido por mínimos cuadrados aprende la media a posteriori"}

<!--en:45f2af35-->
[Eliminación de ruido óptima]{.kicker}

<!--en:037f21fa-->
- **Descomposición ortogonal:** Al condicionar en $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, el término cruzado se anula por esperanza iterada.

<!--en:398c6b50-->
- **Modelo óptimo de Bayes para eliminación de ruido:** Punto a punto en $\tilde{\mathbf{x}}$, el error cuadrático se minimiza de forma única en la **media a posteriori** $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$.

<!--en:44a0d5b6-->
::: {.slide title="Denoising score matching: identidad de Vincent"}

<!--en:6424cbc4-->
[De scores condicionales a marginales]{.kicker}

<!--en:17998d6f-->
- **Score condicional conocido:** Para $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_0, \sigma^2\mathbf{I})$, el score condicional es $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2 = -\boldsymbol\epsilon/\sigma$.

<!--en:43f62f46-->
- **Teorema de Vincent (2011):** Al derivar $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\,d\mathbf{x}_0$ se obtiene $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}[-\boldsymbol\epsilon/\sigma \mid \tilde{\mathbf{x}}]$, de modo que la regresión sobre $-\boldsymbol\epsilon/\sigma$ ajusta $\nabla\log p_\sigma$ con exactitud.

<!--en:ea77baab-->
::: {.slide title="Fórmula de Tweedie y equivalencia de predicciones"}

<!--en:1f70213d-->
[Equivalencia entre modelo de eliminación de ruido, score y ruido]{.kicker}

<!--en:2bbae4ac-->
Como el score condicional $(\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ es una función afín de $\mathbf{x}_0$ con $\tilde{\mathbf{x}}$ fijo, tomar esperanzas condicionales da la **fórmula de Tweedie**:

<!--en:6be1e3a0-->
- **Interpretación geométrica:** El modelo óptimo de eliminación de ruido da un paso determinista de tamaño de paso $\sigma^2$ en sentido ascendente a lo largo del score de la densidad suavizada $p_\sigma$.

<!--en:03869b06-->
- **Tres parametrizaciones equivalentes:** Cualquier predictor entrenado determina de inmediato los otros dos:
  $$\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + \sigma^2 \hat{\mathbf{s}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}})$$

<!--en:ee2459a9-->
::: {.slide title="Ejemplo resuelto: contracción analítica en gaussianas"}

<!--en:a112197e-->
[Fórmula de Tweedie en forma cerrada]{.kicker}

<!--en:c3812658-->
- **Contracción de James-Stein / Wiener:** Para $\mathbf{x}_0 \sim \mathcal{N}(\boldsymbol\mu, v\mathbf{I})$, el paso de Tweedie contrae los desplazamientos ruidosos hacia el centro del modo $\boldsymbol\mu$ según la razón entre la varianza de señal y la varianza total $v/(v + \sigma^2)$.

<!--en:fc440a5e-->
- **Prueba cuantitativa ($v = s^2 = 0.25, \sigma = 0.3$):** El factor de contracción es $0.25/0.34 = \mathbf{0.735}$, lo que reduce el MSE de puntos 2D en un $27\%$, de $2\sigma^2 = 0.180$ a $0.132$.

<!--en:f2561cf5-->
::: {.slide title="Verificación del paso de Tweedie con un MLP de score entrenado"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:336b9541-->
Se entrena un MLP de 2 capas (`TimeMLP(128, 2)`) sobre $J_{\mathrm{DSM}}$ con $\sigma = 0.3$ durante $2{,}000$ pasos de Adam y se evalúa la fórmula de Tweedie en $20{,}000$ muestras nuevas de prueba:

<!--en:ab343583-->
**Amplificación oculta de los errores del score:** El exceso de MSE de eliminación de ruido respecto a la media a posteriori exacta es $\mathbb{E}\|\sigma^2(\hat{\mathbf{s}} - \nabla \log p_\sigma)\|^2 = \sigma^4\,\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$. Como $\sigma^4 = 0.0081$, una pequeña brecha de $0.001$ en eliminación de ruido oculta un **error de score de Fisher de $0.06$**.

<!--en:a5894893-->
::: {.slide title="¿Por qué aprender un score en lugar de una densidad de energía?"}

<!--en:14024a29-->
[Evitar la función de partición]{.kicker}

<!--en:e8c1f945-->
Un modelo basado en energía (EBM) define una densidad $p_{\boldsymbol\theta}(\mathbf{x}) = \exp(-E_{\boldsymbol\theta}(\mathbf{x})) / Z_{\boldsymbol\theta}$ mediante una red escalar $E_{\boldsymbol\theta}(\mathbf{x})$:

<!--en:9488f6b3-->
- **Constante de normalización intratable $Z_{\boldsymbol\theta}$:** Garantizar que la masa de probabilidad total sea igual a $1$ exige integrar sobre todo $\mathbb{R}^d$:
  $$Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\,d\mathbf{x}$$

<!--en:6e5b0f41-->
- **Gradientes de verosimilitud costosos:** Maximizar $\log p_{\boldsymbol\theta}(\mathbf{x})$ requiere $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$, lo que exige un muestreo MCMC costoso en cada paso de gradiente.

<!--en:0617697d-->
- **Invariancia del score:** Derivar $\log p_{\boldsymbol\theta}(\mathbf{x})$ respecto a $\mathbf{x}$ elimina por completo $\log Z_{\boldsymbol\theta}$: $\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}(\mathbf{x})$.

<!--en:0eefbf5a-->
::: {.slide title="Comparación de tres objetivos de score matching"}

<!--en:38e40ada-->
[De la divergencia de Fisher a la eliminación de ruido]{.kicker}

<!--en:7f0c7fa7-->
- **Divergencia de Fisher exacta $D_{\mathrm{F}}(p, \mathbf{s}_{\boldsymbol\theta}) = \frac{1}{2}\mathbb{E}_p[\|\mathbf{s}_{\boldsymbol\theta} - \nabla\log p\|^2]$:** Objetivo ideal, pero intratable porque se desconoce el score de referencia de los datos $\nabla\log p(\mathbf{x})$.

<!--en:2cc56934-->
- **Score matching explícito (Hyvärinen, 2005):** Elimina $\nabla\log p$ mediante integración por partes, pero la divergencia jacobiana $\nabla \cdot \mathbf{s}_{\boldsymbol\theta}$ requiere $O(d)$ pasadas hacia atrás.

<!--en:8c9e7cba-->
- **Denoising score matching (Vincent, 2011):** Pasada rápida $O(1)$ de regresión de ruido en cualquier dimensión $d$, que cambia la traza de la matriz jacobiana por un sesgo de suavizado controlable a escala $\sigma$.

<!--en:ce3974ee-->
::: {.slide title="El dilema de un único nivel de ruido: varianza frente a sesgo"}

<!--en:2f10aa11-->
[Compromiso estadístico en σ]{.kicker}

<!--en:d3c3c6ee-->
- **$\sigma$ pequeño (explosión de la varianza del objetivo):** El valor objetivo condicional $-\boldsymbol\epsilon/\sigma$ tiene varianza $d/\sigma^2 \to \infty$ cuando $\sigma \to 0$, lo que aumenta la varianza del estimador y atrapa las cadenas en modos locales.

<!--en:2adad3df-->
- **$\sigma$ grande (sesgo de suavizado):** La regresión está bien condicionada, pero $\nabla\log p_\sigma$ subestima el score limpio y nítido $\nabla\log p$ (el sesgo sube de $0.0004$ en $\sigma = 0.05$ a $2.6$ en $\sigma = 1.0$).

<!--en:2d197043-->
::: {.slide title="Gradientes patológicos cerca de variedades de baja dimensión"}

<!--en:fa49430c-->
[Fallo geométrico con σ pequeño]{.kicker}

<!--en:d6ef6ace-->
- **Engrosamiento gaussiano anisotrópico:** Para datos contenidos en la recta 1D $x_2 = 0$ dentro de $\mathbb{R}^2$, el score tangencial $\partial_{\tilde{x}_1}\log q_\sigma$ es $O(1)$, mientras que el score normal es $-\tilde{x}_2/\sigma^2$.

<!--en:6b2f9ba6-->
- **Riesgo de acantilado en la variedad:** Cuando $\sigma \to 0$, la red debe ajustar una pared normal infinitamente empinada (pendiente $-1/\sigma^2$) a la vez que promedia ruido $O(1/\sigma)$ tangencial a la variedad.

<!--en:3d178259-->
::: {.slide title="Curva en U del error de estimación del score respecto a σ" layout="tight"}

<!--en:9c65169a-->
[Barrido empírico de valores entre sesgo y varianza]{.kicker}

<!--en:a7878d09-->
Entrenar modelos `TimeMLP` en siete niveles de ruido $\sigma \in [0.05, 1.0]$ y evaluar su divergencia de Fisher respecto al score limpio $\nabla \log p$ revela una curva en U clásica:

<!--en:8d45cc92-->
- **Régimen dominado por el sesgo ($\sigma \ge 0.5$):** Ambas semillas de entrenamiento se sitúan a menos de unos $0.1$ de la curva analítica de sesgo de suavizado; la red aprende $\nabla \log p_\sigma$ con precisión, pero $p_\sigma \neq p$.

<!--en:c4305295-->
- **Régimen dominado por la varianza ($\sigma < 0.1$):** El sesgo de suavizado desaparece, pero el ruido $1/\sigma$ del valor objetivo hace que el error de prueba repunte bruscamente y varíe mucho entre semillas.

<!--en:faa58119-->
- **Punto óptimo de un único nivel:** El error se minimiza cerca de $\sigma \approx s/3 \in [0.1, 0.2]$ (aprox. $0.15$-$0.25$).

<!--en:060fd76a-->
::: {.slide title="Por qué la divergencia de Fisher es ciega a los pesos de los modos"}

<!--en:6c3b1909-->
[Límite estructural de los scores locales]{.kicker}

<!--en:9e937740-->
Comparar la mezcla verdadera $\pi = (0.5, 0.3, 0.2)$ con una mezcla de pesos iguales $\pi_{\textrm{eq}} = (1/3, 1/3, 1/3)$ mediante cuadratura numérica 2D en una cuadrícula de $721 \times 721$:

<!--en:7cee7047-->
- **Cuatro órdenes de magnitud por debajo del error de la red:** En $\sigma = 0$, la divergencia KL es $0.069$ nats, pero la divergencia de Fisher es solo **$1.5 \times 10^{-5}$** (frente a $\ge 0.15$ para el mejor MLP entrenado).

<!--en:d594db06-->
- **Motivo:** Dentro de cada modo $k$, $\nabla \log p(\mathbf{x}) \approx (\boldsymbol\mu_k - \mathbf{x})/s^2$ no depende de $\pi_k$; los scores difieren solo en los valles vacíos donde $p(\mathbf{x}) \approx 0$.

<!--en:3bd2d2ca-->
::: {.slide title="Dinámica de Langevin: muestreo con solo un campo de score"}

<!--en:bf0c0444-->
[MCMC basado en score]{.kicker}

<!--en:8a10a542-->
- **Garantía estacionaria frente a inflación por tamaño de paso:** Cuando $h \to 0$ con $\mathbf{s} = \nabla\log p$, la deriva ascendente equilibra el ruido browniano para mantener invariante $p(\mathbf{x})$ (mientras que un $h$ finito infla la varianza a $v/(1 - h/4v)$).

<!--en:9f75ce68-->
- **Cuello de botella por barrera de Kramers:** Cruzar un valle de $\Delta U \approx 10\text{--}12$ nats entre modos requiere un tiempo esperado de $\tau \propto e^{\Delta U} \approx 10^6$ pasos.

<!--en:58752f33-->
::: {.slide title="Cadenas de Langevin en campos de score exactos frente a aprendidos"}

<!--en:044dfbc9-->
[Prueba empírica de mezcla]{.kicker}

<!--en:d876b96e-->
Partiendo de $2{,}000$ cadenas en $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ ($\approx 1/3$ por modo), se ejecutan $2{,}000$ pasos de Langevin ($h = 0.05$) en cinco campos de score:

<!--en:1e99b2d4-->
::: {.slide title="Diagnóstico del fallo del muestreo con un único nivel"}

<!--en:2767482d-->
[Mezcla frente a nitidez]{.kicker}

<!--en:75dc3015-->
- **Score limpio exacto ($\nabla\log p$):** Produce modos nítidos ($\text{spread} \approx 0.50, \text{strays} = 1\text{--}2\%$), pero los valles de $10\text{--}12$ nats atrapan las cadenas en sus proporciones iniciales de alrededor de un tercio cada una.

<!--en:c5a1b13a-->
- **Score suavizado ancho ($\nabla\log p_{1.0}$):** Rellena los valles y recupera pesos cercanos a los verdaderos $[0.5, 0.3, 0.2]$, pero duplica la dispersión dentro de cada modo hasta $\approx 0.97$ ($\text{strays} = 41\text{--}42\%$).

<!--en:bb254374-->
- **Scores de MLP entrenados ($\sigma = 0.3$):** Siguen bloqueados por barreras de $7\text{--}9$ nats; la deriva entre modos proviene presumiblemente de errores de aproximación en los valles vacíos.

<!--en:88f5b598-->
::: {.slide title="Eliminación de ruido en alta dimensión: redes convolucionales frente a Wiener"}

<!--en:3f92be53-->
[Escalado a imágenes de prendas en 784 dimensiones]{.kicker}

<!--en:ebefc0d0-->
- **Subespacio lineal frente a variedad curva ($\sigma = 0.5$ en Fashion-MNIST):** El filtro óptimo de Wiener de $784 \times 784$ contrae cada componente de PCA por $\lambda_i/(\lambda_i + \sigma^2)$ ($\textrm{MSE} = 0.045$), mientras que la red convolucional de 4 capas proyecta sobre la variedad no lineal de prendas ($\textrm{MSE} \approx 0.031$, inferior en más de 20 errores estándar).

<!--en:eaa50c97-->
- **Por qué eliminar ruido en un paso no es generar:** Con ruido alto, $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ promedia prendas compatibles y produce una imagen borrosa.

<!--en:44a7f100-->
::: {.slide title="Repaso de conceptos: fórmula de Tweedie y escalas de ruido"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8e1c2299-->
Poner a prueba la intuición con tres cálculos fundamentales de score matching:

<!--en:0768e674-->
1. **Conversión de ruido a score y punto limpio:** Con nivel de ruido $\sigma = 0.5$, una red de predicción del ruido produce $\hat{\boldsymbol\epsilon} = (0.6, -0.3)$ para la entrada ruidosa $\tilde{\mathbf{x}} = (1.0, 1.0)$. ¿Cuáles son el score implícito $\hat{\mathbf{s}}(\tilde{\mathbf{x}})$ y la estimación sin ruido de Tweedie $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}})$?

<!--en:0fa7d9f6-->
2. **Cálculo del sesgo de suavizado:** Para una componente gaussiana 2D de anchura $s = 0.5$ ($d = 2$), ¿cuál es el sesgo analítico de Fisher $\frac{1}{2}\mathbb{E}_p\|\nabla \log p_\sigma - \nabla \log p\|^2$ en $\sigma = 0.5$ y a qué límite tiende cuando $\sigma \to \infty$?

<!--en:2c1fc5a8-->
3. **Compromiso de un único nivel:** ¿Por qué ningún nivel de ruido único $\sigma$ puede ofrecer a la vez pesos globales exactos de los modos y muestras locales nítidas bajo dinámica de Langevin?

<!--en:557b98b6-->
**Respuestas:**

<!--en:df93b0f2-->
1. **Score:** $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma = \mathbf{(-1.2, 0.6)}$. **Punto sin ruido:** $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon} = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = (1, 1) - (0.3, -0.15) = \mathbf{(0.7, 1.15)}$.

<!--en:4e961506-->
2. **Sesgo en $\sigma = s = 0.5$:** $\frac{d\sigma^4}{2s^2(s^2+\sigma^2)^2} = \frac{2(0.0625)}{2(0.25)(0.5)^2} = \mathbf{1.0}$. Cuando $\sigma \to \infty$, $\nabla \log p_\sigma \to \mathbf{0}$, por lo que el sesgo se satura en la norma completa del score limpio $d/(2s^2) = \mathbf{4.0}$.

<!--en:2dd8e481-->
3. Con $\sigma$ pequeño, los valles de baja densidad aíslan los modos ($D_{\mathrm{F}}$ es ciega a los pesos y el escape de Kramers tarda $\sim 10^6$ pasos); con $\sigma$ grande, los valles se rellenan y las cadenas mezclan, pero las muestras estacionarias siguen la densidad ancha $p_\sigma$.

<!--en:017ce887-->
::: {.slide title="Resumen: eliminación de ruido, scores y límites de un único nivel"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:09fa3c65-->
| Concepto / herramienta | Forma matemática | Comportamiento / complejidad | Papel en la difusión generativa |

<!--en:70b09eb8-->
| **Modelo óptimo de eliminación de ruido (MSE)** | $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ | Promedio a posteriori sobre puntos limpios | Sustituye el juego adversarial por regresión directa |

<!--en:d2f73785-->
| **Denoising score matching** | $\frac{1}{2}\mathbb{E}\big[\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \boldsymbol\epsilon/\sigma\|^2\big]$ | Pasada de retropropagación $O(1)$; sin $Z_{\boldsymbol\theta}$ ni traza jacobiana | Ajusta el score marginal suavizado $\nabla \log p_\sigma(\tilde{\mathbf{x}})$ |

<!--en:259e8aa8-->
| **Fórmula de Tweedie** | $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ | Aplicación afín que vincula $\hat{\mathbf{x}}_0$, $\hat{\mathbf{s}}$ y $\hat{\boldsymbol\epsilon}$ | Unifica predictores de eliminación de ruido, ruido y score |

<!--en:d309a924-->
| **Régimen de $\sigma$ pequeño** | Objetivo $-\boldsymbol\epsilon/\sigma$, pendiente normal $-1/\sigma^2$ | Pérdida mínima debida al ruido $\propto d/\sigma^2$; tiempo de Kramers $\propto e^{\Delta U}$ | Modos locales nítidos, pero cadenas atrapadas y pesos erróneos |

<!--en:96111313-->
| **Régimen de $\sigma$ grande** | Densidad suavizada $p_\sigma = p * \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ | Sesgo del score $\propto \sigma^4$; varianza de modo $s^2 + \sigma^2$ | Mezcla global rápida entre modos, pero muestras muy difuminadas |

<!--en:17cab15e-->
| **Siguiente (caminos de §{sec_diffusion-gaussian-paths})** | $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ ($t \in [0, 1]$) | Recocido desde ruido puro ($t=1$) hasta datos ($t=0$) | Combina mezcla a gran escala con nitidez fina |
