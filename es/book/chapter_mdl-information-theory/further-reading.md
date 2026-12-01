<!--en:7902ddfd-->
# Lecturas recomendadas

<!--en:cb8b64be-->
Las secciones principales de este capítulo se centran en resultados que podemos demostrar con claridad y comprobar en ejemplos pequeños. Cada una de las notas breves siguientes retoma una sección donde la dejamos y aborda ideas afines que quedaron fuera del recorrido central. Si dispone de poco tiempo, comience por los tres temas que surgen más directamente en la práctica diaria: la calibración de modelos, la constante de pérdida irreducible en las leyes de escalado y el compromiso entre sesgo y varianza de los estimadores de información mutua. También vale mucho la pena leer sobre la codificación bits-back, solo por lo ingenioso del truco. La capacidad del canal y la geometría de la información pueden esperar sin problema, y nada de lo que viene más adelante en el libro depende de esta página.

<!--en:198fec87-->
## Entropía y pérdidas

<!--en:50387741-->
### Calibración tras el entrenamiento

<!--en:b874e174-->
En principio, al minimizar la pérdida logarítmica poblacional se recuperan las verdaderas probabilidades condicionales de clase (:numref:`subsec_mdl-irreducible-loss`), que están calibradas automáticamente. Sin embargo, las redes neuronales entrenadas rara vez alcanzan ese óptimo. Como observaron :citet:`Guo.Pleiss.Sun.Weinberger.2017` en un estudio muy conocido, las redes modernas tienden a equivocarse en una dirección concreta: muestran un exceso de confianza. Las etiquetas de entrenamiento one-hot son una de las principales culpables. Como recompensan alejar indefinidamente el logit ganador del resto (:numref:`sec_mdl-information_theory`), una vez que una red clasifica el conjunto de entrenamiento a la perfección, la única forma de seguir reduciendo la pérdida consiste en separar cada vez más los logits. En etapas avanzadas del entrenamiento, los mismos autores observan que la pérdida logarítmica en datos reservados empieza a aumentar aun cuando el error de clasificación en esos datos permanece estable: la red sobreajusta sus estimaciones de probabilidad y no sus decisiones. El escalado por temperatura (:numref:`sec_classification`) corrige gran parte de este problema mediante un único escalar ajustado en un conjunto de validación reservado. Se trata del mismo parámetro de temperatura que se emplea en la destilación, reutilizado aquí para suavizar las predicciones con exceso de confianza.

<!--en:231481ef-->
¿Hasta dónde puede llegar una recalibración posterior de este tipo? Sea $\bar{\mathbf{p}}(\mathbf{q})$ el vector de frecuencias empíricas reales de clase entre todas las entradas para las que el modelo produce el vector de probabilidades $\mathbf{q}$. Puesto que toda entropía cruzada se descompone en una entropía más una divergencia KL, aplicar esa identidad de forma condicional a cada vector predicho $\mathbf{q}$ divide la pérdida logarítmica en datos reservados en dos partes:

<!--en:9284eb3f-->
El primer término mide el desajuste de calibración en nats: se anula si y solo si los sucesos ocurren en realidad con la misma frecuencia que indican las probabilidades predichas por el modelo. El segundo término es la incertidumbre que aún queda sobre la etiqueta verdadera incluso después de conocer la predicción del modelo. Cualquier transformación posterior de las probabilidades predichas puede llevar el primer término hacia cero, pero nunca puede reducir el segundo. El escalado por temperatura es una familia uniparamétrica de este tipo de transformaciones, lo que lo hace sumamente sencillo, aunque un único escalar no puede corregir un modelo que muestra exceso de confianza en algunas clases y falta de confianza en otras. De forma más general, toda regla de puntuación propia admite una descomposición análoga en un término de divergencia y un término de entropía :cite:`Gneiting.Raftery.2007`.

<!--en:e798f114-->
### Entropía relativa a una referencia

<!--en:dd615881-->
En la :numref:`subsec_mdl-differential-entropy` vimos una peculiaridad incómoda de la entropía diferencial: cambiar las unidades de metros a centímetros la incrementa en $\ln 100$. En cambio, una divergencia KL no varía, porque ambas densidades dentro del cociente cambian de escala por el mismo factor. Podemos dotar a la entropía de la misma invariancia frente a cambios de coordenadas si la medimos respecto a una densidad de referencia $m$, mediante $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$. La entropía diferencial ordinaria $h$ es solo el caso particular $m = 1$ en las unidades que hayamos elegido. Como una densidad uniforme de uno por metro no es la misma medida que una de uno por centímetro, ese desplazamiento de $\ln 100$ era en realidad un cambio oculto de referencia. :citet:`Jaynes.1968` deduce esta forma relativa como el límite de entropías discretas sobre cuadrículas cada vez más finas; con ella, el principio de entropía máxima adopta la forma natural «mantenerse tan cerca de la medida de referencia como permitan las restricciones». Salvo el signo, la penalización KL de un autocodificador variacional (:numref:`subsec_mdl-variational-bottleneck`) es una entropía de este tipo en la que la distribución a priori desempeña el papel de $m$, razón por la cual permanece invariante frente a reparametrizaciones suaves del espacio latente.

<!--en:0b7a4e8f-->
## Códigos y compresión

<!--en:ee8c3a56-->
### Compresión sin modelo

<!--en:ca28237f-->
Todos los compresores de la :numref:`sec_mdl-coding-compression` dependen de un modelo probabilístico explícito para predecir el símbolo siguiente. La familia Lempel-Ziv prescinde por completo de ese requisito. LZ77 :cite:`Ziv.Lempel.1977` sustituye cualquier subcadena repetida por un puntero corto a una aparición anterior, mientras que LZ78 :cite:`Ziv.Lempel.1978` construye un diccionario de frases sobre la marcha conforme recorre el archivo. Sorprendentemente, ambos algoritmos son *universales*: para cualquier fuente estacionaria y ergódica (a grandes rasgos, una cuyas estadísticas a largo plazo se revelan en una sola muestra larga), la longitud media del código se aproxima a la verdadera tasa de entropía a medida que crece el archivo, aunque nadie les indique nada de antemano sobre la fuente. Sin embargo, en la práctica la convergencia a ese límite es lenta. En *The Time Machine*, `zlib` (que combina LZ77 con la codificación de Huffman) emplea $2.84$ bits por carácter, mientras que el sencillo modelo de conteo de la :numref:`subsec_mdl-lm-compressor`, que predice cada carácter a partir de los tres anteriores, ya logra bajar a $2.55$.

<!--en:7e225c8f-->
### Codificación bits-back

<!--en:1bdf9c43-->
Un modelo de variables latentes como un autocodificador variacional no puede alimentar directamente el codificador aritmético de la :numref:`subsec_mdl-arithmetic-coding`. El codificador necesita la probabilidad marginal exacta $p(x)$, mientras que el modelo solo proporciona la ELBO (:numref:`sec_mdl-latent-em-elbo`), una cota inferior de $\log p(x)$ construida a partir de una distribución a posteriori aproximada $q(z \mid x)$. Sorprendentemente, esa cota inferior sigue correspondiendo a una longitud de archivo alcanzable gracias a una ingeniosa dualidad: decodificar un flujo comprimido equivale matemáticamente a muestrear. Si se introducen bits aleatorios en un decodificador diseñado para $q(z \mid x)$, este consume aproximadamente $\log_2 1/q(z \mid x)$ bits y produce una muestra latente $z$ extraída de $q$.

<!--en:aedd0e83-->
La *codificación bits-back* convierte esta observación en un esquema práctico. Supongamos que el emisor ya tiene un archivo comprimido que almacena puntos de datos anteriores; como una buena compresión elimina la redundancia, los bits al final de ese archivo resultan indistinguibles de lanzamientos aleatorios de una moneda. Para codificar un nuevo punto de datos $x$, el emisor toma prestados $\log_2 1/q(z \mid x)$ bits del final del archivo y los «decodifica» con $q(z \mid x)$ para extraer una variable latente $z$. A continuación, codifica $x$ mediante $p(x \mid z)$ y $z$ mediante la distribución a priori $p(z)$, y añade ambos al archivo. Para descomprimir $x$, el receptor invierte el proceso: decodifica $z$ a partir de la distribución a priori, decodifica $x$ a partir de $p(x \mid z)$ y luego *recodifica* $z$ con $q(z \mid x)$, lo que devuelve los bits prestados exactamente al lugar de donde salieron. En conjunto, el archivo creció en $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ bits y se redujo en $\log_2 1/q(z \mid x)$ bits, de modo que su crecimiento neto esperado bajo $q$ es el negativo de la ELBO. Dado que el receptor debe deshacer las operaciones del emisor en orden «último en entrar, primero en salir», el codificador subyacente tiene que comportarse como una pila. El argumento bits-back se remonta a :citet:`Wallace.1990` y :citet:`Hinton.Van-Camp.1993`, y :citet:`Frey.Hinton.1997` construyeron a partir de él el primer codificador funcional sobre la codificación aritmética tradicional, que en cambio se comporta como una cola. Los sistemas numéricos asimétricos :cite:`Duda.2013` se basan de forma natural en una pila y, mediante ellos, :citet:`Townsend.Bird.Barber.2019` demostraron la compresión de MNIST con un pequeño autocodificador variacional a tasas muy próximas al negativo de su ELBO.

<!--en:71f3fe1f-->
### Longitud de descripción más allá de los códigos en dos partes

<!--en:90b82ad3-->
El código en dos partes de la :numref:`subsec_mdl-mdl` codifica explícitamente los parámetros del modelo con una precisión elegida, lo que hace que la longitud de descripción total sea sensible a la finura con que discreticemos el espacio de parámetros. Un código *precuencial* (en inglés, prequential) evita enviar parámetro alguno. En su lugar, codifica cada punto de datos con el modelo ajustado a los puntos vistos hasta ese momento, igual que el modelo de conteo adaptativo de la :numref:`subsec_mdl-lm-compressor`, de modo que el costo de aprender el modelo queda absorbido directamente en la longitud del código de los datos. :citet:`Blier.Ollivier.2018` emplearon la codificación precuencial para comprimir las etiquetas de entrenamiento de redes neuronales profundas y obtuvieron códigos mucho más cortos que los códigos en dos partes o los códigos variacionales (que aplican la codificación bits-back a los pesos de la red). Incluso una red fuertemente sobreparametrizada comprime sus etiquetas cuando se mide de esta manera. :citet:`Grunwald.2007` desarrolla tanto los códigos precuenciales como la máxima verosimilitud normalizada, el código que minimiza el arrepentimiento en el peor caso respecto al mejor modelo de la clase elegido a posteriori. Llevar esta perspectiva de la compresión hasta su extremo teórico conduce a la complejidad de Kolmogorov, la longitud del programa informático más corto que genera los datos, concepto que unifica todas estas ideas, aunque, como es bien sabido, resulta incomputable :cite:`Li.Vitanyi.2019`.

<!--en:aa0d5d2d-->
### La constante de una ley de escalado

<!--en:8c0f0f75-->
En la :numref:`sec_scaling-laws`, la pérdida en datos reservados de los modelos de lenguaje a lo largo de muchas escalas se modela como una constante $E$ más dos términos de ley de potencias: uno que decae con el número de parámetros y otro que decae con el número de tokens de entrenamiento :cite:`hoffmann2022training`. Resulta tentador interpretar $E$ como la verdadera entropía del texto natural y, en el mejor de los casos, $E$ corresponde en efecto a la tasa de entropía por token (:numref:`subsec_mdl-entropy-rate`), el límite inferior por debajo del cual no puede descender ninguna pérdida esperada. Sin embargo, en la práctica $E$ es solo una constante de regresión ajustada y extrapolada a partir de pérdidas que se sitúan todas muy por encima de ella, no una medición directa de la tasa de entropía. En un trabajo anterior, :citet:`kaplan2020scaling` ajustaron curvas de escalado similares sin ninguna constante aditiva, una aproximación que debe fallar tarde o temprano a una escala suficientemente grande porque la pérdida no puede caer por debajo del límite de entropía. Conviene recordar también que $E$ se mide por token: las constantes ajustadas con distintos tokenizadores no se pueden comparar directamente hasta que ambas se conviertan a bits por byte (:numref:`subsec_bits-per-byte`).

<!--en:91d5bbee-->
## Comparación de distribuciones

<!--en:41aa6e51-->
### Divergencias de Rényi y privacidad

<!--en:e2855dc6-->
¿Cuánta información filtra un algoritmo aleatorizado sobre un único registro de entrenamiento cuando lo ejecutamos de forma repetida? La privacidad diferencial formaliza esta filtración como una divergencia entre las distribuciones de salida del algoritmo para dos conjuntos de datos que difieren únicamente en ese registro. Como el SGD con privacidad diferencial inyecta ruido en cada paso de gradiente y se ejecuta durante miles de iteraciones, necesitamos una divergencia que se componga con limpieza a lo largo de pasos independientes. La divergencia de Rényi de orden $\alpha$ :cite:`Renyi.1961`,

<!--en:09037f16-->
posee esta propiedad. Observemos que el logaritmo queda *fuera* de la suma, mientras que una f-divergencia aplica su función convexa dentro. Como la suma se factoriza sobre coordenadas independientes, el logaritmo convierte ese producto en una suma, de modo que $D_\alpha$ se suma directamente a lo largo de pasos independientes, al igual que la divergencia KL y a diferencia de la divergencia $\chi^2$ o la distancia de variación total. La privacidad diferencial de Rényi :cite:`Mironov.2017` acota $D_\alpha$ para un solo paso con ruido y luego suma esa cota a lo largo de toda la ejecución de entrenamiento. Aunque la divergencia KL también se suma entre pasos, solo controla en promedio el logaritmo de la razón de densidades $\log(p(x)/q(x))$. Dado que $D_\alpha$ crece de forma monótona con $\alpha$ e interpola entre la divergencia KL cuando $\alpha \to 1$ y el logaritmo de la razón en el peor caso cuando $\alpha \to \infty$, elegir un orden $\alpha$ mayor protege también frente a salidas poco frecuentes con una filtración elevada. :citet:`Van-Erven.Harremoes.2014` ofrecen un catálogo exhaustivo de estos límites y desigualdades, y el ejercicio :exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d de la :numref:`sec_mdl-divergences-distances` relaciona $D_\alpha$ con las $\alpha$-divergencias.

<!--en:61740827-->
### Geometría de la información

<!--en:ca692b58-->
En la :numref:`sec_mdl-divergences-distances`, un breve desarrollo de Taylor mostró que toda f-divergencia suave entre $q_{\boldsymbol\theta + \mathbf{h}}$ y $q_{\boldsymbol\theta}$ se reduce, a segundo orden, a la forma cuadrática $\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$ definida por la matriz de información de Fisher. Esto podría parecer una coincidencia algebraica, pero el teorema de Chentsov demuestra que no podía haber sido de otro modo. Una forma cuadrática definida positiva asigna una longitud a cada paso infinitesimal $\mathbf{h}$ y convierte el espacio de distribuciones en una variedad riemanniana (que mide pasos locales, mientras que las métricas de la :numref:`sec_mdl-what-is-a-divergence` miden distancias globales entre dos distribuciones). Para distribuciones sobre conjuntos finitos, Chentsov demostró que la información de Fisher es, salvo una constante positiva, la *única* métrica riemanniana invariante cuando los datos originales se sustituyen por un estadístico suficiente :cite:`Cencov.1982`. Toda f-divergencia comparte esta invariancia: como los datos se pueden volver a muestrear a partir de un estadístico suficiente sin conocer $\boldsymbol\theta$, la desigualdad de procesamiento de datos de la :numref:`subsec_mdl-f-div-data-processing` se aplica en ambos sentidos, lo que impone la igualdad. En consecuencia, la aproximación cuadrática local de cualquier f-divergencia suave debe ser un múltiplo de la información de Fisher. Dar pasos de gradiente cuya longitud se mide en esta geometría produce el gradiente natural, que K-FAC aproxima con un producto de Kronecker por capa (:numref:`subsec_mdl-preconditioning-ladder`), y la región de confianza KL de la :numref:`sec_ppo` es, a segundo orden, una bola en esta misma métrica. :citet:`Amari.2016` desarrolla esta perspectiva geométrica en profundidad y muestra cómo la máxima verosimilitud y ambos pasos del algoritmo EM (:numref:`sec_mdl-latent-em-elbo`) pueden interpretarse como proyecciones ortogonales.

<!--en:e66547a1-->
### Divergencias de Sinkhorn y distancia de Wasserstein rebanada

<!--en:ae9603d6-->
Convertir una distancia de transporte óptimo en una pérdida práctica sobre minilotes de alta dimensión tropieza con dos obstáculos: el costo computacional y el sesgo estadístico. La regularización entrópica (:numref:`subsec_mdl-sinkhorn`) resuelve el problema computacional, pero introduce un sesgo sutil: el costo de transporte regularizado de una distribución consigo misma es estrictamente distinto de cero, por lo que un modelo entrenado para minimizarlo tiende a contraerse hacia una distribución más estrecha que la de los datos. La divergencia de Sinkhorn del ejercicio :exref:`ex_mdl-divergences-distances-sinkhorn-divergences` de la :numref:`sec_mdl-test-functions-transport` corrige este defecto al restar la media de los dos costos de autotransporte. Más allá de ese ejercicio está el teorema que la convierte en un objetivo de entrenamiento fiable: en un dominio acotado, con la distancia euclidiana o su cuadrado como costo base, la divergencia de Sinkhorn es no negativa, se anula si y solo si ambas distribuciones coinciden y converge a cero si y solo si el modelo converge en distribución a los datos :cite:`Feydy.Sejourne.Vialard.ea.2019`.

<!--en:04881087-->
La distancia de Wasserstein *rebanada* (en inglés, sliced Wasserstein distance) sigue un camino completamente distinto. Si proyectamos dos muestras de alta dimensión sobre una única recta unidimensional, el transporte óptimo se reduce a ordenar los valores proyectados (:numref:`sec_mdl-optimal-transport`). Promediar este costo unidimensional sobre muchas direcciones aleatorias produce la distancia de Wasserstein rebanada :cite:`Bonneel.Rabin.Peyre.ea.2015`. El inconveniente en dimensiones altas es que una dirección aleatoria rara vez se alinea con el subespacio en el que las dos distribuciones difieren realmente. Para sortear esta dificultad, :citet:`Deshpande.Zhang.Schwing.2018` entrenan un discriminador que extrae características informativas y calculan la distancia de Wasserstein rebanada en ese espacio de características aprendido, en lugar de hacerlo sobre los píxeles sin procesar.

<!--en:1f2dd48b-->
### Críticos de Lipschitz en las GAN de Wasserstein

<!--en:295af25a-->
El dual de Kantorovich-Rubinstein de la :numref:`sec_mdl-optimal-transport` optimiza sobre funciones 1-Lipschitz, una restricción que una red neuronal ordinaria no cumple por sí sola. La :numref:`sec_gan_objectives` compara las tres formas principales de imponerla (el recorte de pesos, la normalización espectral y las penalizaciones del gradiente), mientras que la :numref:`sec_gan_convergence` examina en detalle las penalizaciones del gradiente. En particular, la penalización de :citet:`Gulrajani.Ahmed.Arjovsky.ea.2017` empuja la norma del gradiente del crítico hacia uno en puntos aleatorios interpolados entre muestras reales y generadas, lo que refleja el hecho geométrico de que un crítico óptimo tiene pendiente unitaria a lo largo de los rayos de transporte que unen puntos emparejados (ejercicio :exref:`ex_mdl-test-functions-transport-optimal-critics`d de la :numref:`sec_mdl-test-functions-transport`).

<!--en:7f1cebf5-->
### Descenso de gradiente variacional de Stein

<!--en:bb75a17e-->
Extraer muestras de una distribución $Q$ conocida únicamente a través de su score $s_Q$ requiere habitualmente ejecutar un largo paseo aleatorio estocástico (:numref:`sec_mdl-scores`). En la :numref:`sec_mdl-ksd` vimos que la discrepancia de Stein con núcleo mide a qué distancia se encuentra una distribución de muestras $P$ de un modelo $Q$ de este tipo. El descenso de gradiente variacional de Stein :cite:`Liu.Wang.2016` convierte esa discrepancia en un algoritmo determinista que transporta activamente un conjunto de partículas hacia $Q$. A partir de cualquier nube inicial de puntos con distribución $P$, cada partícula $y$ se desplaza en pequeños pasos a lo largo del campo de velocidades

<!--en:c2cab908-->
Los dos términos dentro de la esperanza desempeñan papeles complementarios. El primero es un promedio de los scores cercanos a $y$, ponderado por el núcleo, que dirige las partículas en ascenso hacia regiones de mayor densidad de probabilidad. El segundo es una fuerza repulsiva que aleja a $y$ de sus vecinos y asume el papel del ruido aleatorio en la dinámica de Langevin; sin ella, todas las partículas colapsarían en una única moda. Al normalizarlo en la bola unitaria del espacio de Hilbert con núcleo reproductor de la :numref:`sec_mdl-ksd`, este campo de velocidades resulta ser la dirección de descenso más pronunciado para $D_{\textrm{KL}}(P\|Q)$ y reduce la divergencia KL a una tasa $\|v\| = \mathrm{KSD}(P, Q)$. Sorprendentemente, el mismo operador de Stein sirve tanto de prueba de bondad de ajuste como de regla de transporte de partículas. Aunque las partículas siguen necesitando muchos pasos pequeños, las actualizaciones son deterministas y las partículas se distribuyen de forma cooperativa, lo que hace que el método sea adecuado para aproximar una distribución a posteriori con solo unas pocas docenas de ellas, como los pesos de una red neuronal pequeña en el artículo original.

<!--en:0e8ee723-->
## Información mutua

<!--en:c8b9966a-->
### Códigos que se aproximan a la capacidad

<!--en:5b7fc8fe-->
El teorema de codificación de canal de Shannon (:numref:`subsec_mdl-channel-capacity`) garantiza que la comunicación fiable es posible a cualquier tasa por debajo de la capacidad del canal, pero su demostración se apoya en libros de códigos aleatorios cuya decodificación requiere tiempo exponencial. Cerrar la brecha entre ese teorema de existencia y el hardware práctico llevó décadas. Los códigos de comprobación de paridad de baja densidad (LDPC), que se decodifican de forma eficiente mediante el paso de mensajes en un grafo de factores disperso, se acercan notablemente a la capacidad en la práctica :cite:`Richardson.Urbanke.2008`. Los códigos polares :cite:`Arikan.2009` van un paso más allá: constituyen la primera familia explícita de códigos para la que se ha demostrado que alcanza la capacidad en canales simétricos de entrada binaria, con codificación y decodificación en $O(n \log n)$ operaciones para una longitud de bloque $n$. Los estándares inalámbricos 5G modernos emplean ambas familias.

<!--en:4cf7227a-->
### Compresión con pérdida aprendida

<!--en:3a5bd207-->
En la :numref:`subsec_mdl-rate-distortion` dedujimos la curva exacta de tasa-distorsión para una fuente gaussiana. Para fotografías naturales no se conoce ninguna función de tasa-distorsión en forma cerrada, de modo que cualquier códec de imágenes aprendido representa un punto de operación práctico por encima de esa frontera desconocida. :citet:`Balle.Laparra.Simoncelli.2017` entrenan tres componentes de forma conjunta: un codificador, un decodificador y un *modelo de entropía* que define una distribución de probabilidad aprendida sobre la representación latente cuantizada. Como el redondeo tiene gradiente nulo casi en todas partes, sustituyen la cuantización por ruido uniforme aditivo durante el entrenamiento. Su objetivo minimiza $R + \lambda D$, donde la tasa $R$ es la longitud de la codificación aritmética de la variable latente bajo el modelo de entropía (:numref:`sec_mdl-coding-compression`) y $D$ es la distorsión de reconstrucción de la imagen decodificada; variar $\lambda$ traza la curva de tasa-distorsión del códec al seleccionar el punto con pendiente $-\lambda$. En un trabajo posterior, :citet:`Balle.Minnen.Singh.ea.2018` condicionan el modelo de entropía a una segunda variable latente más pequeña, llamada *hiperprior*, que captura las variaciones espaciales en la complejidad de la imagen y reduce sustancialmente la tasa de bits con la misma calidad visual.

<!--en:4071a501-->
## Estimación de la información mutua

<!--en:9164835c-->
### Cotas superiores

<!--en:d22a5b6d-->
Todos los estimadores variacionales desarrollados en la :numref:`sec_mdl-mi-estimation` son cotas *inferiores* de la información mutua. Eso resulta útil cuando se desea maximizar la información compartida, pero no permite certificar que una representación aprendida retiene *poca* información sobre un atributo sensible o protegido que debería descartar. Para obtener una verdadera cota superior se necesita acceso a la densidad condicional $p(z \mid x)$, que proporciona un codificador estocástico. El cuello de botella de información variacional (:numref:`subsec_mdl-variational-bottleneck`) es una cota superior de este tipo y utiliza una aproximación marginal fija $r(z)$. La cota superior contrastiva de razón logarítmica, o CLUB :cite:`Cheng.Hao.Dai.ea.2020`, prescinde por completo de $r(z)$: promedia $\log p(z \mid x)$ sobre los pares correspondientes de un minilote y resta el promedio sobre los pares no correspondientes. Cuando $p(z \mid x)$ es la verdadera densidad del codificador, CLUB es una cota superior en esperanza. Sin embargo, entre una representación y un atributo protegido no se dispone de una densidad condicional analítica, por lo que hay que ajustar una red neuronal en su lugar. La cota superior entonces solo se cumple si la densidad condicional ajustada está más cerca, en divergencia KL, de la verdadera distribución conjunta que del producto de las marginales, una condición que no puede verificarse sin la misma densidad que faltaba desde el principio.

<!--en:5c8575b1-->
### Sesgo y varianza de las cotas

<!--en:c8d02af2-->
Incluso con el crítico óptimo exacto, las cotas variacionales se enfrentan a un marcado compromiso: NWJ es insesgada en promedio pero sufre una varianza elevada, mientras que InfoNCE tiene poca varianza pero está acotada superiormente por $\log N$ (:numref:`subsec_mdl-exact-critics`). :citet:`Poole.Oord.Alemi.ea.2019` introducen un único parámetro de mezcla que interpola suavemente entre ambas cotas y permite desplazarse a lo largo de este compromiso. Peor aún, :citet:`Song.Ermon.2020b` demuestran que la explosión de la varianza es fundamental y no un artefacto de un objetivo concreto: tanto en la cota NWJ como en la de Donsker-Varadhan, la varianza del estimador crece exponencialmente con la verdadera información mutua, incluso con un crítico exacto. La solución que proponen recorta la razón de densidades del crítico, lo que controla la varianza a costa de introducir sesgo. En resumen, todos los remedios disponibles desplazan el error entre la varianza y el sesgo en lugar de eliminarlo.

<!--en:6ab2338b-->
Como en los datos reales rara vez se conoce la información mutua verdadera, los mismos autores sugieren comprobaciones básicas de autocoherencia que no requieren conocer la respuesta: un estimador fiable debe permanecer inalterado cuando se añade a una variable una función determinista de sí misma, y debe duplicarse cuando un único par $(X, Y)$ se sustituye por dos copias independientes de sí mismo. En los conjuntos de datos de imágenes, los estimadores estándar que evalúan no superan estas pruebas básicas. Como regla práctica, compare siempre una estimación de información mutua de varios nats con el logaritmo del tamaño del lote, y confíe en un estimador con sus propios datos solo después de comprobar que supera allí estas pruebas de coherencia.

<!--en:161096d4-->
### Redes con ruido y la perspectiva del cuello de botella

<!--en:9cf578d6-->
El debate sobre la compresión de la :numref:`subsec_mdl-compression-debate` comenzó cuando :citet:`Tishby.Zaslavsky.2015` propusieron representar cada capa de una red neuronal frente a la frontera del cuello de botella de información (:numref:`sec_mdl-information-bottleneck`), que describe el valor máximo de $I(Y; Z)$ alcanzable para un $I(X; Z)$ dado. Sin embargo, como vimos en esa subsección, la idea tropieza con un escollo matemático: en una red determinista con entradas continuas, $I(X; Z)$ es formalmente infinita, por lo que no existe ninguna curva de compresión finita que seguir. :citet:`Goldfeld.Berg.Greenewald.ea.2019` convierten el problema en una cuestión bien planteada al inyectar un pequeño ruido gaussiano en las activaciones ocultas, lo que hace que $I(X; Z)$ sea finita. Bajo este modelo con ruido, $I(X; Z)$ puede efectivamente disminuir durante el entrenamiento, y los autores atribuyen esa caída a un agrupamiento geométrico a medida que las representaciones ocultas de la misma clase se aproximan entre sí. Según argumentan, ese agrupamiento es lo que en realidad estaban captando desde el principio las estimaciones anteriores de información mutua por intervalos en redes deterministas.

<!--en:e8db4f80-->
## Recursos generales de teoría de la información

<!--en:f3e47eb0-->
**Libros**

<!--en:5d2dbe48-->
- [Elements of Information Theory — Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X): la referencia clásica de posgrado que desarrolla la entropía, la divergencia KL (llamada aquí entropía relativa), la información mutua y sus reglas de la cadena desde primeros principios, junto con la codificación de fuente, la capacidad del canal y la teoría de tasa-distorsión; acompaña a la :numref:`sec_mdl-information_theory`, la :numref:`sec_mdl-coding-compression` y la :numref:`sec_mdl-mutual-information`.

<!--en:1c9c53df-->
- [Information Theory, Inference, and Learning Algorithms — David MacKay](https://www.inference.org.uk/mackay/itila/): disponible de forma gratuita en línea; entrelaza a lo largo de toda la obra la teoría de la información y el aprendizaje automático, con capítulos sobre códigos de símbolos y códigos de flujo (incluida la codificación aritmética) que acompañan a la :numref:`sec_mdl-coding-compression`.

<!--en:1fa9ddc6-->
- [Information Theory: From Coding to Learning — Polyanskiy & Wu](https://www.cambridge.org/9781108832908): un texto moderno de posgrado orientado a la estadística y el aprendizaje automático, cuyo tratamiento de las f-divergencias, las representaciones variacionales y el procesamiento de datos acompaña a la :numref:`sec_mdl-divergences-distances` y la :numref:`sec_mdl-mutual-information`; los [apuntes del curso MIT 6.441](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) a partir de los cuales nació el libro están disponibles de forma gratuita.

<!--en:4940a6ad-->
- [Computational Optimal Transport — Peyré & Cuturi](https://optimaltransport.github.io/book/): cubre las distancias de Wasserstein, la regularización entrópica y las iteraciones de Sinkhorn para la ciencia de datos, y complementa la mitad dedicada al transporte de la :numref:`sec_mdl-test-functions-transport`; el texto completo también está disponible en [arXiv](https://arxiv.org/abs/1803.00567).

<!--en:ae356d1b-->
- [The Minimum Description Length Principle — Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/): desarrolla el aprendizaje estadístico como compresión de datos mediante códigos en dos partes y códigos universales, y amplía la :numref:`subsec_mdl-mdl`; las ideas principales también se presentan en un [tutorial de acceso libre](https://arxiv.org/abs/math/0406077).

<!--en:b4a79945-->
**Cursos, tutoriales y software**

<!--en:912d6a39-->
- [Stanford EE376A Information Theory — Tsachy Weissman](https://web.stanford.edu/class/ee376a/): un curso accesible con [apuntes de clase](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf) públicos redactados por estudiantes que cubren la entropía, los códigos prefijo y los conjuntos típicos, y que acompañan a la :numref:`sec_mdl-information_theory` y la :numref:`sec_mdl-coding-compression`.

<!--en:268070ac-->
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/): una introducción visual intuitiva que avanza desde las longitudes de palabra código hasta la entropía, la entropía cruzada y la información mutua; acompaña a la :numref:`sec_mdl-information_theory`, la :numref:`sec_mdl-coding-compression` y la :numref:`sec_mdl-mutual-information`.

<!--en:ce625855-->
- [From GAN to WGAN — Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/): un recorrido claro que compara las pérdidas KL, de Jensen-Shannon y de Wasserstein para modelos generativos, en paralelo con la :numref:`sec_mdl-divergences-distances` y la :numref:`sec_mdl-test-functions-transport`.

<!--en:bc259aa4-->
- [POT: Python Optimal Transport — Flamary et al.](https://pythonot.github.io/): una biblioteca de Python de código abierto que ofrece solucionadores tanto para el transporte óptimo exacto como para las iteraciones de Sinkhorn con regularización entrópica, útil para calcular las distancias de la :numref:`sec_mdl-optimal-transport` en conjuntos de datos propios.

<!--en:13e6eab6-->
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): un tutorial accesible que explica por qué las funciones score evitan las constantes de normalización y cómo el score matching las ajusta a los datos (tema de la :numref:`sec_mdl-scores`), antes de pasar al muestreo y a los modelos de difusión.

<!--en:d63f4e40-->
**Artículos fundamentales**

<!--en:ab57dafd-->
- [Language Modeling Is Compression — Delétang et al.](https://arxiv.org/abs/2309.10668): combina un codificador aritmético con las probabilidades del siguiente token de un modelo de lenguaje, exactamente la idea demostrada en la :numref:`subsec_mdl-lm-compressor`.

<!--en:6a1067d6-->
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization — Nowozin et al.](https://arxiv.org/abs/1606.00709): muestra que cualquier f-divergencia da lugar a un objetivo de entrenamiento adversarial a través de su cota inferior mediante la conjugada de Fenchel, tal como se deduce en la :numref:`sec_mdl-f-gan-dual`.

<!--en:ebed8555-->
- [A Kernel Two-Sample Test — Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html): introduce la discrepancia máxima de medias, su estimador insesgado de dos muestras y la prueba de hipótesis resultante de la :numref:`sec_mdl-ipm-mmd`.

<!--en:ac6b4748-->
- [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875): sustituye la divergencia de Jensen-Shannon por la distancia de Wasserstein-1 para que los gradientes sigan siendo informativos incluso cuando los soportes no se solapan; acompaña a la :numref:`sec_mdl-optimal-transport`.

<!--en:d6f3fa17-->
- [Estimation of Non-Normalized Statistical Models by Score Matching — Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html): ajusta modelos no normalizados al emparejar el gradiente de la log-densidad con el de los datos y eliminar el score desconocido de los datos mediante integración por partes, los dos pasos clave de la :numref:`sec_mdl-scores`.

<!--en:58989f40-->
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests — Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html): contrasta si una muestra proviene de un modelo conocido únicamente a través de su score mediante evaluaciones por pares del núcleo, tal como se presenta en la :numref:`sec_mdl-ksd`.

<!--en:9c21094d-->
- [The Information Bottleneck Method — Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057): formula el problema de comprimir $X$ conservando información sobre $Y$, el marco teórico estudiado en la :numref:`sec_mdl-information-bottleneck`.

<!--en:a3fdafab-->
- [Estimating Mutual Information — Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641): estima la información mutua de variables continuas a partir de distancias a los vecinos más cercanos, el estimador de la :numref:`subsec_mdl-ksg` sobre el que se basa [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) de scikit-learn.

<!--en:9fed735f-->
- [On Variational Bounds of Mutual Information — Poole et al.](https://arxiv.org/abs/1905.06922): unifica las cotas de Barber-Agakov, Donsker-Varadhan, NWJ e InfoNCE en un único marco y analiza sus compromisos entre sesgo y varianza; acompaña a la :numref:`sec_mdl-mi-variational-bounds`.

<!--en:e06d1664-->
- [Representation Learning with Contrastive Predictive Coding — van den Oord et al.](https://arxiv.org/abs/1807.03748): introduce la pérdida InfoNCE como una cota inferior de la información mutua para el aprendizaje autosupervisado de representaciones, tal como se desarrolla en la :numref:`sec_mdl-infonce`.

<!--en:e67f7d89-->
[Discusiones](https://d2l.discourse.group/t/36867)
