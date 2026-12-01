<!--en:8e665c76-->
# Inicialización

<!--en:5a0276f0-->
Todas las redes neuronales que entrenamos hasta ahora partieron de pesos aleatorios. Por lo general, el inicializador predeterminado del framework se encargó de generarlos. Sin embargo, en la :numref:`sec_numerical_stability` vimos hasta qué punto importa esa elección. Si cada capa amplifica o atenúa ligeramente las activaciones, al apilar muchas capas el efecto se acumula de forma exponencial y el entrenamiento se estanca antes siquiera de empezar.

<!--en:6ce14970-->
En esa sección también dedujimos cómo resolver el problema para una sola capa. Generamos pesos con desviación estándar $g/\sqrt{n_\textrm{in}}$, donde $n_\textrm{in}$ es la anchura de entrada de la capa. La *ganancia* (en inglés, gain) $g$ compensa el efecto de la función de activación que sigue. Elegimos $g = \sqrt{2}$ antes de una ReLU (inicialización de He, véase la :numref:`subsec_he_init`) y $g = 1$ para una salida lineal. Con esta regla, cada capa conserva la media de los cuadrados de su entrada.

<!--en:290b36c7-->
Cabría esperar que aplicar esta regla a todas las capas resolviera de una vez por todas el problema de la inicialización. Sin embargo, en una red residual las activaciones siguen creciendo de forma explosiva con la profundidad, incluso si aplicamos la inicialización de He a cada capa. Cada bloque residual suma a su entrada la salida de su cuerpo $f$ (:numref:`sec_model_construction`). Supongamos que el cuerpo conserva la media de los cuadrados de la entrada y que su salida no está correlacionada con la entrada. Entonces la media de los cuadrados de la suma es el *doble* de la de la entrada. Tras 32 bloques residuales, la desviación estándar de las activaciones se multiplica por $2^{16} \approx 65{,}000$ antes del primer paso de gradiente.

<!--en:9d316d5d-->
Por tanto, una buena inicialización depende tanto del tipo de cada capa como de *cómo se conectan las capas en la arquitectura*. Necesitamos una forma sencilla de aplicar reglas personalizadas a todo un árbol de módulos. En la primera mitad de esta sección veremos cómo aplicar inicializadores a todo el árbol, limitar los valores extremos con distribuciones normales truncadas, escribir inicializadores personalizados y modificar los pesos en la misma zona de memoria. Dedique más tiempo a la segunda mitad. Allí analizaremos cómo crece la varianza de un bloque residual al siguiente. Veremos cómo controlar ese crecimiento de dos maneras, ya sea reduciendo la escala de la proyección de salida de cada bloque o inicializando sus pesos a cero.

<!--en:d794788b-->
## Aplicación de inicializadores

<!--en:9f3f4f2a-->
Como vimos en la :numref:`sec_numerical_stability`, los inicializadores predeterminados de las capas lineales no aplican la inicialización de He (:numref:`subsec_he_init`). Para aplicarla a todo el modelo, recorremos el árbol de módulos (:numref:`sec_model_construction`). Más adelante deduciremos una regla de ganancia que ajusta la escala de las ramas residuales en función de la profundidad. El mismo recorrido sirve para aplicarla. A continuación comparamos la inicialización predeterminada con la de He en una pila de 10 capas con ReLU, de anchura 256 y sin sesgos. Usamos 1024 entradas extraídas de la distribución normal estándar.

<!--en:09971a39-->
Por defecto, Gluon extrae los pesos de $U(-0.07, 0.07)$. La llamada `net.initialize(init.MSRAPrelu(factor_type='in', slope=0), force_reinit=True)` aplica la inicialización de He ($g = \sqrt{2}$) a todo el árbol de bloques y sobrescribe los pesos existentes:

<!--en:2330a90c-->
Por defecto, PyTorch extrae los pesos de $U(-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}})$, cuya varianza es la sexta parte de la que usa la inicialización de He. La llamada `net.apply(init_he)` ejecuta `init_he` en cada submódulo. La función `nn.init.kaiming_normal_` (con guion bajo al final) modifica los pesos en la misma zona de memoria, de modo que las referencias existentes a `nn.Parameter` siguen siendo válidas:

<!--en:90400139-->
Por defecto, Keras usa la distribución uniforme de Glorot. Para volver a inicializar un modelo de Keras, recorremos `model.layers` y usamos `assign` para asignar nuevos valores aleatorios en la misma zona de memoria. En cada capa creamos una instancia nueva con `initializer_class()` porque, si reutilizamos una instancia de un inicializador de Keras sin semilla explícita, obtenemos los mismos números:

<!--en:2509bf53-->
Por defecto, NNX usa la distribución normal de LeCun, con la mitad de la varianza de la inicialización de He. Recorremos `nnx.iter_modules(model)` y dividimos la clave aleatoria para obtener una nueva por cada capa `nnx.Linear`. Actualizamos `layer.kernel[...]` en la misma zona de memoria con `nnx.initializers.he_normal()`:

<!--en:f7fa322f-->
Con el inicializador predeterminado, la media de los cuadrados de la salida cae varios órdenes de magnitud porque cada capa multiplica la varianza por un factor estrictamente menor que uno. Al pasar a la inicialización de He, la media de los cuadrados de la salida vuelve a situarse aproximadamente entre la mitad y el doble de 1, la media de los cuadrados de la entrada. La dispersión restante se debe a las fluctuaciones aleatorias propias de una anchura finita, cuyo efecto se acumula a lo largo de las diez capas.

<!--en:a0c185f9-->
Esta es toda la interfaz. En capítulos posteriores usaremos funciones auxiliares que siguen este patrón, como `init_cnn` para las redes convolucionales. En cada caso, una función como `init_he` se pasa como argumento a `apply`.

<!--en:68e70fa3-->
### Distribuciones normales truncadas

<!--en:031a2497-->
Una distribución gaussiana sin truncar da la varianza deseada, pero sus colas se extienden hasta el infinito. En una capa muy pequeña esto rara vez importa. Sin embargo, entre los $10^8$ pesos de un modelo grande, es casi seguro que decenas de elementos disten de la media más de cinco desviaciones estándar. Para evitar valores atípicos extremos en la inicialización, modelos modernos de lenguaje y de visión como BERT y Vision Transformer extraen los pesos de una *distribución normal truncada*. Si una muestra dista de la media más de un múltiplo fijo de $\sigma$, se descarta y se vuelve a muestrear :cite:`Devlin.Chang.Lee.ea.2018,Dosovitskiy.Beyer.Kolesnikov.ea.2021`. El truncamiento de las colas también reduce ligeramente la varianza. Algunas implementaciones de los frameworks compensan esa reducción con un cambio de escala y otras conservan la varianza reducida.

<!--en:dde7d87f-->
Como `mxnet.init` carece de un inicializador integrado para la distribución normal truncada, usamos un bucle para volver a muestrear cada elemento que quede fuera de los límites $\pm 2\sigma$:

<!--en:865db9a3-->
`nn.init.trunc_normal_` recibe los límites *absolutos* `a` y `b` (por defecto, $\pm 2$). Por tanto, para truncar en $\pm 2\sigma$ con `std=0.02`, hay que pasar `a=-0.04, b=0.04`:

<!--en:e7538756-->
`tf.keras.initializers.TruncatedNormal` trunca la distribución en $\pm 2\sigma$ sin cambiar la escala. En cambio, `HeNormal` trunca la distribución y ajusta la escala para alcanzar la varianza objetivo:

<!--en:c81d9fca-->
`nnx.initializers.truncated_normal` recibe los límites expresados en múltiplos de $\sigma$ (`lower=-2.0, upper=2.0` por defecto):

<!--en:3070ac10-->
Al extraer un millón de pesos de una distribución normal con $\sigma = 0.02$, los pesos más extremos se acercan en valor absoluto a $5\sigma = 0.1$. En cambio, la normal truncada garantiza que $|w| \leq 0.04$. Al truncar las colas, la desviación estándar empírica baja de $0.02$ a unos $0.0176$. Los métodos que fijan $\sigma$, como el de BERT, aceptan esa ligera reducción. Los métodos que preservan la varianza ajustan la escala después del truncamiento para alcanzar exactamente la varianza objetivo.

<!--en:571b69e3-->
## Inicializadores personalizados y modificaciones directas

<!--en:9cf8b1b0-->
Cuando los inicializadores integrados no ofrecen lo que requiere un artículo o una arquitectura, podemos escribir nuestro propio inicializador o modificar directamente los tensores de parámetros. En ambos casos usamos la interfaz de inicialización de cada framework:

<!--en:6250ce76-->
En Gluon, un inicializador es una subclase de `init.Initializer`. Su método `_init_weight` recibe un array y lo llena en la misma zona de memoria.

<!--en:a1fe1c6a-->
En PyTorch, un inicializador es una función que sobrescribe un parámetro en la misma zona de memoria.

<!--en:c8d611cc-->
En Keras, un inicializador es un objeto que toma el par `(shape, dtype)` y devuelve un tensor. Para definirlo, creamos una subclase de `tf.keras.initializers.Initializer` e implementamos `__call__`. Luego podemos pasar una instancia a las capas mediante sus argumentos de inicialización.

<!--en:aa45a973-->
En NNX, cualquier función con la firma `(key, shape, dtype)
-> array` sirve como inicializador.

<!--en:902e89a0-->
### Una regla con ganancia configurable

<!--en:e90c85b3-->
Implementemos ahora la regla de inicialización normal de la introducción, que toma la ganancia como parámetro. Extraemos los pesos de una distribución normal con desviación estándar $g/\sqrt{n_\textrm{in}}$ para cualquier ganancia $g$ que elijamos. La inicialización de He corresponde a $g = \sqrt{2}$. En los experimentos con redes residuales también probaremos las ganancias $g = 1$, $g = 1/\sqrt{N}$ (para $N$ bloques) y $g = 0$ en la proyección de salida de cada bloque. Un solo inicializador reutilizable cubre los cuatro casos.

<!--en:3c1cfdd3-->
La subclase guarda la ganancia. En Gluon, el tensor de pesos tiene la forma $(n_\textrm{out}, n_\textrm{in})$:

<!--en:d2114cd4-->
La función sigue la convención de `torch.nn.init`. Sobrescribe el tensor que recibe y su nombre termina en un guion bajo. En PyTorch, el tensor de pesos tiene la forma $(n_\textrm{out}, n_\textrm{in})$:

<!--en:708ae98b-->
La subclase guarda la ganancia. En Keras, la matriz de pesos tiene la forma $(n_\textrm{in}, n_\textrm{out})$:

<!--en:a166fe8a-->
La función recibe la ganancia y devuelve el inicializador. En NNX, la matriz de pesos tiene la forma $(n_\textrm{in}, n_\textrm{out})$:

<!--en:1621841d-->
### Modificaciones directas

<!--en:394186ab-->
A veces queremos modificar directamente los valores de los parámetros, ya sea justo después de la inicialización o después de cargar los pesos. Como ReLU es positivamente homogénea, si reducimos a la mitad los pesos de la última capa de la pila de diez capas, cada activación de salida también se reduce a la mitad. Por tanto, la media de los cuadrados de las activaciones de salida debería reducirse a la cuarta parte.

<!--en:d09c81f1-->
`weight.data()[:] *= 0.5` modifica el array subyacente en la misma zona de memoria, fuera de `autograd.record()`.

<!--en:b59385f9-->
Para modificar los tensores hoja de tipo `nn.Parameter` en la misma zona de memoria, incluya las operaciones en un bloque `with torch.no_grad():` para que la diferenciación automática las admita.

<!--en:1ca11600-->
`w.assign(0.5 * w)` actualiza la variable `tf.Variable` en la misma zona de memoria, fuera de cualquier `GradientTape`.

<!--en:f1fbd632-->
`kernel[...] *= 0.5` modifica el array almacenado en la variable `nnx.Param` cuyo estado registra NNX.

<!--en:fc0e538e-->
En efecto, la media de los cuadrados de las activaciones de salida se reduce exactamente a la cuarta parte de su valor anterior.

<!--en:3a31b6a7-->
## Inicialización de redes residuales

<!--en:e05a429d-->
### Crecimiento de la varianza de un bloque al siguiente

<!--en:675db8eb-->
Antes afirmamos que, en una pila profunda de bloques residuales, las activaciones se disparan en la inicialización incluso cuando cada capa sigue la regla de He. Para demostrarlo, recordemos que un bloque residual calcula $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$. Tomemos el cuerpo de dos capas de la :numref:`sec_model_construction` y cuadrupliquemos la anchura intermedia, como en muchos bloques residuales y Transformers modernos. La primera capa lineal aumenta la anchura de $d$ a $4d$. Le siguen una ReLU y una *proyección de salida* lineal que reduce la anchura de $4d$ a $d$. Todos los sesgos se inicializan a cero. La primera capa usa la inicialización de He ($g = \sqrt{2}$) porque le sigue una ReLU. Para los pesos de la proyección de salida usamos una desviación estándar de $g/\sqrt{4d}$ y dejamos libre la ganancia $g$ ($g = 1$ corresponde a la regla habitual para capas lineales de la :numref:`sec_numerical_stability`).

<!--en:666bb71c-->
![Media de los cuadrados de la señal en cada punto de un bloque residual. La capa con inicialización de He duplica $m_k$, la ReLU reduce el resultado a la mitad y la proyección de salida lo multiplica por $g^2$. El camino de identidad conserva $m_k$ sin pasar por el cuerpo. Al sumar las dos señales, se suman sus medias de los cuadrados.](../img/bg-res-variance.svg)

<!--en:f9ef1c3c-->
Sea $m_k$ la media de los cuadrados de los elementos de $\mathbf{x}_k$. La :numref:`fig_bg_res-variance` muestra cómo cambia esta magnitud a lo largo del bloque. La primera capa lineal duplica $m_k$ y la ReLU reduce el resultado a la mitad, con lo que se recupera $m_k$ (:numref:`subsec_he_init`). A continuación, la proyección de salida multiplica la media de los cuadrados por $4d \cdot g^2/(4d) = g^2$. Así, la salida del cuerpo $f_k(\mathbf{x}_k)$ tiene una media de los cuadrados igual a $g^2 m_k$. Llegamos al paso decisivo. Como los pesos de la proyección de salida tienen media cero y son independientes de $\mathbf{x}_k$, la salida del cuerpo $f_k(\mathbf{x}_k)$ no está correlacionada con la señal $\mathbf{x}_k$ de la conexión de salto (en inglés, skip connection). Por tanto, al sumar las dos señales, se suman sus medias de los cuadrados:

<!--en:9558c174-->
Cada bloque multiplica la media de los cuadrados de las activaciones por $1 + g^2 > 1$ siempre que $g \neq 0$. Con $g = 1$, cada bloque duplica la varianza. Por tanto, tras $N$ bloques, la desviación estándar de las activaciones se multiplica por $2^{N/2}$. Alcanza $2\times$ su valor inicial tras 2 bloques, $16\times$ tras 8 bloques y $65{,}536\times$ tras 32 bloques. Cada capa por separado respetó la regla de la varianza y, aun así, las activaciones de la red se dispararon. La regla local no tiene en cuenta que la conexión de salto vuelve a sumar la entrada en cada bloque.

<!--en:041f0e21-->
### Reducción de la escala de la proyección de salida

<!--en:071c6ddb-->
Tras $N$ bloques, el factor multiplicativo acumulado es $(1 + g^2)^N$. Por tanto, para mantener las activaciones a una escala adecuada a cualquier profundidad, debemos reducir $g$ a medida que aumenta $N$. Si elegimos $g^2 = 1/N$, es decir, si multiplicamos los pesos de la proyección de salida de cada cuerpo por $1/\sqrt{N}$, obtenemos la siguiente cota:

<!--en:647ea4c7-->
porque $(1 + 1/N)^N$ crece de forma monótona y converge a $e$. Ahora la desviación estándar de las activaciones crece, como máximo, por un factor de $\sqrt{e} \approx 1.65$, sea cual sea la profundidad ($1.5$ tras 2 bloques, $1.60$ tras 8 y $1.64$ tras 32). El mismo factor de escala $1/\sqrt{N}$ se usa ampliamente en la práctica. GPT-2 :cite:`Radford.Wu.Child.ea.2019`, por ejemplo, multiplica la desviación estándar inicial de los pesos de la proyección de salida de cada *rama* residual por $1/\sqrt{N}$, donde $N$ es el número total de ramas residuales de la red. Sus bloques normalizan las entradas, por lo que el crecimiento es aditivo en lugar de multiplicativo (véanse los ejercicios). El mismo factor de escala mantiene acotada la suma. Fixup :cite:`Zhang.Dauphin.Ma.2019` deduce una regla de escala de este tipo, dependiente de la profundidad, para redes residuales sin ninguna capa de normalización.

<!--en:688036a4-->
### Proyecciones de salida nulas

<!--en:d2050dd3-->
¿Qué ocurre si llevamos esta idea al límite y fijamos $g = 0$? A primera vista, la inicialización a cero parece arriesgada. Si inicializamos a cero *todos* los pesos, la simetría hace que todas las unidades ocultas se comporten siempre de manera idéntica (:numref:`sec_numerical_stability`). El resultado cambia si inicializamos a cero *solo* la proyección de salida de cada cuerpo residual. En el paso cero, la salida de cada cuerpo es cero y cada bloque actúa exactamente como la aplicación identidad. Así, la red empieza con un comportamiento estable y el efecto de la profundidad aparece poco a poco durante el entrenamiento. La primera capa del cuerpo conserva sus pesos aleatorios. En la primera pasada hacia atrás, la proyección de salida recibe un gradiente distinto de cero porque las activaciones que recibe de la ReLU no son todas cero. La proyección deja de ser nula en la primera actualización. A partir del segundo paso, los gradientes también llegan a la primera capa. La :numref:`fig_bg_zero-out-proj` muestra las tres etapas y las compara con lo que sucede al inicializar todos los pesos a cero.

<!--en:4fa35449-->
![Solo se inicializa a cero la proyección de salida $W_{\mathrm{out}}$ de un cuerpo residual. En la primera pasada hacia adelante, la salida del cuerpo es $f = 0$, por lo que el bloque calcula la identidad, aunque el vector de activaciones ocultas $\mathbf{h}$ es distinto de cero. Por tanto, en la primera pasada hacia atrás, $W_{\mathrm{out}}$ recibe el gradiente no nulo $\boldsymbol{\delta}\mathbf{h}^\top$, donde $\boldsymbol{\delta}$ es el gradiente que llega a la salida del cuerpo. En cambio, el gradiente de $W_{\mathrm{in}}$ es cero. A partir del paso siguiente se entrenan ambas capas. En la fila inferior, ambas capas se inicializan a cero, por lo que $\mathbf{h} = 0$ y los gradientes de ambas matrices de pesos permanecen en cero.](../img/bg-zero-out-proj.svg)

<!--en:2bd65afb-->
La inicialización a cero de las ramas residuales tiene varios antecedentes. :citet:`Goyal.Dollar.Girshick.ea.2017` inicializaron a cero el factor de escala final de cada bloque residual para entrenar redes ResNet con minilotes grandes (en inglés, minibatches). Fixup combina las proyecciones de salida nulas con una regla de escala que depende de la profundidad. En trabajos posteriores se sustituye la matriz nula de cada rama por un único parámetro escalar que se inicializa a cero y se ajusta durante el entrenamiento :cite:`De.Smith.2020,Bachlechner.Majumder.Mao.ea.2021`.

<!--en:f4419e59-->
### Medición de la desviación estándar de las activaciones en función de la profundidad

<!--en:9f32ca44-->
Comprobemos ahora las tres predicciones de forma empírica. `WideResidualBlock` implementa el bloque residual $d \to 4d \to d$ con el inicializador normal personalizado de ganancia ajustable. La capa de expansión usa una ganancia de $\sqrt{2}$ y la proyección de salida usa la ganancia que fijemos con `out_gain`:

<!--en:f6b03778-->
A continuación, `std_across_depth` apila `num_blocks` bloques de anchura 64 y les pasa 256 vectores de entrada con elementos extraídos de $\mathcal{N}(0, 1)$. La función registra la desviación estándar de las activaciones en la entrada y después de cada bloque:

<!--en:b7b94990-->
Comparamos las tres reglas de ganancia: sin cambio de escala ($g = 1$), ajustada a la profundidad ($g = 1/\sqrt{N}$) y nula ($g = 0$). Mostramos las desviaciones estándar finales para $N = 2, 8, 32$ y trazamos la curva completa de la desviación estándar en función de la profundidad para $N = 32$:

<!--en:49d922c0-->
Las curvas empíricas confirman el análisis. En la pila sin cambio de escala, la desviación estándar se multiplica aproximadamente por $\sqrt{2}$ en cada bloque, lo que da una recta en la escala logarítmica. Tras 32 bloques, alcanza valores de entre unos 20 000 y 200 000 según la ejecución. En la mayoría de las ejecuciones queda ligeramente por debajo del valor teórico $\sqrt{\mathbb{E}[m_{32}]} = 65{,}536$. El producto de factores aleatorios positivos da lugar aquí a una distribución de la media de los cuadrados con asimetría hacia la derecha. Su mediana queda por debajo de su media, y ese orden se conserva al tomar la raíz cuadrada. Con activaciones iniciales que ya alcanzan decenas de miles, apenas tiene sentido intentar entrenar la pila sin cambio de escala. En cambio, con el factor de escala $1/\sqrt{N}$, la desviación estándar al final de cada pila se sitúa entre 1.4 y 1.9 para todas las profundidades ensayadas, en consonancia con el intervalo previsto de 1.5 a 1.65. Al inicializar a cero las proyecciones de salida, la desviación estándar conserva su valor inicial, aproximadamente 1, a lo largo de los 32 bloques.

<!--en:86496eb7-->
Con una comprobación rápida como esta en la pasada hacia adelante, detectamos de inmediato los fallos de inicialización antes de desperdiciar tiempo de GPU en el entrenamiento. Sin embargo, esta comprobación no permite determinar si la optimización será más rápida con el factor de escala $1/\sqrt{N}$ o con la inicialización a cero. Ambas opciones conservan la escala de la señal en el paso cero. La única diferencia es si las ramas residuales están activas desde el principio o se activan durante las primeras actualizaciones.

<!--en:b1cb85bb-->
Por último, recordemos que la inicialización solo controla el paso cero. Después, los pesos cambian con cada paso de gradiente. La inicialización por sí sola no garantiza que las activaciones conserven una escala adecuada durante el entrenamiento. Las capas de normalización ayudan a mantener esa escala (:numref:`sec_batch_norm`).

<!--en:30ac03ff-->
## Resumen

<!--en:1d69c352-->
Los inicializadores predeterminados de los frameworks no aplican la inicialización de He. Por eso, en las redes profundas sin capas de normalización debemos inicializar los pesos de forma explícita. Podemos hacerlo mediante argumentos del constructor, funciones de devolución de llamada que se aplican a todo el árbol de módulos o modificaciones directas en la misma zona de memoria. En los modelos grandes, las distribuciones normales truncadas evitan los valores atípicos extremos que pueden aparecer en raras ocasiones. En las redes residuales, las reglas de varianza por capa (véase la :numref:`sec_numerical_stability`) no bastan para controlar el crecimiento de las activaciones. Cada bloque suma a su entrada la salida de su cuerpo. Esta suma multiplica la media de los cuadrados de las activaciones por $1 + g^2$. Con $g = 1$, la desviación estándar de las activaciones se multiplica por $\sqrt{2}$ en cada bloque. Si multiplicamos los pesos de la proyección de salida de cada bloque por $1/\sqrt{N}$, la desviación estándar al final de la pila es como máximo $\sqrt{e}$ veces la desviación estándar de entrada para cualquier profundidad $N$. Si inicializamos a cero la proyección de salida, cada bloque calcula al principio la aplicación identidad sin que la simetría impida el aprendizaje.

<!--en:2294243a-->
## Ejercicios

<!--en:0b8f0959-->
1. **Normal truncada.** Al truncar una distribución normal en $\pm 2\sigma$, ¿qué fracción de los valores extraídos se descarta y cuánto se reduce la desviación estándar? Ninguna de las dos cantidades tiene una expresión cerrada elemental. Exprese ambas en función de la densidad y de la función de distribución de la normal estándar y calcúlelas con valores tabulados. Compruebe la desviación estándar con el valor que imprime el código de la :numref:`subsec_truncated_normals`. Para comprobar la fracción descartada, cuente los elementos de la muestra normal sin truncar de ese mismo ejemplo que quedan fuera de los límites $\pm 2\sigma$.

<!--en:e7513012-->
2. [code] **Entradas normalizadas.** Muchas redes residuales normalizan la entrada del cuerpo de cada bloque. Para cada ejemplo, el cuerpo recibe $\mathbf{x}_k / r_k$, donde $r_k$ es la media cuadrática de los elementos de $\mathbf{x}_k$, en lugar de recibir directamente $\mathbf{x}_k$.
    1. Demuestre que la media de los cuadrados de la salida del cuerpo es entonces $g^2$, sea cual sea la escala de $\mathbf{x}_k$. Demuestre también que, con $m_0 = 1$, la media de los cuadrados tras $N$ bloques es $1 + N g^2$. ¿En qué se diferencia este crecimiento con la profundidad del que presentan los bloques sin normalización de esta sección?
    1. ¿Qué ganancia mantiene la media de los cuadrados al final de la pila en 2 para todo $N$? Compárela con el factor de escala de GPT-2.
    1. Añada la normalización a `WideResidualBlock` y mida la desviación estándar en función de la profundidad para $g = 1$ y $g = 1/\sqrt{N}$ con $N = 32$. Compare los resultados con sus predicciones y con las mediciones de la gráfica de la :numref:`subsec_variance_across_depth`.

<!--en:8ea92892-->
3. [code] **Inicialización de Kaiming.** Implemente los inicializadores uniforme y normal de Kaiming (He) de la :numref:`subsec_he_init`. Incluya un argumento explícito `nonlinearity` que seleccione la ganancia correspondiente a `'relu'` o a `'linear'`.
    1. Pruebe ambos inicializadores en la matriz de pesos de una capa con 512 entradas y 256 salidas. Mida la media, la desviación estándar y el intervalo de valores. Para el inicializador normal, compare los resultados con los del inicializador normal con ganancia ajustable de esta sección. Para el uniforme, compruebe si los pesos respetan la cota teórica y compare la desviación estándar medida con la prevista. Explique cualquier diferencia entre los intervalos de valores.
    1. Aplique su inicializador normal a la pila de la :numref:`subsec_variance_across_depth` con la ganancia de `'relu'` en ambas capas de cada bloque. Prediga el factor por el que cada bloque multiplica la media de los cuadrados. Añada la curva que obtenga de las mediciones a la gráfica de la :numref:`subsec_variance_across_depth` y compruebe su predicción.

    *Adaptado de CMU 10-714, [Homework 2](https://github.com/dlsyscourse/hw2) y [Homework 4](https://github.com/dlsyscourse/hw4).*

<!--en:87579008-->
4. [code] **Gradientes en función de la profundidad.** ● En la pasada hacia atrás por un bloque, la traspuesta de la matriz jacobiana de $\mathbf{x} \mapsto \mathbf{x} + f(\mathbf{x})$ multiplica el gradiente.
    1. Repita el razonamiento de esta sección para la pasada hacia atrás. Demuestre que el cuerpo multiplica la media de los cuadrados del gradiente por $g^2$, aunque en la pasada hacia atrás la suma recorra las salidas de cada capa en lugar de las entradas. Así, cada bloque vuelve a multiplicar esa media por $1 + g^2$.
    1. Compruebe la predicción para las tres opciones de ganancia con $N = 32$. Calcule el gradiente de la suma de las salidas de la pila respecto a su entrada y compare la media de los cuadrados de ese gradiente con la del gradiente en la salida.

<!--en:4e24f4d9-->
5. [code] **Calibración a partir de los datos.** ● Inicialice la pila de la :numref:`subsec_variance_across_depth` con la ganancia sin escalar. Después, calíbrela bloque por bloque con un minilote de entradas de varianza unitaria. Para cada bloque por turno, propague el minilote hasta ese bloque y mida la desviación estándar de la salida $f_k(\mathbf{x}_k)$ de su cuerpo. Ajuste la escala de la proyección de salida del bloque para que esa desviación estándar sea $1/\sqrt{N}$. Así se adapta a una pila de bloques residuales el método de inicialización de :citet:`Mishkin.Matas.2016`, que ajusta la varianza a uno capa por capa.
    1. Explique por qué hay que calibrar los bloques en orden y por qué una sola pasada hacia adelante no basta para calibrarlos todos a la vez.
    1. Explique por qué se calibra la desviación estándar de la salida del cuerpo y no la de la salida del bloque $\mathbf{x}_k + f_k(\mathbf{x}_k)$.
    1. Prediga la desviación estándar al final de la pila calibrada. Trace la curva de la desviación estándar en función de la profundidad para la pila calibrada. Trace a su lado la curva que se obtiene con la regla de ganancia que depende de la profundidad y explique la diferencia.

<!--en:c9cd8213-->
[Discusiones](https://d2l.discourse.group/t/36754)

<!--en:63ca25c0-->
Inicialización de parámetros<br>**inicializadores predeterminados del framework · inicializadores para todo el árbol · normales truncadas · varianza residual $(1 + g^2)^N$ · factores de escala $1/\sqrt{N}$ y cero**

<!--en:ead987e9-->
::: {.slide title="Por qué las activaciones se disparan en las ResNet incluso con inicialización de He en cada capa"}

<!--en:4bb8ae0b-->
[La paradoja de la inicialización de redes residuales]{.kicker}

<!--en:9f7049f6-->
- **Conexiones de salto aditivas:** Cada bloque residual calcula $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$.

<!--en:99a6e699-->
- **Las varianzas de señales no correlacionadas se suman:** Si las señales $\mathbf{x}_k$ y $f_k(\mathbf{x}_k)$ tienen media de los cuadrados igual a uno y no están correlacionadas, la media de los cuadrados de su suma es el **doble** (varianza de salida igual a $2\times$ la de entrada en cada bloque).

<!--en:0950e4cd-->
- **Crecimiento exponencial con la profundidad:** Tras $N = 32$ bloques residuales, la desviación estándar de las activaciones alcanza $2^{32/2} = 2^{16} = 65{,}536\times$ su valor de entrada ya en el paso $0$.

<!--en:3d87873d-->
::: {.slide title="Los inicializadores predeterminados no aplican la inicialización de He" only="pytorch"}

<!--en:c9f9870b-->
[Por qué la inicialización predeterminada atenúa la señal al apilar muchas capas ReLU]{.kicker}

<!--en:3f3a2187-->
- **Factor multiplicativo predeterminado de la varianza por capa ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nn.Linear` extrae los pesos de $U(\pm 1/\sqrt{n_{\text{in}}})$. Por tanto, $\sigma^2 = \frac{1}{3n_{\text{in}}}$ y cada capa multiplica la media de los cuadrados por $\frac{1}{6}$ ($6^{-10} \approx 1.7 \times 10^{-8}$ tras 10 capas).

<!--en:0324cefa-->
- Con la **inicialización de He** ($\sigma^2 = 2/n_{\text{in}}$), el factor multiplicativo vale exactamente $1$.

<!--en:48656355-->
::: {.slide title="Los inicializadores predeterminados no aplican la inicialización de He" only="tensorflow"}

<!--en:c9f9870b-2-->
[Por qué la inicialización predeterminada atenúa la señal al apilar muchas capas ReLU]{.kicker}

<!--en:667b5732-->
- **Factor multiplicativo predeterminado de la varianza por capa ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `Dense` usa la uniforme de Glorot. Si $n_{\text{in}} = n_{\text{out}}$, se obtiene $\sigma^2 = \frac{1}{n_{\text{in}}}$ y el factor es $\frac{1}{2}$ ($2^{-10} \approx 9.8 \times 10^{-4}$ tras 10 capas).

<!--en:0324cefa-2-->
- Con la **inicialización de He** ($\sigma^2 = 2/n_{\text{in}}$), el factor multiplicativo vale exactamente $1$.

<!--en:d12b2438-->
::: {.slide title="Los inicializadores predeterminados no aplican la inicialización de He" only="jax"}

<!--en:c9f9870b-3-->
[Por qué la inicialización predeterminada atenúa la señal al apilar muchas capas ReLU]{.kicker}

<!--en:97d082c1-->
- **Factor multiplicativo predeterminado de la varianza por capa ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nnx.Linear` usa la normal de LeCun con $\sigma^2 = \frac{1}{n_{\text{in}}}$. Por tanto, cada capa multiplica la media de los cuadrados por $\frac{1}{2}$ ($2^{-10} \approx 9.8 \times 10^{-4}$ tras 10 capas).

<!--en:0324cefa-3-->
- Con la **inicialización de He** ($\sigma^2 = 2/n_{\text{in}}$), el factor multiplicativo vale exactamente $1$.

<!--en:cdc8aaf7-->
::: {.slide title="Los inicializadores predeterminados no aplican la inicialización de He" only="mxnet"}

<!--en:c9f9870b-4-->
[Por qué la inicialización predeterminada atenúa la señal al apilar muchas capas ReLU]{.kicker}

<!--en:2e2cb1d0-->
- **Factor multiplicativo predeterminado de la varianza por capa ReLU ($\frac{1}{2}n_{\text{in}}\sigma^2$):** `nn.Dense` extrae los pesos de $U(-0.07, 0.07)$. El factor es $0.21$ para una anchura de $256$ ($\approx 1.6 \times 10^{-7}$ tras 10 capas).

<!--en:0324cefa-4-->
- Con la **inicialización de He** ($\sigma^2 = 2/n_{\text{in}}$), el factor multiplicativo vale exactamente $1$.

<!--en:97915821-->
::: {.slide title="Aplicación de la inicialización de He a todo un árbol de módulos de 10 capas"}

<!--en:40fcfc2c-->
[Inicialización de todo el árbol]{.kicker}

<!--en:3327a490-->
- Si se recorre el árbol de módulos y se aplica la inicialización de He ($\sigma = \sqrt{2 / n_{\text{in}}}$), la media de los cuadrados de la salida de una pila de 10 capas ReLU vuelve a ser del orden de uno.

<!--en:6c981907-->
::: {.slide title="Recorrido del árbol de módulos para aplicar la inicialización de He"}

<!--en:40fcfc2c-2-->
[Inicialización de todo el árbol]{.kicker}

<!--en:bc871219-->
::: {.slide title="Eliminación de valores atípicos extremos al inicializar con una normal truncada"}

<!--en:2e227be1-->
[Límites en las colas al muestrear a gran escala]{.kicker}

<!--en:50d85ee0-->
- Con $10^8$ pesos, una gaussiana produce decenas de valores atípicos de magnitud $>5\sigma$. BERT y ViT usan una **normal truncada**: si una muestra cae fuera de los límites $\pm 2\sigma$, se extrae otra (desviación estándar $\approx 0.88\times$ la original):

<!--en:b382ea61-->
::: {.slide title="Implementación de un inicializador personalizado con ganancia ajustable" only="pytorch,mxnet"}

<!--en:b3fa61f9-->
[Interfaz de un inicializador personalizado]{.kicker}

<!--en:65b4a3cf-->
- Se implementa un inicializador normal reutilizable con desviación estándar $\sigma = g / \sqrt{n_{\text{in}}}$ (los pesos se almacenan con la forma `(n_out, n_in)`):

<!--en:3c28b707-->
::: {.slide title="Implementación de un inicializador personalizado con ganancia ajustable" only="tensorflow,jax"}

<!--en:b3fa61f9-2-->
[Interfaz de un inicializador personalizado]{.kicker}

<!--en:aef389a6-->
- Se implementa un inicializador normal reutilizable con desviación estándar $\sigma = g / \sqrt{n_{\text{in}}}$ (las matrices de pesos se almacenan con la forma `(n_in, n_out)`):

<!--en:9de1d271-->
::: {.slide title="Edición directa de tensores de parámetros en la misma memoria"}

<!--en:f4dd4886-->
[Modificación directa de los pesos]{.kicker}

<!--en:32be834a-->
También se puede cambiar la escala de los tensores de parámetros o editarlos directamente en la misma zona de memoria. Como ReLU es positivamente homogénea, al reducir a la mitad los pesos de la última capa, la media de los cuadrados de la salida se reduce a la cuarta parte:

<!--en:52e8d812-->
::: {.slide title="Deducción del factor de crecimiento de la varianza al pasar por un bloque residual"}

<!--en:c82ffbad-->
[Análisis de la varianza en un bloque residual]{.kicker}

<!--en:5cb33b84-->
1. **La expansión seguida de ReLU conserva la escala de la entrada:** La capa de expansión de $d \to 4d$ con inicialización de He ($\text{Var} = 2/d$) duplica la media de los cuadrados hasta $2m_k$. ReLU la reduce a la mitad y recupera el valor $m_k$.

<!--en:1e112da2-->
2. **La proyección de salida multiplica la media de los cuadrados por $g^2$:** Con la proyección de $4d \to d$ ($\text{Var} = g^2/(4d)$), la media de los cuadrados a la salida del cuerpo es $g^2 m_k$.

<!--en:024d4efc-->
3. **Las señales de la conexión de salto y del cuerpo no están correlacionadas, por lo que sus medias de los cuadrados se suman:** $\mathbb{E}[\mathbf{x}_k^\top f_k(\mathbf{x}_k)] = 0 \implies m_N = (1 + g^2)^N m_0$.

<!--en:7fb08e55-->
::: {.slide title="Tres reglas de ganancia para pilas de bloques residuales de profundidad N"}

<!--en:44f46334-->
[Control del crecimiento acumulado de la varianza con la profundidad]{.kicker}

<!--en:125ac519-->
- **Ganancia sin cambio de escala ($g = 1$):** La varianza se duplica en cada bloque ($m_N = 2^N m_0$). La desviación estándar de las activaciones alcanza $2^{16} = 65{,}536\times$ su valor de entrada cuando $N = 32$.

<!--en:e701b842-->
- **Ganancia ajustada a la profundidad ($g = 1/\sqrt{N}$, GPT-2):** La varianza se multiplica por $1 + 1/N$ en cada bloque, por lo que se cumple la cota $m_N \le e\,m_0$ ($\text{std} \le \sqrt{e} \approx 1.65\times$).

<!--en:6f339093-->
- **Inicialización a cero ($g = 0$, Fixup):** Al inicio, cada bloque residual implementa exactamente la aplicación identidad ($m_N = m_0$, $\text{std} = 1.00\times$).

<!--en:685cfc63-->
::: {.slide title="Por qué el factor 1/√N limita el crecimiento de la desviación estándar a √e a cualquier profundidad"}

<!--en:ccee0831-->
[Regla de GPT-2 para el cambio de escala de las ramas residuales]{.kicker}

<!--en:10773cc4-->
- **Cota independiente de la profundidad:** Como $(1 + 1/N)^N \nearrow e$, la desviación estándar de las activaciones nunca supera $\sqrt{e} \approx 1.65\times$ la desviación estándar de la entrada, ya tenga el modelo 8, 32 o 1000 bloques.

<!--en:7c37133f-->
- **Uso en la práctica:** GPT-2 multiplica por $1/\sqrt{N}$ la desviación estándar inicial de los pesos de la proyección de salida de cada rama residual.

<!--en:781f5f9d-->
::: {.slide title="Por qué al inicializar a cero las proyecciones de salida se evita la trampa de la simetría"}

<!--en:75f1be44-->
[Proyecciones de salida nulas (g = 0)]{.kicker}

<!--en:0c83a622-->
- **Paso 0 (la red calcula la identidad):** Al inicializar a cero *solo* la proyección de salida ($\mathbf{W}_{\text{out}} = \mathbf{0}$), se obtiene $f_k(\mathbf{x}_k) = \mathbf{0}$. Por tanto, $\mathbf{x}_{k+1} = \mathbf{x}_k$ y la varianza sigue siendo unitaria.

<!--en:ed7d43e8-->
- **Pasada hacia atrás del paso 1 (gradiente de la proyección):** Como la capa de expansión ($d \to 4d$) tiene pesos aleatorios con inicialización de He, los vectores de activaciones $\mathbf{h}_k$ que produce ReLU pueden ser distintos de cero y diferir entre ejemplos.

<!--en:560efa37-->
- **Primera actualización:** En el paso 1 se usa el gradiente $\nabla_{\mathbf{W}_{\text{out}}} L = (\nabla_{\mathbf{x}_{k+1}} L)\mathbf{h}_k^\top \neq \mathbf{0}$ para actualizar $\mathbf{W}_{\text{out}}$. A partir del paso 2, los gradientes ya se propagan a través de la proyección de salida hacia el interior del cuerpo.

<!--en:23468837-->
::: {.slide title="WideResidualBlock con ganancia de salida configurable"}

<!--en:5e7332f1-->
[Diseño del experimento]{.kicker}

<!--en:ca2d0705-->
Se prueban las tres reglas de ganancia en un bloque residual de $d \to 4d \to d$ (`WideResidualBlock`, de anchura $d = 64$), con inicialización de He ($g = \sqrt{2}$) en la capa de expansión y ganancia `out_gain` en la proyección de salida:

<!--en:cc2c4972-->
::: {.slide title="Medición de la desviación estándar de las activaciones en función de la profundidad"}

<!--en:70e4f6ac-->
[Diagnóstico mediante una pasada hacia adelante]{.kicker}

<!--en:7901f818-->
`std_across_depth` apila `num_blocks` bloques de anchura $d = 64$, introduce un minilote de 256 vectores con componentes de distribución $\mathcal{N}(0, 1)$ y registra la desviación estándar empírica tras cada bloque:

<!--en:94131e87-->
::: {.slide title="Comprobación empírica a lo largo de 32 bloques residuales"}

<!--en:24d6ce89-->
[Comparación entre teoría y mediciones]{.kicker}

<!--en:bd9175e1-->
Las mediciones con ganancias de $g = 1$, $1/\sqrt{N}$ y $0$ en pilas de $N \in \{2, 8, 32\}$ bloques confirman el factor de crecimiento $(1+g^2)^N$ de la media de los cuadrados:

<!--en:81229fdc-->
- **Comprobar siempre la pasada hacia adelante en el paso 0:** Basta con pasar un lote de entradas de varianza unitaria por una arquitectura nueva para detectar en milisegundos si la varianza se dispara.

<!--en:36c90c3c-->
::: {.slide title="Repaso de conceptos: inicialización y cambio de escala de las ramas residuales"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:4f7fedec-->
Calcular los factores multiplicativos de la varianza en estos tres casos de inicialización:

<!--en:3355259e-->
1. Un MLP de 10 capas con activación ReLU ($256 \to 256$, sin sesgos) usa un inicializador uniforme $\mathcal{U}(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$. ¿Por qué factor multiplica cada capa la media de los cuadrados de las activaciones? ¿Qué ocurre tras 10 capas?

<!--en:0c1c1141-->
2. Un inicializador extrae pesos de $\mathcal{N}(0, \sigma^2)$ y trunca la distribución en $\pm 2\sigma$ (la desviación estándar se multiplica por $0.88$). Después cambia la escala para que la desviación estándar final sea $\sigma = 0.02$. ¿Cuál es el máximo valor posible de $|w|$ tras el cambio de escala?

<!--en:ebce58c3-->
3. ¿Cuál es la mayor ganancia $g$ de la proyección de salida para la que la media de los cuadrados tras $N = 100$ bloques residuales no supera $3\times$ la media de los cuadrados de la entrada?

<!--en:557b98b6-->
**Respuestas:**

<!--en:c774da1f-->
1. **$\frac{1}{6}$ por capa ($6^{-10} \approx 1.7 \times 10^{-8}$ tras 10 capas):** Con $\text{Var}(w) = \frac{1}{3 n_{\text{in}}}$, la capa lineal multiplica la media de los cuadrados por $\frac{1}{3}$. ReLU la reduce a la mitad, por lo que el factor multiplicativo de la capa completa es $\frac{1}{6}$.

<!--en:f2eadc11-->
2. **$|w|_{\max} = \frac{2\sigma}{0.88} \approx 2.27\sigma = 0.0455$:** El cambio de escala divide los límites de truncamiento $\pm 0.04$ por $0.88$.

<!--en:547ac629-->
3. **$g \le \sqrt{3^{1/100} - 1} \approx \sqrt{\ln(3)/100} \approx 0.105$** (el límite está cerca de $1/\sqrt{100} = 0.10$, ganancia con la que se obtiene un factor de $1.01^{100} \approx 2.70$).

<!--en:efdf9274-->
::: {.slide title="Resumen: inicialización de parámetros"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f2767a5e-->
- **Inicialización de una capa y de todo el árbol:** Aplicar la regla $\sigma = g/\sqrt{n_{\text{in}}}$ ($g = \sqrt{2}$ para ReLU) a todo el árbol de módulos evita que la señal se atenúe con la profundidad. Las normales truncadas descartan los valores atípicos de magnitud $>2\sigma$.

<!--en:1e256ed2-->
- **Crecimiento de la media de los cuadrados en los bloques residuales:** Según la relación $m_{k+1} = (1 + g^2)m_k \implies m_N = (1 + g^2)^N m_0$, la media de los cuadrados se multiplica por $2^N$ cuando $g = 1$.

<!--en:554487e1-->
- **Cambio de escala de las ramas residuales:** Con una ganancia de $g = 1/\sqrt{N}$ en la proyección de salida, la desviación estándar alcanza como máximo $\sqrt{e} \approx 1.65\times$ su valor de entrada. Con $g = 0$, cada bloque actúa exactamente como la aplicación identidad al inicio.
