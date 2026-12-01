<!--en:6c8090c7-->
# Capas y funciones personalizadas

<!--en:113b57c0-->
La biblioteca integrada de un framework de aprendizaje profundo ofrece las capas que ya son de uso común, como las proyecciones lineales, las funciones de activación y el dropout. Sin embargo, la investigación avanza más rápido que los ciclos de publicación de nuevas versiones. Una capa recién propuesta puede tardar años en aparecer en las bibliotecas oficiales. Un ejemplo es *RMSNorm*, una capa de normalización que ajusta la escala de cada vector de activaciones para que su media cuadrática (en inglés, root mean square, RMS) sea aproximadamente uno. La propuesta se publicó en 2019 :cite:`Zhang.Sennrich.2019` y tardó años en llegar a las bibliotecas estándar de capas. Hasta entonces, cada proyecto que necesitaba RMSNorm tenía que implementarla a mano o importar una versión de terceros. Para que una capa personalizada funcione como una capa integrada, sus parámetros deben llegar al optimizador y su estado debe poder serializarse en checkpoints y transferirse a las GPU. Además, debe poder combinarse con las capas integradas en contenedores tanto secuenciales como personalizados.

<!--en:9beb757b-->
A veces, la dificultad está en la derivada de una operación de la pasada hacia adelante (en inglés, forward pass). Para que un modelo de 8000 millones de parámetros (:numref:`sec_model_construction`) quepa en una memoria limitada, es habitual cuantizar los pesos como enteros de 4 bits. Así, los pesos ocupan solo 4 GB, la cuarta parte de lo que ocuparían en punto flotante de 16 bits. Cuantizar un modelo ya entrenado no requiere gradientes. *Entrenar* con pesos cuantizados en la pasada hacia adelante sí los requiere, y ahí el redondeo supone un obstáculo. Su derivada es cero en casi todas partes, por lo que todo peso que se cuantiza durante esa pasada recibe un gradiente nulo y deja de aprender.

<!--en:108a220e-->
En esta sección construiremos ambos tipos de extensiones. Las operaciones del framework (optimización, guardado de checkpoints y traslado entre dispositivos) recorren el estado registrado en el árbol de módulos (:numref:`sec_model_construction`). Para que una capa personalizada participe automáticamente en estas operaciones, basta con crear una subclase del módulo base y registrar sus tensores. Veremos cuatro ejemplos. Empezaremos con una capa sin estado y luego implementaremos `RMSNorm` con un parámetro que se aprende durante el entrenamiento. El tercer ejemplo es una capa de características aleatorias (en inglés, random features) con búferes fijos que no se entrenan. En el cuarto, personalizaremos la pasada hacia atrás (en inglés, backward pass) con el *estimador de paso directo* (en inglés, straight-through estimator) para propagar el gradiente a través del redondeo.

<!--en:fce2e222-->
## Capas sin parámetros

<!--en:3d5a6aa1-->
Empecemos con la capa personalizada más sencilla posible, una capa que no conserva ningún estado. `CenteredLayer` resta la media global del tensor de entrada a cada uno de sus elementos. Para construirla, creamos una subclase del módulo base del framework e implementamos solo la pasada hacia adelante.

<!--en:4ea1c8fb-->
El vector `[1, 2, 3, 4, 5]` tiene media 3, por lo que `CenteredLayer` desplaza sus valores de modo que van de $-2$ a $2$:

<!--en:5939ba1c-->
Como `CenteredLayer` tiene la misma interfaz de módulo que las capas integradas, podemos insertarla directamente en un contenedor secuencial después de una capa lineal para centrar las salidas de esta última. La media resultante debería ser cero. En aritmética de punto flotante, un pequeño residuo del orden de $10^{-8}$ o menor se debe al error de redondeo habitual y no indica un fallo del código.

<!--en:aa9687f2-->
La capa `Dense` que precede a la capa personalizada tiene parámetros, por lo que debemos ejecutar `initialize()` antes de llamar al contenedor por primera vez.

<!--en:23fc7cf7-->
NNX crea los parámetros de `Linear` en el constructor de la capa, por lo que allí especificamos las anchuras de entrada y de salida.

<!--en:102c9ddf-->
## Capas con parámetros

<!--en:22f2a493-->
En la :numref:`sec_numerical_stability` vimos que, según los pesos de las capas, la escala de las activaciones puede desviarse cada vez más de su valor inicial a medida que aumenta la profundidad. Una *capa de normalización* elimina esa sensibilidad al cambiar la escala de cada vector de activaciones para llevarlo a una magnitud controlada. La red puede ajustar esa magnitud mediante un parámetro de escala que aprende durante el entrenamiento. Estudiaremos esta familia de capas en detalle a partir de la :numref:`sec_batch_norm`. Aquí implementaremos la más sencilla, *RMSNorm*.

<!--en:bb93ce31-->
### RMSNorm

<!--en:96e0926e-->
Sea $\mathbf{x} \in \mathbb{R}^d$ un vector de entrada cuya media cuadrática es $\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$. RMSNorm divide $\mathbf{x}$ por su media cuadrática y multiplica el resultado, elemento a elemento, por un vector de *ganancia* (en inglés, gain) $\mathbf{g} \in \mathbb{R}^d$ que se aprende durante el entrenamiento:

<!--en:7cb19041-->
Una constante pequeña $\epsilon$ (por ejemplo, $10^{-6}$) evita la división por cero. Si inicializamos $\mathbf{g}$ en $\mathbf{1}$, la media cuadrática de la salida es cercana a 1 siempre que la media de los cuadrados de la entrada sea mucho mayor que esa constante. Por ejemplo, para $\mathbf{x} = (3, 4)$, la media de los cuadrados es $(9 + 16)/2 = 12.5$ y la media cuadrática es aproximadamente $3.536$. Así obtenemos $(0.849, 1.131)$. Si cambiamos la escala de la entrada a $(300, 400)$, obtenemos la misma salida con la precisión indicada. Desde el punto de vista geométrico (:numref:`fig_bg_rmsnorm`), si despreciamos la constante, RMSNorm conserva la dirección de $\mathbf{x}$ al proyectarlo sobre la esfera de radio $\sqrt{d}$. A continuación, $\mathbf{g}$ cambia la escala de cada eje de coordenadas.

<!--en:a452fff6-->
![RMSNorm en dos dimensiones, sin la constante de estabilización. A la izquierda, con ganancia 1, cada entrada no nula (azul) se desplaza por la semirrecta que parte del origen y pasa por ella hasta alcanzar la circunferencia de radio $\sqrt{2}$ (naranja). Dos entradas de longitudes 0.6 y 2.9 situadas en la misma semirrecta llegan al mismo punto. A la derecha, la ganancia $\mathbf{g} = (1.5, 0.5)$ transforma la circunferencia en una elipse de semiejes $1.5\sqrt{2}$ y $0.5\sqrt{2}$.](../img/bg-rmsnorm.svg)

<!--en:9133da9f-->
RMSNorm simplifica la *normalización por capas* (en inglés, layer normalization) :cite:`Ba.Kiros.Hinton.2016`. Esta última resta además la media de cada ejemplo (como si se aplicara `CenteredLayer` a cada fila) y suma un sesgo aprendido después del cambio de escala. Zhang y Sennrich mostraron que omitir el centrado respecto a la media reduce el cálculo y rara vez perjudica el rendimiento. Por eso, muchos modelos de lenguaje modernos, entre ellos Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` (:numref:`sec_model_construction`), usan RMSNorm en toda la red.

<!--en:b43cd0c3-->
Como debemos entrenar $\mathbf{g}$, la capa lo registra como parámetro (:numref:`sec_parameters`). El resto de la implementación sigue directamente la fórmula.

<!--en:6f6bb63d-->
En Gluon, al asignar un `gluon.Parameter` a un atributo, el parámetro queda registrado. Lo declaramos con un nombre, una forma y un inicializador. Su array se crea al ejecutar `initialize()`. En la pasada hacia adelante, `data(X.device)` recupera la copia que se encuentra en el mismo dispositivo que la entrada.

<!--en:d0bec796-->
En PyTorch, al asignar a un atributo un tensor envuelto en `nn.Parameter`, el tensor queda registrado como parámetro.

<!--en:853b1c21-->
En Keras, `add_weight` crea y registra una variable. Lo invocamos en el método `build`, que se ejecuta en la primera llamada a la capa, una vez que se conoce la forma de la entrada. Así, no hace falta indicar la anchura de la capa.

<!--en:c9e19d33-->
En NNX, al asignar a un atributo un array envuelto en `nnx.Param`, el array se convierte en un parámetro del módulo.

<!--en:5245170c-->
Probamos `RMSNorm` con el vector $(3, 4)$ y con el que se obtiene al multiplicarlo por 100, $(300, 400)$. Para ambas filas deberíamos obtener $(0.849, 1.131)$:

<!--en:4e246375-->
### Registro

<!--en:d2329f3e-->
¿Por qué implementar RMSNorm como una subclase del módulo base en vez de llamar a una función con un tensor de ganancia independiente? El registro da a la capa personalizada las mismas cuatro capacidades que a las capas integradas. Los optimizadores pueden localizar sus parámetros. Además, la capa se puede combinar con otras en un contenedor, guardar su estado en un checkpoint y trasladarse de un dispositivo a otro (véanse la :numref:`sec_model_construction` y la :numref:`sec_parameters`). Para comprobarlo de extremo a extremo, colocamos `RMSNorm` entre dos capas lineales y damos un paso de gradiente para que cambie el vector de ganancia, cuyos elementos valían uno. Después copiamos el estado completo en un clon recién inicializado. Ambos modelos deberían producir salidas idénticas. En la :numref:`sec_read_write` aplicaremos el mismo procedimiento con checkpoints en disco.

<!--en:f755d2ea-->
En efecto, el vector de ganancia cambia tras la actualización y la salida del clon coincide bit a bit con la del modelo entrenado. En `RMSNorm` basta con registrar `self.gain`, sin añadir código repetitivo.

<!--en:f0a7369f-->
### Comparación con las implementaciones de los frameworks

<!--en:6765297f-->
Superar las pruebas de integración demuestra que la capa se integra correctamente en el framework. Aún queda por comprobar que los cálculos sean correctos. Cuando la biblioteca ofrece una implementación nativa equivalente, podemos hacer de inmediato una comprobación numérica básica al comparar ambas implementaciones con pesos no triviales.

<!--en:8e4bad43-->
Gluon ofrece `nn.LayerNorm`, pero carece de una capa RMSNorm integrada. Por eso usamos nuestra implementación de `RMSNorm`.

<!--en:f68182cb-->
Asignamos la misma ganancia no trivial (`linspace(0.5, 1.5, 8)`) a la capa personalizada `RMSNorm` y a la capa nativa `nn.RMSNorm` y comprobamos que sus salidas coinciden:

<!--en:29091cf2-->
Asignamos la misma ganancia no trivial (`linspace(0.5, 1.5, 8)`) a la capa personalizada `RMSNorm` y a la capa nativa `tf.keras.layers.RMSNormalization` y comprobamos que sus salidas coinciden:

<!--en:25f896ce-->
Asignamos la misma ganancia no trivial (`linspace(0.5, 1.5, 8)`) a la capa personalizada `RMSNorm` y a la capa nativa `nnx.RMSNorm` y comprobamos que sus salidas coinciden:

<!--en:ae3304f5-->
Si una capa integrada de la biblioteca cumple sus especificaciones, úsela de preferencia en producción por la facilidad de mantenimiento y la velocidad de los kernels fusionados. Escriba capas personalizadas para implementar operaciones nuevas o modificaciones que la biblioteca no ofrezca.

<!--en:27ce4ae6-->
## Capas con estado fijo

<!--en:03ff3ec5-->
Algunas capas dependen de arrays que no se aprenden por descenso de gradiente ni se vuelven a calcular desde cero en cada llamada. Se generan una sola vez al construir la capa y deben permanecer fijos durante toda la vida del modelo. Un ejemplo clásico es la capa de *características aleatorias* :cite:`Rahimi.Recht.2007`. Esta capa proyecta un minilote (en inglés, minibatch) $\mathbf{X}$ mediante una matriz fija $\mathbf{W} \in \mathbb{R}^{d \times D}$ cuyos elementos se extraen de una distribución normal estándar. A continuación, suma las fases aleatorias $\mathbf{b} \in \mathbb{R}^D$, que se extraen de una distribución uniforme en $[0, 2\pi]$, y aplica el coseno elemento a elemento:

<!--en:4a230b3d-->
Cada fila de $\mathbf{Z}$ proporciona $D$ características no lineales fijas. Lo sorprendente es que, sin actualizar nunca $\mathbf{W}$ ni $\mathbf{b}$, una sola capa lineal entrenable que recibe estas características puede aproximar una gran variedad de funciones no lineales.

<!--en:a8ff0aeb-->
Al igual que las estadísticas móviles de `Standardizer` (:numref:`subsec_params_buffers`), $\mathbf{W}$ y $\mathbf{b}$ deben permanecer fijos durante la optimización. También deben guardarse con el modelo en los checkpoints y acompañarlo cuando se traslada a otro dispositivo. Por eso los registramos como búferes:

<!--en:a2a5cc02-->
Usemos ahora `RandomFeatures` para ajustar $y = \sin(3x)$ en 100 puntos equiespaciados del intervalo $[-2, 2]$. Las 500 características aleatorias sirven de entrada a una sola capa lineal que entrenamos con Adam. Como $\mathbf{W}$ y $\mathbf{b}$ se registran como búferes y no como parámetros, el optimizador solo actualiza el cabezal lineal, aunque le pasemos el modelo completo:

<!--en:09f4acb5-->
La combinación aprendida aproxima bien $\sin(3x)$ y alcanza un error cuadrático medio (en inglés, mean squared error, MSE) inferior a 0.01, frente a 0.5 para el modelo de referencia que siempre predice cero.

<!--en:1ccef5ce-->
Veamos qué ocurre si el checkpoint solo guarda el cabezal lineal entrenado. Al crear una nueva instancia del modelo, se generan valores aleatorios completamente distintos para $\mathbf{W}$ y $\mathbf{b}$. Así, la capa lineal recibe características que nunca vio durante el entrenamiento. Comparamos el ajuste que se recupera al restaurar solo el cabezal lineal con el que se recupera al restaurar el estado completo, incluidos los búferes:

<!--en:6fd9c038-->
Si cargamos solo los pesos de la capa lineal, el MSE aumenta en más de dos órdenes de magnitud y el resultado no mejora el de predecir siempre cero. En cambio, si restauramos el estado completo, incluidos los búferes, recuperamos exactamente el ajuste obtenido durante el entrenamiento.

<!--en:6ac608ef-->
En capítulos posteriores usaremos este mismo mecanismo de búferes para almacenar tablas no entrenables y estadísticas móviles. Dos ejemplos son la media móvil y la varianza móvil de la normalización por lotes (en inglés, batch normalization) (:numref:`sec_batch_norm`).

<!--en:3018e5db-->
## Funciones con gradientes personalizados

<!--en:ef8a0dc2-->
Hasta ahora hemos escrito las pasadas hacia adelante y hemos dejado la pasada hacia atrás en manos de la diferenciación automática. Este método calcula la derivada de cada operación, y a veces eso mismo dificulta el aprendizaje. Volvamos al ejemplo inicial de la cuantización a 4 bits. En la pasada hacia adelante, la función que redondea los pesos a enteros es constante por tramos. Su derivada exacta es cero en casi todas partes. Así, cada peso al que se aplica el redondeo recibe un gradiente nulo:

<!--en:c7d93d64-->
TensorFlow declara que el redondeo no es diferenciable. Por eso, si omitimos el argumento `unconnected_gradients`, la cinta de gradientes (en inglés, gradient tape) devuelve `None`. Con ese argumento podemos pedir que devuelva ceros, que coinciden con la derivada en los puntos del ejemplo.

<!--en:3dc0468a-->
El gradiente nulo es matemáticamente exacto allí donde existe la derivada, pero detiene el aprendizaje. El *estimador de paso directo* (STE) :cite:`Bengio.Leonard.Courville.2013` evita este problema al desacoplar las dos pasadas. En la pasada hacia adelante se sigue redondeando a enteros. En la pasada hacia atrás se trata el redondeo como si fuera la función identidad (derivada 1) y se transmite el gradiente entrante sin modificarlo. Por diseño, esta derivada *no* es la derivada exacta del redondeo. Aun así, la aproximación funciona bien en la práctica porque la función escalonada $\textrm{round}(x)$ nunca se aparta de la identidad en más de $1/2$ (:numref:`fig_bg_ste`). Como la diferenciación automática calcula la derivada de la función que se evalúa en la pasada hacia adelante, definimos explícitamente la regla que usará la derivada sustituta en la pasada hacia atrás.

<!--en:e5146107-->
![El estimador de paso directo. En la pasada hacia adelante, la función escalonada round(x) se mantiene cerca de la identidad (línea discontinua). La derivada exacta del redondeo es cero en casi todas partes. En la pasada hacia atrás, el estimador usa la derivada de la identidad, que vale 1.](../img/bg-ste.svg)

<!--en:2ee77b5e-->
En Gluon usamos una subclase de `autograd.Function` y definimos un método para cada pasada:

<!--en:c98f8612-->
En PyTorch usamos una subclase de `torch.autograd.Function` y definimos un método estático para cada pasada:

<!--en:49b5cb73-->
En TensorFlow usamos el decorador `@tf.custom_gradient`. La función decorada devuelve la salida junto con la regla para la pasada hacia atrás:

<!--en:454a60d8-->
En JAX usamos `jax.custom_vjp` para asociar a una función ordinaria una regla para la pasada hacia atrás. En esa regla implementamos a mano el producto vector-jacobiana (en inglés, vector-Jacobian product, VJP):

<!--en:2b660eb1-->
Cree una instancia nueva con `RoundSTE()` en cada llamada, ya que cada instancia de `Function` solo se puede usar una vez. Si `backward` necesita tensores de la pasada hacia adelante, guárdelos con `self.save_for_backward`.

<!--en:43efd269-->
Llame siempre a `RoundSTE.apply(X)`. Si llama directamente a `forward`, la operación no queda registrada para la diferenciación automática. Si `backward` necesita tensores de la pasada hacia adelante, guárdelos con `ctx.save_for_backward`.

<!--en:2b442889-->
Al usar `@tf.custom_gradient`, el cuerpo de la función que escribimos devuelve `(output, grad_fn)`. El cierre (en inglés, closure) `grad(upstream)` puede capturar cualquier tensor de la pasada hacia adelante que esté en el ámbito de la función que lo contiene.

<!--en:68796c57-->
`round_ste_fwd` devuelve `(output, residuals)` (con `None` como segundo elemento si no se necesitan valores de la pasada hacia adelante). Por su parte, `round_ste_bwd(residuals, grad_output)` devuelve una tupla de un solo elemento `(grad_output,)`, ya que la función tiene un solo argumento de entrada.

<!--en:03a6e364-->
Para comprobar la regla personalizada de la pasada hacia atrás, multiplicamos los pesos redondeados por $(1, 2, 3)$ y sumamos los productos. El estimador de paso directo debería devolver directamente $(1, 2, 3)$ como gradiente respecto a $\mathbf{w}$:

<!--en:0f66e764-->
El gradiente se propaga directamente hasta $\mathbf{w}$ como si el redondeo fuera la identidad, mientras que la pasada hacia adelante sigue usando los pesos redondeados a enteros. ¿Podemos aprender los pesos por descenso de gradiente con esta derivada sustituta? Ajustamos un modelo lineal de ocho pesos que se redondean a enteros en la pasada hacia adelante. Para generar los datos sintéticos, extraemos los pesos verdaderos de una distribución uniforme en $[-7, 7]$ (la parte simétrica del intervalo de los enteros de 4 bits con signo, $[-8, 7]$). Partimos de $\mathbf{w} = \mathbf{0}$ y comparamos el redondeo ordinario con el estimador de paso directo. Mostramos también la pérdida inicial y, como referencia, la pérdida que se obtiene al redondear los pesos verdaderos (redondear cada peso por separado no garantiza el mejor ajuste con pesos enteros):

<!--en:14b58c45-->
Con el redondeo ordinario, todos los gradientes son cero y la pérdida se mantiene en su valor inicial. Con el estimador de paso directo, la pérdida cae de decenas o cientos a 1 o 2. Este valor difiere solo por un pequeño factor multiplicativo de la pérdida obtenida con los pesos verdaderos redondeados. Así, un gradiente sustituto que elegimos deliberadamente como aproximación permite entrenar un modelo cuantizado.

<!--en:61fd37c6-->
La identidad es solo una de las funciones sustitutas posibles. Un cuantizador completo de 4 bits también aplica un recorte a sus entradas para mantenerlas en $[-8, 7]$. Por eso, en la práctica, muchas implementaciones solo dejan pasar los gradientes dentro del intervalo representable y los anulan fuera de él, en la zona de saturación (véanse los ejercicios). La elección de la función sustituta es una decisión de modelado que depende de la operación que se quiere aproximar.

<!--en:c96fb68c-->
Cuando la función sustituta *es* la identidad, basta una línea de código para evitar escribir una función personalizada de diferenciación automática. Esta es la solución más frecuente en el código de producción. El operador de *detención del gradiente* (en inglés, stop-gradient) actúa como la identidad en la pasada hacia adelante y tiene derivada cero en la pasada hacia atrás. Con este operador, la expresión $X + \textrm{stop}(\textrm{round}(X) - X)$ da $\textrm{round}(X)$ en la pasada hacia adelante. En la pasada hacia atrás, el gradiente solo se propaga a través del primer término $X$. Si la función sustituta difiere de la identidad, como ocurre cuando se anula el gradiente fuera del intervalo de recorte, esta línea ya no implementa la regla deseada y podemos definir la pasada hacia atrás completa. Para el redondeo ordinario con el estimador de paso directo, ambas definiciones producen exactamente los mismos valores y gradientes:

<!--en:ce7c8011-->
En MXNet, la operación de detención del gradiente es `npx.stop_gradient`.

<!--en:1f97b86f-->
En PyTorch, la operación de detención del gradiente es el método `detach()`. Devuelve un tensor con los mismos valores que el original. La diferenciación automática trata el tensor devuelto como una constante.

<!--en:388b195a-->
En TensorFlow, la operación de detención del gradiente es `tf.stop_gradient`.

<!--en:6b775ebd-->
En JAX, la operación de detención del gradiente es `jax.lax.stop_gradient`.

<!--en:78a559be-->
Si escribimos a mano una regla para la pasada hacia atrás, la regla puede contener un error que la pasada hacia adelante nunca revelará. La prueba habitual es la *comprobación del gradiente* (en inglés, gradient check). Perturbamos ligeramente cada entrada, medimos cuánto cambia la salida y comparamos la pendiente que obtenemos por diferencias finitas con el gradiente que devuelve la regla. A continuación aplicamos esta prueba a una función suave integrada y a nuestra regla de paso directo:

<!--en:c9a34505-->
La función integrada supera la comprobación del gradiente. El estimador de paso directo falla, tal como se espera por su diseño. En la pasada hacia adelante, el redondeo es una función escalonada con pendiente cero en el interior de cada escalón. En cambio, la regla de la pasada hacia atrás devuelve una pendiente de uno. Por tanto, la comprobación del gradiente evalúa si la regla reproduce la derivada de la pasada hacia adelante. Una regla puede ser útil aunque falle esta comprobación. Aplíquela a toda regla que deba ser exacta, como la del recorte en los ejercicios.

<!--en:f0969e75-->
Un gradiente personalizado sustituye la derivada de una expresión construida con las operaciones primitivas que ya existen para los tensores. Escribir desde cero kernels personalizados para GPU es una especialidad de la ingeniería de sistemas que queda fuera del alcance de este libro. En el :numref:`chap_performance` veremos cómo alcanzar la máxima velocidad con las operaciones primitivas que ya ofrecen los frameworks.

<!--en:3ba34a95-->
Sobre capas como `RMSNorm` queda una pregunta fundamental: ¿son seguros sus cálculos en punto flotante? En los formatos de 16 bits, es fácil que se produzca un desbordamiento al elevar las activaciones al cuadrado y sumar los resultados. En la :numref:`sec_numerics` estudiaremos los formatos numéricos y el entrenamiento con precisión mixta.

<!--en:30ac03ff-->
## Resumen

<!--en:732f25fb-->
Una capa personalizada es una subclase del módulo base del framework que implementa una pasada hacia adelante. Gracias al registro de los tensores de la capa, el framework gestiona automáticamente la optimización, la integración en contenedores, el guardado de checkpoints y la asignación de dispositivos. Los pesos aprendidos, como la ganancia de `RMSNorm`, se registran como parámetros. Los tensores fijos no entrenables, como las proyecciones aleatorias de `RandomFeatures`, se registran como búferes para que los checkpoints los conserven y el optimizador no tenga acceso a ellos. Cuando la derivada exacta de una operación aporta poca información, como ocurre con el redondeo, una regla personalizada para la pasada hacia atrás permite continuar el entrenamiento. Un ejemplo es el estimador de paso directo, que también se puede implementar con el atajo de detención del gradiente. Si una capa integrada de la biblioteca cumple sus requisitos, elíjala por la facilidad de mantenimiento y la velocidad de los kernels fusionados.

<!--en:2294243a-->
## Ejercicios

<!--en:f425b8b5-->
1. [code] **Invariancia de RMSNorm ante cambios de escala.** ● Fije $\epsilon = 0$ y considere una entrada no nula.
    1. Demuestre que $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ para todo $c > 0$.
    1. Derive ambos miembros respecto a $c$ en $c = 1$ y deduzca que la matriz jacobiana $\mathbf{J}$ de RMSNorm en $\mathbf{x}$ satisface $\mathbf{J}\mathbf{x} = \mathbf{0}$.
    1. Deduzca que el gradiente de cualquier función de pérdida respecto a la entrada $\mathbf{x}$ de RMSNorm es ortogonal a $\mathbf{x}$. Compruébelo mediante diferenciación automática con un vector aleatorio $\mathbf{x}$ y una función de pérdida lineal aleatoria. ¿Cómo cambia la longitud de $\mathbf{x}$ al dar un pequeño paso de gradiente?

<!--en:5f38661c-->
2. [code] **Sesgo de RMSNorm.** Añada un sesgo entrenable opcional $\mathbf{b}$ a `RMSNorm`. Este desplazamiento se suma después de aplicar la ganancia y recupera una de las operaciones de la normalización por capas. Compruebe que el archivo que escribe `save_parameters` para un modelo que incluye la capa contiene la entrada adicional esperada. Coloque la capa justo antes de una capa lineal con matriz de pesos $\mathbf{W}$ y sesgo $\mathbf{c}$. Demuestre que se puede incorporar $\mathbf{b}$ a $\mathbf{c}$ sin cambiar las salidas. ¿Cuál es el sesgo resultante?

<!--en:6813322e-->
2. [code] **Sesgo de RMSNorm.** Añada un sesgo entrenable opcional $\mathbf{b}$ a `RMSNorm`. Este desplazamiento se suma después de aplicar la ganancia y recupera una de las operaciones de la normalización por capas. Compruebe que el diccionario de estado de un modelo que incluye la capa contiene la entrada adicional esperada. Coloque la capa justo antes de una capa lineal con matriz de pesos $\mathbf{W}$ y sesgo $\mathbf{c}$. Demuestre que se puede incorporar $\mathbf{b}$ a $\mathbf{c}$ sin cambiar las salidas. ¿Cuál es el sesgo resultante?

<!--en:463044e2-->
2. [code] **Sesgo de RMSNorm.** Añada un sesgo entrenable opcional $\mathbf{b}$ a `RMSNorm`. Este desplazamiento se suma después de aplicar la ganancia y recupera una de las operaciones de la normalización por capas. Compruebe que la lista que devuelve `get_weights` para un modelo que incluye la capa contiene el elemento adicional esperado. Coloque la capa justo antes de una capa lineal con matriz de pesos $\mathbf{W}$ y sesgo $\mathbf{c}$. Demuestre que se puede incorporar $\mathbf{b}$ a $\mathbf{c}$ sin cambiar las salidas. ¿Cuál es el sesgo resultante?

<!--en:b70bb4ba-->
2. [code] **Sesgo de RMSNorm.** Añada un sesgo entrenable opcional $\mathbf{b}$ a `RMSNorm`. Este desplazamiento se suma después de aplicar la ganancia y recupera una de las operaciones de la normalización por capas. Compruebe que el estado de los parámetros de un modelo que incluye la capa contiene la entrada adicional esperada. Coloque la capa justo antes de una capa lineal con matriz de pesos $\mathbf{W}$ y sesgo $\mathbf{c}$. Demuestre que se puede incorporar $\mathbf{b}$ a $\mathbf{c}$ sin cambiar las salidas. ¿Cuál es el sesgo resultante?

<!--en:b0c1b606-->
3. [code] **Las características aleatorias aproximan una función núcleo.** Sea $\mathbf{w}$ un vector cuyos elementos son independientes y siguen una distribución normal estándar. Sea $b$ una variable aleatoria independiente de ese vector y con distribución uniforme en $[0, 2\pi]$.
    1. Use las identidades $\cos\alpha\cos\beta = \frac{1}{2}(\cos(\alpha - \beta) + \cos(\alpha + \beta))$ y $\mathbb{E}[\cos(\mathbf{w}^\top\mathbf{u})] = \exp(-\|\mathbf{u}\|^2/2)$ para demostrar que las características $\mathbf{z}(\mathbf{x})$ de `RandomFeatures` satisfacen $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\|\mathbf{x} - \mathbf{x}'\|^2/2)$ para cualquier número $D$ de características.
    1. Compruébelo numéricamente para dos entradas a distancia 1 entre sí, con $D = 10$, 100, 1000 y 10 000. Para cada $D$, promedie el error de varias capas. ¿Cómo disminuye el error al aumentar $D$?
    1. Repita el ajuste de $\sin(3x)$ de esta sección con $D = 5$ y con $D = 50$ características. Repítalo también con un modelo lineal que use solo $x$ en lugar de las características aleatorias. ¿Qué error alcanza cada modelo y por qué?

    *Adaptado de :cite:`Rahimi.Recht.2007`.*

<!--en:9b142d6a-->
4. [code] **Recorte con un gradiente personalizado.** Implemente una subclase de `autograd.Function` que evalúe `mnp.clip(X, lo, hi)` en la pasada hacia adelante. La pasada hacia atrás debe dejar pasar el gradiente solo donde el valor de entrada estaba estrictamente dentro del intervalo de recorte. El método `forward` debe guardar `X` con `save_for_backward`. Compare los gradientes de su implementación con los de la operación nativa `mnp.clip` para entradas en el interior del intervalo, fuera de él y exactamente en sus extremos. ¿Qué convención usa la operación nativa en los extremos?

    *Adaptado del tutorial de PyTorch [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) y del cuaderno de Jupyter de JAX [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:3d848a36-->
4. [code] **Recorte con un gradiente personalizado.** Implemente una subclase de `autograd.Function` que evalúe `X.clamp(lo, hi)` en la pasada hacia adelante. La pasada hacia atrás debe dejar pasar el gradiente solo donde el valor de entrada estaba estrictamente dentro del intervalo de recorte. Compare los gradientes de su implementación con los de la operación nativa `torch.clamp` para entradas en el interior del intervalo, fuera de él y exactamente en sus extremos. ¿Qué convención usa la operación nativa en los extremos?

    *Adaptado del tutorial de PyTorch [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) y del cuaderno de Jupyter de JAX [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:1c134af0-->
4. [code] **Recorte con un gradiente personalizado.** Implemente una función con el decorador `@tf.custom_gradient` que evalúe `tf.clip_by_value(X, lo,
   hi)` en la pasada hacia adelante. La pasada hacia atrás debe dejar pasar el gradiente solo donde el valor de entrada estaba estrictamente dentro del intervalo de recorte. El cierre que calcula el gradiente debe capturar `X`. Compare los gradientes de su implementación con los de la operación nativa `tf.clip_by_value` para entradas en el interior del intervalo, fuera de él y exactamente en sus extremos. ¿Qué convención usa la operación nativa en los extremos?

    *Adaptado del tutorial de PyTorch [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) y del cuaderno de Jupyter de JAX [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:a3f294e2-->
4. [code] **Recorte con un gradiente personalizado.** Implemente una función con `custom_vjp` que evalúe `jnp.clip(X, lo, hi)` en la pasada hacia adelante. La pasada hacia atrás debe dejar pasar el gradiente solo donde el valor de entrada estaba estrictamente dentro del intervalo de recorte. La regla de la pasada hacia adelante debe guardar `X` como valor residual. Compare los gradientes de su implementación con los de la operación nativa `jnp.clip` para entradas en el interior del intervalo, fuera de él y exactamente en sus extremos. ¿Qué convención usa la operación nativa en los extremos?

    *Adaptado del tutorial de PyTorch [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html) y del cuaderno de Jupyter de JAX [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).*

<!--en:37513a18-->
[Discusiones](https://d2l.discourse.group/t/36755)

<!--en:fe4d8bc5-->
Capas y funciones personalizadas<br>**módulos sin estado · RMSNorm · RandomFeatures con búferes fijos · pasada hacia atrás personalizada y estimador de paso directo**

<!--en:ee5a19f5-->
::: {.slide title="Por qué es necesario ampliar la biblioteca en la práctica"}

<!--en:7a8cd49a-->
[Más allá de las operaciones primitivas integradas]{.kicker}

<!--en:15df0653-->
- **Desfase entre investigación y bibliotecas:** *RMSNorm* se publicó en 2019 y se usó en Llama y Gopher, pero algunas de las principales bibliotecas tardaron años en incorporarla.

<!--en:defb959a-->
- **Composición en las mismas condiciones que las capas integradas:** Las capas personalizadas deben dar a los optimizadores acceso a los pesos entrenables, serializar los búferes en checkpoints y trasladarse automáticamente de un dispositivo a otro.

<!--en:9ef66ea9-->
- **Operaciones no diferenciables en la pasada hacia adelante:** Al cuantizar los pesos a 4 bits, $\text{round}(w)$ tiene derivada cero en casi todas partes. Por eso se necesita una pasada hacia atrás personalizada que use una derivada sustituta.

<!--en:44b0ab39-->
::: {.slide title="Capas personalizadas sin estado como subclases del módulo base"}

<!--en:f65941c9-->
[Capas sin parámetros]{.kicker}

<!--en:8160ffcd-->
- Para crear una capa sin estado persistente (`CenteredLayer`), basta con definir una subclase del módulo base e implementar la pasada hacia adelante:

<!--en:be4ebf48-->
::: {.slide title="Composición de capas sin estado en contenedores secuenciales"}

<!--en:8d1d4d16-->
[Integración en contenedores]{.kicker}

<!--en:f8be3352-->
- Como `CenteredLayer` hereda la interfaz del módulo, se integra directamente en pipelines secuenciales (`|output.mean()| ≲ 10⁻⁸`):

<!--en:a7e87a17-->
::: {.slide title="RMSNorm: normalización por capas mediante la media cuadrática"}

<!--en:968fb60f-->
[Capas personalizadas con parámetros]{.kicker}

<!--en:4ce1f4b3-->
- **Invariancia de escala:** Tanto $(3, 4)$ como $(300, 400)$ dan la misma salida redondeada, $(0.849, 1.131)$, cuando $\mathbf{g} = \mathbf{1}$.

<!--en:db13f357-->
- **LayerNorm simplificada:** En los 65 puntos donde Llama 3 8B aplica la normalización, se omiten la resta de la media y la suma del sesgo.

<!--en:3adbd33c-->
::: {.slide title="Interpretación geométrica de RMSNorm en dos dimensiones"}

<!--en:3a4e4bd7-->
[Conservación de la dirección y cambio de escala de los ejes]{.kicker}

<!--en:eb7a5f86-->
- **Proyección sobre una esfera:** Al dividir cada vector no nulo por $\text{RMS}(\mathbf{x}) = \|\mathbf{x}\|_2 / \sqrt{d}$, todos los vectores de una misma semirrecta que parte del origen se proyectan sobre el mismo punto de la esfera de radio $\sqrt{d}$ (izquierda). Después, $\mathbf{g}$ cambia la escala de cada coordenada y transforma la esfera en un elipsoide alineado con los ejes de coordenadas (derecha).

<!--en:2b4c5e4e-->
::: {.slide title="Implementación de RMSNorm mediante el registro del parámetro de ganancia"}

<!--en:8bdb981e-->
[RMSNorm en código]{.kicker}

<!--en:5c1ba3cc-->
::: {.slide title="El registro garantiza la composición de extremo a extremo"}

<!--en:2c265d8f-->
[Verificación de la optimización y la serialización]{.kicker}

<!--en:67b158ea-->
- Tras un paso de SGD, `gain` difiere del vector inicial de unos. Un clon que carga el estado guardado reproduce las salidas bit a bit:

<!--en:a0bd0008-->
::: {.slide title="Verificación de una capa personalizada por comparación con la implementación nativa" except="mxnet"}

<!--en:ff2af144-->
[Comprobación numérica básica]{.kicker}

<!--en:e44bd121-->
- Comparar las salidas de las capas personalizadas con las de la versión nativa del framework usando pesos no triviales (`linspace(0.5, 1.5, 8)`):

<!--en:6e946c52-->
::: {.slide title="Pruebas de capas personalizadas sin equivalente nativo" only="mxnet"}

<!--en:ff2af144-2-->
[Comprobación numérica básica]{.kicker}

<!--en:c8f365f4-->
- **Tres comprobaciones para cualquier capa nueva:**
  1. **Cálculo analítico a mano:** Comprobar la invariancia de escala con ganancia unitaria. La salida para $(3, 4)$ debe coincidir a tres decimales con la del ejemplo $(300, 400) \mapsto (0.849, 1.131)$.
  2. **Flujo del gradiente:** Confirmar que, tras un solo paso del optimizador, cada parámetro registrado difiere de su valor inicial.
  3. **Guardado y carga:** Guardar el estado, cargarlo en un clon nuevo y comprobar que las salidas coinciden exactamente.

<!--en:f534a3d6-->
::: {.slide title="Capas con estado fijo: características aleatorias de Fourier"}

<!--en:6b0c034d-->
[Búferes no entrenables en capas personalizadas]{.kicker}

<!--en:2c2d5101-->
- **Aproximación de la función núcleo (Rahimi y Recht, 2007):** Una vez fijados $\mathbf{W} \sim \mathcal{N}(0, 1)$ y $\mathbf{b} \sim \mathcal{U}(0, 2\pi)$, el producto escalar de los vectores de características aleatorias aproxima la función núcleo gaussiana de base radial (RBF). Con estas características, un cabezal lineal puede ajustar valores objetivo que dependen de la entrada de forma no lineal.

<!--en:f4949bc0-->
- **Por qué $\mathbf{W}, \mathbf{b}$ deben ser búferes:** El optimizador nunca debe modificarlos, pero deben guardarse en los checkpoints.

<!--en:4d52d0dc-->
::: {.slide title="Implementación de RandomFeatures con búferes registrados"}

<!--en:02fa69c4-->
[Búferes en código]{.kicker}

<!--en:47021609-->
Se registran `W` y `b` como búferes no entrenables:

<!--en:b54a8aa1-->
::: {.slide title="Ajuste de sin(3x) con 500 características aleatorias fijas"}

<!--en:c4cbf17a-->
[Regresión lineal con características no lineales]{.kicker}

<!--en:74c99878-->
Al apilar una sola capa lineal entrenable (`500 -> 1`) sobre `RandomFeatures(1, 500)`, se ajusta $y = \sin(3x)$ con un error cuadrático medio inferior a $0.01$. Adam mantiene intactos los búferes de la proyección aleatoria:

<!--en:1845c3c9-->
::: {.slide title="Error frecuente: al guardar solo el cabezal lineal se pierde el ajuste"}

<!--en:95028879-->
[Por qué se deben guardar los búferes en los checkpoints]{.kicker}

<!--en:7a0d7179-->
- Si se carga solo el cabezal lineal en un modelo con una capa `RandomFeatures` nueva (con otros valores aleatorios de $\mathbf{W}', \mathbf{b}'$), el error cuadrático medio aumenta en un factor superior a $100\times$. Al cargar el estado completo, se recupera el ajuste obtenido durante el entrenamiento:

<!--en:6d5ffbee-->
::: {.slide title="Cuantización y redondeo: cuando la derivada exacta impide el aprendizaje"}

<!--en:88299513-->
[El obstáculo del gradiente cero]{.kicker}

<!--en:78452938-->
- Como $\text{round}(w)$ es una función escalonada, su derivada exacta es cero salvo en los semienteros. Por eso, los pesos a los que se aplica el redondeo no se actualizan:

<!--en:d1a5765a-->
::: {.slide title="El estimador de paso directo (STE)"}

<!--en:d4f8e439-->
[Pasadas hacia atrás con derivadas sustitutas]{.kicker}

<!--en:12e71b1b-->
El **estimador de paso directo** (Bengio et al., 2013) desacopla la pasada hacia adelante de la pasada hacia atrás:

<!--en:1634f248-->
- **Pasada hacia adelante (discreta):** Evalúa la función escalonada exacta de cuantización $y = \text{round}(x)$.

<!--en:badd18b1-->
- **Pasada hacia atrás (con la identidad como sustituta):** Sustituye la derivada nula por la derivada de la aplicación identidad ($\frac{\partial y}{\partial x} \gets 1$) y transmite los gradientes entrantes sin modificarlos:
  $$\nabla_{\mathbf{x}} L \gets \nabla_{\mathbf{y}} L$$

<!--en:c968979c-->
::: {.slide title="Definición de una función personalizada para la pasada hacia atrás"}

<!--en:c2f221d6-->
[Operaciones primitivas personalizadas de diferenciación automática]{.kicker}

<!--en:5dfdc939-->
Cuando la regla de la pasada hacia atrás difiere de la derivada de la función que se evalúa en la pasada hacia adelante, se definen ambas pasadas de forma explícita:

<!--en:a7e71c16-->
::: {.slide title="Entrenamiento de pesos cuantizados con el STE"}

<!--en:e50ed8dc-->
[Optimización que tiene en cuenta la cuantización]{.kicker}

<!--en:3513c4f8-->
Se ajusta un modelo lineal de 8 pesos que se redondean a enteros en cada pasada hacia adelante (los valores de `w_true` siguen una distribución uniforme en $[-7, 7]$). Con el STE, la pérdida disminuye hasta acercarse a la de los pesos verdaderos redondeados. Con el redondeo ordinario, la pérdida permanece en el valor del paso 0:

<!--en:1b9fa3bd-->
- **Detención del gradiente en una línea:** Si se usa la identidad como sustituta, la expresión `X + stop_gradient(round(X) - X)` da `round(X)` en la pasada hacia adelante. En la pasada hacia atrás solo se deriva a través del primer término, `X`, sin necesidad de una clase personalizada.

<!--en:d9fa4700-->
::: {.slide title="Atajo con detención del gradiente cuando se usa la identidad como sustituta"}

<!--en:6adb7e79-->
[Implementación del STE en una línea]{.kicker}

<!--en:0976dd65-->
- Comprobar que `X + stop_gradient(round(X) - X)` y la función personalizada `RoundSTE` producen las mismas salidas en la pasada hacia adelante y los mismos gradientes en la pasada hacia atrás:

<!--en:a257c5e5-->
::: {.slide title="Repaso de conceptos: capas personalizadas y gradientes sustitutos"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:f060d63d-->
Responder a estas tres preguntas de diseño:

<!--en:028570e3-->
1. En Llama 3 8B (32 bloques, anchura de la capa oculta $d = 4096$), cada bloque tiene dos capas `RMSNorm`. El modelo tiene además una última capa `RMSNorm` antes del cabezal de salida. ¿Cuántos parámetros suman los vectores de ganancia de `RMSNorm` y qué fracción de los 8000 millones de parámetros del modelo representan?

<!--en:4baf77c1-->
2. Si la matriz aleatoria `W` se guarda como atributo ordinario de `RandomFeatures` en vez de registrarse como búfer, ¿qué dos problemas surgen al guardar un checkpoint y al trasladar el modelo a una GPU?

<!--en:1165786c-->
3. Si se usa el redondeo con estimador de paso directo `round_ste`, ¿cuál es el gradiente de $L(\mathbf{w}) = \sum_i (\text{round\_ste}(w_i))^2$ en $\mathbf{w} = (0.9, 1.4, 2.6)$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:8917d87d-->
1. **$65 \times 4096 = 266{,}240$ parámetros ($\approx 0.0033\%$ de los 8000 millones):** Su huella de memoria es mínima, pero son esenciales para estabilizar cada rama residual.

<!--en:3c243253-->
2. **Checkpoint incompleto y error al ejecutar el modelo en la GPU:** `W` queda fuera del estado guardado. Al volver a cargar el modelo, se genera una base aleatoria distinta de la usada en el entrenamiento. Al trasladar el modelo a la GPU, la matriz permanece en la CPU.

<!--en:334a130d-->
3. **$\nabla_{\mathbf{w}} L = 2\,\text{round}(\mathbf{w}) = (2, 2, 6)$:** La operación de elevar al cuadrado toma como entradas los valores redondeados $(1, 1, 3)$ de la pasada hacia adelante. En la pasada hacia atrás, el STE sustituye $\text{round}'(w_i) = 0$ por $1$.

<!--en:e2ea0c8f-->
::: {.slide title="Resumen: capas y funciones personalizadas"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:78ece916-->
- **Capas sin estado y capas con parámetros:** Crear una subclase de `Module` (como `CenteredLayer`) y registrar los pesos entrenables como instancias de `Parameter` (como en `RMSNorm`).

<!--en:e65eab19-->
- **Búferes de estado fijo:** Registrar los tensores no entrenables como búferes (como en `RandomFeatures`) para que se guarden en los checkpoints y se trasladen a las GPU.

<!--en:c8590350-->
- **Gradientes sustitutos:** Implementar productos vector-jacobiana (VJP) personalizados (como en `RoundSTE`) o usar la expresión de una línea `X + stop_gradient(f(X) - X)` para propagar el gradiente a través de operaciones discretas durante el entrenamiento.
