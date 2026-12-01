<!--en:321a9f76-->
# Diferenciación automática

<!--en:c6fa9d57-->
En la :numref:`sec_calculus` calculamos sin dificultad el gradiente $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r}) = (2, 4)$ del modelo de una recta con dos parámetros. Repetir ese cálculo a mano con decenas de capas y miles de millones de parámetros sería inviable. Los frameworks modernos de aprendizaje profundo automatizan el cálculo mediante la *diferenciación automática* (en inglés, *autograd*). Mientras el programa evalúa una pérdida escalar, el framework registra las operaciones elementales en un *grafo computacional*. Luego recorre el grafo en sentido inverso y aplica en cada operación la regla de la cadena (*retropropagación*, en inglés, backpropagation). Tanto si el modelo tiene dos parámetros como si tiene mil millones, basta un solo barrido hacia atrás para calcular el gradiente exacto respecto a *todos* ellos. El costo de ese barrido equivale al de la pasada hacia adelante (en inglés, forward pass) multiplicado por un pequeño factor constante.

<!--en:cf8ffdd8-->
## Cálculo de gradientes

<!--en:9a7f0043-->
### La pasada hacia adelante

<!--en:e1a73137-->
Primero implementamos con tensores del framework el modelo de una recta con pérdida $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ en el punto $\mathbf{w} = (1, 0)$, como en la :numref:`sec_calculus`. Solo escribimos la pasada hacia adelante:

<!--en:24a843c5-->
Registrar operaciones y guardar activaciones intermedias consume memoria. Por eso, el framework solo registra las operaciones que dependen de parámetros marcados explícitamente para el cálculo de gradientes.

<!--en:85210098-->
La llamada a `w.attach_grad()` marca `w` para el seguimiento de gradientes (en inglés, gradient tracking) y reserva memoria para su búfer de gradiente `w.grad`, que se inicializa con ceros:

<!--en:4291d98a-->
La llamada a `w.requires_grad_(True)` activa el seguimiento de gradientes en el propio tensor `w`. A partir de ese momento, PyTorch registra las operaciones en las que interviene `w` y guarda el gradiente resultante en `w.grad`:

<!--en:c7aea1f1-->
Al encapsular `w` en `tf.Variable`, lo marcamos como un parámetro entrenable que las cintas de gradientes (en inglés, gradient tapes) siguen automáticamente:

<!--en:117f3d1f-->
Ahora evaluamos `L = loss(w)` dentro de un bloque `with autograd.record():` para que MXNet registre las operaciones que conectan `w` con `L`:

<!--en:5a5f91b6-->
Ahora evaluamos `L = loss(w)` y PyTorch registra automáticamente la secuencia de operaciones que conectan `w` con `L`:

<!--en:9c74c5e4-->
Ahora evaluamos `L = loss(w)` dentro de un bloque `with tf.GradientTape() as t:` para que TensorFlow registre las operaciones que conectan `w` con `L` en la cinta `t`:

<!--en:26ef09db-->
JAX adopta un enfoque puramente funcional. Sus arrays no tienen búferes de gradiente mutables. Por eso, si evaluamos `loss(w)` por separado, JAX ejecuta las operaciones aritméticas habituales con arrays y devuelve `1.0`. En cambio, `jax.grad(loss)` registrará las operaciones de `loss` cuando la diferenciemos más adelante:

<!--en:5bee0d8c-->
Observemos que `grad_fn=<SumBackward0>` en `L` identifica la última operación registrada en el grafo computacional.

<!--en:1dbba45a-->
La traza de ejecución forma el *grafo computacional* de la :numref:`fig_autograd_graph`. El grafo descompone el cálculo de la pérdida en cuatro operaciones primitivas: $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$, $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$, $\mathbf{s} = \mathbf{r} \odot \mathbf{r}$ y $L = \sum_i s_i$.

<!--en:77e38cac-->
![Grafo computacional de $L = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ en $\mathbf{w} = (1, 0)$, con un nodo para $\mathbf{w}$ y otro para cada valor calculado a partir de ese vector. Las constantes $\mathbf{X}$ y $\mathbf{y}$ no se muestran. El producto $\mathbf{r} \odot \mathbf{r}$ representa el cuadrado elemento a elemento. Cada nodo muestra su valor (en negro) y el gradiente de $L$ respecto a ese valor (en rojo). La pasada hacia adelante (en azul) recorre el grafo de izquierda a derecha. La pasada hacia atrás (en rojo) parte del valor $1$ en el nodo $L$ y aplica la regla local de cada operación de derecha a izquierda.](../img/autograd-comp-graph.svg)

<!--en:e2e02f72-->
### La pasada hacia atrás

<!--en:cab06b1c-->
La pasada hacia atrás (en inglés, backward pass) propaga las sensibilidades desde la salida, donde $\partial L/\partial L = 1$, hasta $\mathbf{w}$. En cada nodo se aplica la regla local de derivación,

<!--en:687852ac-->
con lo que obtenemos de nuevo $(2, 4)$:

<!--en:1da3ec35-->
`L.backward()` ejecuta la pasada hacia atrás y almacena el gradiente en `w.grad`.

<!--en:d81950c1-->
`t.gradient(L, w)` calcula el gradiente de `L` respecto a `w` a partir de las operaciones registradas en la cinta `t`.

<!--en:2e8dce24-->
`jax.grad(loss)(w)` evalúa la función gradiente en `w`.

<!--en:dfdf2445-->
Como las reglas locales de la pasada hacia atrás necesitan activaciones intermedias y entradas de la pasada hacia adelante (como $\mathbf{r}$ y $\mathbf{X}$, respectivamente), el entrenamiento consume mucha más memoria que la inferencia (:numref:`fig_autograd_memory`).

<!--en:67689383-->
![Uso de memoria durante una pasada hacia adelante por cuatro capas cuyas salidas son $\mathbf{h}_1, \ldots, \mathbf{h}_4$. (a) Cuando se hace un seguimiento de los gradientes, se conserva cada salida porque la pasada hacia atrás (en rojo) la necesitará. (b) Cuando no se hace ese seguimiento, como ocurre durante la inferencia, se puede liberar cada salida en cuanto la siguiente capa la haya usado.](../img/autograd-activation-memory.svg)

<!--en:5bafdc1d-->
### Pasadas sucesivas hacia atrás

<!--en:2fe9e585-->
¿Qué ocurre si evaluamos el gradiente por segunda vez en el mismo vector de parámetros $\mathbf{w}$?

<!--en:3a89e956-->
`jax.grad(loss)(w)` evalúa una función pura que devuelve un array nuevo en cada llamada y no almacena ningún estado en `w`. Si repetimos la llamada con el mismo argumento, volvemos a obtener `(2, 4)` sin efectos secundarios. Para acumular los gradientes de varios microlotes, sumamos explícitamente los arrays devueltos.

<!--en:93959838-->
De forma predeterminada, MXNet sobrescribe `w.grad` en cada nueva pasada hacia atrás, por lo que volvemos a obtener `(2, 4)`.

<!--en:8515fec6-->
En PyTorch, `w.grad` pasa a valer `(4, 8)` porque el framework *suma* cada nuevo gradiente al valor de `w.grad` de forma predeterminada. Esto facilita la suma de los gradientes de varios microlotes o de varios términos de la pérdida. En un bucle de entrenamiento habitual, ponga siempre el búfer a cero con `w.grad.zero_()` antes del siguiente paso.

<!--en:1a4fd689-->
`t.gradient(L, w)` devuelve un tensor nuevo sin almacenar ningún estado en `w`, por lo que volvemos a obtener `(2, 4)`. Para acumular los gradientes de varios microlotes, sumamos explícitamente los tensores devueltos.

<!--en:ea810815-->
### Funciones con valores vectoriales

<!--en:685fbefd-->
Consideremos una operación que produce un vector de $m$ salidas $\mathbf{u} \in \mathbb{R}^m$ a partir de $n$ entradas $\mathbf{x} \in \mathbb{R}^n$. Su matriz jacobiana $\mathbf{J}$ es de $m \times n$. Si iniciamos la pasada hacia atrás con un vector de pesos $\mathbf{v} \in \mathbb{R}^m$, calculamos la transpuesta del *producto vector-jacobiana* (en inglés, vector–Jacobian product, VJP), $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{x}}(\mathbf{v}^\top \mathbf{u})$, sin construir explícitamente $\mathbf{J}$. Si pasamos $\mathbf{v} = \mathbf{1}$ al diferenciar el vector de errores cuadráticos $(r_1^2, r_2^2, r_3^2)$, uno por ejemplo, obtenemos el gradiente de su suma:

<!--en:012c6d66-->
`losses.backward(v)` acepta $\mathbf{v}$ (si se omite, usa $\mathbf{1}$).

<!--en:6202f257-->
Al llamar a `backward()` sobre un tensor no escalar, hay que pasar $\mathbf{v}$ de forma explícita mediante `gradient=torch.ones(3)` (esta llamada equivale a `losses.sum().backward()`).

<!--en:c8b5621d-->
`t.gradient` acepta $\mathbf{v}$ mediante `output_gradients` (si se omite, usa $\mathbf{1}$).

<!--en:56f63dc5-->
`jax.vjp(losses, w)` devuelve el valor de la pasada hacia adelante y una función que lleva $\mathbf{v}$ a $(\mathbf{J}^\top\mathbf{v},)$.

<!--en:f5d36c16-->
## Control del grafo

<!--en:5054076c-->
### Desconexión de valores

<!--en:a12480a2-->
Al *desconectar* (en inglés, detach) un tensor, se crea una vista o una copia con los mismos valores numéricos y sin conexión con sus antecesores en el grafo computacional. Por eso, la retropropagación trata el resultado como una constante. Consideremos $u = x^2$ y $z = u x$ para $\mathbf{x} = (0, 1, 2, 3)$ (:numref:`fig_autograd_detach`). Cuando $u$ sigue conectado al grafo, el gradiente se propaga por ambos caminos y obtenemos $\partial z/\partial x = 3x^2$. Si desconectamos $u$ y llamamos $c$ al resultado, al derivar $z = c x$ tratamos $c$ como una constante y obtenemos $\partial z/\partial x = c = x^2$. Esta desconexión es esencial cuando una red calcula su propio objetivo de bootstrap, como en el Q-learning profundo (véase la :numref:`sec_dqn`).

<!--en:1fe60a00-->
![El producto $z = ux$ con $u = x^2$ en dos casos: (a) el primer factor sigue conectado al grafo y (b) se desconecta ese factor. Las flechas azules representan las operaciones de la pasada hacia adelante. Las rojas muestran la pasada hacia atrás y sus etiquetas indican la derivada local por la que se multiplica el gradiente en cada paso. Al desconectar $u$, se crea una constante $c$ con el mismo valor y sin conexión con $x$.](../img/autograd-detach.svg)

<!--en:d370327f-->
`u.detach()` devuelve un tensor que comparte los valores de `u` pero carece de su historial de operaciones.

<!--en:eded9e78-->
`tf.stop_gradient(u)` deja pasar `u` en la pasada hacia adelante y bloquea los gradientes en la pasada hacia atrás.

<!--en:6537b7d4-->
`jax.lax.stop_gradient(u)` bloquea los gradientes dentro de la función que se deriva.

<!--en:7d9d00fd-->
En cambio, si calculamos `z = u * x` directamente sin desconectar `u`, la retropropagación recorre ambos factores de $z = x^3$ y obtenemos $\partial z / \partial x = 3x^2 = (0, 3, 12, 27)$:

<!--en:0b77f7b8-->
### Desactivación del seguimiento de gradientes

<!--en:44c4d108-->
Durante la validación, la inferencia o las actualizaciones de parámetros $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$, desactivamos el seguimiento de gradientes para que esas operaciones no se registren en el grafo de la pérdida:

<!--en:c6ef6e53-->
Al ejecutar código fuera de `autograd.record()`, no se registran las operaciones. La asignación `w[:] = ...` actualiza `w` en la misma zona de memoria y conserva `w.grad`.

<!--en:3e99d3fa-->
`with torch.no_grad():` desactiva el seguimiento de gradientes. Es necesario desactivar ese seguimiento para actualizar en la misma zona de memoria un tensor hoja con `requires_grad=True`.

<!--en:8f5847ed-->
Al ejecutar código fuera de `tf.GradientTape`, no se registran las operaciones. La llamada a `w.assign_sub(...)` actualiza `w` en la misma zona de memoria.

<!--en:fd254edc-->
Fuera de `jax.grad`, las operaciones aritméticas con arrays se ejecutan sin generar una traza.

<!--en:9fa8f97b-->
Como en la :numref:`sec_calculus`, un paso de tamaño $\eta = 0.1$ cambia el valor de $\mathbf{w}$ de $(1, 0)$ a $(0.8, -0.4)$ y reduce la pérdida de $1$ a $0.4$.

<!--en:cde7bea8-->
## Diferenciación de programas

<!--en:08cc83c2-->
### Flujo de control

<!--en:6a4c84b4-->
La diferenciación automática registra la secuencia de operaciones elementales que *se ejecutaron realmente* para una entrada concreta. Por eso puede diferenciar directamente funciones de Python con bucles `while` y bifurcaciones `if`/`else` que dependen de los datos:

<!--en:874ee0de-->
Para cada escalar $a$ distinto de cero (si $a = 0$, el bucle `while` nunca terminaría), `f(a)` ejecuta una secuencia fija de multiplicaciones por $2$ y, según el caso, una multiplicación por $100$. Por tanto, `f(a) = k * a` es lineal por tramos, con pendiente local $k = f(a)/a$ (:numref:`fig_autograd_dynamic`). Cuando $a = 0.3$, el valor se duplica $12$ veces hasta alcanzar $0.3 \times 2^{12} = 1228.8 \ge 1000$ y se ejecuta la rama positiva ($k = 2^{12} = 4096$). En cambio, cuando $a = -0.75$, el valor se duplica $11$ veces hasta llegar a $-1536$ y se ejecuta la rama `else` ($k = 100 \times 2^{11} = 204{,}800$). Con la diferenciación automática obtenemos ambas pendientes:

<!--en:a609f90f-->
![Grafos que se registran al ejecutar `f` con dos entradas. Para $a = 0.3$, `f` duplica el valor de $a$ un total de $12$ veces y se ejecuta la primera rama. Para $a = -0.75$, duplica el valor de $a$ un total de $11$ veces y se ejecuta la segunda rama. Cada grafo representa una función lineal de $a$ con su propia pendiente.](../img/autograd-dynamic.svg)

<!--en:d983e5f5-->
La diferenciación automática calcula la derivada a partir de la *traza de ejecución*. En un umbral donde cambia el número de iteraciones del bucle, la función matemática $f(a)$ es discontinua. Aun así, el método devuelve la pendiente de la rama que se ejecutó.

<!--en:8dcc7309-->
## Modos directo e inverso

<!--en:ec4a3859-->
Para una aplicación $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$ con matriz jacobiana $\mathbf{J}$ de $m \times n$, podemos aplicar la regla de la cadena en cualquiera de los dos sentidos, como muestra la :numref:`fig_autograd_fwd_rev` (véanse :citet:`Wengert.1964,Linnainmaa.1970` y la :numref:`sec_mdl-matrix-calculus-autodiff`):

<!--en:2a33f32d-->
* **Modo inverso (producto vector-jacobiana, VJP):** Un barrido inverso que parte del vector $\mathbf{v} \in \mathbb{R}^m$ en las salidas calcula $\mathbf{J}^\top \mathbf{v}$. Si partimos del vector $j^\textrm{th}$ de la base canónica, $\mathbf{v} = \mathbf{e}_j$, obtenemos la fila $j$ de $\mathbf{J}$ (se necesitan $m$ barridos para obtener la matriz jacobiana completa).

<!--en:66ded8ad-->
* **Modo directo (producto jacobiana-vector, en inglés, Jacobian–vector product, JVP):** Un barrido directo que parte de un vector tangente $\mathbf{d} \in \mathbb{R}^n$ en las entradas propaga las derivadas hacia adelante junto con los valores para calcular $\mathbf{J}\mathbf{d}$. Si partimos de $\mathbf{d} = \mathbf{e}_i$, obtenemos la columna $i$ de $\mathbf{J}$ (se necesitan $n$ barridos para obtener la matriz jacobiana completa, con un factor constante de $2\times$ en el uso de memoria).

<!--en:ffb242db-->
![Dos formas de completar la matriz jacobiana $\mathbf{J}$ de $m \times n$ de una función con $n$ entradas y $m$ salidas. (a) En modo directo se necesitan $n$ barridos en total. (b) En modo inverso se necesitan $m$ barridos en total.](../img/autograd-fwd-vs-rev.svg)

<!--en:0a96d980-->
MXNet solo implementa la diferenciación automática en modo inverso.

<!--en:2511c0e9-->
PyTorch ofrece `torch.func.vjp`, `torch.func.jvp`, `torch.func.jacrev` y `torch.func.jacfwd`.

<!--en:34a5499e-->
TensorFlow ofrece `GradientTape.jacobian` (modo inverso) y `tf.autodiff.ForwardAccumulator` (modo directo).

<!--en:911ee726-->
JAX ofrece `jax.vjp`, `jax.jvp`, `jax.jacrev` y `jax.jacfwd`.

<!--en:1621c5cb-->
Una función de pérdida escalar tiene $m = 1$ salida y $n$ parámetros, por lo que su matriz jacobiana consta de una sola fila, $\nabla_{\mathbf{w}} L^\top$. El modo inverso (*retropropagación*) calcula las $n$ componentes del gradiente en *un solo barrido*, mientras que el modo directo necesitaría $n$ barridos. Por eso el modo inverso se usa de forma universal para entrenar redes profundas.

<!--en:30ac03ff-->
## Resumen

<!--en:5af680dd-->
La diferenciación automática registra en un grafo computacional las operaciones elementales de la pasada hacia adelante. Para calcular gradientes exactos, recorre el grafo en sentido inverso y aplica las reglas locales de derivación. Así obtenemos de nuevo $\nabla_{\mathbf{w}} L = (2, 4)$ para el modelo de recta sin tener que programar las derivadas a mano. Al desconectar un valor intermedio, rompemos el vínculo con las operaciones que lo produjeron, por lo que la retropropagación lo trata como una constante. Al desactivar el seguimiento de gradientes, dejamos fuera del grafo las actualizaciones de parámetros y las evaluaciones durante la inferencia. Así evitamos almacenar en caché las activaciones de la pasada hacia adelante. Como el grafo registra las operaciones que se ejecutaron para una entrada concreta, la diferenciación automática también se aplica directamente a programas de Python con bucles y condicionales. Por último, un barrido en modo directo calcula un producto jacobiana-vector $\mathbf{J}\mathbf{d}$ (una columna por cada vector de la base canónica que se usa como valor inicial). Un barrido en modo inverso calcula un producto vector-jacobiana $\mathbf{J}^\top\mathbf{v}$ (una fila por cada vector de la base canónica que se usa como valor inicial). Por tanto, para una pérdida escalar ($m = 1$), basta un solo barrido en modo inverso para obtener el gradiente respecto a los $n$ parámetros.

<!--en:2294243a-->
## Ejercicios

<!--en:46543801-->
1. [code] **Valores intermedios desconectados.** Defina `u = x * x` y `c = u.detach()` y considere los casos `z = c * c`, `z = u * c` y `z = u * u`. Para cada `z`, vuelva a calcular `u`, `c` y `z` dentro de un bloque `autograd.record()` y llame a `z.backward()`. Antes de ejecutar el código, prediga qué ocurrirá en cada llamada y qué valor tendrá `x.grad`. Compruebe sus predicciones y explique la razón entre los gradientes de `z = u * c` y `z = u * u`.

<!--en:5ee70aef-->
2. [code] **Actualizaciones manuales de parámetros.** Ejecute el paso de gradiente de esta sección con `w = w - 0.1 * w.grad` en lugar de `w[:] = w - 0.1 * w.grad` y examine `w.grad`. Explique qué ocurre con el búfer que reservó `attach_grad` cuando se reasigna el nombre de la variable al nuevo tensor. Prediga qué ocurrirá si registra una segunda pasada hacia adelante y luego llama a `backward`. Compruebe su predicción.

<!--en:ba97f06b-->
1. [code] **Valores intermedios desconectados.** Defina `u = x * x` y `c = u.detach()` y considere los casos `z = c * c`, `z = u * c` y `z = u * u`. Para cada `z`, vuelva a calcular `u` y `c`, reinicie `x.grad` y llame a `backward` sobre la suma de los elementos de `z`. Antes de ejecutar el código, prediga qué ocurrirá en cada llamada y qué valor tendrá `x.grad`. Compruebe sus predicciones y explique la razón entre los gradientes de `z = u * c` y `z = u * u`.

<!--en:70f8818c-->
2. [code] **Actualizaciones manuales de parámetros.** Ejecute el paso de gradiente de esta sección con `w = w - 0.1 * w.grad` fuera de `torch.no_grad()` y examine `w.requires_grad`, `w.grad_fn`, `w.is_leaf` y `w.grad`. Explique cómo ha cambiado el grafo con la actualización. Prediga qué quedará en `w.grad` tras una segunda pasada hacia adelante seguida de otra hacia atrás. Compruebe su predicción.

<!--en:145bfcd7-->
1. [code] **Valores intermedios desconectados.** Defina `u = x * x` y `c = tf.stop_gradient(u)` dentro de una cinta persistente de tipo `tf.GradientTape` llamada `t`. Antes de ejecutar el código, prediga el resultado de `t.gradient(z, x)` para cada uno de los tres casos `z = c * c`, `z = u * c` y `z = u * u`. En los tres casos, haga el cálculo dentro de `t`. Compruebe sus predicciones y explique la razón entre los resultados de `z = u * c` y `z = u * u`.

<!--en:93468bd7-->
2. [code] **Actualizaciones manuales de parámetros.** Ejecute el paso de gradiente de esta sección con `w = w - 0.1 * g`, donde `g` es el gradiente que devuelve la cinta, en lugar de usar `assign_sub`. Examine `type(w)`. Prediga qué devolverá `gradient` para una segunda pasada hacia adelante registrada en una cinta nueva. Compruebe su predicción y explique por qué un bucle de entrenamiento actualiza las variables con `assign_sub`.

<!--en:d8691d1d-->
1. [code] **Valores intermedios desconectados.** Escriba tres funciones de `x` que calculen `u = x * x` y `c = jax.lax.stop_gradient(u)` y devuelvan `c * c`, `u * c` y `u * u`, respectivamente. Antes de ejecutar el código, prediga el gradiente de la suma de los elementos de cada resultado respecto a `x`. Compruebe sus predicciones con `jax.grad` y explique la razón entre los resultados de `u * c` y `u * u`.

<!--en:8f79c6d8-->
2. [code] **Actualizaciones manuales de parámetros.** Defina `w = jnp.arange(4.0)` y `g = lambda x: (w * x).sum()`. La función lee `w` del ámbito que la contiene. Prediga el resultado de `jax.grad(g)(x)`, compruebe su predicción e indique respecto a qué array calcula la derivada `jax.grad`. A continuación, reescriba `g` para que `jax.grad` devuelva el gradiente de `(w * x).sum()` respecto a `w`. Use ese gradiente para actualizar `w` una vez con una tasa de aprendizaje de 0.1. Explique qué implica esto para la forma en que un bucle de entrenamiento de JAX debe pasar los parámetros a la función de pérdida.

<!--en:48f06460-->
3. [code] **De una entrada escalar a una vectorial.** Sustituya la entrada escalar `a` de la función `f` definida en la :numref:`subsec_autograd_control_flow` por un vector aleatorio de longitud 5 y derive la suma de los elementos de `fa = f(a)` respecto a `a`.
    1. Exprese `f(a)` en función de `a` e indique la matriz jacobiana de `f` en `a` y el gradiente de la suma de los elementos de `fa`.
    1. Calcule este gradiente mediante diferenciación automática y compruebe si sigue siendo igual a `fa / a` elemento a elemento.
    1. Describa el conjunto de entradas `a` en las que `f` presenta un salto. ¿Qué parte de este conjunto carece de equivalente para una entrada escalar?

<!--en:8a45abd7-->
1. [code] **Programas frente a funciones.** La diferenciación automática deriva las operaciones que ejecuta un programa. La función matemática por sí sola no determina el resultado.
    1. Las funciones $|x|$ y $\sqrt{x^2}$ son iguales. Calcule la derivada de cada una en $x = 0$ mediante diferenciación automática. Use las operaciones de valor absoluto y raíz cuadrada del framework. Explique ambos resultados a partir de las derivadas locales de las operaciones que intervienen. Ninguna de las dos funciones tiene derivada en $0$. ¿Cuál de los dos resultados perjudica más al entrenamiento y por qué?
    1. Escriba un programa que devuelva $x^2$ para cada entrada $x$ y para el que la diferenciación automática dé una derivada de $1$ en lugar de $0$ en el punto $x = 0$. Explique por qué la diferenciación automática no puede detectar la diferencia.

<!--en:7827b2eb-->
1. **Costo de las segundas derivadas.** ● Según el recuento de barridos de la :numref:`subsec_autograd_fwd_rev`, calcular el gradiente de una pérdida escalar con $n$ parámetros cuesta un barrido en modo inverso. Use el mismo razonamiento para estimar, en unidades de evaluaciones de la función, el costo de calcular la hessiana completa (la matriz de $n \times n$ de segundas derivadas) y el costo de calcular un solo producto hessiana-vector. Explique la diferencia entre los dos costos.

<!--en:a0062c88-->
[Discusiones](https://d2l.discourse.group/t/34)

<!--en:c6310535-->
[Discusiones](https://d2l.discourse.group/t/35)

<!--en:aace7e50-->
[Discusiones](https://d2l.discourse.group/t/200)

<!--en:e6d9297e-->
[Discusiones](https://d2l.discourse.group/t/17970)

<!--en:882c7fed-->
Diferenciación automática con grafos computacionales, modo inverso y programas con flujo de control dinámico<br>**modos directo e inverso · grafos computacionales · productos vector-jacobiana (VJP) · desconexión y control de memoria · flujo de control dinámico**

<!--en:e9d67459-->
::: {.slide title="Tres formas de diferenciar código y por qué el aprendizaje profundo necesita la diferenciación automática"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:402fd5d8-->
- **Álgebra simbólica:** El tamaño de las expresiones crece exponencialmente. El método falla con los bucles y las bifurcaciones de Python.

<!--en:33486ca2-->
- **Diferencias finitas numéricas:** El método requiere $O(n)$ evaluaciones de la pasada hacia adelante ($10^9$ por paso) y pierde la mitad de la precisión de `float32` por cancelación en la resta.

<!--en:4a5e8037-->
- **Diferenciación automática en modo inverso:** Aplica las reglas locales exactas del VJP a lo largo de la traza de ejecución para calcular $\nabla_{\mathbf{w}} L \in \mathbb{R}^n$ en **un solo barrido hacia atrás**.

<!--en:0932e548-->
::: {.slide title="Asimetría entre los modos directo e inverso de diferenciación automática cuando n ≫ m"}

<!--en:3141b480-->
[Matrices jacobianas y barridos]{.kicker}

<!--en:78720556-->
Para una función $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ con matriz jacobiana $\mathbf{J}$ de $m \times n$ ($J_{ji} = \partial f_j / \partial x_i$):

<!--en:b0152040-->
- **Modo directo (JVP, $\mathbf{d} \mapsto \mathbf{J}\mathbf{d}$):** Se inicializa el vector tangente de entrada con $\dot{\mathbf{x}} = \mathbf{e}_i$ y se propaga hacia adelante. Se obtiene **una columna de $\mathbf{J}$** por barrido ($n$ barridos).

<!--en:5769e42a-->
- **Modo inverso (VJP, $\mathbf{v} \mapsto \mathbf{J}^\top \mathbf{v}$):** Se inicializa el vector adjunto de salida con $\bar{\mathbf{y}} = \mathbf{e}_j$ y se propaga hacia atrás. Se obtiene **una fila de $\mathbf{J}$** por barrido ($m$ barridos).

<!--en:2d5d550d-->
- **Por qué la retropropagación es eficiente con muchos parámetros:** Para una pérdida escalar, $m = 1 \ll n$. Por tanto, el modo inverso calcula las $n$ componentes de $\nabla_{\mathbf{w}} L$ en **una sola pasada hacia atrás**.

<!--en:99ec0250-->
::: {.slide title="Definición de la pasada hacia adelante: de la fórmula de la pérdida al código"}

<!--en:43bf2c56-->
[Traza de la pasada hacia adelante]{.kicker}

<!--en:f01bea4b-->
- En los frameworks de aprendizaje profundo se programa **solo la pasada hacia adelante**. El código del modelo no incluye ninguna fórmula de derivación escrita a mano.

<!--en:7363c44c-->
- **Ejemplo de la sección (§{sec_calculus}):** Pérdida $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ del modelo lineal con matriz de diseño $\mathbf{X} \in \mathbb{R}^{3 \times 2}$ y valores objetivo $\mathbf{y} = [1, 1, 0]^\top$, evaluada en $\mathbf{w} = [1, 0]^\top$

<!--en:8b4f3a81-->
- Cada operador primitivo de `loss(w)` (producto de una matriz por un vector, resta, cuadrado elemento a elemento y suma) tiene su propia regla local para calcular el VJP en la pasada hacia atrás.

<!--en:87558343-->
::: {.slide title="Activación del seguimiento de gradientes y registro de la traza de la pasada hacia adelante" except="jax"}

<!--en:f39e2496-->
[Construcción del grafo]{.kicker}

<!--en:41f766b6-->
- **La activación explícita ahorra VRAM:** Los frameworks solo registran los nodos del grafo dirigido acíclico (DAG) que dependen de parámetros marcados explícitamente para el seguimiento de gradientes.

<!--en:ef715e25-->
::: {.slide title="Diferenciación funcional con jax.grad mediante funciones puras sin estado mutable" only="jax"}

<!--en:f39e2496-2-->
[Construcción del grafo]{.kicker}

<!--en:d8b1a04f-->
- **Transformación funcional pura:** Los arrays de JAX no guardan estado en `.grad`. `jax.grad(loss)` crea una función pura que calcula el gradiente de `loss(w)`. En el punto del ejemplo devuelve $\nabla_{\mathbf{w}} L(\mathbf{w}) = [2, 4]^\top$.

<!--en:953fe067-->
::: {.slide title="Valores de la pasada hacia adelante y adjuntos de la pasada hacia atrás en el grafo computacional"}

<!--en:71b62cf0-->
[Cómo funciona la retropropagación]{.kicker}

<!--en:905933a9-->
- **Pasada hacia adelante (azul, izquierda $\to$ derecha):** Se calculan y se almacenan en caché las activaciones intermedias en $\mathbf{w} = (1, 0)$:
  - $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} = (1,1,1)$ $\to$ $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y} = (0,0,1)$
  - $\mathbf{s} = \mathbf{r}^{\odot 2} = (0,0,1)$ $\to$ $L = \sum_i s_i = 1$

<!--en:dcc5557b-->
- **Pasada hacia atrás (rojo, derecha $\to$ izquierda):** Se parte de $\bar{L} = 1$ y se aplica la regla local del VJP de cada nodo:
  - $\bar{L}=1$ $\to$ $\bar{\mathbf{s}}=(1,1,1)$ $\to$ $\bar{\mathbf{r}} = 2\mathbf{r} \odot \bar{\mathbf{s}} = (0,0,2)$
  - $\bar{\hat{\mathbf{y}}} = \bar{\mathbf{r}} = (0,0,2)$ $\to$ $\bar{\mathbf{w}} = \mathbf{X}^\top \bar{\hat{\mathbf{y}}} = (2,4)$

<!--en:93808dc4-->
::: {.slide title="Ejecución de la pasada hacia atrás y comprobación de los gradientes analíticos"}

<!--en:fe05ce94-->
[Pasada hacia atrás]{.kicker}

<!--en:a5b82d6f-->
- La pasada hacia atrás recorre el grafo en orden topológico inverso y obtiene el gradiente analítico exacto $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r}) = [2, 4]^\top$.

<!--en:e67a5f1a-->
- **Comprobación a mano en $\mathbf{w} = [1, 0]^\top$:**
  - **Residuos:** $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y} = [1, 1, 1]^\top - [1, 1, 0]^\top = [0, 0, 1]^\top$.
  - **VJP en la pasada hacia atrás:** $\mathbf{X}^\top(2\mathbf{r}) = \begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{bmatrix} \begin{bmatrix} 0 \\ 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$.

<!--en:71a68ca1-->
::: {.slide title="Por qué PyTorch acumula los gradientes en .grad de forma predeterminada" only="pytorch"}

<!--en:8dbd01f1-->
[Búferes con estado]{.kicker}

<!--en:7e78258e-->
- **Acumulación predeterminada (`w.grad += g`):** Permite sumar los gradientes de varios microlotes cuando el lote completo no cabe en la memoria de la GPU.

<!--en:c723cd28-->
- **Error frecuente:** Si se omite `w.grad.zero_()` antes del siguiente paso, el nuevo gradiente se suma al que quedó en el búfer (`(2, 4) + (2, 4) = (4, 8)`).

<!--en:ecb7d932-->
::: {.slide title="Un nuevo gradiente en la segunda pasada hacia atrás" only="tensorflow,mxnet"}

<!--en:7d59fdbd-->
[Gradientes sin estado]{.kicker}

<!--en:7d72253e-->
- **Sin acumulación de forma predeterminada:** Cada pasada hacia atrás calcula solo el gradiente de la pérdida actual. Por eso, la segunda pasada vuelve a dar $(2, 4)$ en vez de $(4, 8)$.

<!--en:32f3c2d5-->
- Por tanto, para **acumular los gradientes de varios microlotes** hay que sumar explícitamente los gradientes obtenidos en las distintas pasadas.

<!--en:8431ea91-->
::: {.slide title="Acumulación de gradientes frente a su cálculo con funciones puras en JAX" only="jax"}

<!--en:7d59fdbd-2-->
[Gradientes sin estado]{.kicker}

<!--en:5375bb6c-->
- **El gradiente no se guarda como estado:** `jax.grad(loss)(w)` devuelve un array nuevo en cada llamada. Así, no hay que poner a cero ningún búfer ni queda un gradiente anterior que altere el siguiente paso.

<!--en:ea5671d2-->
::: {.slide title="Pasada hacia atrás para salidas no escalares mediante productos vector-jacobiana (VJP)"}

<!--en:a9ce307a-->
[Salidas vectoriales]{.kicker}

<!--en:705dd6ac-->
- Al diferenciar $\mathbf{u}(\mathbf{w}) \in \mathbb{R}^m$ en modo inverso, no se construye la matriz jacobiana de $m \times n$. La pasada hacia atrás parte de $\mathbf{v} \in \mathbb{R}^m$ y calcula $\mathbf{J}^\top \mathbf{v} = \nabla_{\mathbf{w}}(\mathbf{v}^\top \mathbf{u})$ (con $\mathbf{v} = \mathbf{1}$ se suman los gradientes de los ejemplos).

<!--en:ca293c24-->
::: {.slide title="Desconexión de subgrafos con detach y stop_gradient"}

<!--en:a5ae4216-->
[Modificación del grafo]{.kicker}

<!--en:bbceca6c-->
- Para $u = x^2$ y $z = u \cdot x = x^3$:
  - **Conectado (a):** Los gradientes se propagan por ambos caminos $\implies \frac{\partial z}{\partial x} = 2x^2 + x^2 = 3x^2$.
  - **Desconectado (b):** `c = u.detach()` (`stop_gradient(u)`) crea una constante con el valor de $u$, es decir, $x^2 \implies \frac{\partial z}{\partial x}\big|_c = c = x^2$.

<!--en:2587f097-->
- **Aplicaciones en aprendizaje automático:** Redes objetivo en DQN, ramas del maestro en BYOL y SimSiam y actualizaciones del discriminador en las GAN

<!--en:e4577fd5-->
::: {.slide title="Desconexión en el código: gradientes con el tensor conectado (3x²) y desconectado (x²)"}

<!--en:af80e978-->
[Desconexión en la práctica]{.kicker}

<!--en:45e0b126-->
- **Con `detach()` / `stop_gradient()` (`z = c * x`):**
  En $\mathbf{x} = [0, 1, 2, 3]^\top$, $c = \mathbf{x}^2 = [0, 1, 4, 9]^\top$ actúa como una constante, por lo que se obtiene $\nabla_{\mathbf{x}} \sum_i z_i = \mathbf{x}^2 = [0, 1, 4, 9]^\top$:

<!--en:18959810-->
- **Sin `detach()` (`z = u * x`):**
  Los gradientes se propagan por ambos caminos entre $\mathbf{x}$ y $\mathbf{z}$, por lo que se obtiene la derivada completa de la función cúbica $\nabla_{\mathbf{x}} \sum_i z_i = 3\mathbf{x}^2 = [0, 3, 12, 27]^\top$:

<!--en:ca039c3c-->
::: {.slide title="Memoria para activaciones y desactivación del seguimiento de gradientes"}

<!--en:7d907b49-->
[Memoria e inferencia]{.kicker}

<!--en:eeba108d-->
- **Durante el entrenamiento se almacenan en caché $O(L)$ activaciones:** Los VJP de la pasada hacia atrás necesitan valores intermedios de la pasada hacia adelante ($\mathbf{r}$ para $2\mathbf{r}$ y $\mathbf{X}$ para $\mathbf{X}^\top$). Por eso, las activaciones de cada capa se conservan en la memoria HBM hasta la pasada hacia atrás.

<!--en:506fd4e5-->
- **Inferencia sin seguimiento de gradientes:** El búfer de cada capa se puede liberar en cuanto la siguiente capa haya usado su salida (memoria $O(1)$ respecto a la profundidad). Al desactivar el seguimiento durante los pasos de SGD, también se evita registrarlos en la cinta.

<!--en:978f2682-->
::: {.slide title="Flujo de control dinámico y diferenciación de programas con bucles y bifurcaciones de Python"}

<!--en:90325ab6-->
[Programas diferenciables]{.kicker}

<!--en:47ac8bfd-->
- **Traza definida durante la ejecución:** En cada pasada hacia adelante se registra la secuencia exacta de operaciones primitivas con tensores que *se ejecutaron realmente* para esa entrada.

<!--en:3d6dc927-->
- Considerar `f(a)`:
  1. Tras la duplicación inicial, la función duplica `b` en un bucle `while` cuya condición depende de los datos hasta que $\|\mathbf{b}\|_2 \ge 1000$ ($k$ duplicaciones en total).
  2. Según el resultado de `b.sum() > 0`, toma una de dos ramas y devuelve `b` o `100 * b`.

<!--en:a29efbab-->
- Para cualquier entrada escalar $a \neq 0$, la traza de ejecución es una cadena de multiplicaciones $f(a) = m \cdot 2^k \cdot a$ con $m \in \{1, 100\}$.

<!--en:43a07bc3-->
::: {.slide title="Construcción del grafo propio de cada traza de ejecución y cálculo de su pendiente exacta"}

<!--en:5f712abd-->
[Traza de ejecución frente a función]{.kicker}

<!--en:745298a1-->
- En cada camino de ejecución, $f(a) = k \cdot a$ es lineal. Por tanto, la derivada de la traza coincide con la pendiente exacta $k = f(a) / a$:
  - $a = 0.3 > 0$: $12$ duplicaciones (rama `if`) $\implies k = 2^{12} = 4096$.
  - $a = -0.75 < 0$: $11$ duplicaciones (rama `else`) $\implies k = 100 \cdot 2^{11} = 204{,}800$.

<!--en:65b26457-->
- **Advertencia:** La diferenciación automática calcula la derivada a partir de la *traza de ejecución*. En los umbrales donde cambia el número de iteraciones del bucle y la función presenta un salto, devuelve la pendiente de la rama que se ejecutó.

<!--en:a215e57b-->
::: {.slide title="Repaso de conceptos: memoria para activaciones, desconexión y errores de acumulación de gradientes" only="pytorch"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:63b829c1-->
Predecir qué ocurre en cada caso y qué gradiente se obtiene:

<!--en:fc1ad2fb-->
1. **Sin puesta a cero:** Se evalúan 3 microlotes y se llama a `L.backward()` en cada uno sin llamar a `w.grad.zero_()`. ¿Qué contiene `w.grad`?

<!--en:4d0ad23c-->
2. **Ramas desconectadas:** Se definen `u = x * x` y `c = u.detach()` (o `stop_gradient(u)`). ¿Cuánto vale $\nabla_{\mathbf{x}} \sum_i z_i$ en los casos (a) `z = u * u`, (b) `z = u * c` y (c) `z = c * c`?

<!--en:173df157-->
3. **Barridos directos e inversos:** Un simulador físico toma $n = 3$ parámetros que describen la forma de un ala y calcula $m = 10^6$ valores de presión en una malla. ¿Qué modo de diferenciación automática calcula más rápido la matriz jacobiana completa de $10^6 \times 3$ y cuántos barridos necesita?

<!--en:557b98b6-->
**Respuestas:**

<!--en:fac9efca-->
1. **La suma de los gradientes de los 3 microlotes** ($\sum_{b=1}^3 \nabla_{\mathbf{w}} L_b$). Es el resultado buscado al acumular gradientes de varios microlotes. Es un error si el optimizador ya actualizó los parámetros después de cada uno de los microlotes 1 y 2.

<!--en:1c7a1c21-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**. (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (la mitad de $4\mathbf{x}^3$, porque uno de los factores se mantiene constante). (c) `z = c * c` carece de un camino activo hasta `x` $\implies$ derivada matemática **$0$**. En PyTorch, el resultado carece de `grad_fn` y la llamada a la pasada hacia atrás falla.

<!--en:299ddd4c-->
3. El **modo directo (JVP)** solo necesita **$n = 3$ barridos** (uno por columna), mientras que el modo inverso necesita $m = 10^6$ barridos (uno por fila).

<!--en:3f5bca23-->
::: {.slide title="Repaso de conceptos: memoria para activaciones, desconexión y errores de acumulación de gradientes" except="pytorch"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:63b829c1-2-->
Predecir qué ocurre en cada caso y qué gradiente se obtiene:

<!--en:8f5912e4-->
1. **Microlotes:** Se ejecuta la pasada hacia atrás en 3 microlotes consecutivos. ¿Qué contiene el último gradiente y cómo se acumulan los tres?

<!--en:4d0ad23c-2-->
2. **Ramas desconectadas:** Se definen `u = x * x` y `c = u.detach()` (o `stop_gradient(u)`). ¿Cuánto vale $\nabla_{\mathbf{x}} \sum_i z_i$ en los casos (a) `z = u * u`, (b) `z = u * c` y (c) `z = c * c`?

<!--en:173df157-2-->
3. **Barridos directos e inversos:** Un simulador físico toma $n = 3$ parámetros que describen la forma de un ala y calcula $m = 10^6$ valores de presión en una malla. ¿Qué modo de diferenciación automática calcula más rápido la matriz jacobiana completa de $10^6 \times 3$ y cuántos barridos necesita?

<!--en:557b98b6-2-->
**Respuestas:**

<!--en:b0a55fb5-->
1. **Solo el gradiente del tercer microlote** $\nabla_{\mathbf{w}} L_3$. No se suma nada a los resultados anteriores, por lo que hay que sumar explícitamente los tres gradientes obtenidos.

<!--en:1c7a1c21-2-->
2. (a) `z = u * u = x^4` $\implies$ **$4\mathbf{x}^3$**. (b) `z = u * c = c * x^2` $\implies$ **$2c\mathbf{x} = 2\mathbf{x}^3$** (la mitad de $4\mathbf{x}^3$, porque uno de los factores se mantiene constante). (c) `z = c * c` carece de un camino activo hasta `x` $\implies$ derivada matemática **$0$**. La forma de indicar la desconexión depende del framework (`grad_fn` es propio de PyTorch).

<!--en:299ddd4c-2-->
3. El **modo directo (JVP)** solo necesita **$n = 3$ barridos** (uno por columna), mientras que el modo inverso necesita $m = 10^6$ barridos (uno por fila).

<!--en:50e899fb-->
::: {.slide title="Resumen de las operaciones primitivas de diferenciación automática, su efecto en la memoria y sus aplicaciones en aprendizaje automático" only="pytorch"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:1d2b114b-->
| Operación o concepto | API | Efecto en el grafo y la memoria | Uso principal en aprendizaje profundo |

<!--en:5116f977-->
| **Seguimiento explícito y registro de la traza** | `w.requires_grad_(True)` | Guarda en la VRAM las activaciones de la pasada hacia adelante para calcular los VJP en la pasada hacia atrás | Entrenamiento habitual de redes neuronales ($O(1)$ barridos inversos) |

<!--en:10f45677-->
| **Barrido inverso (VJP)** | `L.backward()` o `u.backward(v)` | Libera los búferes de activaciones tras calcular $\mathbf{J}^\top \mathbf{v}$ | Retropropagación a partir de una pérdida escalar ($m = 1$) o del vector $\mathbf{v}$ recibido de la operación siguiente |

<!--en:78a1bfc1-->
| **Puesta a cero o acumulación** | `w.grad.zero_()` (por defecto se suma con `+=`) | Si se conserva el búfer, el nuevo gradiente se suma al anterior. Si se pone a cero, solo queda el nuevo | Acumulación de gradientes de varios microlotes o nuevo paso del optimizador |

<!--en:9e0f8049-->
| **Desconexión de un subgrafo** | `u.detach()` | Crea una vista constante sin copiar los datos y corta la arista de la pasada hacia atrás | Redes objetivo en aprendizaje por refuerzo, rama del maestro en BYOL y SimSiam y pasos de entrenamiento de las GAN |

<!--en:666da2dd-->
| **Inferencia sin seguimiento de gradientes** | `with torch.no_grad():` | Evita construir el grafo y almacenar activaciones en caché ($3\text{--}10\times$ menos VRAM) | Bucles de validación, inferencia en producción y actualizaciones de parámetros |

<!--en:9c45af02-->
::: {.slide title="Resumen de las operaciones primitivas de diferenciación automática, su efecto en la memoria y sus aplicaciones en aprendizaje automático" only="tensorflow"}

<!--en:c5a222f8-2-->
[Ideas clave]{.kicker}

<!--en:1d2b114b-2-->
| Operación o concepto | API | Efecto en el grafo y la memoria | Uso principal en aprendizaje profundo |

<!--en:dd331d1c-->
| **Seguimiento explícito y registro de la traza** | `tf.Variable` + `tf.GradientTape()` | Guarda en la VRAM las activaciones de la pasada hacia adelante para calcular los VJP en la pasada hacia atrás | Entrenamiento habitual de redes neuronales ($O(1)$ barridos inversos) |

<!--en:99837903-->
| **Barrido inverso (VJP)** | `t.gradient(L, w)` o `t.gradient(u, w, output_gradients=v)` | Libera los búferes de activaciones tras calcular $\mathbf{J}^\top \mathbf{v}$ | Retropropagación a partir de una pérdida escalar ($m = 1$) o del vector $\mathbf{v}$ recibido de la operación siguiente |

<!--en:ddaaeaf3-->
| **Puesta a cero o acumulación** | Ninguna llamada específica (cada llamada devuelve un tensor nuevo) | El bucle de entrenamiento decide si suma el nuevo gradiente al anterior o lo reemplaza | Acumulación de gradientes de varios microlotes o nuevo paso del optimizador |

<!--en:e2ffcd7f-->
| **Desconexión de un subgrafo** | `tf.stop_gradient(u)` | Conserva los valores y corta la arista de la pasada hacia atrás | Redes objetivo en aprendizaje por refuerzo, rama del maestro en BYOL y SimSiam y pasos de entrenamiento de las GAN |

<!--en:523fca08-->
| **Inferencia sin seguimiento de gradientes** | Fuera de `GradientTape` | Evita construir el grafo y almacenar activaciones en caché ($3\text{--}10\times$ menos VRAM) | Bucles de validación, inferencia en producción y actualizaciones de parámetros |

<!--en:fc0d418a-->
::: {.slide title="Resumen de las operaciones primitivas de diferenciación automática, su efecto en la memoria y sus aplicaciones en aprendizaje automático" only="jax"}

<!--en:c5a222f8-3-->
[Ideas clave]{.kicker}

<!--en:1d2b114b-3-->
| Operación o concepto | API | Efecto en el grafo y la memoria | Uso principal en aprendizaje profundo |

<!--en:ee184a57-->
| **Seguimiento explícito y registro de la traza** | `jax.grad(f)` | Guarda en la VRAM las activaciones de la pasada hacia adelante para calcular los VJP en la pasada hacia atrás | Entrenamiento habitual de redes neuronales ($O(1)$ barridos inversos) |

<!--en:295715f7-->
| **Barrido inverso (VJP)** | `jax.grad(loss)(w)` o `jax.vjp(f, w)` | La función que devuelve la segunda llamada conserva los valores intermedios necesarios para calcular $\mathbf{J}^\top \mathbf{v}$ | Retropropagación a partir de una pérdida escalar ($m = 1$) o del vector $\mathbf{v}$ recibido de la operación siguiente |

<!--en:06df609b-->
| **Puesta a cero o acumulación** | Ninguna llamada específica (cada llamada devuelve un array nuevo) | El bucle de entrenamiento decide si suma el nuevo gradiente al anterior o lo reemplaza | Acumulación de gradientes de varios microlotes o nuevo paso del optimizador |

<!--en:7ae527b9-->
| **Desconexión de un subgrafo** | `jax.lax.stop_gradient(u)` | Conserva los valores y corta la arista de la pasada hacia atrás | Redes objetivo en aprendizaje por refuerzo, rama del maestro en BYOL y SimSiam y pasos de entrenamiento de las GAN |

<!--en:cfb2ff22-->
| **Inferencia sin seguimiento de gradientes** | Fuera de `jax.grad` | Evita construir el grafo y almacenar activaciones en caché ($3\text{--}10\times$ menos VRAM) | Bucles de validación, inferencia en producción y actualizaciones de parámetros |

<!--en:0768ef12-->
::: {.slide title="Resumen de las operaciones primitivas de diferenciación automática, su efecto en la memoria y sus aplicaciones en aprendizaje automático" only="mxnet"}

<!--en:c5a222f8-4-->
[Ideas clave]{.kicker}

<!--en:1d2b114b-4-->
| Operación o concepto | API | Efecto en el grafo y la memoria | Uso principal en aprendizaje profundo |

<!--en:4b2fa311-->
| **Seguimiento explícito y registro de la traza** | `w.attach_grad()` + `autograd.record()` | Guarda en la VRAM las activaciones de la pasada hacia adelante para calcular los VJP en la pasada hacia atrás | Entrenamiento habitual de redes neuronales ($O(1)$ barridos inversos) |

<!--en:10f45677-2-->
| **Barrido inverso (VJP)** | `L.backward()` o `u.backward(v)` | Libera los búferes de activaciones tras calcular $\mathbf{J}^\top \mathbf{v}$ | Retropropagación a partir de una pérdida escalar ($m = 1$) o del vector $\mathbf{v}$ recibido de la operación siguiente |

<!--en:242c8227-->
| **Puesta a cero o acumulación** | Ninguna llamada específica (MXNet sobrescribe `w.grad` de forma predeterminada) | Con la configuración predeterminada, el bucle de entrenamiento debe sumar los gradientes para acumularlos | Acumulación de gradientes de varios microlotes o nuevo paso del optimizador |

<!--en:9e0f8049-2-->
| **Desconexión de un subgrafo** | `u.detach()` | Crea una vista constante sin copiar los datos y corta la arista de la pasada hacia atrás | Redes objetivo en aprendizaje por refuerzo, rama del maestro en BYOL y SimSiam y pasos de entrenamiento de las GAN |

<!--en:0bff2f9c-->
| **Inferencia sin seguimiento de gradientes** | Fuera de `autograd.record()` | Evita construir el grafo y almacenar activaciones en caché ($3\text{--}10\times$ menos VRAM) | Bucles de validación, inferencia en producción y actualizaciones de parámetros |
