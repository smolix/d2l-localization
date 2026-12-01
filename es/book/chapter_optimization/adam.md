<!--en:a8637903-->
# Adam y AdamW

<!--en:ef5fe0e6-->
En la :numref:`sec_test_models` vimos que, en `TinyLM`, el SGD con minilotes (en inglés, minibatch SGD) y sin momentum necesitó una tasa de aprendizaje (en inglés, learning rate) de $\eta = 0.5$ para alcanzar una pérdida de unos $2.1$ nats por byte. Con $\eta = 3 \times 10^{-3}$, una tasa de aprendizaje más de cien veces menor, Adam alcanza una pérdida de $1.59$ nats por byte en los mismos $2{,}000$ pasos, como comprobaremos más adelante. ¿Por qué se entrena el modelo más rápido con un optimizador cuya tasa de aprendizaje nominal es cien veces menor? ¿Por qué es Adam la opción predeterminada universal para los Transformers?

<!--en:894e3ede-->
En la :numref:`sec_momentum` vimos que el momentum promedia los gradientes a lo largo del tiempo, pero sigue aplicando un único tamaño de paso escalar a todos los parámetros. En las redes profundas, sobre todo en los Transformers, las magnitudes de los gradientes difieren en varios órdenes de magnitud entre los embeddings, las proyecciones de atención, las capas de los MLP y los parámetros de normalización. **Adam** (*Adaptive Moment Estimation*, :citet:`Kingma.Ba.2014`) combina el momentum con un precondicionador que utiliza la media cuadrática (en inglés, root mean square, RMS) del gradiente de cada coordenada. El precondicionamiento por coordenada evolucionó con **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` y **RMSProp** :cite:`Tieleman.Hinton.2012`. Al dividir la actualización de cada coordenada por la escala histórica de su gradiente, la tasa de aprendizaje $\eta$ pasa a determinar directamente la longitud del paso en el espacio de parámetros, en vez de multiplicar los gradientes sin normalizar.

<!--en:8315c05e-->
Sin embargo, con esa misma división por coordenada, la regularización $\ell_2$ estándar deja de producir un decaimiento uniforme. Al sumar $\frac{\lambda}{2}\|\mathbf{x}\|^2$ a la pérdida, la tasa de decaimiento de cada peso se multiplica por el inverso de la escala de su gradiente. :citet:`Loshchilov.Hutter.2019` resolvieron el problema al desacoplar el decaimiento de pesos (en inglés, weight decay) del precondicionador adaptativo y así crearon **AdamW**. En esta sección veremos cómo se pasó de AdaGrad y RMSProp a Adam. Mediremos las escalas de los gradientes por coordenada y compararemos Adam con el SGD con momentum en `TinyLM`. Deduciremos la regla de actualización de AdamW, la escala temporal del decaimiento de pesos $\tau = 1/(\eta\lambda)$ y la norma de equilibrio. Por último, detallaremos qué grupos de parámetros deben quedar exentos del decaimiento de pesos.

<!--en:8056206f-->
## Tasas de aprendizaje adaptativas por coordenada

<!--en:a42d48be-->
### AdaGrad y RMSProp

<!--en:1ba631ca-->
En los modelos con características dispersas o heterogéneas, una sola tasa de aprendizaje global resulta inadecuada para algunas coordenadas. Es el caso de los embeddings de tokens. Los tokens frecuentes aparecen en todos los minilotes y los poco frecuentes solo de vez en cuando. **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` acumula en $\mathbf{s}_t$ la suma de los cuadrados de los gradientes, elemento a elemento. Divide el paso de cada coordenada por el elemento correspondiente de $\sqrt{\mathbf{s}_t + \epsilon}$:

<!--en:f0633bad-->
donde $\mathbf{s}_0 = \mathbf{0}$ y $\epsilon > 0$ evita la división por cero. En un valle alineado con los ejes, ajustar el paso de cada coordenada según la magnitud de su propio gradiente compensa automáticamente la diferencia de curvatura entre direcciones. Así aproximamos el precondicionador diagonal de la :numref:`subsec_gd-preconditioning` usando solo gradientes (:numref:`subsec_mdl-per-coordinate`).

<!--en:0a169e47-->
Como $\mathbf{s}_t$ acumula los cuadrados de los gradientes de forma monótona y sin límite, el tamaño de paso efectivo de AdaGrad decrece como $O(t^{-1/2})$ cuando persisten los gradientes estocásticos. Con el tiempo, el aprendizaje se estanca al entrenar redes profundas con una función objetivo no convexa. **RMSProp** :cite:`Tieleman.Hinton.2012` sustituye la suma acumulada por una media móvil exponencial (en inglés, exponential moving average, EMA) $\mathbf{v}_t$ de los cuadrados de los gradientes, con una ventana de $\sim 1/(1-\beta_2)$ pasos:

<!--en:7ba73e1a-->
*(Nota: según la notación habitual en optimización, aquí $\mathbf{v}_t$ representa la media de los cuadrados de los gradientes, que estima el segundo momento. En la :numref:`sec_momentum`, el mismo símbolo representa el vector de velocidad).* Al olvidar los gradientes más antiguos, RMSProp mantiene un tamaño de paso que no tiende a cero incluso con una tasa de aprendizaje moderada de $\eta = 0.4$:

<!--en:7913f864-->
Observemos dos propiedades de la :eqref:`eq_rmsprop`:

<!--en:246c077e-->
1. **Amplificación del paso inicial sin corrección de sesgo:** Como $\mathbf{v}_0 = \mathbf{0}$, en el primer paso tenemos $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$. Si el término de estabilización del denominador es despreciable, esto produce un salto inicial excesivo de magnitud $\eta/\sqrt{1-\beta_2} \approx 3.16\,\eta$ con $\beta_2 = 0.9$ (y de $31.6\,\eta$ con $\beta_2 = 0.999$).

<!--en:a4103cec-->
2. **Longitud del paso normalizada:** Cuando la magnitud del gradiente de una coordenada se mantiene casi constante, $\sqrt{v_t} \approx |g_t|$. Mientras el término de estabilización sea despreciable frente a esa magnitud, la actualización mide $\approx \eta$ incluso para valores pequeños de $|g_t|$. En ese régimen, un método adaptativo con tasa de aprendizaje constante oscila en un entorno de tamaño $O(\eta)$ alrededor del mínimo hasta que se reduce $\eta$ según el programa de la tasa de aprendizaje (:numref:`sec_scheduler`).

<!--en:7d762b3b-->
### Adam y la corrección de sesgo

<!--en:d91eeacc-->
**Adam** :cite:`Kingma.Ba.2014` combina una EMA del primer momento (el momentum, $\mathbf{m}_t$) con una EMA del segundo momento no centrado ($\mathbf{v}_t$). Aplica a ambos estimadores una **corrección de sesgo** (en inglés, bias correction) que compensa exactamente el efecto de la inicialización en cero. Al desarrollar la recurrencia obtenemos $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ a partir de $\mathbf{v}_0 = \mathbf{0}$. Vemos así que los pesos suman $1 - \beta_2^t$ en lugar de $1$. Al dividir las dos medias por $1 - \beta_1^t$ y $1 - \beta_2^t$, respectivamente, obtenemos los estimadores de los momentos $\hat{\mathbf{m}}_t$ y $\hat{\mathbf{v}}_t$, que son insesgados si los momentos se mantienen constantes:

<!--en:7a1252af-->
Para actualizar los parámetros, dividimos el primer momento con corrección de sesgo por la suma de la escala RMS de cada coordenada, $\sqrt{\hat{\mathbf{v}}_t}$, y el término de estabilización:

<!--en:5c2b5f66-->
Los valores predeterminados habituales son $\beta_1 = 0.9$, $\beta_2 = 0.999$ (o $\beta_2 = 0.95$ al entrenar modelos de lenguaje de gran tamaño :cite:`brown2020language`) y $\epsilon = 10^{-8}$. En el paso $t = 1$ se cumple que $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ y $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$. Por tanto, si se desprecia el término del denominador que evita la división por cero, el paso inicial es $-\eta\,\operatorname{sign}(\mathbf{g}_1)$.

<!--en:e2a17231-->
En general, si cambiamos la escala del gradiente de la función objetivo en cualquier coordenada por un factor positivo $c > 0$, tanto $\hat{m}_{t,i}$ como $\sqrt{\hat{v}_{t,i}}$ se multiplican por $c$. Su cociente permanece invariante cuando $\epsilon \to 0$. Por tanto, **en Adam, $\eta$ determina directamente la longitud del paso por coordenada en el espacio de parámetros**. Si el gradiente mantiene el mismo signo, la coordenada se desplaza $\approx \eta$ por paso. Si predomina el ruido de media cero, la magnitud cuadrática media del desplazamiento por paso es $\approx \eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$.

<!--en:bf6d195e-->
Para implementar Adam desde cero, necesitamos mantener un contador de pasos $t$ y dos búferes $(\mathbf{m}, \mathbf{v})$ por cada tensor de parámetros:

<!--en:bf97666a-->
## Adam en un modelo de lenguaje

<!--en:0b5e2a05-->
### Escalas de los gradientes y comparación con SGD en `TinyLM`

<!--en:55d22636-->
¿Por qué es tan importante el cambio de escala por coordenada en los Transformers? Para medir las escalas de los gradientes en los distintos componentes de `TinyLM` (véase la :numref:`subsec_tinylm`), primero cargamos el conjunto de datos `WikiText103` con $b = 64$ y una longitud de ventana de $64$:

<!--en:cf723051-->
A continuación, definimos `gradients(model, data)` para calcular la media cuadrática (RMS) del gradiente de cada tensor de parámetros a partir de $10$ minilotes. También definimos `snapshot(model)` para copiar los valores de los parámetros y creamos una instancia inicial de `TinyLM` con Adam ($\eta = 3 \times 10^{-3}$):

<!--en:a9ff1c09-->
Agrupamos los tensores en los $8$ tipos de parámetros según su función mediante `rms_by_kind`. Para cada grupo, comparamos la magnitud RMS de los gradientes en el paso $0$ y en el paso $500$ junto con la longitud normalizada del paso de Adam $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$:

<!--en:4bbed372-->
En la inicialización, el cociente entre la mayor y la menor de las magnitudes de los gradientes sin normalizar es **de $40\times$** (desde $\sim 2 \times 10^{-4}$ en los embeddings de tokens hasta $\sim 7 \times 10^{-3}$ en los sesgos). En el paso $500$, ese cociente es **de $15\times$**. Con una única tasa de aprendizaje escalar, el SGD modifica los grupos con los mayores gradientes (los sesgos, los parámetros de LayerNorm y el cabezal de salida) $15\text{--}40\times$ más rápido que los embeddings. Con Adam, los tamaños de paso de los ocho grupos de parámetros se concentran en un intervalo estrecho, con un cociente de aproximadamente $2\times$ entre los extremos ($0.1\eta\text{--}0.3\eta$ antes de dividir por la tasa de aprendizaje, cerca de lo que predice el cociente para ruido puro, $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$).

<!--en:9fc21fb7-->
En `TinyLM`, las escalas de los gradientes se sitúan aproximadamente en el intervalo $10^{-4}\text{--}10^{-2}$ y la media móvil exponencial de Adam incluye el factor $(1-\beta_1) = 0.1$. Por eso, con $\eta \sim 3 \times 10^{-3}$, Adam actualiza los parámetros con pasos de magnitud comparable a los del SGD con momentum de $0.9$ y $\eta \sim 0.3$. Para comparar los dos optimizadores con las mismas $3$ semillas (en inglés, seed), primero definimos las clausuras (en inglés, closure) `make_lm`, `make_sgd` y `make_adam`, que crean el modelo y los optimizadores:

<!--en:b105798f-->
Para cada semilla, partimos de los mismos pesos iniciales en todos los ensayos. En el barrido de tasas de aprendizaje, probamos el SGD con momentum para $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ y Adam para $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$:

<!--en:60a250e9-->
Identificamos la mejor tasa de aprendizaje de cada optimizador con `best_rate` y comparamos los intervalos de tasas de aprendizaje utilizables. Cada intervalo abarca las tasas cuya pérdida media final queda como máximo $0.15$ nats por encima de la óptima. Con la mejor tasa de cada optimizador, comparamos los pasos necesarios para alcanzar $1.8$ nats, el mayor pico de pérdida en un solo paso y las curvas de pérdida suavizadas:

<!--en:7102bfae-->
En `TinyLM`, Adam alcanza la pérdida objetivo de $1.8$ nats en casi la mitad de los pasos que necesita el SGD con momentum ($650\text{--}800$ frente a $1{,}100\text{--}1{,}500$) y termina con una pérdida menor. En el intervalo de tasas de aprendizaje utilizables, la más alta es $10\times$ la más baja (de $10^{-3}$ a $10^{-2}$). La pérdida sigue siendo finita incluso con $\eta = 3 \times 10^{-2}$ porque la normalización mantiene la longitud típica de las actualizaciones por coordenada en el orden de $\eta$. La mejor tasa del SGD, $\eta = 0.3$, queda justo un punto de la cuadrícula por debajo de la primera tasa con la que se observa divergencia. Los mayores aumentos de la pérdida en un solo paso son varias veces los de Adam. Con $\eta = 0.5$, la pérdida diverge a `inf` en la mayoría de las ejecuciones. En Transformers más grandes con vocabularios de subpalabras, esta diferencia se amplía aún más por la heterogeneidad de la hessiana entre bloques :cite:`Zhang.Chen.Ding.ea.2024` y por la distribución de cola pesada de las frecuencias de los tokens :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`.

<!--en:333a8557-->
En la ejecución del SGD con una de las semillas, un solo pico retrasa tanto el avance que la pérdida nunca alcanza $1.8$.

<!--en:f11b62d5-->
### Papel de $\epsilon$ y límites de la estimación del segundo momento

<!--en:6dbe2a5b-->
En la :eqref:`eq_adam-update`, $\epsilon$ limita la tasa de aprendizaje efectiva de cada coordenada a un máximo de $\eta / \epsilon$. En el límite $\epsilon \gg \sqrt{\hat{v}_{t,i}}$, una vez que la corrección de sesgo del primer momento es despreciable, Adam se reduce a SGD con momentum y tamaño de paso $(1-\beta_1)\eta/\epsilon$. Si $\beta_2$ es demasiado pequeño, una estimación del segundo momento con memoria corta hace que los gradientes pequeños y frecuentes puedan producir pasos mayores que los gradientes grandes y ocasionales de signo opuesto. :citet:`Reddi.Kale.Kumar.2019` aprovecharon este fenómeno para construir un contraejemplo sintético con funciones convexas cuyos gradientes siguen el patrón periódico ($+4, -1, -1$). En este caso, Adam no converge con $\beta_2$ pequeño (véanse la :numref:`subsec_mdl-adam-counterexample` y el ejercicio :exref:`ex_adam-two-repairs-variance-estimate`). En la práctica, mantener $\beta_2 \in [0.95, 0.999]$ ayuda a evitar este problema. AMSGrad aplica otra solución: conserva en cada coordenada el mayor valor observado hasta entonces para la estimación del segundo momento.

<!--en:faf73fbb-->
## Decaimiento desacoplado de pesos (AdamW)

<!--en:7b574ad8-->
### Regularización $\ell_2$ acoplada frente al decaimiento desacoplado de pesos

<!--en:6529a6bf-->
Con el SGD sin momentum (véase la :numref:`sec_weight_decay`), añadir una penalización $\ell_2$ de valor $\frac{\lambda}{2}\|\mathbf{x}\|^2$ a la función objetivo equivale a sumar $\lambda\mathbf{x}_t$ al gradiente. En cada actualización, esto equivale a multiplicar los pesos por $(1 - \eta\lambda)$ y restar el paso calculado con el gradiente sin penalizar en los pesos originales:

<!--en:52fe8f24-->
Sin embargo, cuando usamos el gradiente penalizado $\mathbf{g}_t + \lambda\mathbf{x}_t$ con Adam, el optimizador divide el término de penalización por el precondicionador de cada coordenada, $\sqrt{\hat{v}_{t,i}} + \epsilon$:

<!--en:35729dec-->
Con la regularización $\ell_2$ acoplada, el decaimiento en las coordenadas donde el gradiente de la pérdida es pequeño puede ser hasta $10^3\times$ más intenso que en aquellas donde es grande. Si el término $\lambda|x_{t,i}|$ domina la componente del gradiente de la pérdida, Adam normaliza la penalización por su propia magnitud y acerca el peso a cero a razón de $\eta$ por paso hasta que $\lambda|x| \sim |g_{\text{loss}}|$.

<!--en:0d7dd9bb-->
:citet:`Loshchilov.Hutter.2019` introdujeron **AdamW**, que desacopla el decaimiento de pesos del paso adaptativo de gradiente:

<!--en:3744beaf-->
donde $\hat{\mathbf{m}}_t$ y $\hat{\mathbf{v}}_t$ se calculan solo a partir del gradiente de la pérdida en los datos, $\mathbf{g}_t$.

<!--en:1d103323-->
Para comparar en `TinyLM` las configuraciones sin decaimiento, con penalización acoplada (`Adam + l2`) y con decaimiento desacoplado (`AdamW`), primero definimos `matrix_rms`. Esta función calcula la media cuadrática de los elementos de las matrices de pesos 2D, con excepción de las tablas de embeddings. También definimos `train_tracked`, que registra la pérdida de cada paso y mide la media cuadrática de esos elementos al inicio y cada $250$ pasos:

<!--en:7b802673-->
Al ejecutar las tres configuraciones durante $1{,}000$ pasos con $\eta = 3 \times 10^{-3}$ y $\lambda = 0.1$ a partir de la misma semilla, observamos una marcada diferencia entre la penalización $\ell_2$ acoplada y el decaimiento desacoplado de pesos:

<!--en:8f23c06c-->
Con la penalización acoplada, `Adam + l2` con $\lambda = 0.1$ reduce la media cuadrática de los pesos de las capas ocultas de $0.045$ a $< 0.003$. Las representaciones internas de la red se deterioran y la pérdida se estanca en la entropía de la distribución de unigramas de bytes ($\sim 3.2$ nats por byte). Con el decaimiento desacoplado de `AdamW`, el entrenamiento progresa a la par que el del modelo de referencia sin regularización y el crecimiento de los pesos se mantiene acotado.

<!--en:c41f0208-->
### Escala temporal del decaimiento de pesos y norma de equilibrio

<!--en:3d808424-->
Escribimos $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ para representar la dirección de actualización normalizada de Adam. Al desarrollar la recurrencia de la :eqref:`eq_adamw` a lo largo de $t$ pasos, obtenemos

<!--en:b2eb197f-->
Así, los parámetros $\mathbf{x}_t$ de AdamW combinan la contribución de los pesos iniciales y una suma de las actualizaciones anteriores con ponderación exponencial. El factor de decaimiento es $1 - \eta\lambda \approx e^{-\eta\lambda}$. La **escala temporal del decaimiento de pesos** es de

<!--en:b9b66ece-->
pasos :cite:`Wang.Aitchison.2025`. Con $\eta = 3 \times 10^{-3}$ y $\lambda = 0.1$, la escala temporal del decaimiento de pesos es de $\tau = 1 / 0.0003 \approx 3{,}333$ pasos. En una ejecución de $T$ pasos, el decaimiento de pesos actúa durante un intervalo equivalente a $T / \tau = T\eta\lambda$ veces esa escala temporal.

<!--en:6c1dcbd9-->
En ejecuciones de más de $\tau = 1/(\eta\lambda)$ pasos, se atenúa la contribución de los pesos iniciales y la media cuadrática de cada coordenada $x_{t,i}$ se aproxima a su **norma de equilibrio**. En ese equilibrio estocástico, la contracción por paso $\eta\lambda x_{t,i}$ compensa el aporte de las actualizaciones normalizadas $-\eta n_{t,i}$. La media de los cuadrados de $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$ es aproximadamente uno, $\sigma^2 \approx 1$. Aplicamos la misma recurrencia de la varianza que para la bola de ruido del SGD (véase la :numref:`sec_sgd`), con $\lambda_{\text{decay}}$ en lugar de la curvatura:

<!--en:fc419ecd-->
Al estabilizar la media cuadrática de los pesos en $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$, se estabiliza la **tasa relativa de actualización angular** de las matrices de pesos normalizadas en $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$ (*equilibrio rotacional*, :citet:`Kosson.Messmer.Jaggi.2024`). Así se evita el crecimiento sin control, proporcional a $\sqrt{t}$, que experimentan los pesos sin regularización al seguir un paseo aleatorio. De otro modo, ese crecimiento haría que el tamaño efectivo del paso angular disminuyera como $1/\sqrt{t}$ durante las ejecuciones largas de preentrenamiento :cite:`DAngelo.Andriushchenko.Varre.ea.2024`. Al explorar distintos valores de $\eta$, mantener fija la contracción por paso $s = \eta\lambda$ (y, por tanto, la escala temporal $\tau = 1/s$) desacopla la búsqueda de la tasa de aprendizaje de la escala temporal del decaimiento de pesos :cite:`Loshchilov.Hutter.2019,Wang.Aitchison.2025,Bergsma.Dey.Gosal.ea.2025b`.

<!--en:04ee3719-->
### Parámetros exentos del decaimiento de pesos y memoria del estado del optimizador

<!--en:6842756a-->
Las configuraciones habituales de entrenamiento de Transformers aplican el decaimiento desacoplado de pesos a las matrices de pesos y excluyen los sesgos y los parámetros de normalización. OLMo 2 excluye también las tablas de embeddings, y aquí seguimos ese criterio. Así, aplicamos el decaimiento **solo a las matrices 2D de proyección interna** (el $90\%$ de los parámetros de `TinyLM`). Quedan exentos dos grupos de parámetros ($\lambda = 0$):

<!--en:834db49d-->
1. **Sesgos 1D y vectores de ganancia y desplazamiento de LayerNorm y RMSNorm:** Los factores de escala de la normalización se inicializan cerca de $1$ y controlan directamente la varianza de las características. Si el decaimiento acerca esos factores a cero, distorsiona las activaciones de las capas en vez de regular la velocidad de actualización angular.

<!--en:9fba5b40-->
2. **Tablas de embeddings de tokens y de posiciones (la excepción de OLMo 2):** Cada fila de la tabla de embeddings de tokens recibe gradientes solo cuando su token aparece en un minilote. En cambio, el decaimiento desacoplado contrae todas las filas en cada paso. Esto hace que las representaciones de los tokens raros colapsen y que aumenten los gradientes en las capas LayerNorm posteriores :cite:`OLMo.2025`.

<!--en:ef05da27-->
### Memoria del estado del optimizador

<!--en:22924577-->
Por último, mantener los dos búferes $(\mathbf{m}_t, \mathbf{v}_t)$ por parámetro duplica la huella de memoria estática de los parámetros y sus gradientes. En punto flotante de 32 bits ($4$ bytes por escalar), cada parámetro entrenable requiere **$16$ bytes** de memoria del dispositivo. Se destinan $4$ bytes al parámetro $\mathbf{x}$, $4$ bytes al gradiente $\mathbf{g}$ y $8$ bytes al estado de AdamW $(\mathbf{m}, \mathbf{v})$ (:numref:`sec_memory_precision`). En un modelo con $10^9$ parámetros, solo el estado del optimizador ocupa $8\text{ GB}$ antes de almacenar las activaciones. Congelar parámetros, es decir, excluirlos del optimizador, elimina ese costo para dichos parámetros. Cuantizar o factorizar $(\mathbf{m}, \mathbf{v})$ reduce directamente el costo adicional de $8$ bytes por parámetro.

<!--en:d7363093-->
AdamW normaliza los elementos de la actualización por separado. Cada matriz de pesos 2D actúa como un operador lineal sobre los vectores de activación. En la :numref:`sec_muon` examinaremos si podemos mejorar los resultados al normalizar en conjunto la actualización de cada matriz, tratándola como un operador lineal.

<!--en:30ac03ff-->
## Resumen

<!--en:45a7a112-->
**AdaGrad** divide el paso de cada coordenada por la raíz cuadrada de la suma acumulada de los cuadrados de sus gradientes. **RMSProp** sustituye esa suma sin cota superior por una media móvil exponencial $\mathbf{v}_t$ que da cada vez menos peso a los cuadrados de los gradientes antiguos. **Adam** añade el momentum del primer momento $\mathbf{m}_t$ y las correcciones de sesgo $1 - \beta_1^t$ y $1 - \beta_2^t$. Al dividir $\hat{\mathbf{m}}_t$ por $\sqrt{\hat{\mathbf{v}}_t}$, Adam es invariante ante un cambio de escala diagonal del gradiente. Así, $\eta$ determina directamente la longitud del paso por coordenada en el espacio de parámetros. Las actualizaciones pasan a tener magnitudes similares en los distintos grupos de parámetros de un Transformer, aunque las magnitudes de sus gradientes sin normalizar difieran por un factor de $15\text{--}40\times$. **AdamW** desacopla el decaimiento de pesos del precondicionador adaptativo mediante la actualización $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$. Así se obtiene una escala temporal del decaimiento de pesos uniforme, $\tau = 1/(\eta\lambda)$. En equilibrio, la media cuadrática de los pesos es proporcional a $\sqrt{\eta/(2\lambda)}$ y el paso angular relativo se mantiene estable y es proporcional a $\sqrt{2\eta\lambda}$. Las configuraciones habituales aplican el decaimiento solo a las matrices de pesos 2D. Quedan exentos los sesgos 1D y los parámetros de normalización, además de las tablas de embeddings si se sigue el criterio de OLMo 2. Los búferes $(\mathbf{m}_t, \mathbf{v}_t)$ ocupan $8$ de los $16$ bytes que requiere cada parámetro entrenable en `float32`.

<!--en:2294243a-->
## Ejercicios

<!--en:8a807910-->
1. [code] **Rotación de coordenadas frente a invariancia ante un cambio de escala diagonal.**
    1. Verifique con `adam_2d` en `d2l.f_valley` que la trayectoria de Adam es aproximadamente invariante al multiplicar la función objetivo por $c > 0$ (para $c \gg \epsilon$) y al cambiar $\lambda_2$ de $4$ a $400$.
    1. Gire el valle $45^\circ$ mediante la función $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$. Ejecute `adagrad_2d`, `rmsprop_2d` y `adam_2d` con $\eta = 0.4$ durante $2{,}000$ pasos tanto en el valle original como en el girado (también con $\lambda_2 = 400$). Explique por qué reaparece el mal condicionamiento con los precondicionadores diagonales cuando la base de vectores propios deja de estar alineada con los ejes de coordenadas.
   :exlabel:`ex_adam-rotation`

<!--en:5dab189c-->
1. [code] **Ciclos límite con tasa de aprendizaje constante y AMSGrad.** ●
    1. Demuestre que, si con Adam una coordenada oscila en régimen estacionario según $x_t = (-1)^t a$ para la función $f(x) = \frac{\lambda}{2}x^2$, la amplitud es $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$ e independiente de $\lambda$ cuando se desprecia épsilon.
    1. Ejecute `adam_2d` en `f_valley` durante $20{,}000$ pasos. Explique por qué el iterado se acerca a menos de $10^{-40}$ del origen mientras $\hat{v}_t$ conserva la influencia de los gradientes iniciales. Explique también por qué el iterado se aleja bruscamente cuando $\hat{v}_t$ cae por debajo del umbral de estabilidad del momentum. Verifique que sustituir $\hat{v}_t$ por $\max_{s \le t} \hat{v}_s$ (AMSGrad) evita ese salto.
   :exlabel:`ex_adam-constant-rate`

<!--en:661a48c7-->
1. [extended] **Tokens frecuentes y raros y tasas de aprendizaje por grupo.**
    1. Siga el método de :citet:`Kunstner.Yadav.Milligan.ea.2024` y clasifique los $256$ valores de byte de `WikiText103` en tokens frecuentes ($\ge 0.1\%$) y raros ($< 0.1\%$). Compare la pérdida de validación de cada grupo con el SGD con momentum tras ajustar sus hiperparámetros, con Adam y con el descenso por el signo del gradiente con momentum ($\eta\,\operatorname{sign}(\mathbf{m}_t)$).
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. Asigne una tasa de aprendizaje independiente a cada uno de los tres grupos de parámetros de `TinyLM` (embeddings, matrices 2D y vectores 1D) al usar el SGD con momentum. Mida cuánto reduce la diferencia entre el SGD y Adam el cambio de escala por grupo en comparación con el cambio de escala por coordenada.
       :exlabel:`ex_adam-per-group-learning-rates`

<!--en:0765ea34-->
1. [code] **Gradientes periódicos adversarios y correcciones de la estimación del segundo momento.** Considere la sucesión de período 3 definida por $f_t(x) = 4x$ cuando $t \equiv 1 \pmod 3$ y por $f_t(x) = -x$ en los demás pasos, con dominio $x \in [-1, 1]$ :cite:`Reddi.Kale.Kumar.2019`. Ejecute Adam con $\beta_1 = 0, \beta_2 = 1/17, \eta_t = 0.5/\sqrt{t}$ y compárelo con AMSGrad y Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018`.
   :exlabel:`ex_adam-two-repairs-variance-estimate`

<!--en:dc804bc8-->
1. **Dos límites de AdamW y equilibrio rotacional.**
   :exlabel:`ex_adamw-two-limits`
    1. Para $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$, deduzca el equilibrio determinista $|x_\infty| = 1/\lambda$ cuando $n_t = -1$ es constante. Deduzca el equilibrio con ruido de media cero $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$ cuando los valores de $n_t$ son independientes e idénticamente distribuidos con $\mathbb{E}[n_t]=0, \mathbb{E}[n_t^2]=1$. Deduzca también el equilibrio mixto $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$ cuando $n_t = \bar{n} + \xi_t$.
    1. Simule $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$ en $\mathbb{R}^{1000}$ con $\mathbf{u}_t \perp \mathbf{x}_t$ :cite:`Kosson.Messmer.Jaggi.2024`. Verifique que la media cuadrática de los pesos en equilibrio coincide con $\sqrt{\eta/(2\lambda)}$ y que el ángulo de rotación por paso coincide con $\sqrt{2\eta\lambda}$.

<!--en:6ca9574e-->
1. [code] **Búsqueda conjunta de $(\eta, \lambda)$ y grupos de parámetros exentos del decaimiento.** ●
    1. Entrene `TinyLM` con $8{,}000$ ventanas superpuestas de `d2l.TimeMachine` durante $800$ pasos para cada combinación de una cuadrícula de valores de $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ y $\lambda$. Compare la parametrización mediante $\lambda$ con la parametrización mediante la contracción por paso $s = \eta\lambda$.
       :exlabel:`ex_adamw-joint-search`
    1. Compare la perplejidad de validación en `WikiText103` con $\lambda \in \{0.5, 1.0\}$ al aplicar el decaimiento a todos los parámetros y al aplicarlo solo a las matrices de pesos 2D (véase la :numref:`subsec_adamw-what-not-to-decay`). Determine si la mayor parte de la mejora se debe a la exclusión de los embeddings o a la de los vectores 1D.
       :exlabel:`ex_adamw-exemptions`

<!--en:0b71c54f-->
[Discusiones](https://d2l.discourse.group/t/1078)

<!--en:d5ba59f0-->
[Discusiones](https://d2l.discourse.group/t/1079)

<!--en:2ecbc1b4-->
Métodos con tasa de aprendizaje adaptativa: AdaGrad, RMSProp, Adam y AdamW<br>**cambio de escala por coordenada mediante la media cuadrática (RMS) · corrección de sesgo · invariancia de la longitud de paso · decaimiento desacoplado de pesos · escala temporal y norma de equilibrio**

<!--en:97a0d94f-->
::: {.slide title="Por qué los Transformers necesitan tasas de aprendizaje por coordenada"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:08656d77-->
- **Diferencias de hasta 40× entre los gradientes de distintas capas:** En un Transformer, las magnitudes de los gradientes sin normalizar difieren por un factor de $15\text{--}40\times$ entre los embeddings de tokens, las proyecciones de atención, las capas de los MLP y los parámetros de LayerNorm. Con cualquier tamaño de paso escalar del SGD, los embeddings reciben actualizaciones demasiado pequeñas.

<!--en:93b5e1ac-->
- **Precondicionamiento adaptativo mediante RMS:** Dividir la actualización de cada coordenada por la estimación histórica de la media cuadrática de su gradiente hace que $\eta$ **determine directamente la longitud del paso por coordenada en el espacio de parámetros** ($\eta^\star \approx 3 \times 10^{-3}$ frente a $0.5$ para el SGD) y exige **desacoplar el decaimiento de pesos** (AdamW).

<!--en:3b357688-->
::: {.slide title="AdaGrad: precondicionamiento mediante la suma acumulada de los cuadrados de los gradientes"}

<!--en:a292733c-->
[Cambio de escala por coordenada]{.kicker}

<!--en:b6dc4e9f-->
**AdaGrad** (Duchi et al., 2011) acumula los cuadrados de los gradientes elemento a elemento según $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$, a partir de $\mathbf{s}_0 = \mathbf{0}$. Divide el paso de cada coordenada por el elemento correspondiente de $\sqrt{\mathbf{s}_t + \epsilon}$:

<!--en:765af9e7-->
- **Características poco frecuentes y frecuentes:** Las coordenadas que se actualizan con poca frecuencia (p. ej., las de los embeddings de tokens poco frecuentes) mantienen un denominador $\sqrt{s_{t,i}}$ pequeño. Cada vez que aparece la característica correspondiente, el paso conserva su magnitud.

<!--en:78de294a-->
- **Precondicionamiento automático con ejes alineados:** Como $|g_i| = \lambda_i |x_i|$ es proporcional a la curvatura, dividir por $\sqrt{s_{t,i}}$ compensa la diferencia de curvatura correspondiente a $\kappa = 20$ entre las direcciones $x_1$ y $x_2$ del valle.

<!--en:876d2768-->
::: {.slide title="RMSProp: medias móviles exponenciales de los cuadrados de los gradientes"}

<!--en:dd0f2e3d-->
[Olvido de los gradientes antiguos]{.kicker}

<!--en:0e4e33d1-->
- **Por qué AdaGrad se estanca en redes profundas:** La suma $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ crece de forma monótona y sin cota superior ($\mathbf{s}_t \propto t$). Por eso, el tamaño de paso efectivo de AdaGrad decrece como $O(t^{-1/2})$ y el aprendizaje se detiene antes de tiempo.

<!--en:147142ef-->
- **RMSProp** (Tieleman y Hinton, 2012) sustituye la suma acumulada por una media móvil exponencial (EMA) con una ventana de memoria de $\tau_2 = \frac{1}{1-\beta_2}$ pasos:
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$

<!--en:b6acf52a-->
- Al dar cada vez menos peso a los gradientes antiguos ($\beta_2 = 0.9 \implies 10$ pasos de memoria), RMSProp mantiene un tamaño de paso que no tiende a cero y se acerca con rapidez al mínimo del valle con $\eta = 0.4$.

<!--en:06425692-->
::: {.slide title="Dos consecuencias de la normalización RMS sin corrección de sesgo"}

<!--en:e6a92478-->
[Saltos iniciales y oscilación en la fase final]{.kicker}

<!--en:88ac056d-->
- **1. Amplificación del paso por la inicialización en cero:** Se parte de $\mathbf{v}_0 = \mathbf{0}$. En el paso 1 se obtiene $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$. Si se desprecia el término de estabilización, el salto excesivo tiene magnitud $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$ ($3.16\,\eta$ con $\beta_2=0.9$ y **$31.6\,\eta$** con $\beta_2=0.999$).

<!--en:cca5b714-->
- **2. Pasos que no se acortan cerca del mínimo:** Si $|g_t|$ se mantiene casi constante cerca de un mínimo, $\sqrt{v_t} \approx |g_t|$. Si se desprecia el término de estabilización, la actualización se aproxima a $-\eta\,\operatorname{sign}(g_t)$, de longitud fija $\eta$. En la oscilación simétrica, la coordenada se mueve dentro de un margen de $\pm\eta/2$ hasta que $\eta_t \to 0$ (§{sec_scheduler}).

<!--en:24d3e5ec-->
::: {.slide title="Adam: primer y segundo momento con corrección de sesgo"}

<!--en:f96f640d-->
[Estimación adaptativa de momentos]{.kicker}

<!--en:c1f6dae8-->
- **Dos medias móviles ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$):**
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$

<!--en:4943e33f-->
- **Actualización con corrección de sesgo:**
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$

<!--en:229f5793-->
- Al dividir por $1 - \beta^t$, se normalizan los pesos de la progresión geométrica en cada paso $t \ge 1$ (valores predeterminados: $\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$).

<!--en:d42b4cf0-->
::: {.slide title="Invariancia de escala: η determina directamente la longitud del paso por coordenada"}

<!--en:ec0cc5fe-->
[Geometría de Adam]{.kicker}

<!--en:5d1ad436-->
- **Magnitud del paso 1 cuando se desprecia épsilon:** En $t = 1$ se cumple que $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ y $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$. Si $\sqrt{\hat{v}_{1,i}} \gg \epsilon$, se puede despreciar épsilon y se obtiene
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  Cada coordenada se desplaza **$\pm\eta$** en el paso 1 (una diagonal de $45^\circ$ en el valle).

<!--en:e58d319f-->
- **Invariancia ante un cambio de escala diagonal:** Al multiplicar la pérdida o la componente del gradiente de la coordenada $i$ por $c > 0$, se obtiene $g_{t,i} \to c\,g_{t,i}$, $\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$ y $\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$. Si el término de estabilización es despreciable, el factor $c$ se cancela en el cociente que determina el paso.

<!--en:1dadfca4-->
- **Longitudes características del paso:** Si el gradiente mantiene el signo y una magnitud aproximadamente constante, la longitud del paso es $\approx \eta$. En el modelo de ruido de media cero, la media cuadrática de la longitud del paso es $\approx \eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$.

<!--en:f8055ce6-->
::: {.slide title="Implementación de Adam desde cero"}

<!--en:a4fbb6b9-->
[Implementación en código]{.kicker}

<!--en:ff77a51e-->
Para cada tensor de parámetros entrenables se mantienen un contador de pasos $t$ y dos búferes $(\mathbf{m}, \mathbf{v})$ con la misma forma que el tensor:

<!--en:645d6589-->
::: {.slide title="Cociente entre máximo y mínimo: 40× en los gradientes frente a 2× en los pasos de Adam"}

<!--en:b4ea92bb-->
[Escalas del gradiente en TinyLM]{.kicker}

<!--en:d0ff0f1d-->
- La media cuadrática del gradiente en $10$ minilotes para cada uno de los $8$ grupos funcionales de parámetros de `TinyLM` muestra por qué el SGD tiene dificultades con una sola tasa de aprendizaje escalar:
  - **En el paso 0:** La media cuadrática del gradiente sin normalizar varía entre grupos por un **factor de $40\times$** (de $2 \times 10^{-4}$ en `token_emb` a $7 \times 10^{-3}$ en `biases`).
  - **En el paso 500:** La media cuadrática del gradiente aún varía por un **factor de $15\times$**.

<!--en:7d8bb88a-->
- **Cómo reduce Adam las diferencias:** Al dividir por $\sqrt{\hat{\mathbf{v}}_t}$, el paso normalizado $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ varía entre los $8$ grupos por un **factor de apenas $2\times$ ($0.12\text{--}0.28\,\eta$ antes de dividir por la tasa de aprendizaje)**.

<!--en:500c43fe-->
::: {.slide title="Barrido de valores de la tasa de aprendizaje: Adam frente a SGD con momentum" layout="tall-output"}

<!--en:529d752a-->
[Comparación en una cuadrícula de tasas con 3 semillas]{.kicker}

<!--en:2cf95604-->
- Se evalúan el SGD con momentum ($\beta = 0.9$) para $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ y Adam para $\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$ con $3$ semillas ($2{,}000$ pasos en `TinyLM`):
  - **Diferencia de 100× en la tasa nominal:** La mejor tasa para el SGD es $\eta = 0.3$ y para Adam es $\eta = 3 \times 10^{-3}$ ($\approx 0.1 \times \frac{0.3}{\text{scale}}$).
  - **Deterioro gradual con tasas altas:** Con el SGD, la pérdida diverge a `inf` en la mayoría de las ejecuciones cuando $\eta = 0.5$ (menos de $2\times$ la tasa óptima). Con Adam, la pérdida sigue siendo finita incluso cuando $\eta = 3 \times 10^{-2}$ ($10\times$ la tasa óptima), porque la longitud típica del paso por coordenada es del orden de $\eta$.

<!--en:4c7a976b-->
::: {.slide title="Adam alcanza la pérdida objetivo en la mitad de los pasos que necesita el SGD"}

<!--en:511a36d4-->
[Velocidad, intervalo de tasas y estabilidad]{.kicker}

<!--en:9a0443fd-->
- Al comparar las $3$ ejecuciones con la mejor tasa de aprendizaje de cada optimizador, se observan tres ventajas decisivas de Adam en `TinyLM`:
  1. **Velocidad de convergencia:** Adam alcanza $1.8$ nats en **$650\text{--}775$ pasos**, frente a $1{,}125\text{--}1{,}550+$ pasos para el SGD con momentum.
  2. **Intervalo de tasas de aprendizaje utilizables (hasta $+0.15$ nats por encima de la pérdida óptima):** La tasa más alta es **$10\times$ la más baja** (de $10^{-3}$ a $10^{-2}$). Para el SGD sirven uno o dos puntos de la cuadrícula (de $0.1$ a $0.3$).
  3. **Resistencia a los picos de pérdida:** El mayor aumento de la pérdida en un solo paso ronda los $0.2$ nats en cada ejecución con Adam. Con el SGD, los máximos por ejecución se sitúan entre $1\text{--}1.7$ nats.

<!--en:9003682e-->
::: {.slide title="Descenso por el signo del gradiente, papel de ε y problemas con valores pequeños de β₂"}

<!--en:6b3e6a18-->
[Funcionamiento y casos límite]{.kicker}

<!--en:2bef4448-->
- **Descenso por el signo del gradiente con suavizado:** Con $\beta_1 = \beta_2 = 0, \epsilon = 0$, el paso en las coordenadas con gradiente distinto de cero viene dado por $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$. Al añadir momentum, el descenso por el signo del gradiente reproduce la ventaja de Adam sobre el SGD en los Transformers (Kunstner et al., 2023).

<!--en:2a04100f-->
- **Límite superior de la tasa de aprendizaje impuesto por $\epsilon$:** Se cumple $\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$. Si $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ y la corrección de sesgo del primer momento es despreciable, Adam se reduce al SGD con momentum y tasa de aprendizaje $(1-\beta_1)\eta/\epsilon$.

<!--en:99be6189-->
- **Por qué $\beta_2$ no debe ser demasiado pequeño (Reddi et al., 2018):** Si $\beta_2$ es demasiado pequeño, el estimador tiene poca memoria. Cada gradiente grande y poco frecuente eleva $\sqrt{v_t}$ y limita su propio paso. Los gradientes pequeños de signo opuesto pueden dar pasos más largos. En la práctica, mantener $\beta_2 \in [0.95, 0.999]$ ayuda a evitar este problema.

<!--en:7907a72e-->
::: {.slide title="Por qué la regularización ℓ₂ estándar produce un decaimiento desigual con Adam"}

<!--en:03107fc6-->
[Decaimiento de pesos acoplado frente a desacoplado]{.kicker}

<!--en:c893ee44-->
- **Penalización $\ell_2$ acoplada en Adam ($\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$):** Si se fija el precondicionador y se omite el efecto del momentum, la contribución de la penalización al paso por coordenada es
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$

<!--en:fa580a0d-->
- **Comportamiento patológico:** Si el gradiente de la pérdida es pequeño, la tasa de decaimiento del peso puede llegar a ser $10^3\times$ la de los pesos activos. Cuando domina la penalización, su propia magnitud puede dominar también la escala del denominador. El peso se acerca entonces a cero ($x_{t,i} \to 0$) a razón de aproximadamente $\eta$ por paso.

<!--en:6271520a-->
::: {.slide title="AdamW: desacoplamiento del decaimiento de pesos respecto al precondicionador"}

<!--en:f660ab7a-->
[Loshchilov y Hutter (2019)]{.kicker}

<!--en:9cc0fb60-->
**AdamW** calcula $\hat{\mathbf{m}}_t$ y $\hat{\mathbf{v}}_t$ solo a partir del gradiente de la pérdida en los datos $\mathbf{g}_t$ y aplica directamente a los pesos una contracción multiplicativa uniforme de factor $(1 - \eta\lambda)$:

<!--en:cc222010-->
::: {.slide title="Colapso de las matrices de pesos con regularización ℓ₂ acoplada y entrenamiento estable con AdamW"}

<!--en:009ce442-->
[Comparación tras 1000 pasos con λ = 0.1]{.kicker}

<!--en:7dc766a7-->
- Se entrena `TinyLM` durante $1{,}000$ pasos con $\eta = 3 \times 10^{-3}$ a partir de los mismos pesos iniciales. Se usa $\lambda = 0.1$ en las configuraciones con decaimiento (media cuadrática inicial de las matrices $= 0.0447$):
  - **Sin decaimiento ($\lambda = 0$):** Pérdida final de **$\approx 1.74$ nats**. La media cuadrática sube a $0.108\text{--}0.110$.
  - **`AdamW` con decaimiento desacoplado ($\lambda = 0.1$):** Pérdida final de **$1.72\text{--}1.74$ nats**. La media cuadrática queda en $0.097\text{--}0.100$.
  - **`Adam + ℓ2` con penalización acoplada ($\lambda = 0.1$):** La media cuadrática se reduce $16\times$, hasta **$0.0027\text{--}0.0028$**. Se pierden las representaciones internas y la pérdida se estanca en **$3.15\text{--}3.16$ nats** (la entropía de la distribución de unigramas de bytes es de $3.18$).

<!--en:0c147f33-->
::: {.slide title="Desarrollo de la recurrencia de AdamW: escala temporal del decaimiento de pesos τ = 1/(ηλ)"}

<!--en:fee52234-->
[Los pesos como media móvil exponencial de las actualizaciones]{.kicker}

<!--en:868cda0b-->
- **Suma con ponderación exponencial de las actualizaciones normalizadas $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ (Wang y Aitchison, 2025):**
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$

<!--en:6e56b88b-->
- **Escala temporal del decaimiento de pesos:** $\tau = \frac{1}{\eta\lambda}$ pasos ($3{,}333$ pasos con $\eta = 3 \times 10^{-3}, \lambda = 0.1$).

<!--en:57162f92-->
- **Desacoplamiento de los hiperparámetros:** Al variar $\eta$, mantener fija la contracción por paso $s = \eta\lambda = 1/\tau$ ($\lambda = s/\eta$).

<!--en:97489e78-->
::: {.slide title="Norma de equilibrio de los pesos y equilibrio rotacional"}

<!--en:0c89e46d-->
[Dinámica de los pesos en régimen estacionario]{.kicker}

<!--en:05498d7d-->
- **Equilibrio estocástico de la norma ($t \gtrsim 2\tau$):** Al equilibrar el decaimiento representado por $(1-\eta\lambda)x_t$ con los pasos $-\eta n_t$, cuya dirección normalizada tiene media cuadrática unitaria, se obtiene:
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$

<!--en:6f0e8879-->
- **Por qué $\lambda = 0$ ralentiza el aprendizaje angular:** Sin decaimiento de pesos, la media cuadrática de los pesos crece por paseo aleatorio según $\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$. Por eso, en las subcapas con LayerNorm invariantes a la escala, el paso angular relativo disminuye como $1/\sqrt{t}$.

<!--en:1bac190d-->
- **Equilibrio rotacional (Kosson et al., 2024):** Con AdamW, el paso angular relativo $\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ se mantiene constante en todas las capas.

<!--en:b124f4ce-->
::: {.slide title="Parámetros exentos del decaimiento de pesos y memoria del estado del optimizador"}

<!--en:e0039170-->
[Grupos de parámetros y huella de memoria de 16 bytes por parámetro]{.kicker}

<!--en:a1eb5ac6-->
- **Aplicar el decaimiento solo a las matrices 2D de proyección interna ($90\%$ de los parámetros de `TinyLM`):** La primera exención es la habitual y la segunda sigue el criterio de OLMo 2.
  - **Excluir los sesgos 1D y los vectores de ganancia y desplazamiento de LayerNorm ($\lambda = 0$):** Las ganancias de LayerNorm parten de valores cercanos a $1.0$ y controlan directamente la varianza de las características. Aplicarles decaimiento distorsiona las activaciones.
  - **Excluir los embeddings de tokens y de posición ($\lambda = 0$):** Las filas de los tokens raros solo reciben gradientes cuando esos tokens aparecen en la muestra. Aplicar el decaimiento en cada paso hace que estos embeddings tiendan a cero y aumenta los gradientes de las capas LayerNorm posteriores (OLMo 2, 2025).

<!--en:9a600dad-->
- **16 bytes por parámetro en `float32`:** Peso ($4\text{ B}$) $+$ gradiente ($4\text{ B}$) $+$ estado de AdamW $\mathbf{m}, \mathbf{v}$ ($8\text{ B}$) $= 16\text{ B}$ ($8\text{ GB}$ solo para el estado del optimizador en un modelo de mil millones de parámetros, $1\text{B}$).

<!--en:c011b1f1-->
::: {.slide title="Repaso de conceptos: corrección de sesgo, escalas temporales y VRAM"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:4ef5ca81-->
Comprobar lo aprendido con tres cálculos concretos:

<!--en:bf140907-->
1. **Ausencia de corrección de sesgo:** Si se ejecuta Adam con $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ *sin* corrección de sesgo, ¿qué magnitud tiene la actualización del parámetro $|\Delta x_{1,i}|$ en el paso $t = 1$ en comparación con la actualización de Adam con corrección de sesgo?

<!--en:090372a6-->
2. **Invariancia de la escala temporal y del paso relativo:** En una ejecución de AdamW se usan $\eta = 3 \times 10^{-3}$ y $\lambda = 0.5$. Si se reduce la tasa de aprendizaje a la mitad, hasta $\eta = 1.5 \times 10^{-3}$, y se duplica el coeficiente de decaimiento de pesos, hasta $\lambda = 1.0$, ¿cómo cambian la escala temporal del decaimiento de pesos $\tau$, la media cuadrática de los pesos en equilibrio y el paso angular relativo $\eta / \text{RMS}$?

<!--en:14df45e0-->
3. **Cálculo del uso de VRAM:** Se entrena con AdamW un Transformer de $7$ mil millones de parámetros. Los pesos maestros, los gradientes y $(\mathbf{m}, \mathbf{v})$ se mantienen en `float32`. ¿Cuántos gigabytes ocupan estos búferes estáticos antes de almacenar las activaciones?

<!--en:557b98b6-->
**Respuestas:**

<!--en:977d5435-->
1. Si se desprecia épsilon, sin corrección de sesgo se obtiene $|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$** ($3.16\times$ la longitud del paso de Adam con corrección de sesgo, que en ese caso es $\eta = 10^{-3}$).

<!--en:692bef24-->
2. Como el producto $\eta\lambda = 1.5 \times 10^{-3}$ se mantiene constante, tanto la **escala temporal del decaimiento de pesos $\tau = \frac{1}{\eta\lambda} \approx 667$ pasos** como el **paso angular relativo $\sqrt{2\eta\lambda} \approx 0.055$** permanecen **sin cambios**. La norma de equilibrio $\sqrt{\eta/(2\lambda)}$ **se reduce a la mitad**, un cambio que no afecta a las subcapas con LayerNorm invariantes a la escala.

<!--en:a16c6e5f-->
3. Con $16\text{ bytes/parameter}$, los búferes estáticos ocupan $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$**, de los cuales **$56\text{ GB}$ ($50\%$)** corresponden al estado de AdamW $(\mathbf{m}, \mathbf{v})$.

<!--en:08a2fded-->
::: {.slide title="Resumen: métodos adaptativos por coordenada y AdamW"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4d246ed8-->
| Optimizador o concepto | Regla de actualización o invariante | Memoria y escala temporal | Papel en el aprendizaje profundo |

<!--en:4cda9446-->
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | $1$ búfer ($4\text{ B}$ por parámetro). El tamaño de paso decrece como $O(t^{-1/2})$ | Útil en problemas convexos con características dispersas. Se estanca al entrenar redes profundas con objetivos no convexos |

<!--en:94c79ca8-->
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | $1$ búfer. Ventana de $\tau_2 = \frac{1}{1-\beta_2}$ pasos para estimar la escala del gradiente | Pasos adaptativos cuyo tamaño no tiende a cero. Sin momentum ni corrección de sesgo |

<!--en:4d3c4bd8-->
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | $2$ búferes ($8\text{ B}$ por parámetro). Escalas temporales $\tau_1 = 10, \tau_2 = 1{,}000$ | Invariante ante un cambio de escala diagonal. Compensa diferencias de un factor de $40\times$ entre las magnitudes de los gradientes de distintas capas |

<!--en:38b6f7c4-->
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | Escala temporal del decaimiento de pesos $\tau = \frac{1}{\eta\lambda}$ | El decaimiento es independiente del cambio de escala por $\sqrt{\hat{v}_t}$. Se aplica solo a las matrices de pesos 2D |

<!--en:b1d54e68-->
| **Norma de equilibrio** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | Se estabiliza tras $\sim 2\tau = \frac{2}{\eta\lambda}$ pasos | Evita que la magnitud de los pesos crezca como $\sqrt{t}$ y que el paso angular relativo disminuya como $1/\sqrt{t}$ |
