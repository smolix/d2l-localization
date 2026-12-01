<!--en:cadd2e6d-->
# Tamaño del lote

<!--en:2bacf06e-->
En la práctica, solemos elegir el tamaño $b$ del minilote (en inglés, minibatch) para ocupar toda la memoria del acelerador y luego lo mantenemos fijo. Sin embargo, cuando ampliamos el entrenamiento a varias GPU o sopesamos el tiempo transcurrido durante el entrenamiento frente al total de operaciones de punto flotante (FLOPs), surge una pregunta fundamental. Si duplicamos el tamaño $b$ del minilote y, con ello, el cómputo paralelo por paso, ¿alcanzamos la pérdida objetivo con la mitad de los pasos?

<!--en:169b74b1-->
En la :numref:`sec_sgd` vimos que un minilote de $b$ ejemplos reduce a $\operatorname{tr}(\boldsymbol{\Sigma})/b$ la varianza del gradiente debida al muestreo. De aquí se desprenden dos regímenes:

<!--en:62d29a2a-->
1. **Régimen de lotes pequeños (dominado por el ruido):** Cuando el ruido de muestreo supera en magnitud al gradiente exacto, duplicar $b$ reduce a la mitad la varianza del ruido. Así podemos usar una tasa de aprendizaje mayor y reducir a la mitad el número de pasos necesarios $S(b)$. El total de ejemplos procesados $E(b) = b\,S(b)$ se mantiene constante (*escalado lineal perfecto*).

<!--en:1c4d282c-->
2. **Régimen de lotes grandes (dominado por la curvatura):** Cuando $b$ es lo bastante grande, el gradiente de minilote se aproxima al gradiente exacto del lote completo. A partir de ahí, aumentar $b$ ahorra cada vez menos pasos $S(b)$ y hace crecer linealmente el costo en datos y cómputo $E(b)$.

<!--en:754e990d-->
:citet:`McCandlish.Kaplan.Amodei.ea.2018` mostraron que la transición entre ambos regímenes ocurre en el **tamaño crítico del lote** (en inglés, critical batch size) $b_{\text{crit}}$. Podemos predecirlo a partir de la **escala del ruido del gradiente** (en inglés, gradient-noise scale) $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$. En esta sección construimos un estimador con dos tamaños de lote para $b_{\text{noise}}$. Deducimos la frontera de eficiencia entre el número de pasos y el de ejemplos procesados, junto con las reglas de escalado de la tasa de aprendizaje para SGD ($\eta \propto b$) y Adam ($\eta \propto \sqrt{b}$). Ponemos a prueba ambas predicciones en `TinyLM` y `FashionCNN`.

<!--en:0bfe3da5-->
## Escala del ruido del gradiente

<!--en:dd283bf6-->
### Señal, ruido y estimador con dos tamaños de lote

<!--en:a7bb4e29-->
Sea $\nabla f(\mathbf{x})$ el gradiente exacto del conjunto de datos completo y sea $\hat{\mathbf{g}}_b$ el gradiente de minilote que obtenemos al promediar los gradientes de $b$ ejemplos independientes. Denotamos por $\boldsymbol{\Sigma}$ la covarianza del gradiente por ejemplo. Como $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$ y $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$, la esperanza del cuadrado de la norma del gradiente de minilote es la suma de la potencia de la señal $\|\nabla f\|^2$ y la potencia del ruido $\operatorname{tr}(\boldsymbol{\Sigma})/b$:

<!--en:d8fc180b-->
El tamaño del lote para el que se igualan la potencia de la señal y la del ruido se denomina **escala simple del ruido del gradiente** :cite:`McCandlish.Kaplan.Amodei.ea.2018`:

<!--en:c165652c-->
Podemos estimar tanto $\operatorname{tr}\boldsymbol{\Sigma}$ como $\|\nabla f\|^2$ sin recorrer todo el conjunto de datos. Para ello, medimos la media del cuadrado de la norma del gradiente $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ con dos tamaños de lote $b_{\text{s}} < b_{\text{l}}$ y resolvemos el sistema lineal de dos ecuaciones con dos incógnitas que resulta de la :eqref:`eq_sqnorm-bias`:

<!--en:829be3bc-->
Primero cargamos WikiText-103 y Fashion-MNIST en el acelerador y definimos las funciones `sample_fashion(b)` y `sample_lm(b)` para extraer minilotes al azar:

<!--en:395800a5-->
A partir de estas funciones de muestreo, definimos la función auxiliar de entropía cruzada `ce_loss`, la función `grad_sq_norm` y el estimador con dos tamaños de lote `noise_scale`. La segunda calcula el cuadrado de la norma del gradiente respecto a todos los parámetros. Guardamos las tres funciones en `d2l`:

<!--en:4249b65b-->
Evaluamos ahora `noise_scale` en `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$) al inicializar el modelo y de nuevo después de $500$ pasos de Adam ($\eta = 3 \times 10^{-3}$):

<!--en:1fd356fa-->
¿Crece de la misma manera la escala del ruido en una red convolucional que procesa imágenes? Repetimos la medición en `FashionCNN` con los tamaños de lote predeterminados de $b_{\text{s}} = 16$ y $b_{\text{l}} = 2{,}048$ imágenes. Medimos al inicializar el modelo y después de $200$ pasos de Adam ($\eta = 0.004$, la tasa del barrido de valores que aparece más adelante para $b = 256$):

<!--en:9c4ab989-->
Al inicializar `TinyLM`, todas las ventanas requieren el mismo ajuste general de las frecuencias de los unigramas. Por eso, la potencia de la señal $\|\nabla f\|^2$ es alta y $b_{\text{noise}} \approx 2$ secuencias. Al llegar al paso $500$, el modelo ya ha aprendido las estadísticas de frecuencia de los bytes que comparten las ventanas. La potencia de la señal $\|\nabla f\|^2$ disminuye, mientras persiste la varianza entre secuencias $\operatorname{tr}\boldsymbol{\Sigma}$. Por ello, $b_{\text{noise}}$ se multiplica por más de diez y llega a $\sim 50\text{--}150$ secuencias.

<!--en:47ce57dd-->
`FashionCNN` se comporta de otra manera. Sus diez clases están equilibradas, de modo que, antes del entrenamiento, la red no encuentra un ajuste común a todas las imágenes. Por eso, desde el primer paso, la escala del ruido es del orden de $100$ imágenes. A lo largo de los $200$ pasos, la estimación aumenta o disminuye según la ejecución. En ambos casos varía por un factor menor que dos y sigue siendo del orden de $100$ imágenes.

<!--en:5183c8d4-->
## Tamaño del lote, eficiencia por paso y escalado de la tasa de aprendizaje

<!--en:33ca62ec-->
### Tamaño de paso óptimo y frontera de eficiencia

<!--en:c4201e54-->
Tomamos la esperanza en ambos miembros de la cota de descenso para una función suave con constante $L$, $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$. Al sustituir la expresión de la :eqref:`eq_sqnorm-bias`, obtenemos

<!--en:9dfd9547-->
Al minimizar el miembro derecho respecto a $\eta$, obtenemos el tamaño de paso óptimo $\eta_{\text{opt}}(b)$ y la disminución que garantiza la cota para la pérdida esperada en un paso:

<!--en:2485581c-->
*(Si sustituimos la cota escalar de suavidad $L\mathbf{I}$ por la hessiana local $\mathbf{H}$, obtenemos exactamente las mismas expresiones con la escala del ruido ponderada por la curvatura $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ :cite:`McCandlish.Kaplan.Amodei.ea.2018`. La magnitud $b_{\text{noise}}$ de la :eqref:`eq_noise-scale` aproxima esta escala sin necesidad de calcular la hessiana).*

<!--en:b16a653f-->
Con un tamaño del lote de $b$, el avance en cada paso es una fracción $(1 + b_{\text{noise}}/b)^{-1}$ del avance de un paso con el gradiente exacto del lote completo. Por tanto, para alcanzar una pérdida objetivo que requiere $S_{\min}$ pasos con el lote completo, necesitamos $S(b)$ pasos y un total de $E(b) = b\,S(b)$ ejemplos de entrenamiento:

<!--en:9f953a45-->
donde $E_{\min} = b_{\text{noise}} S_{\min}$ es el presupuesto mínimo de datos, medido en ejemplos procesados. Se alcanza en el límite de lotes pequeños $b \ll b_{\text{noise}}$. En el **tamaño crítico del lote** $b_{\text{crit}} = b_{\text{noise}}$, tanto el número de pasos como el de ejemplos equivalen al doble de su mínimo teórico ($S = 2S_{\min}, E = 2E_{\min}$). Este punto marca el codo de la frontera de Pareto $((E/E_{\min} - 1)(S/S_{\min} - 1) = 1$).

<!--en:f2fe8d67-->
### Escalado lineal de la tasa de aprendizaje frente al escalado por raíz cuadrada

<!--en:dcf4be1b-->
Si aumentamos el tamaño del lote de $b_0$ a $b$ en el régimen donde predomina el ruido ($b_0, b \ll b_{\text{noise}}$), ¿cómo debe variar la tasa de aprendizaje $\eta$?

<!--en:2d22cced-->
* **SGD y momentum (escalado lineal):** De la :eqref:`eq_best-step` se deduce que, cuando $b \ll b_{\text{noise}}$, se cumple $\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$. De forma equivalente, $k$ pasos de tamaño $\eta_0$ con lotes de tamaño $b_0$ equivalen a un paso de tamaño $k\eta_0$ con un lote de tamaño $k b_0$. En ambos casos se mantiene la misma pérdida mínima debida al ruido ($\propto \eta / b$) :cite:`Goyal.Dollar.Girshick.ea.2017,Smith.Kindermans.Ying.ea.2018`.

<!--en:720c7ef6-->
* **Adam y AdamW (escalado por raíz cuadrada):** En el régimen dominado por el ruido, consideremos una componente del gradiente con media $\bar{g}$ y desviación estándar $\sigma / \sqrt{b}$. Adam normaliza esta componente por su valor cuadrático medio (RMS), $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$. Así, en cada paso la deriva es $-\eta(\sqrt{b}/\sigma)\bar{g}$ y el ruido es $-\eta z$ ($z \sim \mathcal{N}(0, 1)$). El denominador $\sigma/\sqrt{b}$ ya aporta un factor de $\sqrt{b/b_0}$. Por tanto, para reproducir en un solo paso grande la deriva y la varianza acumuladas en $k = b/b_0$ pasos pequeños, hay que multiplicar $\eta$ por $\sqrt{b/b_0}$ :cite:`Malladi.Lyu.Panigrahi.ea.2022`:

<!--en:8470d842-->
Una vez que $b$ supera $b_{\text{crit}}$, el ruido del gradiente deja de predominar en el denominador. La tasa de aprendizaje óptima se estabiliza en el límite que impone la curvatura en el caso determinista y deja de crecer con $b$ :cite:`Shallue.Lee.Antognini.ea.2019`.

<!--en:62c64e47-->
## Verificación empírica: pasos hasta la pérdida objetivo y reglas de escalado

<!--en:9e42aae0-->
Para medir el número de pasos $S(b)$ necesarios para alcanzar una pérdida objetivo fija en los datos reservados para validación, definimos primero `eval_loss`. Esta función evalúa `ce_loss` en los tensores de validación por bloques de $4{,}096$ ejemplos:

<!--en:85cfdc94-->
La función `train_to_target` comprueba el valor de `eval_loss` cada `eval_every` pasos dentro de `d2l.train_steps`. Devuelve el número de pasos necesarios para alcanzar `target`, o `inf` si se agotan los `max_steps` pasos antes de alcanzar el objetivo:

<!--en:e0019e25-->
Primero ejecutamos `train_to_target` con `TinyLM` y fijamos en $1.9$ nats por byte la pérdida de validación objetivo. Probamos lotes de $b \in \{4, 16, 64, 256\}$ secuencias. En cada ejecución partimos de la misma inicialización y ajustamos la tasa de aprendizaje de Adam según $\eta = 0.003\sqrt{b / 64}$:

<!--en:6937fccb-->
Repetimos el barrido de valores con `FashionCNN` para medir cuántos pasos se necesitan para alcanzar la pérdida objetivo de $0.35$. Probamos lotes de $b \in \{8, 32, 128, 512, 2048\}$ imágenes y aumentamos la tasa de aprendizaje según $\eta = 0.004\sqrt{\min(b, 512)/256}$ hasta $b = 512$:

<!--en:ab6caecc-->
Como $S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ es lineal en $1/b$, `fit_steps` estima el número mínimo asintótico de pasos $S_{\min}$ y el tamaño crítico del lote $b_{\text{crit}}$ para ambos modelos mediante un ajuste por mínimos cuadrados ponderados:

<!--en:e9818edb-->
En cada ejecución dividimos el recuento de ejemplos $E(b) = b\,S(b)$ por $E_{\min} = b_{\text{crit}} S_{\min}$ y el recuento de pasos por $S_{\min}$. Así podemos representar los resultados de ambos modelos junto a la frontera universal de Pareto de la :eqref:`eq_steps-examples`:

<!--en:f7017527-->
Los puntos de ambas arquitecturas quedan cerca de la curva universal $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$. Un punto próximo a $E = E_{\min}$ cae en el tramo de mayor pendiente, donde un pequeño error en el recuento de pasos medido lo desplaza mucho hacia arriba o hacia abajo. El ajuste da tamaños críticos del lote de $b_{\text{crit}} \sim 100$ secuencias para `TinyLM` y de $b_{\text{crit}} \sim 200\text{--}400$ imágenes para `FashionCNN`. Para `TinyLM`, el ajuste concuerda con la estimación de $b_{\text{noise}}$ que obtuvimos antes con dos tamaños de lote, algo inferior a $100$ secuencias. Para `FashionCNN`, el ajuste da entre dos y cuatro veces la estimación de unas $100$ imágenes. La escala simple del ruido del gradiente omite la curvatura, por lo que solo indica el orden de magnitud de $b_{\text{crit}}$.

<!--en:dbd79c7e-->
Por último, comparamos directamente las dos reglas de escalado de la tasa de aprendizaje de la :eqref:`eq_lr-rules`: la regla de escala lineal ($\eta \propto b$) y la regla de la raíz cuadrada ($\eta \propto \sqrt{b}$). Para ello usamos `FashionCNN` con un presupuesto fijo de $12{,}800$ imágenes ($1/5$ de época). La función auxiliar `final_loss_at` ejecuta `d2l.lr_sweep` durante `num_examples // b` pasos con un lote de tamaño `b`. Devuelve como pérdida final de cada ejecución la media de las pérdidas del último cuarto de sus pasos:

<!--en:898e4ff2-->
Con SGD con momentum ($\beta = 0.9$), multiplicamos por $8\times$ el tamaño del lote, de $b = 8$ a $b = 64$. En el barrido de valores de `sgd_lrs`, la tasa de aprendizaje óptima aumenta por un factor de $4\text{--}8\times$. Con $b = 64$, la pérdida final apenas varía entre las tasas de aprendizaje $\eta = 0.05$ y $0.1$:

<!--en:cf749ca5-->
Con Adam, al aumentar el tamaño del lote por un factor de $64\times$, de $b = 2$ a $b = 128$, la tasa de aprendizaje óptima del barrido de valores de `adam_lrs` solo aumenta por un factor de $4\text{--}8\times$ (de $2$ a $3$ intervalos de la cuadrícula, con un factor de $2\times$ por intervalo). El aumento concuerda con la predicción de la regla de la raíz cuadrada, $\sqrt{64} = 8\times$, y queda muy por debajo del factor lineal de $64\times$:

<!--en:439f8d23-->
### Procedimiento práctico para elegir el tamaño del lote

<!--en:de13f5a4-->
1. **Sature primero las unidades aritméticas del hardware:** Aumente $b$ al menos hasta que el tiempo de ejecución por paso empiece a crecer linealmente con $b$ (:numref:`sec_sgd`).

<!--en:23ea1577-->
2. **Estime $b_{\text{noise}}$ después del calentamiento:** Mida `noise_scale` después de la caída inicial de la pérdida (por ejemplo, tras unos cientos de pasos de entrenamiento). En la inicialización, $b_{\text{noise}}$ puede ser muy pequeño y luego crecer $1\text{--}2$ órdenes de magnitud durante el entrenamiento, como ocurrió con `TinyLM`. Esto motiva el aumento gradual del tamaño del lote durante el calentamiento en preentrenamientos a gran escala como el de GPT-3 :cite:`brown2020language`.

<!--en:e9f0228a-->
3. **Elija $b$ en función de $b_{\text{crit}} \approx b_{\text{noise}}$:** Si el cuello de botella es el cómputo o la cantidad de datos, elija $b \lesssim 0.3\,b_{\text{crit}}$. Si el cuello de botella es el tiempo transcurrido al entrenar con aceleradores en paralelo, elija $b \approx b_{\text{crit}}$. En ese punto, $S = 2S_{\min}$ y $E = 2E_{\min}$. Evite $b \gg b_{\text{crit}}$.

<!--en:01eccfbd-->
4. **Ajuste $\eta$ según la :eqref:`eq_lr-rules`:** Use $\eta \propto b$ para SGD con o sin momentum y $\eta \propto \sqrt{b}$ para AdamW hasta llegar a $b_{\text{crit}}$. Combine estas reglas con un calentamiento lineal (:numref:`subsec_scheduler-warmup`).

<!--en:30ac03ff-->
## Resumen

<!--en:3bc7148b-->
La **escala del ruido del gradiente** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ indica el tamaño del lote para el que la potencia del ruido de muestreo iguala a la potencia de la señal. Podemos estimarla durante el entrenamiento sin recorrer todo el conjunto de datos, a partir de las normas del gradiente al cuadrado para dos tamaños de lote $b_{\text{s}} < b_{\text{l}}$ (véase la :eqref:`eq_sqnorm-bias`). Con tasas de aprendizaje ajustadas, hay un compromiso hiperbólico entre el número de pasos $S(b)$ y el número de ejemplos $E(b) = b\,S(b)$ necesarios para alcanzar una pérdida objetivo. Lo describen las relaciones $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ y $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$. El codo de la curva, en $b_{\text{crit}} \approx b_{\text{noise}}$, separa dos regímenes. Con lotes pequeños ($b \ll b_{\text{crit}}$), el número de ejemplos se aproxima al mínimo. Con lotes grandes ($b \gg b_{\text{crit}}$), el número de pasos apenas disminuye al aumentar el tamaño del lote. Por debajo de $b_{\text{crit}}$, la tasa de aprendizaje óptima crece linealmente con el tamaño del lote ($\eta \propto b$) para el SGD y el método de momentum. Para Adam y AdamW, crece en proporción a la raíz cuadrada del tamaño del lote ($\eta \propto \sqrt{b}$). La tasa se estabiliza cuando $b$ supera $b_{\text{crit}}$.

<!--en:2294243a-->
## Ejercicios

<!--en:788c2e66-->
1. **Aumento del tamaño del lote con una tasa de aprendizaje fija.** Use la :eqref:`eq_noisy-step` y la :eqref:`eq_best-step` para demostrar que, si se mantiene $\eta$ en $\eta_0 = \eta_{\text{opt}}(b_0)$ y se aumenta el tamaño del lote hasta $b > b_0$, la disminución de la pérdida garantizada en un paso se multiplica por el factor $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$. Incluso cuando $b \to \infty$, la disminución nunca supera el doble de la inicial.
   :exlabel:`ex_batch-size-fixed-rate`

<!--en:6bb1aa02-->
1. **Tamaño del lote que minimiza el tiempo frente al óptimo para el presupuesto de cómputo.** Suponga que, con un tamaño del lote $b$, el tiempo transcurrido por paso es $t(b) = t_0(1 + b/b_{\text{sat}})$. Use la :eqref:`eq_steps-examples` para deducir el tamaño del lote $b^\star$ que minimiza el tiempo total transcurrido $T(b) = t(b)S(b)$. Calcule el cociente $E(b^\star)/E_{\min}$ entre el número de ejemplos que requiere ese tamaño del lote y el mínimo de ejemplos.
   :exlabel:`ex_batch-size-time-optimal-compute-optimal`

<!--en:6b6b083c-->
1. [code] **Evolución de la señal y del ruido durante el entrenamiento.** Modifique `noise_scale` para que devuelva por separado $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ y el cociente entre ambas magnitudes, $b_{\text{noise}}$. Registre las tres magnitudes para `TinyLM` en los pasos $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$. Compruebe que el aumento de $100\times$ en $b_{\text{noise}}$ se debe principalmente a la caída de la potencia de la señal $\|\nabla f\|^2$ y que, si $\operatorname{tr}\boldsymbol{\Sigma}$ aumenta, su contribución es menor.
   :exlabel:`ex_batch-size-noise-scale-over-training`

<!--en:718b1d9a-->
1. [code] **Escalado de la tasa de aprendizaje por encima del tamaño crítico del lote.** Amplíe el barrido de tamaños de lote que se usó para medir los pasos hasta alcanzar la pérdida objetivo en `TinyLM` (véase la :numref:`subsec_batch-size-steps`). Incluya $b = 1{,}024$ y compare la regla de la raíz cuadrada $\eta \propto \sqrt{b}$ con la opción de mantener $\eta$ en el valor usado para $b = 256$. Explique por qué seguir aumentando $\eta$ cuando el tamaño del lote supera $b_{\text{crit}}$ perjudica la convergencia.
   :exlabel:`ex_batch-size-past-elbow`

<!--en:27eaf5d4-->
[Discusiones](https://d2l.discourse.group/t/36765)

<!--en:d8dc56bb-->
Tamaño del lote, escala del ruido del gradiente y tamaño crítico del lote<br>**potencia de la señal frente a potencia del ruido · estimador con dos tamaños de lote · frontera de Pareto entre pasos y ejemplos · tamaño crítico del lote · regla de escala lineal y regla de la raíz cuadrada (√b) para la tasa de aprendizaje**

<!--en:b719757b-->
::: {.slide title="¿Cuándo se reduce a la mitad el número de pasos al duplicar el tamaño del lote?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:ad38c601-->
- **Lote pequeño ($b: 4 \to 16$, $4\times$):** Predomina el ruido. Al promediar los gradientes, disminuye la varianza de muestreo $\operatorname{tr}(\boldsymbol{\Sigma})/b$. El número de pasos **se reduce por un factor de $\approx 3\times$** con un costo en datos casi constante ($\approx 1.1\text{--}1.3\times E(4)$).

<!--en:43fbae7a-->
- **Lote grande ($b: 64 \to 256$, $4\times$):** Predomina la curvatura. Los gradientes de minilote ya se aproximan a $\nabla f$. El número de pasos **solo se reduce por un factor de $\approx 2\times$**, mientras que se duplican los datos procesados y las operaciones de punto flotante.

<!--en:96eb71f5-->
- **Codo de la curva ($b_{\text{crit}} \approx b_{\text{noise}}$):** La escala del ruido del gradiente $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ determina su posición (McCandlish et al., 2018).

<!--en:263794ad-->
::: {.slide title="Potencia de la señal, potencia del ruido y escala del ruido del gradiente"}

<!--en:797916de-->
[Relación señal-ruido de un minilote]{.kicker}

<!--en:4195f4ab-->
- **Descomposición del valor esperado del cuadrado de la norma:**
  $$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \underbrace{\|\nabla f\|^2}_{\text{Signal power}} + \underbrace{\frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}}_{\text{Noise power}}$$

<!--en:fe05393a-->
- **Escala simple del ruido del gradiente:** Tamaño del lote para el que la potencia del ruido iguala a la de la señal:
  $$b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$$

<!--en:743d8572-->
- Si $b \ll b_{\text{noise}}$, en $\hat{\mathbf{g}}_b$ predomina el ruido de muestreo. Si $b \gg b_{\text{noise}}$, $\hat{\mathbf{g}}_b \approx \nabla f$.

<!--en:07aa677e-->
::: {.slide title="Estimador de b_noise con dos tamaños de lote sin recorrer todo el conjunto de datos"}

<!--en:027e1295-->
[Estimación en línea de la escala del ruido]{.kicker}

<!--en:19b86129-->
- Calcular $\|\nabla f\|^2$ directamente exigiría recorrer todo el conjunto de datos.

<!--en:754f274c-->
- En su lugar, medir la media del cuadrado de la norma del gradiente $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$ para dos tamaños de minilote $b_{\text{s}} < b_{\text{l}}$ y resolver el sistema lineal de $2 \times 2$ que resulta de $N_b = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$:
  $$\operatorname{tr}\boldsymbol{\Sigma} \approx \frac{N_{b_{\text{s}}} - N_{b_{\text{l}}}}{1/b_{\text{s}} - 1/b_{\text{l}}}$$

<!--en:add7615f-->
- Para el cuadrado de la norma de la señal se obtiene $\|\nabla f\|^2 \approx \frac{b_{\text{l}} N_{b_{\text{l}}} - b_{\text{s}} N_{b_{\text{s}}}}{b_{\text{l}} - b_{\text{s}}}$. Por ejemplo, si $N_{16} = 0.50$ y $N_{2048} = 0.103$, entonces $\operatorname{tr}\boldsymbol{\Sigma} \approx 6.4$, $\|\nabla f\|^2 \approx 0.10$ y $b_{\text{noise}} \approx 64$.

<!--en:713ef73f-->
::: {.slide title="Crecimiento de b_noise durante el entrenamiento de TinyLM"}

<!--en:1494161b-->
[Evolución de la escala del ruido]{.kicker}

<!--en:cb84686c-->
- Medición con `noise_scale` en `TinyLM` ($b_{\text{s}} = 8, b_{\text{l}} = 256$ secuencias) antes y después de $500$ pasos de Adam ($\eta = 3 \times 10^{-3}$):
  - **En la inicialización (paso 0):** $b_{\text{noise}} \approx 2$ secuencias. Todas las ventanas requieren el mismo ajuste global de las frecuencias de los bytes, por lo que la señal común $\|\nabla f\|^2$ es muy intensa.
  - **Tras 500 pasos:** $b_{\text{noise}}$ aumenta **por un factor de $>30\times$, hasta alcanzar $\sim 50\text{--}150$ secuencias**. La señal $\|\nabla f\|^2$ disminuye, mientras que persiste la variabilidad entre secuencias $\operatorname{tr}\boldsymbol{\Sigma}$.

<!--en:aa9de17e-->
::: {.slide title="Tamaño de paso óptimo y avance en un paso con ruido"}

<!--en:8d7a0212-->
[Cota de descenso con ruido]{.kicker}

<!--en:0088a06a-->
- **Cota de descenso con ruido para una función suave con constante $L$:**
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$

<!--en:622e330d-->
- **Tamaño de paso óptimo y disminución garantizada de la pérdida esperada en un paso:**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$

<!--en:f02ba678-->
- Cuando $b = b_{\text{noise}}$, tanto $\eta_{\text{opt}}$ como $\Delta f_{\text{opt}}$ alcanzan **exactamente la mitad** de sus respectivos valores con el lote completo ($b \to \infty$).

<!--en:f3a41488-->
::: {.slide title="Frontera de Pareto entre pasos y ejemplos: tamaño crítico del lote"}

<!--en:7bcf4b44-->
[Ley universal del compromiso entre pasos y ejemplos]{.kicker}

<!--en:b548adb0-->
- **Pasos $S(b)$ frente a ejemplos $E(b) = b\,S(b)$ ($E_{\min} = b_{\text{crit}}S_{\min}$):**
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$

<!--en:b8c8314d-->
- **Lote pequeño ($b = 0.1\,b_{\text{crit}}$):** Se necesitan $11\,S_{\min}$ pasos y solo $1.10\,E_{\min}$ ejemplos.

<!--en:4d16c020-->
- **Codo de la curva ($b = b_{\text{crit}}$):** El equilibrio se alcanza con **$2\,S_{\min}$ pasos y $2\,E_{\min}$ ejemplos**.

<!--en:13532b42-->
- **Lote demasiado grande ($b = 10\,b_{\text{crit}}$):** El ahorro en pasos es $<50\%$ respecto a $b_{\text{crit}}$, pero el costo en datos aumenta por un factor de $5.5\times$ ($11\,E_{\min}$ ejemplos).

<!--en:cfd6e915-->
::: {.slide title="Por qué la tasa de aprendizaje del SGD crece linealmente (η ∝ b) por debajo de b_crit"}

<!--en:7a9e2359-->
[Regla de escala lineal para optimizadores sin normalización]{.kicker}

<!--en:59405d5a-->
- **Límite de lotes pequeños ($b \ll b_{\text{noise}}$):**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$

<!--en:31a689fa-->
- **Equivalencia de la trayectoria y de la pérdida mínima debida al ruido (Goyal et al., 2017):** Dar $k = b/b_0$ pasos pequeños con $(\eta_0, b_0)$ equivale a dar un paso con $(k\eta_0, kb_0)$. Así se mantienen constantes $\eta/b$ y el exceso de pérdida $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$.

<!--en:f36d7d5d-->
- **Saturación por encima de $b_{\text{crit}}$:** Cuando $b \gg b_{\text{crit}}$, $\eta_{\text{opt}} \to 1/L$. Si se mantiene el crecimiento lineal por encima de $b_{\text{crit}}$, llega a incumplirse la condición $\eta < 2/L$.

<!--en:75643f1f-->
::: {.slide title="Por qué Adam usa la regla de la raíz cuadrada (η ∝ √b) por debajo de b_crit"}

<!--en:03b6e839-->
[Regla de la raíz cuadrada para optimizadores adaptativos]{.kicker}

<!--en:d2a0edf1-->
¿Por qué se aplica el **escalado por raíz cuadrada** $\eta(b) = \sqrt{b/b_0}\,\eta_0$ en **Adam y AdamW**, en lugar del escalado lineal, cuando predomina el ruido (Malladi et al., 2022)?

<!--en:253ba539-->
- Considerar una coordenada en la que el gradiente de minilote tiene media verdadera $\bar{g}$ y ruido de muestreo $z\,\frac{\sigma}{\sqrt{b}}$ ($z \sim \mathcal{N}(0, 1)$), con $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$.

<!--en:d16b6c14-->
- **El denominador de Adam ya es inversamente proporcional a $\sqrt{b}$:** Como $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$, al dividir por $\sqrt{\hat{v}_t}$ se amplifica la deriva debida a la señal por un factor de $\sqrt{b}$:
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$

<!--en:d180120e-->
- **Equivalencia entre $k = b/b_0$ pasos pequeños y $1$ paso grande:** Tras $k$ pasos pequeños con $(\eta_0, b_0)$, el término acumulado que se resta en la actualización es $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$ y la varianza acumulada del ruido es $k\,\eta_0^2$. Un solo paso con un lote de tamaño $b = k b_0$ reproduce **tanto la deriva como la varianza** acumuladas si se cumple
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$

<!--en:5ffde008-->
::: {.slide title="Pasos hasta la pérdida objetivo según el tamaño del lote en TinyLM: resultados empíricos"}

<!--en:ea2b44d4-->
[Barrido de valores del tamaño del lote en el modelo de lenguaje]{.kicker}

<!--en:5814ab3c-->
- Se entrena `TinyLM` con Adam ($\eta = 0.003\sqrt{b/64}$) hasta alcanzar una pérdida de $1.9$ nats por byte en los datos de validación reservados, con lotes de $b \in \{4, 16, 64, 256\}$ secuencias:
  - **$b = 4 \to 16$ ($4\times$):** El número de pasos se reduce por un factor de aproximadamente **$3\times$** ($\approx 4{,}000 \to 1{,}200$) y sigue de cerca la línea discontinua del escalado perfecto ($S \propto 1/b$).
  - **$b = 64 \to 256$ ($4\times$):** El número de pasos se reduce por un factor de solo alrededor de **$2\times$** ($\approx 430 \to 215$). El total de secuencias procesadas se duplica ($\approx 27{,}000 \to 55{,}000$) cuando $b$ supera $b_{\text{crit}} \sim 100$.

<!--en:0946aceb-->
::: {.slide title="Pasos hasta la pérdida objetivo según el tamaño del lote en FashionCNN: resultados empíricos"}

<!--en:e864ea36-->
[Barrido de valores del tamaño del lote en el clasificador de imágenes]{.kicker}

<!--en:2a3e27f0-->
- Se entrena `FashionCNN` con Adam hasta alcanzar una pérdida de $0.35$, con lotes de $b \in \{8, 32, 128, 512, 2048\}$ imágenes:
  - **$b = 8 \to 32 \to 128$:** El número de pasos disminuye casi en proporción inversa al tamaño del lote (de $2{,}300\text{--}3{,}000$ pasos a unos $700$ y luego a unos $240$). El total de ejemplos procesados crece despacio ($\sim 19{,}000\text{--}32{,}000$ imágenes).
  - **$b = 512 \to 2{,}048$ ($4\times$):** Solo se ahorra cerca de un tercio de los pasos ($\approx 120 \to 80$). Se procesan casi el triple de imágenes, hasta llegar a $163{,}840$.

<!--en:252d2a8d-->
::: {.slide title="Ajuste de S_min y b_crit por mínimos cuadrados en función de 1/b"}

<!--en:cafa72dc-->
[Estimación del tamaño crítico del lote]{.kicker}

<!--en:353e1abf-->
- Como $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ es lineal en $1/b$, la regresión lineal ponderada estima ambos parámetros directamente a partir de los recuentos de pasos:
  - **Intercepto:** Número mínimo de pasos con el lote completo $S_{\min}$.
  - **Pendiente / intercepto:** Tamaño crítico empírico del lote $b_{\text{crit}}$.

<!--en:af54f005-->
- Los valores ajustados ($b_{\text{crit}} \sim 80\text{--}110$ secuencias para `TinyLM` y $b_{\text{crit}} \sim 200\text{--}350$ imágenes para `FashionCNN`) son del mismo orden de magnitud que la escala del ruido del gradiente $b_{\text{noise}}$ estimada con dos tamaños de lote.

<!--en:8f8f847c-->
::: {.slide title="Una sola curva universal de Pareto tras la normalización"}

<!--en:0bdf4442-->
[Frontera de Pareto entre pasos y ejemplos]{.kicker}

<!--en:6714c7de-->
- Al eliminar $b / b_{\text{crit}}$ entre las ecuaciones $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ y $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ (donde $E_{\min} = b_{\text{crit}}S_{\min}$), se obtiene una hipérbola independiente de la arquitectura:
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$

<!--en:242f807a-->
- Al normalizar los resultados de `TinyLM` y `FashionCNN` con los valores de $(S_{\min}, E_{\min})$ ajustados para cada modelo, los puntos de ambos quedan sobre la misma curva:
  - **Rama superior izquierda ($b \ll b_{\text{crit}}$):** Se necesitan pocos ejemplos ($E \approx E_{\min}$) y muchos pasos en serie.
  - **Codo ($b = b_{\text{crit}}$):** $(2E_{\min}, 2S_{\min})$.
  - **Rama inferior derecha ($b \gg b_{\text{crit}}$):** El número de pasos se estabiliza ($S \approx S_{\min}$) mientras el número de ejemplos necesarios crece con rapidez.

<!--en:2f9104b8-->
::: {.slide title="Verificación de la regla de escala lineal (η ∝ b) para SGD"}

<!--en:e4d53194-->
[SGD con momentum en FashionCNN]{.kicker}

<!--en:dd7a785c-->
- Con un presupuesto fijo de $E = 12{,}800$ imágenes ($1/5$ de época), se evalúa SGD con momentum ($\beta = 0.9$) en una cuadrícula de tasas de aprendizaje. Cada valor es el anterior multiplicado por $2$. Se comparan $b = 8$ ($1{,}600$ pasos) y $b = 64$ ($200$ pasos):
  - Un aumento de **$8\times$ ($8 \to 64$)** en el tamaño del lote desplaza hacia la derecha la curva de pérdida en forma de U. La tasa de aprendizaje óptima aumenta por un factor de **$4\text{--}8\times$** ($0.0125 \to 0.05\text{--}0.10$).
  - Si se mantiene $\eta$ en $0.0125$ al pasar a $b = 64$, la tasa resulta demasiado baja para avanzar lo suficiente en los $200$ pasos disponibles.

<!--en:4739626c-->
::: {.slide title="Verificación de la regla de la raíz cuadrada (η ∝ √b) para Adam"}

<!--en:83198386-->
[Adam en FashionCNN con un aumento de 64× en el tamaño del lote]{.kicker}

<!--en:362b9bed-->
- Con el mismo presupuesto de $12{,}800$ imágenes, se aumenta el tamaño del lote por un factor de **$64\times$ ($b = 2 \to 128$)** y se evalúa Adam en una cuadrícula de $13$ tasas de aprendizaje. Cada tasa es la anterior multiplicada por $2$:
  - **Sin escalado ($1\times$):** La tasa $\eta$ queda por debajo de la óptima por un factor de $4\text{--}8\times$ con $b = 128$. La pérdida aumenta en unos $0.1$ nats.
  - **Regla de la raíz cuadrada ($\sqrt{64} = 8\times = 2^3$, $+3$ posiciones en la cuadrícula):** La tasa resultante coincide con el óptimo empírico ($\eta = 0.0064$) o queda a una posición de él.
  - **Regla de escala lineal ($64\times = 2^6$, $+6$ posiciones en la cuadrícula):** Se sobrepasa el óptimo y se llega al tramo inestable de la derecha. La pérdida es la mayor de las tres. Con esa tasa o con la siguiente de la cuadrícula, la pérdida se mantiene en $\log 10 \approx 2.3$ y la red no aprende nada.

<!--en:c8d6d134-->
::: {.slide title="Aumento gradual del tamaño del lote y criterios prácticos para elegirlo"}

<!--en:f3151170-->
[Guía práctica de ingeniería]{.kicker}

<!--en:edf89931-->
- **¿Por qué aumentar gradualmente $b$ durante el entrenamiento?** Porque $b_{\text{noise}}$ puede crecer por un factor de $10\text{--}100\times$ entre el paso 0 y la mitad del entrenamiento. Por eso, en entrenamientos de vanguardia se aumenta $b$ de forma gradual (p. ej., en Llama 3, $4\text{M} \to 16\text{M}$ tokens).

<!--en:0ab6a809-->
- **Protocolo de selección en cuatro pasos:**
  1. Fijar $b \ge b_{\text{sat}}$ para saturar los Tensor Core de la GPU.
  2. Medir $b_{\text{noise}}$ después del calentamiento, en el intervalo de pasos $300\text{--}500$.
  3. Elegir $b \lesssim 0.3\,b_{\text{crit}}$ si el entrenamiento está limitado por cómputo o $b \approx b_{\text{crit}}$ si lo limita el tiempo transcurrido.
  4. Ajustar la tasa de aprendizaje según $\eta \propto b$ (SGD) o $\eta \propto \sqrt{b}$ (AdamW), con calentamiento lineal.

<!--en:7427cffb-->
::: {.slide title="Repaso de conceptos: estimador con dos tamaños de lote y reglas de escalado"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:c6382487-->
Calcular la predicción cuantitativa para cada caso según el tamaño del lote:

<!--en:644e8189-->
1. **Estimador con dos tamaños de lote:** En el paso $500$, al medir la media del cuadrado de la norma del gradiente con $b_{\text{s}} = 10$ y $b_{\text{l}} = 100$, se obtienen $N_{10} = 1.0$ y $N_{100} = 0.19$. ¿Cuánto valen $\operatorname{tr}\boldsymbol{\Sigma}$, $\|\nabla f\|^2$ y $b_{\text{noise}}$?

<!--en:ce4492b4-->
2. **Más GPU cerca de $b_{\text{crit}}$:** Se entrena `TinyLM` con AdamW, con $b = 64$ y $\eta = 3 \times 10^{-3}$, en un régimen donde $b_{\text{crit}} = 100$. Si se duplica el tamaño del lote hasta $b = 128$ y se reparte el lote entre dos GPU, ¿qué tasa de aprendizaje recomienda la regla de la raíz cuadrada? ¿Por qué factor se divide el número de pasos $S(b)$ y por qué factor se multiplica el número total de ejemplos $E(b)$?

<!--en:3e4d835d-->
3. **Por qué se necesita calentamiento cuando $b$ es grande:** Si $b_{\text{crit}} = 256$ a mitad del entrenamiento, ¿por qué no se puede aumentar la tasa de aprendizaje por un factor de $\sqrt{256/16} = 4\times$ en el paso $t = 1$ sin calentamiento?

<!--en:557b98b6-->
**Respuestas:**

<!--en:1fcd5d43-->
1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$**, $\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$** y **$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**.

<!--en:1f81038b-->
2. La regla de la raíz cuadrada da **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$**. El número de pasos se divide por un factor de $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$** (con 2 GPU, el tiempo transcurrido se reduce al $69\%$ del original). El número total de ejemplos procesados se multiplica por $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$ ($+39\%$ de datos)**.

<!--en:b41602a6-->
3. En el paso $t = 0$, se cumple $b_{\text{noise}}(0) \approx 2 \ll 256$. Por tanto, con $b = 256$ el entrenamiento comienza en pleno régimen dominado por la curvatura ($b \gg b_{\text{noise}}(0)$). Una tasa de aprendizaje aumentada por un factor de $4\times$ supera el límite de estabilidad inicial.

<!--en:c660a564-->
::: {.slide title="Resumen: escala del ruido del gradiente y tamaño crítico del lote"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:70ad3065-->
| Magnitud o ley | Fórmula matemática | Régimen o comportamiento al variar el tamaño del lote | Consecuencia práctica |

<!--en:0802a335-->
| **Esperanza del cuadrado de la norma del gradiente de minilote** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | Potencia de la señal $+\; 1/b$ de la potencia del ruido de un solo ejemplo | Permite estimar $\operatorname{tr}\boldsymbol{\Sigma}$ y $\|\nabla f\|^2$ con dos tamaños de lote $b_{\text{s}} < b_{\text{l}}$ |

<!--en:69e5acbb-->
| **Escala del ruido del gradiente** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | Puede aumentar por un factor de $10\text{--}100\times$ durante el entrenamiento a medida que disminuye $\|\nabla f\|^2$ | Predice el tamaño crítico del lote $b_{\text{crit}}$ sin calcular la hessiana |

<!--en:0110c915-->
| **Curva de Pareto entre pasos y ejemplos** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | Hipérbola universal $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ | Con $b = b_{\text{crit}}$, se tiene $S = 2S_{\min}$ y $E = 2E_{\min}$. Por encima de $b_{\text{crit}}$, aumentar el lote ahorra cada vez menos pasos |

<!--en:ed60f0a8-->
| **Escalado de la tasa de aprendizaje en SGD** | $\eta(b) = \frac{b}{b_0}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Crece linealmente hasta $b_{\text{crit}}$ y después se estabiliza en $1/L$ | Equipara $k$ pasos pequeños a $1$ paso grande y mantiene constante la pérdida mínima debida al ruido, proporcional a $\eta/b$ |

<!--en:9dab49bd-->
| **Escalado de la tasa de aprendizaje en AdamW** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$ ($b \ll b_{\text{crit}}$) | Crece en proporción a la raíz cuadrada del tamaño del lote porque dividir por $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ ya aporta un factor de $\sqrt{b}$ | Combinar con calentamiento lineal (o con un aumento gradual del tamaño del lote) cuando $b_{\text{noise}}(0)$ es pequeño |
