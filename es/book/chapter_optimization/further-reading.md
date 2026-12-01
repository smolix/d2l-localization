<!--en:7902ddfd-->
# Lecturas complementarias

<!--en:c6951c42-->
Esta sección reúne libros de texto fundamentales, artículos de revisión e investigaciones recientes que amplían los métodos de este capítulo. El :numref:`chap_mdl-optimization` presenta las demostraciones matemáticas de las tasas de convergencia citadas en el texto (véanse también las referencias teóricas de la :numref:`sec_mdl-optimization-further-reading`). El :numref:`chap_hyperopt` trata la optimización automatizada de hiperparámetros y el :numref:`chap_performance` describe los sistemas de entrenamiento distribuido en varios dispositivos.

<!--en:7e6a74bc-->
## Libros de texto fundamentales, artículos de revisión y guías prácticas

<!--en:af678677-->
* **Optimización convexa y numérica:** La obra de :citet:`Boyd.Vandenberghe.2004` (*[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)*) es la referencia habitual para el condicionamiento, el descenso de gradiente, el método de Newton (:numref:`sec_gd`) y el máximo descenso (en inglés, steepest descent) respecto a normas generales (:numref:`sec_muon`). :citet:`Nocedal.Wright.2006` (*Numerical Optimization*) presentan en detalle los métodos de Newton, los métodos cuasi-Newton, la búsqueda lineal (en inglés, line search) y los métodos de región de confianza (en inglés, trust-region methods).

<!--en:06a2b213-->
* **Optimización estocástica:** :citet:`Bottou.Curtis.Nocedal.2018` (*[Optimization Methods for Large-Scale Machine Learning](https://arxiv.org/abs/1606.04838)*) revisan las bolas de ruido (en inglés, noise balls) del gradiente estocástico, el decaimiento del tamaño de paso (:numref:`sec_sgd`) y la reducción de varianza.

<!--en:982305cd-->
* **Guías interactivas y manuales prácticos:** En *[Why Momentum Really Works](https://distill.pub/2017/momentum/)* (Distill, 2017), Gabriel Goh presenta visualizaciones interactivas del amortiguamiento crítico (en inglés, critical damping) y de la ley de aceleración por un factor de $\sqrt{\kappa}$ (:numref:`sec_momentum`). Tanto Jeremy Bernstein en *[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)* como :citet:`Bernstein.Newhouse.2024` ofrecen un tratamiento unificado del máximo descenso para distintas bolas de norma (:numref:`sec_muon`). En *[Practitioner's Guide to Maximal Update Parameterization](https://blog.eleuther.ai/mutransfer/)*, EleutherAI describe en detalle las comprobaciones de coordenadas de $\mu\text{P}$ (:numref:`sec_scaling`). El manual de Google Research *[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)* :cite:`Godbole.Dahl.Gilmer.ea.2023` formaliza la distinción entre hiperparámetros de interés científico, auxiliares (en inglés, nuisance hyperparameters) y fijos. Esta distinción se aplica en la :numref:`sec_test_models` y la :numref:`sec_practice`.

<!--en:efa04b17-->
## La superficie de la función de pérdida

<!--en:d26423de-->
### Visualización de paisajes de la función de pérdida en espacios de alta dimensión y conectividad entre modos

<!--en:522ac3f4-->
Los cortes de baja dimensión de las superficies de la función de pérdida de las redes neuronales pueden resultar engañosos. Para evitar que las invariancias de escala debidas a la homogeneidad positiva distorsionen los cortes, se normalizan las direcciones de perturbación filtro por filtro (al usar $c\,\mathbf{W}_1$ y $c^{-1}\mathbf{W}_2$, la red ReLU calcula la misma función). Con cortes normalizados por filtro, :citet:`Li.Xu.Taylor.ea.2018` mostraron que las conexiones residuales (:numref:`sec_resnet`) transforman superficies accidentadas y no convexas en cuencas suaves.

<!--en:2382e906-->
La interpolación lineal entre dos redes entrenadas de forma independiente atraviesa una barrera de pérdida alta. Sin embargo, :citet:`Garipov.Izmailov.Podoprikhin.ea.2018` y :citet:`Draxler.Veschgini.Salmhofer.ea.2018` descubrieron la **conectividad entre modos** (en inglés, mode connectivity). Curvas sencillas, lineales por tramos y con un solo cambio de dirección, conectan los mínimos obtenidos de forma independiente. Las pérdidas de entrenamiento y de prueba se mantienen bajas a lo largo de todo el recorrido. :citet:`Entezari.Sedghi.Saukh.ea.2022` y :citet:`Ainsworth.Hayase.Srinivasa.2023` demostraron que, al alinear las unidades ocultas mediante la simetría de permutación (:numref:`sec_gd`), la barrera que se observa al interpolar linealmente entre redes anchas casi desaparece.

<!--en:47554bb1-->
### Mínimos planos y Sharpness-Aware Minimization (SAM)

<!--en:d8f23678-->
El método **Sharpness-Aware Minimization (SAM)** :cite:`Foret.Kleiner.Mobahi.ea.2021` parte de la hipótesis de que los mínimos más planos generalizan mejor. Minimiza la pérdida en el peor caso dentro de una bola de norma $\ell_2$ centrada en los pesos actuales. Para ello, perturba los pesos con un paso de ascenso de gradiente antes de evaluar el gradiente para el descenso (con un costo de cálculo de gradientes de $2\times$ el habitual por actualización). Sin embargo, la agudeza (en inglés, sharpness) medida directamente con la hessiana no es invariante ante una reparametrización por capas :cite:`Dinh.Pascanu.Bengio.ea.2017`.

<!--en:afb51542-->
## Métodos clásicos de segundo orden y métodos con reducción de varianza

<!--en:31c92eb8-->
### Métodos cuasi-Newton, búsqueda lineal y métodos de región de confianza

<!--en:e5c00a49-->
Los **métodos cuasi-Newton** aproximan la inversa de la hessiana $\mathbf{H}^{-1}$ a partir de pares secantes sucesivos $(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$ y solo requieren gradientes de primer orden. El método BFGS de memoria limitada (**L-BFGS**, :citet:`Liu.Nocedal.1989`) almacena los $m$ pares más recientes con un costo de memoria de $O(md)$. Es el método preferido para problemas deterministas suaves (:numref:`subsec_mdl-quasi-newton`), aunque es sensible a las diferencias entre gradientes de minilote. La **búsqueda lineal** elige $\eta_t$ de forma dinámica mediante el criterio de descenso suficiente de Armijo. Tanto la búsqueda lineal como los **métodos de región de confianza** (:numref:`subsec_mdl-trust-region`) también destacan en optimización determinista (véase el análisis de Muon mediante regiones de confianza de :citet:`Kovalev.2025`).

<!--en:332f8348-->
### Métodos de Newton sin hessiana explícita y métodos de Newton que evitan los puntos de silla

<!--en:77d9f5b1-->
Para aplicar métodos de segundo orden a redes profundas sin construir la hessiana de $d \times d$, la **optimización sin hessiana explícita** (en inglés, Hessian-free optimization) :cite:`Martens.2010` resuelve de forma aproximada el sistema $\mathbf{H}\mathbf{d} = -\mathbf{g}$ mediante el método del gradiente conjugado. Para ello, calcula productos hessiana-vector (:numref:`subsec_mdl-hvp`) con la matriz de Gauss-Newton, que es semidefinida positiva. Por su parte, **Saddle-Free Newton** :cite:`Dauphin.Pascanu.Gulcehre.ea.2014` usa $|\mathbf{H}|^{-1}$ como precondicionador en un subespacio de Krylov de baja dimensión. Así, en las direcciones de curvatura negativa, los iterados se alejan del punto de silla en vez de acercarse a él.

<!--en:c6c4d065-->
### Tasas de convergencia estocástica y reducción de varianza

<!--en:13a971b4-->
Para objetivos convexos generales, el SGD con minilotes alcanza la tasa $O(1/\sqrt{T})$, óptima en el sentido minimax :cite:`Nemirovski.Yudin.1983` (:numref:`subsec_mdl-fixed-budget-rates`). Para objetivos suaves no convexos, garantiza que $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ :cite:`Ghadimi.Lan.2013` (:numref:`subsec_mdl-nonconvex-sgd`). El promedio de iterados de Polyak-Ruppert :cite:`Polyak.Juditsky.1992` alcanza la covarianza asintótica óptima (:numref:`subsec_practice-weight-averaging`). En conjuntos de datos finitos, **SVRG** :cite:`Johnson.Zhang.2013` (:numref:`sec_mdl-variance-reduction`) elimina la bola de ruido en régimen estacionario mediante variables de control que se calculan periódicamente sobre todo el conjunto de datos. Sin embargo, el aumento de datos y los cambios rápidos en las características limitan su eficacia en el aprendizaje profundo.

<!--en:50312ace-->
## Optimizadores matriciales y estructurales

<!--en:97ac58c1-->
* **Gradiente natural, K-FAC y SOAP:** El **gradiente natural** :cite:`Amari.1998` precondiciona las actualizaciones con la inversa de la matriz de información de Fisher para medir la longitud del paso en el espacio de las distribuciones de salida. **K-FAC** :cite:`Martens.Grosse.2015` aproxima el bloque de la matriz de Fisher de cada capa mediante el producto de Kronecker de dos matrices de covarianza, la de las entradas y la de los gradientes respecto a las salidas (:numref:`subsec_mdl-preconditioning-ladder`). Por su parte, **SOAP** :cite:`Vyas.Morwani.Zhao.ea.2024` ejecuta Adam en la base de vectores propios de los precondicionadores izquierdo y derecho de Shampoo :cite:`Gupta.Koren.Singer.2018`.

<!--en:5efd2c20-->
* **Análisis y escalado de Muon:** :citet:`Wang.Zhang.Li.ea.2025` atribuyen la mayor velocidad de Muon frente a AdamW a las proyecciones de memoria asociativa sobre características poco frecuentes. Estas proyecciones corresponden a las matrices de valores y de salida de la atención y a las matrices del MLP. El resultado es análogo a la ventaja de Adam frente al SGD con tokens poco frecuentes :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`. Por su parte, :citet:`Shah.Polloreno.Stratos.ea.2025` observan que Muon conserva la eficiencia muestral hasta tamaños de lote mayores que los de AdamW. **Scion** :cite:`Pethick.Xie.Antonakopoulos.ea.2025` extiende el máximo descenso respecto a la norma de operador a todas las capas, incluidos los embeddings y los cabezales de salida, sin recurrir a AdamW.

<!--en:88a4ea64-->
* **Ortogonalización eficiente y distribuida:** Tanto **Polar Express** :cite:`Amsel.Persson.Musco.ea.2026` como el trabajo de :citet:`Cesista.You.Jordan.2025` optimizan los coeficientes del polinomio de Newton–Schulz para cada paso (:numref:`fig_opt_ns_maps`). :citet:`Kim.Oh.2026` analizan la convergencia con una ortogonalización inexacta de $q$ pasos. **Dion** :cite:`Ahn.Xu.Abreu.ea.2025` ortogonaliza aproximaciones de bajo rango del momentum para reducir la comunicación entre dispositivos en el entrenamiento con particionamiento.

<!--en:aa166138-->
## Programación de la tasa de aprendizaje, promedios y benchmarks a gran escala

<!--en:1080d580-->
* **Reinicios en caliente, optimización sin programación de la tasa de aprendizaje y sopas de modelos:** El recocido cosenoidal (en inglés, cosine annealing) se introdujo con reinicios periódicos en caliente (en inglés, warm restarts) mediante **SGDR** (:citet:`Loshchilov.Hutter.2016`). Esto hizo posibles los **ensambles de instantáneas** (en inglés, snapshot ensembles) :cite:`Huang.Li.Pleiss.ea.2017`, que promedian las predicciones de distintos ciclos. En cambio, las **sopas de modelos** (en inglés, model soups) :cite:`Wortsman.Ilharco.Gadre.ea.2022` promedian los pesos de modelos que reciben un ajuste fino (en inglés, fine-tuning) a partir de una misma inicialización. **Schedule-Free SGD y Schedule-Free AdamW** :cite:`Defazio.Yang.Mehta.ea.2024` prescinden de programar la tasa de aprendizaje con un horizonte $T$ predeterminado. Para ello, evalúan los gradientes en un punto interpolado entre el iterado actual y el promedio acumulado de los iterados.

<!--en:13afdcce-->
* **Aumento gradual del tamaño del lote y leyes de escalado:** :citet:`Malladi.Lyu.Panigrahi.ea.2022` deducen, a partir de ecuaciones diferenciales estocásticas (en inglés, stochastic differential equations, SDE), las reglas de escalado completas para los hiperparámetros de Adam $(\beta_1, \beta_2, \epsilon)$ al aumentar el tamaño del lote. :citet:`Zhang.Morwani.Vyas.ea.2024` y :citet:`Merrill.Arora.Groeneveld.ea.2025` muestran que el número de tokens procesados explica mejor el aumento del tamaño crítico del lote que el tamaño del modelo. :citet:`Dey.Gosal.Chen.ea.2023`, :citet:`Bi.Chen.Chen.ea.2024` y :citet:`Meta.2025` documentan la transferencia de hiperparámetros entre escalas en modelos de lenguaje en producción.

<!--en:44a96548-->
* **Benchmarks y protocolos para optimizadores:** Las mejoras aparentes de los nuevos optimizadores, como LARS/LAMB :cite:`You.Gitman.Ginsburg.2017` o NorMuon :cite:`Li.Liu.Liang.ea.2026`, suelen reducirse o desaparecer cuando se dedica el mismo esfuerzo a ajustar los hiperparámetros auxiliares del optimizador de referencia :cite:`Nado.Gilmer.Shallue.ea.2021,Schmidt.Schneider.Hennig.2021,Wen.Hall.Ma.ea.2025`. Los benchmarks estandarizados como **AlgoPerf** :cite:`Dahl.Schneider.Nado.ea.2023,Kasimbeg.Schneider.Eschenhagen.ea.2025`, las baterías de pruebas para modelos de lenguaje :cite:`Semenov.Pagliardini.Jaggi.2025` y la categoría de optimización de **NanoGPT speedrun** :cite:`Jordan.2024,Jordan.2026` exigen respetar presupuestos explícitos para el ajuste y umbrales de significación estadística. Por último, el **diario de entrenamiento de OPT-175B** :cite:`zhang2022opt`, de acceso público, documenta día a día y sin filtros los picos de pérdida durante el entrenamiento, la vuelta a checkpoints anteriores y la recuperación del hardware a gran escala.

<!--en:744960d2-->
[Discusiones](https://d2l.discourse.group/t/36851)
