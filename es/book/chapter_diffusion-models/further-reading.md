<!--en:7902ddfd-->
# Lecturas complementarias

<!--en:243f93d1-->
Esta sección reúne monografías, tutoriales, implementaciones de referencia y bibliografía primaria que amplían los métodos desarrollados en este capítulo.

<!--en:21b2a03a-->
## Monografías, cursos y código

<!--en:08face5d-->
- [*The Principles of Diffusion Models*](https://arxiv.org/abs/2510.21890) :cite:`Lai.Song.Kim.ea.2025` deduce los modelos de difusión por las vías variacional, basada en score y basada en flujos, y muestra dónde convergen.

<!--en:7dd3f191-->
- Los [apuntes, clases y prácticas](https://diffusion.csail.mit.edu/) del curso 6.S184 del MIT :cite:`Holderrieth.Erives.2025` cubren el flow matching, los Diffusion Transformers latentes y la difusión discreta.

<!--en:7224b94e-->
- [*Diffusion Meets Flow Matching*](https://diffusionflow.github.io/) :cite:`Gao.Hoogeboom.Heek.ea.2024` ilustra con figuras interactivas que DDIM y el muestreador de Euler para flow matching son equivalentes mediante un cambio de escala de la programación.

<!--en:94286aad-->
- [*Flow Matching Guide and Code*](https://arxiv.org/abs/2412.06264) :cite:`Lipman.Havasi.Holderrieth.ea.2024` y su [biblioteca](https://github.com/facebookresearch/flow_matching) ofrecen demostraciones completas y código de referencia para la :numref:`sec_diffusion-gaussian-paths`.

<!--en:ecb3c42c-->
- [*Step-by-Step Diffusion*](https://arxiv.org/abs/2406.08929) :cite:`Nakkiran.Bradley.Zhou.ea.2025` deduce muestreadores deterministas y estocásticos (:numref:`sec_diffusion-integration` y :numref:`sec_diffusion-samplers`) a partir de probabilidad elemental, sin cálculo estocástico.

<!--en:292b57c7-->
- El [blog](https://sander.ai/) de Sander Dieleman examina la eliminación de ruido en el espacio de frecuencias :cite:`Dieleman.2024`, las representaciones latentes :cite:`Dieleman.2025`, las aplicaciones de flujo :cite:`Dieleman.2026` y la difusión continua frente a la discreta para el lenguaje :cite:`Dieleman.2026b`.

<!--en:f4863c1d-->
- Entre las implementaciones de referencia figuran el [repositorio oficial de DDPM](https://github.com/hojonathanho/diffusion) :cite:`ho2020denoising`, el [repositorio de Score SDE](https://github.com/yang-song/score_sde_pytorch) :cite:`song2021score` y el [repositorio de MDLM](https://github.com/kuleshov-group/mdlm) :cite:`Sahoo.Arriola.Schiff.ea.2024`.

<!--en:c50e15d7-->
- El [curso *Deep Generative Models*](https://kuleshov-group.github.io/dgm-website/) :cite:`Kuleshov.2023`, el [tutorial sobre modelos basados en score](https://yang-song.net/blog/2021/score/) de Yang Song :cite:`Song.2021`, [*What Are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) de Lilian Weng :cite:`Weng.2021` y :citet:`Luo.2022` ofrecen introducciones accesibles al score matching y a la difusión variacional.

<!--en:bad89039-->
Cinco artículos originales resultan especialmente fundamentales: :citet:`Karras.Aittala.Aila.ea.2022` (EDM) separan el muestreador, el precondicionamiento y la programación del ruido; :citet:`Esser.Kulal.Blattmann.ea.2024` (Stable Diffusion 3) combinan el flujo rectificado con Diffusion Transformers multimodales; :citet:`Lu.Zhou.Bao.ea.2025` (DPM-Solver++) analizan los solucionadores de orden superior bajo guiado; :citet:`Lu.Song.2025` (sCM) estabilizan los modelos de consistencia en tiempo continuo a gran escala; y :citet:`Sahoo.Arriola.Schiff.ea.2024` (MDLM) ofrecen una formulación limpia de la difusión discreta enmascarada. En la :numref:`sec_gan-further-reading` (destilación adversarial y por emparejamiento de distribuciones, evaluación con FID) y en la :numref:`sec_mdl-dynamics-further-reading` (integradores exponenciales, cotas del error del score y puentes de Schrödinger) se tratan temas afines.

<!--en:0bde3a80-->
## Modelos basados en energía y score matching

<!--en:358d6d8c-->
**Entrenamiento de modelos basados en energía.** :citet:`Song.Kingma.2021` revisan el entrenamiento por máxima verosimilitud para densidades no normalizadas. La divergencia contrastiva inicializa cadenas MCMC cortas en los datos :cite:`Hinton.2002`, lo que impide la mezcla entre modos separados (:numref:`sec_diffusion-denoising`), mientras que la divergencia contrastiva persistente mantiene los estados de las cadenas a lo largo de las actualizaciones de parámetros :cite:`Tieleman.2008,Du.Mordatch.2019`.

<!--en:2edb1f15-->
**Estimación contrastiva con ruido.** En lugar de eliminar la constante de normalización por diferenciación, :citet:`Gutmann.Hyvarinen.2012` la tratan como un parámetro aprendible y entrenan el modelo mediante regresión logística frente a una distribución de ruido conocida.

<!--en:49172c91-->
**Límites del score matching.** :citet:`Wenliang.Kanagawa.2020` analizan la ceguera de la divergencia de Fisher ante los pesos de los modos separados por valles de baja densidad (:numref:`sec_diffusion-denoising`), y :citet:`Koehler.Heckett.Risteski.2022` acotan la eficiencia estadística del score matching mediante constantes isoperimétricas.

<!--en:843ff3c7-->
**Heurísticas para escaleras de ruido.** :citet:`Song.Ermon.2020` propusieron cuatro reglas prácticas para las escaleras geométricas de ruido (:numref:`sec_diffusion-gaussian-paths`): igualar la escala máxima de ruido a la distancia máxima entre pares de ejemplos de entrenamiento, elegir niveles adyacentes lo bastante próximos como para que sus envolturas de alta probabilidad se solapen (ejercicio :exref:`ex_gaussian-paths-ladder-spacing` de la :numref:`sec_diffusion-gaussian-paths`), ajustar el tamaño de paso de Langevin y aplicar una media móvil exponencial a los pesos.

<!--en:43c71512-->
**Bayes empírico.** La fórmula de Tweedie surgió en la estimación de Bayes empírico :cite:`Robbins.1956`, y :citet:`Efron.2011` popularizó su uso para corregir el sesgo de selección en la estimación en alta dimensión.

<!--en:6b534ab1-->
## Redes para imágenes y guiado

<!--en:f06c3c9d-->
**Arquitecturas U-Net a gran escala.** :citet:`Dhariwal.Nichol.2021` (ADM) ampliaron la U-Net de DDPM con atención multirresolución, remuestreo residual y normalización por grupos adaptativa. :citet:`Karras.Aittala.Lehtinen.ea.2024` (EDM2) rediseñaron la U-Net para preservar las magnitudes de las activaciones y los pesos, e introdujeron la reconstrucción post hoc de la media móvil exponencial (EMA) a partir de checkpoints periódicos.

<!--en:6f1d843b-->
**Guiado sin saturación.** Las escalas de guiado grandes pueden saturar las intensidades de los píxeles (ejercicio :exref:`ex_image-diffusion-thresholding` de la :numref:`sec_diffusion-images`). :citet:`Sadat.Hilliges.Weber.2025` descomponen la actualización de guiado en una componente paralela y otra ortogonal a la predicción condicional, y atenúan la componente paralela para evitar la saturación.

<!--en:8ecba538-->
**Condicionamiento espacial.** ControlNet :cite:`Zhang.Rao.Agrawala.2023` condiciona un modelo preentrenado de texto a imagen con mapas espaciales (bordes, profundidad, postura) mediante una copia entrenable del codificador conectada a través de capas inicializadas a cero.

<!--en:d3bea0c1-->
## Evaluación, memorización y generalización

<!--en:a8fd78b6-->
**Alineación con el prompt.** Dado que la distancia de Fréchet mide la similitud entre distribuciones y no la fidelidad al prompt, CLIPScore :cite:`Hessel.Holtzman.Forbes.ea.2021` evalúa la similitud entre imagen y descripción en un embedding conjunto, mientras que GenEval :cite:`Ghosh.Hajishirzi.Schmidt.2023` verifica recuentos, posiciones y atributos de objetos con un detector de objetos.

<!--en:26873971-->
**Memorización.** :citet:`Carlini.Hayes.Nasr.ea.2023` extraen casi duplicados de imágenes de entrenamiento a partir de grandes modelos de texto a imagen, y :citet:`Biroli.Bonnaire.deBortoli.ea.2024` identifican distintos regímenes dinámicos en el proceso inverso que corresponden a la elección de clase (especiación) y a la memorización de puntos de entrenamiento (colapso).

<!--en:f95f5085-->
**Generalización de los modelos de eliminación de ruido.** Aunque el minimizador empírico exacto del objetivo de eliminación de ruido memoriza un conjunto de entrenamiento finito, :citet:`Bertrand.Gagneux.Massias.ea.2025` muestran que el ruido objetivo por sí solo no explica la generalización. Los modelos de eliminación de ruido entrenados en subconjuntos disjuntos aprenden campos de score casi idénticos :cite:`Kadkhodaie.Guth.Simoncelli.ea.2024`, regidos en gran medida por la localidad y la equivarianza convolucionales :cite:`Kamb.Ganguli.2025`; véase :citet:`Massias.Bertrand.2026` para una revisión del tema.

<!--en:d29b7e35-->
## Muestreadores, edición y problemas inversos

<!--en:f945cc79-->
**Solucionadores para el muestreo guiado.** Las escalas de guiado grandes desestabilizan los solucionadores de orden superior basados en la predicción del ruido (ejercicio :exref:`ex_samplers-dpm-solver` de la :numref:`sec_diffusion-samplers`). En cambio, DPM-Solver++ :cite:`Lu.Zhou.Bao.ea.2025` parametriza las actualizaciones multipaso en función de la estimación de la imagen limpia, y UniPC :cite:`Zhao.Bai.Rao.ea.2023` añade un paso corrector sin costo adicional.

<!--en:278a52df-->
**Estocasticidad en los solucionadores de ODE.** :citet:`Karras.Aittala.Aila.ea.2022` inyectan una pequeña cantidad de ruido antes de cada paso de Heun, mientras que el muestreo Restart :cite:`Xu.Deng.Cheng.ea.2023` alterna la integración determinista de la ODE con saltos más grandes de adición de ruido hacia adelante para reducir el error de discretización acumulado.

<!--en:c02f2f27-->
**Inversión exacta.** Como la inversión DDIM (:numref:`sec_diffusion-samplers`) acumula error de discretización bajo guiado sin clasificador, la inversión con texto nulo :cite:`Mokady.Hertz.Aberman.ea.2023` optimiza el embedding incondicional en torno a una trayectoria no guiada, mientras que EDICT :cite:`Wallace.Gokul.Naik.2023` emplea transformaciones afines acopladas para lograr invertibilidad exacta.

<!--en:d5ace9b1-->
**Problemas inversos sin reentrenamiento.** En problemas inversos lineales como la eliminación de desenfoque o la superresolución, Diffusion Posterior Sampling (DPS) :cite:`Chung.Kim.Mccann.ea.2023` aproxima el gradiente de la verosimilitud de la medida en la media a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t)$, y DDRM :cite:`Kawar.Elad.Ermon.ea.2022` opera en el dominio espectral del operador de medida.

<!--en:01e8f000-->
## Programaciones, ponderación y verosimilitud

<!--en:d3bf9c07-->
**Varianzas inversas aprendidas.** Junto con la programación coseno (:numref:`sec_diffusion-gaussian-paths`), :citet:`Nichol.Dhariwal.2021` parametrizan la varianza inversa como una interpolación aprendida entre $\tilde\beta_k$ y $\beta_k$ entrenada sobre la cota variacional.

<!--en:ad9f0f6f-->
**Ponderación Min-SNR.** :citet:`Hang.Gu.Li.ea.2023` ponderan el error cuadrático sobre la imagen limpia con $\min(\mathrm{SNR}_t, \gamma)$ (lo que equivale a ponderar el error del ruido con $\min(1, \gamma e^{-\lambda})$), de modo que los pasos de bajo ruido no dominen las actualizaciones del gradiente.

<!--en:189c8f12-->
**Optimización de la verosimilitud.** Los modelos de difusión variacional (VDM) :cite:`Kingma.Salimans.Poole.ea.2021` optimizan la programación del ruido para minimizar la varianza del estimador de la ELBO; :citet:`Song.Durkan.Murray.ea.2021` deducen la programación de ponderación por verosimilitud para el score matching en tiempo continuo; y :citet:`Zheng.Lu.Chen.ea.2023` mejoran el entrenamiento y la evaluación de la verosimilitud exacta para la ecuación diferencial ordinaria de flujo de probabilidad.

<!--en:6e0a285c-->
## Variables latentes, texto y video

<!--en:2b27eb53-->
**Condicionamiento por texto.** Los grandes modelos de texto a imagen se condicionan con codificadores de texto congelados como CLIP :cite:`radford2021learning` o T5 :cite:`raffel2020exploring` mediante atención cruzada (:numref:`sec_diffusion-latent`) o autoatención conjunta de imagen y texto :cite:`Esser.Kulal.Blattmann.ea.2024`; :citet:`saharia2022photorealistic` mostraron que aumentar la escala del codificador de texto mejora la alineación con el prompt más que ampliar la U-Net.

<!--en:e46427f5-->
**Alineación de representaciones y autocodificadores.** REPA :cite:`Yu.Kwak.Jang.ea.2025` acelera el entrenamiento de los DiT latentes al alinear los estados ocultos intermedios con un codificador visual preentrenado. Los Deep Compression Autoencoders (DC-AE) :cite:`Chen.Cai.Chen.ea.2025` aumentan el submuestreo espacial más allá de $8\times$, mientras que los autocodificadores de representaciones :cite:`Zheng.Ma.Tong.ea.2026` combinan un codificador semántico congelado (como DINO) con un decodificador aprendido.

<!--en:f2481849-->
**Generación de video.** Los modelos de difusión de video aplican autocodificadores espaciotemporales 3D y atención factorizada o conjunta en el espacio y el tiempo :cite:`Ho.Salimans.Gritsenko.ea.2022,Blattmann.Dockhorn.Kulal.ea.2023,Polyak.Zohar.Brown.ea.2024`.

<!--en:0456db4f-->
## Generación en pocos pasos

<!--en:90de5be8-->
**Destilación progresiva y de guiado.** La destilación progresiva :cite:`Salimans.Ho.2022` reduce iterativamente a la mitad el número de pasos de un maestro e introdujo la predicción de $\mathbf{v}$ para lograr estabilidad numérica con una SNR baja. :citet:`Meng.Rombach.Gao.ea.2023` destilan el guiado sin clasificador en una sola pasada condicionada a la escala de guiado $\gamma$.

<!--en:510cb2e1-->
**Consistencia y aplicaciones de flujo a gran escala.** El entrenamiento de consistencia mejorado (iCT) :cite:`Song.Dhariwal.2024` elimina el maestro en tiempo discreto, mientras que sCM :cite:`Lu.Song.2025` estabiliza el entrenamiento de consistencia en tiempo continuo a escala de ImageNet mediante trayectorias trigonométricas y normalización de la tangente. Improved MeanFlow :cite:`Geng.Lu.Wu.ea.2026` estima directamente las velocidades instantáneas por regresión, y :citet:`Boffi.Albergo.VandenEijnden.2025` analizan la autodestilación en las identidades eulerianas, lagrangianas y composicionales de las aplicaciones de flujo.

<!--en:cc839eee-->
## Difusión discreta

<!--en:ccc7c374-->
**Núcleos alternativos y reenmascaramiento.** El flow matching discreto :cite:`Gat.Remez.Shaul.ea.2024` formula la generación discreta mediante trayectorias de distribuciones de probabilidad en el símplex. Los núcleos de corrupción uniformes permiten revisar los tokens en cualquier paso, y :citet:`Sahoo.Deschenaux.Gokaslan.ea.2025` conectan la difusión discreta uniforme con la difusión gaussiana umbralizada. ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` introduce el reenmascaramiento en la difusión absorbente, y :citet:`Kim.Shah.Kontonis.ea.2025` demuestran el fuerte efecto del desenmascaramiento ordenado por confianza en tareas de razonamiento como el sudoku.

<!--en:badadf1b-->
**Modelos de lenguaje de difusión.** LLaDA :cite:`Nie.Zhu.You.ea.2025` entrena desde cero un modelo de lenguaje de difusión enmascarada de 8000 millones de parámetros, mientras que Dream :cite:`Ye.Xie.Zheng.ea.2025` se inicializa a partir de un checkpoint autorregresivo. La difusión por bloques :cite:`Arriola.Gokaslan.Chiu.ea.2025` combina la generación autorregresiva entre bloques con la difusión en paralelo dentro de cada bloque, y Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` añade la reutilización de la caché KV (:numref:`sec_kv-cache`). :citet:`Zheng.Chen.Mao.ea.2025` advierten que el muestreo Gumbel-max de 32 bits reduce artificialmente la temperatura de muestreo, lo que hace que la perplejidad generativa publicada parezca mejor de lo que es, a costa de la entropía de las muestras.

<!--en:224e09cf-->
## Postentrenamiento y aplicaciones más allá de la visión y el texto

<!--en:6f051c20-->
**Aprendizaje por refuerzo y optimización de preferencias.** DDPO :cite:`Black.Janner.Du.ea.2024` y Flow-GRPO :cite:`Liu.Liu.Liang.ea.2025` aplican actualizaciones de gradiente de política (:numref:`sec_rl_sequences`) a las transiciones inversas estocásticas de los modelos de difusión y de flujo. Diffusion-DPO :cite:`Wallace.Dang.Rafailov.ea.2024` adapta la optimización directa de preferencias al sustituir la log-verosimilitud intratable del modelo por la ELBO de difusión.

<!--en:aafea46a-->
**Audio, robótica y proteínas.** DiffWave :cite:`Kong.Ping.Huang.ea.2021` aplica la difusión a formas de onda de audio en bruto. Las políticas de difusión :cite:`Chi.Feng.Du.ea.2023` modelan trayectorias multimodales de acciones robóticas condicionadas a observaciones visuales y evitan así el fallo por promediado de modos propio de la regresión directa de políticas con MSE. Los modelos multimodales de proteínas :cite:`Campbell.Yim.Barzilay.ea.2024` difunden conjuntamente coordenadas atómicas 3D continuas y secuencias discretas de aminoácidos.

<!--en:f75d086a-->
[Discusiones](https://d2l.discourse.group/t/36894)
