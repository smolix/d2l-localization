<!--en:7902ddfd-->
# Lecturas complementarias

<!--en:34c6c7c0-->
Esta sección conecta los conceptos fundamentales del capítulo (estimación de la razón de densidades, formulaciones de divergencias, objetivos relativistas, penalizaciones del gradiente y postentrenamiento adversarial) con la literatura más amplia y con implementaciones de código abierto.

<!--en:2683e95e-->
## Puntos de partida recomendados y bases de código

<!--en:e2cac79e-->
1. **Convergencia local y penalizaciones del gradiente:** :citet:`Mescheder.Geiger.Nowozin.2018` demuestran el teorema de convergencia local citado en la :numref:`sec_gan_convergence` y muestran que las penalizaciones del gradiente centradas en cero ($R_1$ y $R_2$) estabilizan las actualizaciones alternadas de gradiente cerca del equilibrio, donde fallan el recorte de pesos y las penalizaciones centradas en uno (WGAN-GP). Su [repositorio de estabilidad de GAN](https://github.com/LMescheder/GAN_stability) incluye implementaciones de la Dirac-GAN y de los regularizadores $R_1$/$R_2$.

<!--en:16e9e296-->
2. **Modelo GAN de referencia modernizado (R3GAN):** :citet:`Huang.Gokaslan.Kuleshov.ea.2024` combinan la pérdida de emparejamiento relativista con penalizaciones $R_1 + R_2$ y bloques convolucionales modernos, y muestran que un objetivo bien regularizado elimina muchos de los estabilizadores arquitectónicos ad hoc de las GAN anteriores ([repositorio oficial de R3GAN](https://github.com/brownvc/R3GAN)).

<!--en:971361fe-->
3. **Métricas de evaluación (precisión, exhaustividad, FID, KID):** :citet:`Kynkaanniemi.Karras.Laine.ea.2019` introducen las métricas de precisión y exhaustividad $k$-NN de la :numref:`subsec_gan_precision_recall`, que separan la fidelidad de las muestras de la cobertura de modos. El [repositorio de StyleGAN3](https://github.com/NVlabs/stylegan3) :cite:`Karras.Aittala.Laine.ea.2021` ofrece implementaciones de referencia de FID, KID, precisión y exhaustividad a escala completa.

<!--en:fda0b759-->
4. **Destilación adversarial de difusión:** DMD2 :cite:`Yin.Gharbi.Park.ea.2024` combina la destilación de score por emparejamiento de distribuciones con un discriminador entrenado frente a imágenes reales, lo que permite que un generador estudiante de un solo paso supere a su maestro de difusión de múltiples pasos.

<!--en:e9b7586f-->
5. **Visualización interactiva y panorámicas históricas:** El [tutorial de NIPS 2016](https://arxiv.org/abs/1701.00160) :cite:`Goodfellow.2016` y la [lista de verificación ganhacks](https://github.com/soumith/ganhacks) recogen las primeras heurísticas para el entrenamiento de las GAN, mientras que [GAN Lab](https://poloclub.github.io/ganlab/) :cite:`Kahng.Thorat.Chau.ea.2018` visualiza en el navegador la dinámica 2D del generador y el discriminador. En un benchmark a gran escala, :citet:`Lucic.Kurach.Michalski.ea.2018` demuestran que muchos objetivos adversariales (:numref:`sec_gan_objectives`) alcanzan una FID comparable cuando disponen del mismo presupuesto de optimización de hiperparámetros.

<!--en:9a32726f-->
## Objetivos y dinámica minimax

<!--en:0ad069d1-->
- **Esquemas de codificación de la GAN de mínimos cuadrados (LSGAN):** En la :numref:`sec_gan_objectives` vimos que el discriminador de mínimos cuadrados 0-1 evalúa $\tfrac14 \chi^2(p \,\|\, m)$. :citet:`Mao.Li.Xie.ea.2017` analizan etiquetas objetivo generales $b$ (real), $a$ (falsa) y $c$ (objetivo del generador), y muestran que, en el crítico óptimo, el objetivo del generador se reduce a $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$, un múltiplo positivo de la misma divergencia $\chi^2$ para cualquier $b \neq a$.

<!--en:66c091ce-->
- **Activaciones de salida para las $f$-GAN:** Para garantizar que la salida $t$ del crítico pertenezca al dominio donde la conjugada convexa $f^*(t)$ es finita (:numref:`sec_gan_objectives`), :citet:`Nowozin.Cseke.Tomioka.2016` aplican activaciones de salida $t(v)$ específicas de cada dominio a la salida sin procesar $v$ de la red: la identidad para la KL directa, $-e^{-v}$ para la KL inversa ($t < 0$) y $\log 2 - \mathrm{softplus}(-v)$ para la divergencia de Jensen-Shannon ($t < \log 2$).

<!--en:5d940e57-->
- **Divergencias relativistas generales:** :citet:`Jolicoeur-Martineau.2020` demuestra que el valor óptimo calibrado del objetivo de emparejamiento relativista (:numref:`sec_gan_relativistic`) define una divergencia válida para cualquier función de pago cóncava $\ell$ que satisfaga $\ell(0) = 0$, $\ell'(0) \neq 0$ y $\sup_{t > 0} \ell(t) > 0$.

<!--en:83ff3113-->
- **Algoritmos de optimización para problemas minimax bilineales:** En el problema bilineal $\min_\theta \max_\psi \theta\psi$, el descenso de gradiente simultáneo con tamaño de paso $h$ amplifica la distancia al origen en un factor de $\sqrt{1 + h^2}$ en cada paso. El método de *extragradiente* :cite:`Korpelevich.1976` evalúa el gradiente en un punto de prueba anticipado y contrae la distancia en un factor de $\sqrt{1 - h^2 + h^4} < 1$ para $0 < h < 1$. El *descenso de gradiente optimista* :cite:`Daskalakis.Ilyas.Syrgkanis.ea.2018` aproxima esa anticipación con el gradiente del paso anterior, y el momentum negativo :cite:`Gidel.Askari-Hemmat.Pezeshki.ea.2019` estabiliza las actualizaciones alternadas. Mientras que estos métodos modifican el optimizador, las GAN de imágenes a gran escala modifican, en cambio, el objetivo mediante las penalizaciones del gradiente $R_1$/$R_2$ (:numref:`sec_gan_convergence`).

<!--en:6dbea5a1-->
## Discrepancias fijas frente a aprendidas

<!--en:cef17807-->
¿Se puede entrenar un generador directamente respecto a una distancia fija entre dos muestras sin una red crítica? Las Generative Moment Matching Networks :cite:`Li.Swersky.Zemel.2015` minimizan la MMD con núcleo fijo (:numref:`sec_gan_objectives`), Implicit Maximum Likelihood Estimation (IMLE) :cite:`Li.Malik.2018` empareja cada ejemplo real con la muestra generada más cercana para evitar la omisión de modos y los generadores Sliced Wasserstein :cite:`Deshpande.Zhang.Schwing.2018` promedian distancias de transporte óptimo 1D sobre proyecciones aleatorias. Sin embargo, en imágenes naturales, los núcleos fijos en el espacio de píxeles y las proyecciones aleatorias tienen dificultades para capturar diferencias perceptuales, lo que motiva el aprendizaje adversarial de núcleos en MMD-GAN :cite:`Li.Chang.Cheng.ea.2017,Binkowski.Sutherland.Arbel.ea.2018`.

<!--en:acd8039a-->
## Arquitecturas, espacios de características y eficiencia de datos

<!--en:cff84a2d-->
- **Evolución arquitectónica (2015-2021):** Entre DCGAN :cite:`Radford.Metz.Chintala.2015` y R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`, los avances arquitectónicos abordaron la estabilidad del entrenamiento y la síntesis de alta resolución: el crecimiento progresivo :cite:`Karras.Aila.Laine.ea.2017`, la normalización espectral y la autoatención en SAGAN y BigGAN :cite:`Miyato.Kataoka.Koyama.ea.2018,Zhang.Goodfellow.Metaxas.ea.2019,Brock.Donahue.Simonyan.2019`, así como la red de transformación latente, la modulación/desmodulación de estilo y el remuestreo sin aliasing de StyleGAN :cite:`Karras.Laine.Aila.2019,Karras.Laine.Aittala.ea.2020,Karras.Aittala.Laine.ea.2021`.

<!--en:65c9d879-->
- **Espacios de características y escollos de las métricas:** :citet:`Kynkaanniemi.Karras.Aittala.ea.2023` muestran que las características de Inception-v3 están fuertemente condicionadas por las fronteras de clase de ImageNet, mientras que las características autosupervisadas de DINOv2 se alinean mejor con los juicios perceptuales humanos :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Karras.Aittala.Kynkaanniemi.ea.2024`. Además, el redimensionamiento de imágenes con aliasing puede distorsionar la FID :cite:`Parmar.Zhang.Zhu.2022`, y el sesgo de la FID en muestras finitas escala como $O(1/n)$ con una pendiente que depende del modelo :cite:`Chong.Forsyth.2020`.

<!--en:4d1bda5c-->
- **Características preentrenadas en el crítico:** Projected GAN :cite:`Sauer.Chitta.Muller.ea.2021` y StyleGAN-T :cite:`Sauer.Karras.Laine.ea.2023` aplican cabezales discriminadores ligeros sobre redes troncales de visión preentrenadas y congeladas, lo que acelera la convergencia; en estos casos, la evaluación debe emplear siempre un extractor de características independiente.

<!--en:caecb887-->
- **Amortización de las penalizaciones del gradiente:** Como $R_1$ y $R_2$ requieren retropropagación de segundo orden a través del crítico, StyleGAN2 evalúa la penalización solo una vez cada 16 minilotes (*regularización perezosa*, :citet:`Karras.Laine.Aittala.ea.2020`), mientras que el postentrenamiento de grandes modelos de difusión de video aproxima $R_1$ mediante diferencias finitas bajo pequeñas perturbaciones gaussianas de la entrada :cite:`Lin.Xia.Ren.ea.2025`.

<!--en:42142a37-->
- **Aumento de datos sin fugas:** En conjuntos de datos pequeños, los críticos memorizan rápidamente las imágenes de entrenamiento (:numref:`sec_dcgan`). Adaptive Discriminator Augmentation (ADA) :cite:`Karras.Aittala.Hellsten.ea.2020` y DiffAugment :cite:`Zhao.Liu.Lin.ea.2020` aplican transformaciones invertibles *sin fugas* tanto a las imágenes reales como a las generadas dentro del camino del gradiente, lo que evita el sobreajuste del crítico sin corromper la distribución objetivo.

<!--en:84f41cf8-->
## Condicionamiento, traducción y sistemas híbridos modernos

<!--en:2a5e6f9e-->
- **Capas de modulación de características:** La modulación afín por canales $a(c) \odot h + b(c)$ de la :numref:`sec_gan_conditional` aparece como Conditional Batch Normalization :cite:`De-Vries.Strub.Mary.ea.2017`, FiLM :cite:`Perez.Strub.De-Vries.ea.2018`, Adaptive Instance Normalization (AdaIN) para la transferencia de estilo :cite:`Huang.Belongie.2017` y SPADE con variación espacial para la generación semántica de imágenes :cite:`Park.Liu.Wang.ea.2019`.

<!--en:d13d9eec-->
- **Traducción de imagen a imagen emparejada y no emparejada:** Pix2pix :cite:`Isola.Zhu.Zhou.ea.2017` combina un generador U-Net con un discriminador por parches (PatchGAN) para dar mayor nitidez a las reconstrucciones $L_1$. CycleGAN :cite:`Zhu.Park.Isola.ea.2017` extiende la traducción a dominios no emparejados al imponer consistencia cíclica ($F(G(x)) \approx x$), aunque las aplicaciones con consistencia cíclica pueden ocultar información de origen en perturbaciones esteganográficas de alta frecuencia cuando los dominios difieren en entropía :cite:`Chu.Zhmoginov.Sandler.2017`.

<!--en:900beb96-->
- **Tokenizadores, destilación en pocos pasos y vocoders:** En los tokenizadores visuales (VQGAN, ViTok), las pérdidas adversariales del decodificador sacrifican el PSNR píxel a píxel a cambio de calidad perceptual en la reconstrucción :cite:`Esser.Rombach.Ommer.2021,Hansen-Estruch.Yan.Chung.ea.2025,Hansen-Estruch.Chen.Ramanujan.ea.2026`. En la destilación de difusión, LADD :cite:`Sauer.Boesel.Dockhorn.ea.2024` (usado en FLUX.1-schnell, :citet:`BlackForestLabs.2024`) y SDXL-Lightning :cite:`Lin.Wang.Yang.2024` aplican discriminadores directamente en el espacio latente o en el espacio de parches, mientras que MeanFlow :cite:`Geng.Deng.Bai.ea.2025` y los modelos de consistencia en tiempo continuo :cite:`Lu.Song.2025` exploran objetivos de regresión en pocos pasos sin crítico. En síntesis de voz, RAF :cite:`Lee.Choi.2026` mejora BigVGAN :cite:`Lee.Ping.Ginsburg.ea.2023` con el objetivo de emparejamiento relativista de la :numref:`sec_gan_relativistic`.

<!--en:d598dcf4-->
- **Modelos de verosimilitud como críticos implícitos (DDO):** Direct Discriminative Optimization :cite:`Zheng.Chen.Chen.ea.2025` aplica un ajuste fino a un modelo de verosimilitud o de difusión $q_\theta$ frente a una copia de referencia congelada $q_{\textrm{ref}}$ al parametrizar el propio crítico como el logaritmo de la razón de verosimilitudes $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$, lo que elimina la necesidad de una red discriminadora independiente (ejercicio :exref:`ex_adversarial-losses-ddo-plays-log-loss`).

<!--en:78ea4de4-->
[Discusiones](https://d2l.discourse.group/t/36874)
