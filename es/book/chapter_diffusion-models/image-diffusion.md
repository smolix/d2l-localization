<!--en:27f116f9-->
# Difusión para imágenes

<!--en:9cb27159-->
La regresión de velocidad, la ecuación diferencial ordinaria de flujo de probabilidad y la cadena ancestral de la :numref:`sec_diffusion-gaussian-paths` y la :numref:`sec_diffusion-integration` se aplican en cualquier dimensión $d$. Pasar del plano ($d = 2$) a imágenes de Fashion-MNIST de $28 \times 28$ ($d = 784$) introduce cuatro componentes prácticos:

<!--en:25684d19-->
1. **Arquitectura:** Una U-Net multirresolución :cite:`Ronneberger.Fischer.Brox.2015,ho2020denoising` que combina un cuello de botella de baja resolución de $7 \times 7$ para la estructura global de la imagen con conexiones de salto a resolución completa para el detalle espacial fino, condicionada a los embeddings de tiempo y de clase en cada bloque residual.

<!--en:1503cba9-->
2. **Receta de entrenamiento:** Media móvil exponencial (EMA) de los parámetros del modelo y *dropout de etiquetas* aleatorio durante el entrenamiento, para que una sola red aprenda tanto el campo de velocidades condicional como el no condicional.

<!--en:b70055c9-->
3. **Evaluación:** La distancia de Fréchet (FD) :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` entre las distribuciones de características reales y generadas que extrae un clasificador de dominio, calibrada respecto a su suelo de referencia para muestras finitas.

<!--en:579cb42d-->
4. **Guiado:** *Guiado sin clasificador* (en inglés, classifier-free guidance, CFG) :cite:`Dhariwal.Nichol.2021,Ho.Salimans.2022`, que extrapola a lo largo de la diferencia entre las predicciones condicional y no condicional para intercambiar diversidad de las muestras por tipicidad de clase.

<!--en:4b6d1696-->
Implementamos y medimos los cuatro componentes en Fashion-MNIST con una U-Net de 1.2 millones de parámetros que se puede entrenar en una sola GPU.

<!--en:eaad75ed-->
## La U-Net de eliminación de ruido

<!--en:bddf861d-->
### Conexiones de salto, resoluciones y el embedding de tiempo

<!--en:d786d18b-->
La red de la :numref:`sec_diffusion-gaussian-paths`, `TimeMLP`, recibía un punto y un instante de tiempo y devolvía un punto del mismo tamaño. Una red para imágenes mantiene este contrato: recibe una imagen ruidosa $\mathbf{x}_t$ y el tiempo $t$, y devuelve una predicción de la misma forma, en este caso la velocidad. Las convoluciones se adaptan bien a las imágenes, pero una pila de convoluciones de $3 \times 3$ a resolución completa hace que cada píxel de salida dependa de una ventana pequeña de la entrada, mientras que con mucho ruido la red debe decidir a partir de toda la imagen si una mancha borrosa es un zapato o un bolso.

<!--en:ad467f8a-->
La U-Net trabaja a varias resoluciones. Un codificador reduce la resolución a la mitad dos veces, de $28 \times 28$ a $14 \times 14$ y luego a $7 \times 7$, y duplica los canales una vez, de 64 a 128, de modo que una convolución de $3 \times 3$ en el nivel inferior abarca casi toda la imagen; un decodificador vuelve a aumentar la resolución hasta $28 \times 28$. El cuello de botella por sí solo perdería el detalle fino, como el borde de una manga o las rayas de una zapatilla, por lo que en cada resolución el decodificador recibe además las características del codificador de esa misma resolución, concatenadas con las suyas propias. Estas *conexiones de salto* (en inglés, skip connections) dan a la red su forma de U (:numref:`fig_diffusion-unet`). Ronneberger et al. la diseñaron para segmentar estructuras en imágenes de microscopio, una tarea que pide una etiqueta por píxel: una salida del tamaño de la entrada que depende tanto de la imagen completa como del detalle en cada píxel. Un modelo de eliminación de ruido exige lo mismo.

<!--en:74a12e60-->
![La U-Net de esta sección. Dos etapas de submuestreo, un cuello de botella de $7 \times 7$ y dos etapas de sobremuestreo, con conexiones de salto que concatenan las características del codificador con las del decodificador en la misma resolución. El tiempo y la etiqueta de clase se convierten en embeddings, pasan por un pequeño MLP y se suman dentro de cada bloque.](../img/mdl-diffusion-unet.svg)

<!--en:ffc3e4b4-->
Una sola red elimina el ruido en todos los niveles de ruido, y la mejor predicción cambia según ese nivel: cerca de $t = 0$ la imagen limpia es casi igual a la entrada, mientras que en $t = 1$ solo se puede estimar como un promedio de muchas imágenes. Por tanto, el tiempo entra en cada bloque. La función `d2l.time_embedding` de la :numref:`sec_diffusion-denoising` transforma $t$ en senos y cosenos a 64 frecuencias, espaciadas geométricamente de 1 a 64 radianes por unidad de tiempo. Es la misma construcción que las codificaciones posicionales de la :numref:`sec_positional-information`, pero con frecuencias elegidas para tiempos entre 0 y 1 en lugar de posiciones de hasta miles, de modo que niveles de ruido cercanos obtengan características claramente distintas. Un MLP de dos capas las convierte en un único vector, y cada bloque suma una proyección aprendida de ese vector a sus mapas de características, con un sesgo por canal.

<!--en:02724180-->
Cada bloque aplica dos convoluciones de $3 \times 3$ con normalización por grupos (en inglés, group normalization), suma entre ambas una proyección del embedding de condicionamiento y mantiene una conexión residual alrededor de las dos. La normalización por grupos calcula sus estadísticas sobre grupos de canales dentro de una misma imagen, de modo que, a diferencia de la normalización por lotes, no mezcla las estadísticas de imágenes con distintos niveles de ruido.

<!--en:eb29fac0-->
`d2l.Conv` es `nnx.Conv` con pesos y sesgos extraídos de $U(-a, a)$, donde $a = 1/\sqrt{\textrm{fan-in}}$, igual que hace `d2l.Linear` en las capas densas, en lugar de la configuración predeterminada de Flax con pesos de distribución normal de LeCun y sesgos nulos.

<!--en:bf715ecd-->
La U-Net desciende hasta $7 \times 7$ mediante dos convoluciones con stride 2 y vuelve a subir mediante sobremuestreo por vecino más cercano hasta el tamaño de cada conexión de salto.

<!--en:e36c3e4b-->
¿Dónde guarda sus parámetros una red así y dónde concentra el cómputo? Una convolución de $3 \times 3$ tiene los mismos pesos a cualquier resolución, pero se ejecuta una vez por píxel, de modo que la misma capa cuesta dieciséis veces más en $28 \times 28$ que en $7 \times 7$. Construimos la red con 64 canales a resolución completa y diez clases, y contamos tanto los parámetros como el cómputo en cada resolución.

<!--en:5f11c1a9-->
Los dos niveles inferiores concentran cuatro quintas partes de los parámetros y consumen dos quintas partes de la aritmética; el nivel de resolución completa contiene una sexta parte de los parámetros y consume más de la mitad. En $7 \times 7$, el cuello de botella tiene el 38 % de los pesos con solo el 8 % de las operaciones de multiplicación y suma. La profundidad a baja resolución es barata, y por eso una U-Net coloca sus capas más anchas en la parte inferior. Una evaluación de la red cuesta unos doscientos cincuenta millones de operaciones de multiplicación y suma, una cifra que conviene recordar cuando contemos cuántas evaluaciones requiere una muestra.

<!--en:7d6a41f2-->
Esta es una U-Net deliberadamente sencilla. Sus 1.2 millones de parámetros son una trigésima parte de los 35.7 millones del modelo para CIFAR-10 de :citet:`ho2020denoising`. Aquel modelo trabaja a cuatro resoluciones con dos bloques residuales en cada una y añade autoatención en $16 \times 16$ y dropout; además, el código publicado inicializa a cero la última convolución de cada bloque para que cada uno comience comportándose como su camino de salto. Aquí no usamos ninguno de esos elementos, y las muestras que siguen ya son prendas reconocibles. Desde 2024, la mayoría de los nuevos generadores de imágenes de gran tamaño han sustituido la U-Net por un Transformer sobre parches de una imagen comprimida, condicionado a un prompt de texto en lugar de a una clase (:numref:`sec_diffusion-latent`); el resto de esta sección se aplica sin cambios.

<!--en:8dbecdbc-->
### Condicionamiento por clase

<!--en:bdc05c46-->
Una etiqueta de clase es una entrada más, y la U-Net ya tiene un lugar para ese tipo de entradas: el embedding que cada bloque suma a sus características. Una tabla con un vector aprendido por clase proporciona el vector de la etiqueta, que se suma a las características temporales antes del MLP. La tabla tiene una fila adicional, la *etiqueta nula* $\varnothing$ (aquí el índice 10), que representa «sin clase especificada».

<!--en:c6f1203e-->
Durante el entrenamiento sustituimos cada etiqueta por la etiqueta nula con probabilidad $0.1$, un paso llamado *dropout de etiquetas*. Así, la misma red aprende dos predicciones: $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$, la velocidad de las imágenes de la clase $c$, y $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, \varnothing)$, la velocidad de todo Fashion-MNIST, entrenada con uno de cada diez ejemplos. ¿Por qué enseñar a una red a ignorar la etiqueta que recibe? El guiado, al final de esta sección (:numref:`subsec_diffusion-images-guided`), necesita la predicción sin etiqueta como nivel de referencia para la predicción con etiqueta, y el dropout de etiquetas la proporciona dentro de la misma red casi sin costo. :citet:`Ho.Salimans.2022` comprobaron que tasas de dropout de $0.1$ y $0.2$ funcionan mejor que $0.5$: un nivel de referencia necesita menos datos que las predicciones a las que sirve.

<!--en:a9246ac1-->
Un muestreador integra un campo que depende solo de $(\mathbf{x}, t)$. La función `conditional` fija las etiquetas $c$ de un lote y convierte la red en el campo $(\mathbf{x}, t) \mapsto \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c)$.

<!--en:da03adbc-->
## Entrenamiento y muestreo

<!--en:d3627ede-->
### La pérdida y el costo

<!--en:675be86d-->
La pérdida es la misma de la :numref:`sec_diffusion-gaussian-paths`, pero con
imágenes en lugar de puntos. Extraemos una imagen limpia $\mathbf{x}_0$ en
$[-1, 1]$ con su etiqueta, un tiempo $t$ uniforme en $[0, 1]$ y ruido
$\boldsymbol{\epsilon}$, y formamos
$\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon}$ en la
trayectoria lineal. La salida de la red se ajusta por regresión a la velocidad
condicional $\boldsymbol{\epsilon} - \mathbf{x}_0$, con el error cuadrático
promediado sobre los píxeles. La única incorporación es el dropout de
etiquetas, que `batch_fn` aplica a cada lote de 128 imágenes.

<!--en:3a912870-->
La función `d2l.train_regression` de la :numref:`sec_diffusion-denoising`
ejecuta Adam sobre esta pérdida y devuelve la red entrenada, una media móvil de
sus pesos y las pérdidas. Usamos una tasa de aprendizaje constante de $10^{-3}$
durante 15 000 actualizaciones; :citet:`ho2020denoising` entrenaron con
$2 \cdot 10^{-4}$ durante 800 000 actualizaciones, más de cincuenta veces más.

<!--en:cc23ff34-->
El entrenamiento es la parte más barata de esta sección. Hace pasar
$15{,}000 \times 128 \approx 1.9$ millones de imágenes hacia adelante y hacia
atrás por la red. Las muestras que generamos a continuación, algunas con mil
pasos cada una, requieren unos 20 millones de evaluaciones: tres veces y media
el cómputo aritmético del entrenamiento, contando cada pasada hacia atrás como
dos hacia adelante. Generar muestras con un modelo de difusión puede costar más
que enseñarle a generarlas, y gran parte del resto de este capítulo trata sobre
cómo reducir ese costo. En una RTX 4090 la sección se ejecuta en menos de una
hora; en una CPU tardaría muchas horas. Quien no disponga de una GPU puede
evaluar 1000 muestras en lugar de 5000 y comparar el resultado con el valor de
referencia para 1000 imágenes, que calculamos más abajo.

<!--en:b3078e83-->
La pérdida por píxel, promediada en bloques de 100 actualizaciones, desciende
de aproximadamente 0.5 a cerca de 0.2, y recorre la mayor parte de ese tramo
durante las primeras mil actualizaciones. Se estabiliza muy por encima de cero
porque su cota inferior es la varianza condicional del valor objetivo de
velocidad (:numref:`sec_diffusion-gaussian-paths`): para valores grandes de
$t$, muchas imágenes limpias son compatibles con una misma imagen ruidosa.

<!--en:04def3e0-->
### Muestras y predicciones

<!--en:5662be3d-->
Para muestrear, `d2l.make_pred` de la :numref:`sec_diffusion-integration`
convierte un campo en un predictor de la imagen limpia y del ruido, y
`d2l.ode_sample` integra la ecuación diferencial ordinaria de flujo de
probabilidad desde $t = 1$ hasta $t = 0$, aquí con 50 pasos de Euler. La
función `generate` recibe el campo como argumento, `conditional` por defecto;
el guiado pasará otro. Genera $n$ imágenes por bloques, donde la $i$-ésima
pertenece a la clase $i \bmod 10$. Su ruido inicial proviene de una semilla, 0
salvo que indiquemos lo contrario, de modo que dos llamadas con la misma
semilla difieren únicamente en lo que cambiemos entre ellas.

<!--en:124974fe-->
Cada columna contiene cuatro muestras de una misma clase. La mayoría son
ejemplos reconocibles de la clase solicitada, con formas, estampados y
tonalidades variados; algunas están mal formadas, y las camisas, los suéteres y
los abrigos resultan difíciles de distinguir entre sí, al igual que en las
imágenes reales.

<!--en:2edc7e6d-->
Un muestreador hace a la red la misma pregunta en cada nivel de ruido: ¿qué
imagen limpia hay detrás de esta? Para ver qué es capaz de responder todavía en
cada nivel, la primera fila de la figura siguiente añade ruido a una imagen de
prueba, un botín, en seis instantes de la trayectoria lineal. La segunda fila
muestra la imagen limpia
$\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$
que la red implica en cada uno de ellos, dada la etiqueta. Podemos anticipar
ambos extremos de la segunda fila. En $t = 0$, la entrada es la propia imagen.
En $t = 1$ es ruido puro, y una red entrenada con error cuadrático predice la
media a posteriori (:numref:`sec_diffusion-denoising`) dado lo único que queda,
la etiqueta: la imagen de entrenamiento media de la clase. Las dos primeras
filas impresas dan la raíz de la distancia cuadrática media por píxel de cada
$\hat{\mathbf{x}}_0$ respecto a la imagen original y respecto a esa media.

<!--en:b00d9f06-->
La tercera fila se centra en el propio muestreador. Parte de ruido nuevo, da
los 50 pasos de Euler de `euler50` hacia un botín y, en
$t = 1, 0.8, \ldots, 0.2$, registra la imagen limpia que la red implica por el
camino. La columna $t = 0$ contiene la muestra terminada, y la última fila
impresa indica la distancia de cada predicción respecto a ella.

<!--en:ada20c17-->
Ambos extremos resultan como habíamos previsto: en $t = 1$, la predicción queda
a menos de 0.07 del botín medio y a más de 0.4 de la imagen original. En los
valores intermedios, la red ve mejor que nuestros ojos. En $t = 0.6$ cuesta
distinguir el botín entre el ruido, pero la predicción conserva su contorno y
se sitúa a menos de 0.2 de este botín, frente a más de 0.4 del botín medio. El
detalle desaparece primero y el contorno al final.

<!--en:0232c0a7-->
Un muestreador recorre los niveles en orden inverso, y la tercera fila muestra
qué produce ese orden. En $t = 1$, la predicción es el botín medio borroso, a
una distancia de entre 0.3 y 0.4 de la muestra en la que se convertirá. Al
llegar a $t = 0.6$, ya se encuentra a entre 0.12 y 0.14 de esa muestra y tiene
su contorno definitivo, aunque la imagen a partir de la cual se calcula siga
siendo seis partes de ruido por cuatro de botín. Los pasos restantes definen
los bordes y añaden sombreado y textura. Una muestra fija su forma pronto y su
superficie al final; el ejercicio :exref:`ex_image-diffusion-guidance-interval`
aprovecha esta propiedad.

<!--en:16751782-->
### La media móvil

<!--en:79b7a0c8-->
Muestreamos a partir de `ema`, una media móvil de los pesos, y no a partir de
los pesos de la última actualización. Con una tasa de aprendizaje constante,
los iterados de Adam no se estabilizan: cada actualización arrastra el ruido de
su minilote, de modo que los iterados oscilan en una nube alrededor de una
buena región, y el promedio de los iterados recientes queda más cerca de su
centro :cite:`Polyak.Juditsky.1992`. La clase `d2l.EMA` de la
:numref:`sec_dcgan` mantiene una media móvil exponencial. Tras cada
actualización, desplaza la media un pequeño paso hacia los pesos actuales,

<!--en:7b84e9b9-->
de modo que los pesos de hace $n_{1/2}$ actualizaciones pesan la mitad que los
actuales; $n_{1/2}$ es la *semivida* (en inglés, half-life). Usamos
$n_{1/2} = 1000$, lo que reduce la diferencia en un 0.07 % en cada
actualización. Los artículos y bibliotecas suelen especificar en su lugar el
*decaimiento* (en inglés, decay) $2^{-1/n_{1/2}}$, aquí 0.9993, por lo que
conviene saber convertir entre ambos.

<!--en:cae34e39-->
La semivida debe adecuarse a la duración del entrenamiento. Si es demasiado
corta, la media conserva el ruido de los últimos pasos; si es demasiado larga,
arrastra pesos iniciales aún lejos de la buena región.
:citet:`ho2020denoising` usan un decaimiento de 0.9999, una semivida de unas
7000 actualizaciones en un entrenamiento de 800 000. Cuánto ayuda esta media es
lo primero que mediremos en cuanto dispongamos de una medida.

<!--en:9492db63-->
## Medición de la calidad de las muestras

<!--en:d4afab61-->
### Distancia de Fréchet en características aprendidas

<!--en:7f521943-->
Una cuadrícula de cuarenta muestras permite ver si estas resultan verosímiles,
pero no indica si 5000 muestras tienen la variedad adecuada, si hay demasiados
bolsos y muy pocas sandalias, ni cuál de dos modelos aparentemente buenos es
mejor. Para ello necesitamos un número que compare la distribución de las
muestras con la de las imágenes reales.

<!--en:ea00bf76-->
El espacio de píxeles no es adecuado para esta comparación: desplazar una
zapatilla dos píxeles aleja mucho la imagen en distancia euclidiana sin
cambiar lo que representa. Por tanto, comparamos las imágenes en el espacio de
características de un clasificador, donde las imágenes con contenido similar
quedan cerca entre sí. La *distancia de Fréchet* (FD) de
:citet:`Heusel.Ramsauer.Unterthiner.ea.2017` ajusta las gaussianas
$\mathcal{N}(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ y
$\mathcal{N}(\boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q)$ a las características
de las imágenes reales y generadas, y devuelve el cuadrado de la distancia de
Wasserstein-2 entre ellas, dada en la :numref:`sec_dcgan`:

<!--en:21a52f9e-->
El primer término crece cuando la muestra promedio difiere de la imagen real
promedio, por ejemplo, cuando una clase se genera con demasiada frecuencia; el
segundo, cuando difiere la dispersión, por ejemplo, cuando todos los abrigos
generados se parecen entre sí. Ambos se anulan solo si las dos gaussianas
coinciden.

<!--en:1fdd92fe-->
Las puntuaciones publicadas, llamadas FID, utilizan las características de una
red Inception entrenada en ImageNet. Como en la :numref:`sec_dcgan`, en su
lugar entrenamos la nuestra: `d2l.FeatureCNN`
(:numref:`subsec_utils_feature_cnn`), un pequeño clasificador convolucional
con 128 características, entrenado en Fashion-MNIST durante 15 épocas con el
canal de gris repetido tres veces. Como la red de características es propia,
llamamos FD a esta puntuación y nunca la comparamos con valores publicados.
`fashion_feature_cnn` la entrena y `fd_features` calcula las características
de las imágenes de 1000 en 1000; el cabezal de la red asigna una clase a cada
imagen.

<!--en:97bde827-->
La red de características clasifica correctamente alrededor del 93 % de las
imágenes de prueba, de modo que sus características separan bien las clases.
`fd_and_agreement` calcula la FD de un conjunto de muestras respecto a las
características de referencia, junto con su *concordancia de clase* (en
inglés, class agreement), es decir, la fracción de muestras que la red de
características asigna a la clase solicitada. Evaluamos 5000 muestras frente a
las primeras 5000 imágenes de prueba.

<!--en:ee36f89d-->
Las muestras obtienen una FD de aproximadamente 0.8, y la red de
características asigna casi el 90 % de ellas a la clase solicitada. ¿Es buena
una FD de 0.8? Este valor depende de la red de características y del número de
imágenes, y por sí solo no indica nada; la siguiente subsección proporciona una
escala de referencia.

<!--en:826428ab-->
### Un valor de referencia para la distancia de Fréchet

<!--en:b9b4ebcb-->
Dos conjuntos de imágenes reales también presentan una FD positiva. Sus medias
muestrales y covarianzas difieren por azar, y la estimación por sustitución de
la :eqref:`eq_diffusion-fd` está sesgada al alza, sobre todo en el término de
la traza, en una cantidad aproximadamente proporcional a $1/n$ para $n$
imágenes por conjunto. Para ver cuán grande es este sesgo, evaluamos cinco
conjuntos disjuntos de imágenes reales de entrenamiento frente a las primeras
$n$ imágenes de prueba, el conjunto de referencia de las muestras, con
$n = 1{,}000$ y con $n = 5{,}000$. Llamamos al resultado el *valor de
referencia* de la FD para ese tamaño. Si el sesgo varía como $1/n$, el valor
con 5000 imágenes debería ser aproximadamente una quinta parte del obtenido
con 1000. Junto a él mostramos la distancia Inception con núcleo (en inglés,
kernel inception distance, KID) de :citet:`Binkowski.Sutherland.Arbel.ea.2018`,
una estimación insesgada del cuadrado de la discrepancia máxima de medias con
un núcleo cúbico sobre las mismas características (:numref:`sec_dcgan`), cuyo
valor esperado para dos conjuntos de imágenes reales es cero para todo $n$.

<!--en:cecc3788-->
La predicción se cumple: el valor de referencia es algo inferior a 0.9 con
1000 imágenes y de aproximadamente 0.17 con 5000, cinco veces menor. La KID no
tiene ese sesgo, pero es ruidosa: con 1000 imágenes sus cinco valores se
dispersan unas pocas centésimas a ambos lados de cero, de modo que un solo
valor aporta poca información, y con 5000 imágenes se dispersan unas pocas
milésimas. Los artículos publican la FD, así que este capítulo también la usa
y corrige su sesgo mediante comparación en lugar de aplicar una fórmula.

<!--en:3a84d934-->
En el resto del capítulo solo se comparan valores de FD obtenidos con el mismo
número de imágenes y la misma red de características. Se consideran iguales
dos FD de 5000 imágenes que difieran en menos de unos 0.05, la dispersión de
los cinco conjuntos reales; con 1000 imágenes esa dispersión es de 0.15 a 0.2.
Las secciones siguientes muestran el valor de referencia junto a sus
puntuaciones como el *suelo* (en inglés, floor), la puntuación que
alcanzaría en promedio un generador perfecto.

<!--en:3fba772a-->
Las muestras generadas, con un valor cercano a 0.8, se sitúan unas cinco veces
por encima del valor de referencia para 5000 imágenes; esa brecha corresponde
al error del modelo. Sin embargo, dos conjuntos de 1000 imágenes reales
obtienen una puntuación casi igual al compararse entre sí. Una distancia de
Fréchet sin indicar el número de imágenes carece de sentido.

<!--en:21555037-->
Con una escala de referencia, podemos preguntarnos cuánto ayuda la media móvil
y si un muestreador de mil pasos supera a cincuenta pasos de Euler. El
muestreador de mil pasos es la cadena ancestral de la
:numref:`sec_diffusion-integration`, ejecutada sobre la trayectoria con
preservación de varianza de :citet:`ho2020denoising`. La red se entrenó en la
trayectoria lineal, pero eso no importa: `make_pred` busca el instante en la
trayectoria propia de la red que tiene la misma relación señal-ruido y
reescala el resultado, de modo que cualquier red entrenada sirve para
cualquier trayectoria. La comparación es pareada: los tres muestreadores
parten del mismo ruido inicial, de modo que las diferencias entre realizaciones
aleatorias del ruido no influyen, y repetimos la comparación para tres
realizaciones.

<!--en:54aab2c8-->
Con tres semillas compartidas de ruido inicial, generamos ahora 5000 imágenes
a partir de los pesos EMA con `euler50`, de los pesos finales sin promediar
`net` con `euler50` y de los pesos EMA con `ancestral1000`, y comparamos sus
distancias de Fréchet frente a `f_test[:5000]`:

<!--en:942f7279-->
En esta red, los pesos de la última actualización son peores que su promedio
en todas las realizaciones, con una diferencia de 0.4 a 0.6, mientras que la
FD del promedio solo varía unas pocas centésimas entre realizaciones. Cuánto
peor resulte depende de dónde haya caído por azar la última actualización
dentro de su nube, y otra ejecución de entrenamiento caería en un punto
distinto. Un promedio de los últimos miles de actualizaciones depende mucho
menos de esa suerte, razón por la cual conviene muestrear a partir de él. La
cadena de mil pasos obtiene entre 0.1 y 0.2 menos que los cincuenta pasos de
Euler, de nuevo en todas las realizaciones. Al cambiar a la vez la
trayectoria, el muestreador y el número de pasos, mide el efecto combinado y
no el de cada factor por separado. Se trata de una ganancia modesta para
veinte veces más evaluaciones, por lo que en adelante mediremos con cincuenta
pasos de Euler.

<!--en:07cf17f8-->
## Guiado

<!--en:0dcbe776-->
### Regla de Bayes sobre los scores

<!--en:67bec9f5-->
Las muestras condicionales ya pertenecen a su clase casi el 90 % de las
veces. Algunas no lo hacen: las camisas, los suéteres y los abrigos
resultaban difíciles de distinguir. El control deslizante de la introducción
pide más: un muestreador que siga la etiqueta más de cerca que la red
entrenada. Para ver de dónde podría surgir un muestreador así, veamos qué
efecto tiene una etiqueta sobre un score. La regla de Bayes en el instante
$t$ dice $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})
/ p(c)$, donde $p_t(c \mid \mathbf{x})$ es la probabilidad de que una imagen
con ruido $\mathbf{x}$ en el instante $t$ provenga de una imagen limpia de
la clase $c$, y $p(c)$ desaparece al tomar el gradiente del logaritmo:

<!--en:ca5f46d7-->
El score de la clase es el score de todos los datos más el gradiente de la
log-probabilidad de un clasificador. El *guiado por clasificador* (en inglés,
classifier guidance) :cite:`Dhariwal.Nichol.2021` aporta el segundo término
mediante un clasificador independiente
$p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t)$ y lo multiplica por una *escala
de guiado* (en inglés, guidance scale) $\gamma$:

<!--en:32135e85-->
Con $\gamma = 1$ se recupera la regla de Bayes; :citet:`Dhariwal.Nichol.2021`
comprobaron que las muestras se ajustaban mucho mejor a sus clases con
$\gamma > 1$. El clasificador debe entrenarse con imágenes con ruido, ya que
el muestreador evalúa su gradiente en $\mathbf{x}_t$, donde un clasificador
de imágenes limpias produce gradientes sin sentido. El apéndice analiza esta
regla en una mezcla unidimensional (:numref:`sec_mdl-ddim-guidance`); el
ejercicio :exref:`ex_image-diffusion-clean-classifier-guide` la aplica a
nuestras imágenes.

<!--en:22de41d2-->
### Guiado sin clasificador

<!--en:89b3fdea-->
El guiado por clasificador requiere una segunda red entrenada con imágenes
con ruido, con sus propios errores. En cambio, :citet:`Ho.Salimans.2022`
leen la :eqref:`eq_diffusion-bayes-score` de derecha a izquierda:

<!--en:b62c7d66-->
El gradiente del clasificador es la diferencia entre el score condicional y
el no condicional, y una red entrenada con dropout de etiquetas proporciona
ambos. Al sustituir sus dos scores $\mathbf{s}_c$ y $\mathbf{s}_\varnothing$
en la :eqref:`eq_diffusion-classifier-guidance`, obtenemos el score guiado
$\tilde{\mathbf{s}} = \mathbf{s}_\varnothing + \gamma(\mathbf{s}_c -
\mathbf{s}_\varnothing)$: un guiado por clasificador en el que el
clasificador queda implícito en la red.

<!--en:32b2b65f-->
La red predice velocidades, no scores, pero en un punto fijo
$(\mathbf{x}, t)$ la velocidad es una función afín del score. En la
trayectoria lineal, el diccionario de la :numref:`sec_diffusion-gaussian-paths`
da

<!--en:e4a1fedd-->
El término $-\mathbf{x}/(1-t)$ no depende de la etiqueta y los pesos
$1 - \gamma$ y $\gamma$ suman uno, por lo que atraviesa la combinación sin
cambios y la velocidad guiada resulta ser la misma combinación de ambas
velocidades:

<!--en:c3eb457a-->
`cfg` calcula esta regla. Evalúa la red en un lote duplicado, con las
imágenes una vez con sus etiquetas y otra vez con la etiqueta nula, de modo
que una muestra guiada cuesta dos evaluaciones por paso. En $\gamma = 1$ la
regla se reduce al campo condicional y `cfg` devuelve `conditional(net, c)`
sin la segunda mitad del lote.

<!--en:6434549f-->
El argumento afín vale para todos los valores objetivo del diccionario
(ejercicio :exref:`ex_image-diffusion-equivalent-guidance`).
:citet:`Ho.Salimans.2022` escriben la regla como
$(1 + w)\, \mathbf{u}_c - w\, \mathbf{u}_\varnothing$, de modo que su $w$
corresponde a nuestro $\gamma - 1$. La :numref:`fig_diffusion-guidance`
ilustra la regla en el ejemplo a lo largo del capítulo: para $\gamma > 1$,
la predicción guiada se sitúa sobre la recta que pasa por la predicción no
condicional y la condicional, más allá de esta última.

<!--en:9d8b1dd2-->
![Guiado sin clasificador en la mezcla de tres modos para un nivel de ruido. Desde un punto con ruido $\mathbf{x}_t$, las flechas apuntan a la media a posteriori $\hat{\mathbf{x}}_0^{\varnothing}$ de todos los datos, a la media a posteriori $\hat{\mathbf{x}}_0^{c}$ dado el modo superior y a la predicción guiada $\hat{\mathbf{x}}_0^{\varnothing} + \gamma(\hat{\mathbf{x}}_0^{c} - \hat{\mathbf{x}}_0^{\varnothing})$ con $\gamma = 2$, más allá de $\hat{\mathbf{x}}_0^{c}$. Las curvas de nivel muestran la densidad con ruido y la densidad con ruido del modo superior.](../img/mdl-diffusion-guidance.svg)

<!--en:2677961d-->
Para ver el efecto de $\gamma$ sobre las muestras, generamos 5000 muestras
para cada una de siete escalas a partir del mismo ruido. La FD mide qué tan
bien cubren la distribución de imágenes reales, y la concordancia de clase,
en qué medida respetan sus etiquetas.

<!--en:a6f3d16a-->
Sin condicionamiento por clase ($\gamma = 0$), la concordancia de clase es del $10\%$ (azar) y la FD sube a un valor entre $2.7$ y $2.8$, más del triple de la FD condicional en $\gamma = 1$ ($\approx 0.8$, con casi un $90\%$ de concordancia de clase). Para separar cuánto del aumento de la FD en $\gamma = 0$ proviene de proporciones de clase desequilibradas frente a una menor calidad de imagen dentro de cada clase, la siguiente celda compara el término de la media $\|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2$ de la :eqref:`eq_diffusion-fd`, examina el histograma de clases generadas y calcula la FD de 5000 imágenes reales de entrenamiento remuestreadas para igualar las proporciones de clase de $\gamma = 0$.

<!--en:9db787f1-->
Aunque el muestreador no condicional sobrerrepresenta los suéteres (del $13\%$ al $14\%$) y subrepresenta las sandalias (del $6\%$ al $7\%$), imponer este mismo desequilibrio de clases a imágenes reales solo eleva la FD entre $0.2$ y $0.3$ (de $0.19$ a valores entre $0.4$ y $0.5$), lo que explica menos de una sexta parte de la brecha de $1.9$ en la FD entre $\gamma = 1$ y $\gamma = 0$. El resto de la brecha se debe a que el campo no condicional $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$, entrenado solo con el $10\%$ de los minilotes repartidos entre las diez clases a la vez, produce más prendas deformes o ambiguas. Dado que la :eqref:`eq_diffusion-cfg` puede escribirse como $\mathbf{u}_c + (\gamma - 1)(\mathbf{u}_c - \mathbf{u}_\varnothing)$, cualquier error en el nivel de referencia no condicional $\mathbf{u}_\varnothing$ entra en las muestras guiadas con peso $1 - \gamma$.

<!--en:547a8e94-->
Aumentar $\gamma$ por encima de $1$ ilustra el compromiso entre diversidad y tipicidad. Un guiado suave ($\gamma = 1.25$) eleva la concordancia de clase en unos cinco puntos porcentuales (hasta entre el $93\%$ y el $94\%$) sin incrementar la FD más allá del ruido entre ejecuciones. Para $\gamma \ge 1.5$, la concordancia de clase supera el $96\%$ (y rebasa el $99\%$ con $\gamma = 3$ y $4$, por encima de la exactitud del clasificador en imágenes reales de prueba), mientras la FD sube de forma constante hasta situarse entre $5.5$ y $6$ a medida que la diversidad dentro de cada clase colapsa hacia prototipos canónicos de alto contraste:

<!--en:42aa12da-->
En la práctica, los sistemas de texto a imagen usan escalas de guiado altas porque quien evalúa las imágenes juzga cada una por su fidelidad al prompt y su nitidez visual, en lugar de evaluar la covarianza de un lote de 5000 muestras.

<!--en:776ca69c-->
### La distribución que sigue un muestreador guiado

<!--en:005395f5-->
Con $\gamma = 1$ el muestreador extrae muestras de la clase y con $\gamma = 0$,
de todas las imágenes; para cualquier otra escala, la regla de la
:eqref:`eq_diffusion-cfg` nunca se dedujo a partir de una distribución.
Busquemos una de todos modos. El score guiado
$\nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_t(c \mid \mathbf{x})$
es el gradiente del logaritmo de la densidad *inclinada* (en inglés, tilted)

<!--en:cc8fa6e1-->
Para $\gamma > 1$, la probabilidad del clasificador se eleva a una potencia,
lo que desplaza la masa hacia las imágenes sobre las que el clasificador
tiene mayor certeza; de manera equivalente, se divide por una parte de la
densidad no condicional, lo que aleja las muestras de las regiones que la
clase comparte con las demás.

<!--en:1a3ce173-->
¿Qué magnitud tiene este efecto? El caso más sencillo responde en forma
cerrada. Supongamos que las imágenes de la clase $c$ siguen una distribución
$\mathcal{N}(\boldsymbol{\mu}_c, s^2\mathbf{I})$ y caricaturicemos el
conjunto de todas las imágenes mediante una gaussiana más ancha
$\mathcal{N}(\mathbf{0}, S^2\mathbf{I})$, con $S^2 > s^2$. Es la suposición
más atrevida de esta sección, pues una mezcla de diez clases no es una
gaussiana; también es la que hace exacta cada respuesta. El logaritmo de una
gaussiana es una función cuadrática, de modo que la inclinación de las
imágenes limpias, $\gamma \log p(\mathbf{x} \mid c) + (1 - \gamma) \log
p(\mathbf{x})$ salvo una constante, vuelve a ser el logaritmo de una
gaussiana. Al agrupar sus términos cuadráticos y lineales obtenemos la
varianza inversa $1/v$ y la media,

<!--en:2cdbfb4e-->
La varianza inversa de la clase se cuenta $\gamma$ veces y se resta
$\gamma - 1$ veces la de todas las imágenes. Para $\gamma > 1$, el resultado
supera $1/s^2$ en $(\gamma - 1)(1/s^2 - 1/S^2) > 0$, y el factor que
multiplica a $\boldsymbol{\mu}_c$ es mayor que uno: el guiado estrecha la
clase y la aleja de la media de todas las imágenes. En una dimensión, con
$\mu_c = 1$, $s = 0.5$ y $S^2 = 2$, la escala $\gamma = 4$ reduce la
desviación estándar de la clase de 0.5 a 0.26 y desplaza su media de 1 a
1.10. Este es el intercambio de variedad por tipicidad, expresado en una
fórmula.

<!--en:0fe954d4-->
¿Termina al menos el muestreador guiado en esta gaussiana más estrecha? No,
y la diferencia es grande. En una dimensión, la velocidad guiada de este
ejemplo es afín en $x$ para todo $t$, de modo que la ecuación diferencial
ordinaria de flujo de probabilidad transforma una gaussiana en otra
gaussiana, y su media y varianza pueden integrarse de forma exacta. Resulta
que el muestreador sobrepasa la propia inclinación: partiendo de ruido puro
con $\gamma = 4$, termina con una media de 1.23 y una desviación estándar de
0.02, es decir, una clase reducida más de veinte veces, a menos de una
décima parte de la anchura de la gaussiana inclinada.

<!--en:01b6eb13-->
La inclinación en $t = 0$ no es la distribución que sigue el muestreador,
porque las densidades inclinadas en $t > 0$ no son sus versiones con ruido,
ni las de ninguna otra distribución limpia. Una densidad obtenida al sumar
ruido gaussiano de varianza $\sigma_t^2$ no puede curvarse más bruscamente
que el propio ruido: ningún valor propio de $-\nabla^2 \log p_t$ supera
$1/\sigma_t^2$ (la demostración está en la
:numref:`sec_mdl-denoising-score-matching`). En la trayectoria lineal,
$\sigma_t = t$, y las dos gaussianas siguen siendo gaussianas, con varianzas
$(1 - t)^2 s^2 + t^2$ y $(1 - t)^2 S^2 + t^2$. El mismo cálculo que en
$t = 0$ muestra que la inclinación infringe la cota cerca de $t = 1$ siempre
que $\gamma > S^2/(S^2 - s^2)$, que en nuestro ejemplo vale $8/7$. Con
$\gamma = 1.5$ ocurre para todo $t$ superior a 0.47, y con $\gamma = 4$,
para todo $t$ superior a 0.24 (ejercicio
:exref:`ex_image-diffusion-gaussian-guidance`). Durante gran parte de su
recorrido, el muestreador guiado sigue campos que atraen con más fuerza de
la que puede ejercer cualquier distribución con ruido, y esa atracción se
acumula paso a paso. El apéndice obtiene el mismo resultado para dos clases
en una dimensión (:numref:`sec_mdl-ddim-guidance`).

<!--en:c4e169c6-->
Como el problema aparece con ruido alto,
:citet:`Kynkaanniemi.Aittala.Karras.ea.2024` desactivan allí el guiado y
solo guían en un intervalo intermedio de niveles de ruido, lo que conserva
la mayor parte de la mejora en concordancia con una menor pérdida de
variedad; el ejercicio :exref:`ex_image-diffusion-guidance-interval` prueba
esta técnica en nuestro modelo. En cambio,
:citet:`Karras.Aittala.Kynkaanniemi.ea.2024` cambian la base: sustituyen la
predicción no condicional por una versión más pequeña o menos entrenada del
modelo condicional, cuyos errores se parecen a los del modelo guiado, de
modo que extrapolar alejándose de ella elimina errores en lugar de variedad.

<!--en:6c1f8028-->
Todo esto resulta costoso. Cada muestra guiada anterior costó cien
evaluaciones de la red, cincuenta pasos de un lote duplicado, y la cadena de
mil pasos solo mejoró ligeramente respecto a los cincuenta pasos. Cuán pocas
evaluaciones bastan es la pregunta de la :numref:`sec_diffusion-samplers`.

<!--en:30ac03ff-->
## Resumen

<!--en:50d58468-->
Una U-Net de eliminación de ruido combina capas de cuello de botella de baja resolución, que capturan el contexto global con la mayoría de los parámetros y una fracción de las operaciones aritméticas, con conexiones de salto a resolución completa que preservan los bordes espaciales nítidos, e inyecta embeddings de tiempo y de clase en cada bloque residual. Muestrear a partir de una media móvil exponencial (EMA) de los pesos reduce considerablemente la distancia de Fréchet en comparación con usar los pesos de la última iteración de Adam. A su vez, la propia distancia de Fréchet presenta un sesgo positivo $O(1/n)$ por muestra finita y debe interpretarse siempre respecto al suelo de referencia entre conjuntos reales disjuntos del mismo tamaño $n$. Por último, el dropout aleatorio de etiquetas entrena los campos condicional y no condicional dentro de una sola red para que el guiado sin clasificador $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ pueda orientar la generación: las escalas suaves ($\gamma \approx 1.25$) aumentan la concordancia de clase sin perjudicar la FD, mientras que las escalas mayores ($\gamma > 1.5$) intercambian diversidad de las muestras por tipicidad, ya que los scores inclinados con ruido alto contraen la varianza más bruscamente que cualquier densidad obtenida por convolución gaussiana.

<!--en:2294243a-->
## Ejercicios

<!--en:09f1c585-->
1. **Reglas de guiado equivalentes.** Suponga que las dos velocidades de la red
   son exactas, de modo que, por el diccionario de la
   :numref:`sec_diffusion-gaussian-paths`, son funciones afines de los
   scores $\nabla \log p_t(\mathbf{x} \mid c)$ y
   $\nabla \log p_t(\mathbf{x})$, y que el clasificador es la distribución a
   posteriori exacta de la clase $p_t(c \mid \mathbf{x})$ de las imágenes con
   ruido.
    1. Demuestre que el guiado por clasificador de la
       :eqref:`eq_diffusion-classifier-guidance` con escala $\gamma$ y el
       guiado sin clasificador de la :eqref:`eq_diffusion-cfg` con el mismo
       $\gamma$ producen la misma velocidad guiada.
    1. Cada valor objetivo del diccionario (el ruido, la imagen limpia, el
       score, $\mathbf{v}$ y la velocidad) es, para un $(\mathbf{x}, t)$ fijo,
       una función afín $a(\mathbf{x}, t) + b(t)\, \hat{\mathbf{x}}_0$ de la
       media a posteriori $\hat{\mathbf{x}}_0$. Demuestre que aplicar la regla
       a cualquier valor objetivo y convertir el resultado produce la misma
       predicción guiada que aplicarla a cualquier otro. ¿Qué propiedad de los
       pesos $1 - \gamma$ y $\gamma$ utiliza el argumento?
    1. ¿Seguiría siendo la misma regla para todos los valores objetivo si una
       red predijera $\hat{\mathbf{x}}_0$ recortado a $[-1, 1]$?
   :exlabel:`ex_image-diffusion-equivalent-guidance`

<!--en:a99b47e4-->
1. [code] **Un clasificador de imágenes limpias como guía.** ● El guiado por
   clasificador necesita un clasificador de imágenes con ruido, pero también se
   puede orientar la generación con un clasificador de imágenes limpias
   aplicado a la estimación de la imagen limpia que produce la red.
    1. Indique la exactitud de la red de características `cnn` sobre imágenes
       de prueba con ruido añadido hasta $\mathbf{x}_t$ en
       $t \in \{0.25, 0.5, 0.75\}$ de la trayectoria lineal. ¿Cómo explican estas
       exactitudes por qué el texto exige un clasificador entrenado con
       imágenes con ruido?
    1. Use en su lugar la media a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t)$
       de la predicción no condicional (`cfg(ema, c, 0.0)`) como entrada del
       clasificador y sume
       $\gamma\, \nabla_{\mathbf{x}_t} \log p_{\textrm{cnn}}(c \mid \hat{\mathbf{x}}_0(\mathbf{x}_t))$
       al score no condicional, convertido en velocidad mediante el diccionario.
       Muestree 1000 imágenes para $\gamma \in \{1, 3, 10\}$ con 50 pasos de
       Euler.
    1. Evalúe las muestras con `fd_and_agreement`. La concordancia de clase la
       mide ahora la misma red que guio el muestreador. Entrene una segunda
       red `d2l.FeatureCNN` con otra semilla y evalúe también las muestras con
       ella. ¿Qué indica esta comparación sobre usar un clasificador tanto para
       guiar como para evaluar?
   :exlabel:`ex_image-diffusion-clean-classifier-guide`

<!--en:5d8c457d-->
1. [code] **Guiado en un intervalo limitado.**
   :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` aplican el guiado solo dentro de
   un intervalo de niveles de ruido y usan $\gamma = 1$ fuera de él. Miden el
   nivel de ruido mediante $\bar\sigma_t = \sigma_t / \alpha_t$ y hallaron que
   $0.28 < \bar\sigma_t \leq 2.9$ era el mejor intervalo para uno de sus
   modelos en ImageNet.
    1. Halle los instantes $t$ de la trayectoria lineal en los que $\bar\sigma_t$
       iguala $0.28$ y $2.9$.
    1. Escriba una versión de `cfg` que aplique la escala $\gamma$ solo para
       $t$ en un intervalo dado. Con $\gamma = 4$, calcule la FD y la
       concordancia de clase de 5000 muestras al guiar en el intervalo de ruido
       alto, en el intervalo intermedio y en el intervalo de ruido bajo, y
       compare los resultados con el guiado en todos los pasos y con
       $\gamma = 1$.
    1. ¿Qué intervalo explica la mayor parte de la mejora en concordancia y
       cuál la mayor parte del aumento de la FD? Relacione la respuesta con el
       instante en que una muestra define su clase, el ejercicio
       :exref:`ex_gaussian-paths-commitment-time` de la
       :numref:`sec_diffusion-integration`, y con la tercera fila de la tira de
       predicciones de esta sección. El ejercicio
       :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels` de la
       :numref:`sec_mdl-score-matching-diffusion-flow` plantea la misma pregunta
       para dos clases en una dimensión.
   :exlabel:`ex_image-diffusion-guidance-interval`

<!--en:b2ffc7b5-->
1. [code] **Conexiones de salto.** Escriba una variante de `UNet` sin sus dos
   conexiones de salto, en la que `up1` y `up0` reciban solo las
   características sobremuestreadas, de modo que sus anchuras de entrada se
   reduzcan a `2 * ch` y `ch`.
    1. Antes de entrenar, prediga en qué instantes $t$ importan más las
       conexiones de salto y en cuáles apenas influyen.
    1. Entrene ambas redes durante 5000 actualizaciones. Para 1000 imágenes de
       prueba, calcule el error cuadrático de la imagen limpia que implica la
       velocidad de cada red,
       $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \hat{\mathbf{u}}$, en
       $t \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$, y represente gráficamente ambas
       curvas.
    1. Compare la FD de 5000 muestras de cada red. ¿Predice la curva de error
       de (b) esa diferencia?
   :exlabel:`ex_image-diffusion-skip-connections`

<!--en:556a8987-->
1. [code] **Umbralización de la imagen predicha.** ● La velocidad guiada
   implica una imagen limpia
   $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \tilde{\mathbf{u}}$ en la trayectoria
   lineal. :citet:`saharia2022photorealistic` atribuyen las muestras saturadas
   con escalas de guiado grandes a predicciones $\hat{\mathbf{x}}_0$ fuera del
   intervalo de los datos.
    1. Para $\gamma \in \{1, 4, 16\}$, registre en cada paso de Euler la
       fracción de píxeles de $\hat{\mathbf{x}}_0$ fuera de $[-1, 1]$ y
       represéntela en función de $t$. ¿En qué tramo de la trayectoria sale la
       predicción del intervalo? ¿Cómo cambia esto con $\gamma$?
    1. La *umbralización estática* recorta $\hat{\mathbf{x}}_0$ a $[-1, 1]$
       antes del paso; la *umbralización dinámica* fija, para cada imagen, $m$
       como el máximo entre $1$ y el percentil 99.5 de $|\hat{\mathbf{x}}_0|$,
       recorta a $[-m, m]$ y divide entre $m$. Reescriba el paso de Euler para
       calcular la velocidad a partir de un $\hat{\mathbf{x}}_0$ umbralizado e
       implemente ambos métodos.
    1. Defina la *saturación* de un conjunto de imágenes como la fracción de
       sus píxeles iguales a $1$ tras el recorte. Compare la saturación, la FD
       y la concordancia de clase de los tres muestreadores para
       $\gamma \in \{4, 8, 16\}$.
   :exlabel:`ex_image-diffusion-thresholding`

<!--en:0281106a-->
1. **Guiado en clases gaussianas.** ● Considere las clases gaussianas de esta
   sección: la clase $c$ distribuida según
   $\mathcal{N}(\boldsymbol{\mu}_c, s^2 \mathbf{I})$ y todas las imágenes según
   $\mathcal{N}(\mathbf{0}, S^2 \mathbf{I})$ con $S^2 > s^2$, con ruido añadido
   sobre la trayectoria lineal.
    1. Deduzca la varianza inversa y la media de la gaussiana inclinada en
       $t = 0$ dadas en el texto. A continuación, demuestre que en todo $t$ el
       score guiado
       $\gamma \nabla \log p_t(\mathbf{x} \mid c) + (1 - \gamma) \nabla \log p_t(\mathbf{x})$
       es el score de una gaussiana, halle su varianza y demuestre que cae por
       debajo de $t^2$ cerca de $t = 1$ exactamente cuando
       $\gamma > S^2/(S^2 - s^2)$.
    1. En una dimensión, con $\mu_c = 1$, $s^2 = 0.25$ y $S^2 = 2$, la
       velocidad guiada es afín en $x$ para todo $t$. Escriba las ecuaciones
       diferenciales ordinarias para la media y la varianza, intégrelas desde
       $\mathcal{N}(0, 1)$ en $t = 0.999$ hasta $t = 0$ para
       $\gamma \in \{1, 2, 4\}$ y compruebe el punto final del texto para
       $\gamma = 4$ (media 1.23, desviación estándar 0.02). Compare cada punto
       final con la gaussiana inclinada en $t = 0$ y explique la diferencia con
       la cota del texto.
    1. El truco de truncamiento del ejercicio
       :exref:`ex_conditional-biggan-s-truncation-trick` de la
       :numref:`sec_gan_conditional`, aplicado al generador
       $\boldsymbol{\mu}_c + s \mathbf{z}$, y el muestreo de
       $p(\mathbf{x} \mid c)^{1/T}$ con una temperatura $T < 1$ también
       estrechan la clase. ¿Cuál de los tres métodos desplaza también la media
       de la clase y por qué?
   :exlabel:`ex_image-diffusion-gaussian-guidance`

<!--en:9040a6a3-->
[Discusiones](https://d2l.discourse.group/t/36822)

<!--en:9e3bef89-->
Arquitecturas, evaluación y guiado en difusión de imágenes<br>**U-Net multiescala · condicionamiento temporal y por clase · pesos EMA · distancia de Fréchet y suelo 1/n · guiado sin clasificador (CFG)**

<!--en:25e570af-->
::: {.slide title="Escalado de la difusión del plano 2D a imágenes de dimensión 784"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:22e08607-->
- **1. U-Net multirresolución:** Campo receptivo global de $28 \times 28$ con ruido alto ($t \to 1$) y conexiones de salto a resolución completa con ruido bajo ($t \to 0$).

<!--en:7427e074-->
- **2. EMA de pesos y dropout de etiquetas:** La EMA atenúa el ruido de SGD con minilotes; un $10\%$ de dropout de etiquetas aleatorio entrena los campos condicional y no condicional en una sola red.

<!--en:1c29789e-->
- **3. FD calibrada y guiado sin clasificador (CFG):** Evaluar $5{,}000$ muestras frente al suelo $1/n$ de datos reales frente a reales y extrapolar de $\mathbf{u}_\varnothing$ a $\mathbf{u}_c$ con escala $\gamma$.

<!--en:36c69910-->
::: {.slide title="La U-Net de eliminación de ruido condicionada a tiempo y clase"}

<!--en:09abd9eb-->
[Red troncal multirresolución]{.kicker}

<!--en:86b2dd18-->
Una pila de convoluciones de $3 \times 3$ a resolución completa necesitaría $14$ capas solo para que el campo receptivo de un píxel abarque $28$ píxeles. La **U-Net** (Ronneberger et al., 2015; Ho et al., 2020) combina contexto global a baja resolución con conexiones de salto espaciales finas:

<!--en:bb4570c4-->
- **Jerarquía codificador-decodificador:** Dos convoluciones con stride 2 reducen la resolución a la mitad dos veces ($28 \times 28 \to 14 \times 14 \to 7 \times 7$) y duplican los canales ($64 \to 128$), de modo que un núcleo de $3 \times 3$ en el cuello de botella abarca casi toda la imagen.

<!--en:38d191d7-->
- **Conexiones de salto a resolución completa:** Concatenar los mapas de características del codificador en las etapas del decodificador preserva los bordes nítidos que el cuello de botella de $7 \times 7$ difuminaría.

<!--en:55215043-->
- **Condicionamiento por bloque (`UNetBlock`):** GroupNorm (8 grupos, que evita mezclar lotes con distintos niveles de ruido) + SiLU + convolución de $3 \times 3$, con la suma de una proyección lineal del embedding de tiempo y etiqueta como sesgo por canal.

<!--en:98d1d8d2-->
::: {.slide title="Dónde residen los parámetros frente a dónde se gastan los FLOP" layout="tight"}

<!--en:4c8ebbdd-->
[Perfil de sistemas de la U-Net]{.kicker}

<!--en:10657333-->
- **La baja resolución concentra la capacidad:** Las etapas de $14 \times 14$ y $7 \times 7$ contienen el **$80\%$ de los $1.20\text{M}$ parámetros** (el $38\%$ en el cuello de botella de $7 \times 7$ con solo el $8\%$ del cómputo).

<!--en:0fe553bc-->
- **La resolución completa domina la aritmética:** Los bloques de $28 \times 28$ contienen el $18\%$ de los pesos, pero consumen el **$57\%$ de las $266\text{M}$ operaciones MAC** (aproximadamente $15\times$ más cómputo por peso que en $7 \times 7$).

<!--en:5df76a3a-->
::: {.slide title="Dónde residen los parámetros frente a dónde se gastan los FLOP (código)" layout="tight"}

<!--en:4c8ebbdd-2-->
[Perfil de sistemas de la U-Net]{.kicker}

<!--en:98dd7f3c-->
::: {.slide title="Condicionamiento conjunto mediante dropout de etiquetas aleatorio"}

<!--en:0c4b2635-->
[Una red, dos campos vectoriales]{.kicker}

<!--en:25d3f0c2-->
- **Token de etiqueta nula ($\varnothing = 10$):** En cada minilote de $128$ imágenes, se sustituye aleatoriamente el $10\%$ de las etiquetas de clase por $\varnothing = 10$, la fila 11 de una tabla de embeddings de etiquetas de $11 \times$ `emb_dim`.

<!--en:f9592cff-->
- **Representación compartida:** Una sola U-Net aprende tanto la velocidad condicional por clase $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$ ($90\%$) como la velocidad no condicional $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ ($10\%$) sin costo adicional en parámetros.

<!--en:6b50668d-->
::: {.slide title="Costo de entrenamiento frente a costo de muestreo en difusión de imágenes"}

<!--en:7d5862c2-->
[Dinámica de entrenamiento y presupuesto de cómputo]{.kicker}

<!--en:fe621354-->
Se entrena la U-Net de $1.2\text{M}$ parámetros con Adam ($\text{lr} = 10^{-3}$, tamaño del lote $128$, semivida EMA de $1{,}000$) durante $15{,}000$ actualizaciones:

<!--en:7e73cb0f-->
- **Convergencia rápida hacia la cota de velocidad:** El MSE de velocidad por píxel cae de $\approx 0.50$ a $\approx 0.20$ en los primeros $1{,}000$ pasos y alcanza una meseta en la cota inferior de varianza condicional.

<!--en:24926406-->
- **Por qué muestrear puede costar más que entrenar:** $15{,}000$ actualizaciones procesan $1.92\text{M}$ imágenes de entrenamiento ($\approx 5.8\text{M}$ pasadas equivalentes hacia adelante), mientras que generar los conjuntos de evaluación de $5{,}000$ imágenes de esta sección requiere **$\approx 20\text{M}$ evaluaciones de la U-Net** ($3.5\times$ el cómputo aritmético del entrenamiento).

<!--en:25db1b55-->
::: {.slide title="Generación de prendas condicionada por clase en 50 pasos"}

<!--en:9f10895f-->
[Muestras de la ODE de Euler]{.kicker}

<!--en:bf08903e-->
Integrar el campo de velocidades de la U-Net con EMA en $50$ pasos de Euler (`ode_sample` sobre la trayectoria lineal) genera $40$ prendas condicionadas por clase (una clase por columna):

<!--en:70b9faee-->
::: {.slide title="Trayectoria de grueso a fino: forma al principio, detalle al final"}

<!--en:8ab5eb2b-->
[Inspección de la imagen limpia implícita a lo largo del tiempo]{.kicker}

<!--en:365fdf67-->
La velocidad implica una media a posteriori de imagen limpia $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbf{x}_t - t\,\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$; la adición progresiva de ruido (filas 1-2) frente a una trayectoria inversa de 50 pasos (fila 3) muestra cuándo se forma la estructura:

<!--en:cb3268f5-->
- **Con ruido puro ($t = 1.0$):** Con solo la etiqueta *«Ankle boot»*, la predicción óptima en MSE $\hat{\mathbf{x}}_0$ es el botín borroso de la media de la clase ($\textrm{RMS} = 0.07$ respecto a la media de la clase).

<!--en:e64aeea2-->
- **El contorno queda fijado en $t = 0.6$:** Incluso cuando el estado $\mathbf{x}_{0.6}$ tiene un $60\%$ de ruido gaussiano, $\hat{\mathbf{x}}_0$ ya ha fijado la silueta de la muestra final ($\textrm{RMS} \le 0.14$ respecto a la muestra terminada en $t = 0$).

<!--en:f8ee7c61-->
- **Pasos finales ($t < 0.4$):** Refinan los bordes de alta frecuencia, el sombreado y la textura.

<!--en:5de347cc-->
::: {.slide title="Media móvil exponencial (EMA) de los pesos del modelo"}

<!--en:98c991a7-->
[Estabilización de los iterados del gradiente estocástico]{.kicker}

<!--en:e5f7e7a0-->
- **Parametrización por semivida ($n_{1/2} = 1{,}000$):** Los pesos de hace $1{,}000$ actualizaciones tienen la mitad de peso que el iterado actual ($\beta_{\textrm{EMA}} \approx 0.9993$), lo que amortigua la fluctuación aleatoria de $(t, \boldsymbol\epsilon)$ en cada minilote.

<!--en:18509400-->
- **Ajuste de $n_{1/2}$ al presupuesto:** Si es demasiado corta, conserva el ruido de SGD; si es demasiado larga, arrastra pesos iniciales subajustados.

<!--en:31317eb0-->
::: {.slide title="Evaluación de distribuciones de muestras: distancia de Fréchet"}

<!--en:41fe8f78-->
[Distancia de Wasserstein-2 en características de un clasificador]{.kicker}

<!--en:2fbbd520-->
La distancia euclidiana en el espacio de píxeles no mide la calidad perceptiva (desplazar una zapatilla 2 píxeles produce un error $L_2$ enorme). La **distancia de Fréchet (FD)** (Heusel et al., 2017) ajusta las gaussianas $\mathcal{N}(\boldsymbol\mu_p, \boldsymbol\Sigma_p)$ y $\mathcal{N}(\boldsymbol\mu_q, \boldsymbol\Sigma_q)$ a características de dimensión $128$ extraídas por un clasificador de dominio (`FeatureCNN`, alrededor de un $93\%$ de exactitud de prueba):

<!--en:75b2886b-->
::: {.slide title="Calibración de la FD: el suelo 1/n de muestra finita" layout="tight"}

<!--en:3d3b2cd3-->
[Por qué los valores brutos de FD requieren una escala de referencia]{.kicker}

<!--en:041cac57-->
- **Por qué conjuntos reales disjuntos obtienen $> 0$:** Las covarianzas muestrales fluctúan en $O(1/\sqrt{n})$, lo que genera un sesgo al alza de $+O(1/n)$ a través de $(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2}$.

<!--en:32be8d4e-->
- **Dos reglas estrictas:** (1) No comparar nunca la FD entre distintos tamaños de muestra $n$ (el suelo real cae $5\times$, de $0.87$ con $n = 1{,}000$ a $0.17$ con $n = 5{,}000$); (2) ignorar las diferencias menores que el margen de ruido entre semillas ($\pm 0.05$ con $n = 5{,}000$).

<!--en:e3c3ff6f-->
::: {.slide title="Calibración de la FD: el suelo 1/n de muestra finita (código)" layout="tight"}

<!--en:3d3b2cd3-2-->
[Por qué los valores brutos de FD requieren una escala de referencia]{.kicker}

<!--en:06e62637-->
::: {.slide title="Ablación pareada: pesos EMA frente a cadena de 1000 pasos"}

<!--en:998be979-->
[Medición de EMA y número de pasos con ruido compartido]{.kicker}

<!--en:233c1a32-->
En tres realizaciones compartidas de $5{,}000$ tensores de ruido: 50 pasos de Euler con los pesos EMA (`ema`) y con el iterado final sin promediar (`net`), y 1000 pasos ancestrales VP (mediante `make_pred`):

<!--en:1b1b39f0-->
- **EMA aporta una gran mejora de $\approx +0.5$ en FD:** En todas las realizaciones, los pesos finales sin promediar obtienen $\approx 1.3$-$1.5$ frente a $\approx 0.8$ con EMA, mientras que EMA solo varía en $\pm 0.02$ entre semillas de ruido.

<!--en:5cb91fc9-->
- **La cadena ancestral de 1000 pasos mejora $\approx 0.15$ en FD:** Alcanza $\approx 0.65$ de FD con **$20\times$ el costo computacional** de 50 pasos de Euler (lo que motiva los métodos rápidos de orden superior de §{sec_diffusion-samplers}).

<!--en:f51c25ee-->
::: {.slide title="Regla de Bayes en los scores y guiado por clasificador"}

<!--en:1d6f8365-->
[Orientación de la generación hacia una clase]{.kicker}

<!--en:e2747968-->
¿Cómo orientar las muestras con más fuerza hacia la clase $c$ que con la distribución condicional estándar $p_t(\mathbf{x} \mid c)$? Al escribir la regla de Bayes en el nivel de ruido $t$, $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\,p_t(c \mid \mathbf{x}) / p(c)$, y tomar $\nabla_{\mathbf{x}} \log(\cdot)$, se elimina la distribución a priori $p(c)$:

<!--en:1a255709-->
- **Guiado por clasificador (Dhariwal y Nichol, 2021):** Amplifica el gradiente de la log-verosimilitud de un clasificador externo sensible al ruido $p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$ mediante una **escala de guiado** $\gamma \ge 0$:
  $$\tilde{\mathbf{s}}(\mathbf{x}, t, c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\,\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$$

<!--en:63c46422-->
- **Inconveniente del guiado por clasificador externo:** Requiere entrenar por separado un clasificador condicionado al ruido $p_{\boldsymbol\phi}(c \mid \mathbf{x}_t, t)$ para todo $t \in [0, 1]$, y ascender según $\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}$ puede explotar direcciones adversarias del clasificador.

<!--en:4d6090d8-->
::: {.slide title="Guiado sin clasificador (CFG): orientación implícita"}

<!--en:bc98af52-->
[Eliminación del clasificador externo]{.kicker}

<!--en:d5b0bfed-->
- **Gradiente implícito del clasificador de Bayes (Ho y Salimans, 2022):** Invierte la regla de Bayes de modo que $\nabla_{\mathbf{x}}\log p_t(c \mid \mathbf{x}) = \mathbf{s}_c(\mathbf{x}, t) - \mathbf{s}_\varnothing(\mathbf{x}, t)$.

<!--en:e3a4437b-->
- **Invariancia universal del diccionario:** Como $(1 - \gamma) + \gamma = 1$, exactamente la misma extrapolación lineal se aplica de forma idéntica a las predicciones de $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$, $\hat{\mathbf{v}}$, score y velocidad.

<!--en:4726b46f-->
::: {.slide title="Geometría e implementación por lotes de CFG"}

<!--en:ae0c2513-->
[Extrapolación más allá de la media condicional]{.kicker}

<!--en:0cb15296-->
Para $\gamma > 1$, $\hat{\mathbf{x}}_0^\gamma = \hat{\mathbf{x}}_0^\varnothing + \gamma(\hat{\mathbf{x}}_0^c - \hat{\mathbf{x}}_0^\varnothing)$ extrapola más allá de la media a posteriori de la clase:

<!--en:bf8f983a-->
- **Lote duplicado por paso:** Para $\gamma \neq 1$, `cfg` concatena $[\mathbf{x}, \mathbf{x}]$ con las etiquetas $[c, \varnothing]$, lo que duplica el cómputo por paso ($100$ pasadas por la U-Net para $50$ pasos de Euler).

<!--en:175d3d29-->
::: {.slide title="Compromiso del guiado: diversidad frente a tipicidad"}

<!--en:960e6173-->
[5000 muestras por escala de guiado γ, ruido compartido]{.kicker}

<!--en:31495441-->
El guiado intercambia cobertura (FD) por fidelidad a la clase:

<!--en:d678f042-->
- **$\gamma = 0$:** Concordancia al azar (10 %), FD cercana a $2.7$.

<!--en:1f1e380d-->
- **$\gamma \approx 1$:** Menor FD (aprox. $0.8$); concordancia cercana al $90\%$, próxima al $93\%$ de la red de características en imágenes reales de prueba.

<!--en:96589553-->
- **$\gamma \ge 3$:** Concordancia superior al $99\%$, pero la FD sube a $4$-$6$ al colapsar las muestras hacia prototipos de cada clase.

<!--en:084d5e4a-->
::: {.slide title="Visualización: no condicional (γ = 0) frente a guiado (γ = 4)" layout="tight"}

<!--en:41a539e2-->
[Prototipos canónicos frente a muestras ambiguas]{.kicker}

<!--en:96ef21b9-->
Los mismos $40$ ruidos iniciales con $\gamma = 0$ (izquierda) y $\gamma = 4$ (derecha) muestran por qué suele preferirse un $\gamma$ alto pese a su peor FD:

<!--en:b5cc4ca2-->
::: {.slide title="Diagnóstico de la degradación de la FD sin condicionamiento (γ = 0)" layout="code"}

<!--en:f267ca21-->
[Desequilibrio de clases frente a calidad de las muestras por clase]{.kicker}

<!--en:6ba71050-->
¿Por qué la FD no condicional ($\gamma = 0$, $\mathrm{FD} \approx 2.75$) es más del triple que la condicional ($\gamma = 1$, $\mathrm{FD} \approx 0.82$)? Se comprueba si el desequilibrio de clases explica la brecha:

<!--en:c773f584-->
- **El desequilibrio de clases explica menos de una sexta parte de la brecha:** Aunque $\gamma = 0$ sobrerrepresenta los suéteres ($13\%$-$14\%$) y subrepresenta las sandalias ($6\%$-$7\%$), remuestrear $5{,}000$ imágenes reales con ese mismo histograma desequilibrado solo eleva la FD real en $0.2$-$0.3$ (de $0.19$ a $0.4$-$0.5$).

<!--en:4d2c2f69-->
- **La causa principal (más de cinco sextas partes de la brecha):** Entrenado solo con el $10\%$ de los minilotes sin indicación de clase, $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ produce más prendas ambiguas y mezcladas, y sus errores entran en cada paso guiado con peso $(1 - \gamma)$.

<!--en:e7b6226a-->
::: {.slide title="Teoría: por qué las trayectorias de la ODE guiada sobrepasan la inclinación"}

<!--en:5394b5a0-->
[Análisis exacto en clases gaussianas]{.kicker}

<!--en:18771401-->
- **Inclinación estática frente a sobrepaso dinámico de la ODE ($\mu_c = 1, s = 0.5, S^2 = 2, \gamma = 4$):**
  - La densidad inclinada estática en $t = 0$, $\tilde{p}_0 \propto p_0^{1-\gamma}p_0(\cdot \mid c)^\gamma$, reduce la anchura $2\times$ ($0.50 \to 0.26$) y desplaza la media a $1.10$.
  - Integrar la ODE guiada de $t = 1 \to 0$ reduce la anchura **aprox. $23\times$ hasta $0.02$** y desplaza la media a $1.23$.

<!--en:14115144-->
::: {.slide title="Por qué el guiado con ruido alto infringe la cota de curvatura"}

<!--en:b9009d37-->
[Incoherencia de la trayectoria y soluciones actuales]{.kicker}

<!--en:7561e99f-->
- **Cota de curvatura por convolución gaussiana:** Toda densidad marginal válida $p_t = p_0 * \mathcal{N}(\mathbf{0}, \sigma_t^2\mathbf{I})$ cumple $-\nabla^2\log p_t(\mathbf{x}) \preceq (1/\sigma_t^2)\mathbf{I}$.

<!--en:6dc208c6-->
- **Infracción con ruido alto:** Para $\gamma > S^2/(S^2 - s^2) = 8/7$, la precisión guiada $1/v_t$ supera $1/t^2$ cerca de $t = 1$ (e infringe la cota en todo $t \in (0.24, 1]$ con $\gamma = 4$).

<!--en:3920e360-->
- **Soluciones actuales:** Aplicar $\gamma > 1$ solo en un **intervalo de guiado** intermedio (Kynkäänniemi et al., 2024) o usar **autoguiado** frente a un modelo condicional más débil (Karras et al., 2024).

<!--en:7ce32aa6-->
::: {.slide title="Repaso de conceptos: campos receptivos, suelos de referencia de la FD y CFG"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:31f6717f-->
Comprobación sobre diseño de la U-Net, calibración de la distancia de Fréchet y guiado sin clasificador:

<!--en:4574e17f-->
1. **Submuestreo en U-Net frente a campo receptivo:** Cada convolución de $3 \times 3$ amplía el campo receptivo de un píxel en $2$ píxeles ($1 + 2k$ tras $k$ capas). ¿Cuántas capas $k$ se necesitan para abarcar $28$ píxeles a resolución completa frente al cuello de botella de $7 \times 7$?

<!--en:f1e25516-->
2. **Comparación de FD con distintos tamaños de muestra:** El modelo A obtiene $\mathrm{FD} = 0.85$ evaluado en $n = 1{,}000$ imágenes; el modelo B obtiene $\mathrm{FD} = 0.80$ evaluado en $n = 5{,}000$ imágenes (con la misma `FeatureCNN`). ¿Qué modelo está más cerca de la distribución real?

<!--en:f5d5ea52-->
3. **Cálculo del guiado gaussiano:** Para la clase $\mathcal{N}(1, 0.5^2)$ dentro de $\mathcal{N}(0, 2)$ con escala de guiado $\gamma = 2$, ¿cuáles son la varianza inclinada estática $v$, la desviación estándar $\sqrt{v}$ y la media?

<!--en:557b98b6-->
**Respuestas:**

<!--en:164913dd-->
1. En $28 \times 28$, $1 + 2k \ge 28 \implies \mathbf{k = 14}$ capas. En $7 \times 7$ (donde cada posición cubre un parche de $4 \times 4$), $1 + 2k \ge 7 \implies \mathbf{k = 3}$ capas.

<!--en:86297328-->
2. **El modelo A es mucho mejor:** Con $n = 1{,}000$, el suelo de referencia entre imágenes reales es $\approx 0.87$, por lo que el modelo A ($0.85$) resulta indistinguible de los datos reales. Con $n = 5{,}000$, el suelo real es $\approx 0.17$, de modo que el modelo B ($0.80$) queda casi $5\times$ por encima.

<!--en:5ca8b4f9-->
3. $1/v = \gamma/s^2 - (\gamma - 1)/S^2 = 2/0.25 - 1/2 = 7.5 \implies v = 2/15 \approx 0.133$ (**anchura $\sqrt{v} \approx \mathbf{0.37} < 0.5$**), y **$\text{mean} = \gamma v / s^2 = 2(2/15)/0.25 \approx \mathbf{1.07} > 1$**.

<!--en:3da1e225-->
::: {.slide title="Resumen: difusión de imágenes, evaluación y guiado"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:70902993-->
| Componente | Mecanismo / Fórmula | Resultado cuantitativo en Fashion-MNIST | Recomendación práctica |

<!--en:335f1564-->
| **U-Net de eliminación de ruido** | Codificador-decodificador $28 \to 14 \to 7$ + conexiones de salto | $80\%$ de parámetros en baja res.; $57\%$ de MAC en $28 \times 28$ | Concentrar la capacidad de canales en baja resolución; usar GroupNorm |

<!--en:01ea7032-->
| **EMA de pesos** | $\bar{\boldsymbol\theta} \leftarrow \bar{\boldsymbol\theta} + (1 - 2^{-1/n_{1/2}})(\boldsymbol\theta - \bar{\boldsymbol\theta})$ | Reduce la FD en **$0.4$-$0.6$** frente a la iteración final | Muestrear siempre desde los pesos EMA ($n_{1/2} \approx 10^3$-$10^4$) |

<!--en:b4ea6e86-->
| **Distancia de Fréchet (FD)** | $\|\boldsymbol\mu_p - \boldsymbol\mu_q\|^2 + \operatorname{tr}(\boldsymbol\Sigma_p + \boldsymbol\Sigma_q - 2(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2})$ | El suelo real cae $5\times$ de $0.87$ ($1\text{k}$) a $0.17$ ($5\text{k}$) | Indicar siempre el tamaño de muestra $n$ y el suelo entre reales |

<!--en:6cf6f186-->
| **Dropout de etiquetas** | Reemplazar etiqueta $c \leftarrow \varnothing$ con $p_{\textrm{drop}} = 0.1$ | Entrena $\mathbf{u}_c$ ($90\%$) y $\mathbf{u}_\varnothing$ ($10\%$) conjuntamente | $p_{\textrm{drop}} \in [0.1, 0.2]$ basta para el nivel de referencia no condicional |

<!--en:917d3a02-->
| **Guiado sin clasificador** | $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ | $\gamma = 1.25$ sube la concordancia $89\% \to 94\%$ con FD estable | $\gamma \approx 1.25$ suave para FD de distribución; $\gamma > 2$ para tipicidad |
