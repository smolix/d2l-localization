<!--en:1cfabb9f-->
# Introducción

<!--en:e76b887f-->
Hasta hace poco, casi todos los programas que usábamos en un día cualquiera seguían un conjunto rígido de reglas que especificaban cómo debían comportarse. Supongamos que queremos escribir una aplicación para gestionar una tienda en línea. Tras unas horas de trabajo en torno a una pizarra, podríamos acordar las líneas generales de un diseño viable. Los usuarios accederían a la tienda desde un navegador o una aplicación móvil. Una base de datos llevaría el registro de las existencias, los carritos de compra y los pedidos anteriores. En el centro del sistema, la *lógica de negocio* especificaría qué acción corresponde a cada suceso previsto. Cuando un cliente hace clic para añadir un artículo al carrito, el programa inserta una fila que vincula el identificador del usuario con el del producto. Revisamos los casos límite (¿qué pasa si alguien intenta pagar con el carrito vacío?), corregimos algunos errores durante las pruebas y ponemos en marcha el sistema *antes* de ver al primer cliente real. Si podemos definir reglas explícitas que funcionen el $100\%$ de las veces, no hace falta preocuparse por el aprendizaje automático (en inglés, machine learning).

<!--en:55cc3f8d-->
Por fortuna para la comunidad del aprendizaje automático, hay muchas tareas que nos gustaría automatizar y que ponen a prueba hasta a las personas más ingeniosas. Imagine que vuelve a la pizarra con los mejores programadores que conoce para abordar cualquiera de los siguientes problemas:

<!--en:3ec5ac63-->
* Escriba un programa que pronostique el tiempo de mañana a partir de información geográfica, imágenes de satélite y una ventana temporal con las observaciones más recientes.

<!--en:5996621b-->
* Escriba un programa que reciba una pregunta formulada en texto libre y la responda con exactitud. Si la respuesta requiere un cálculo, el programa debe escribir y ejecutar el código necesario.

<!--en:9f64000b-->
* Escriba un programa que identifique a todas las personas y todos los vehículos en una escena de calle y trace el contorno de cada uno.

<!--en:733eb713-->
* Escriba un programa que recomiende a cada usuario libros o música de su agrado entre millones de opciones que nunca descubriría por su cuenta.

<!--en:6f5db7ca-->
* Escriba un programa que, a partir únicamente de la secuencia de aminoácidos de una proteína, prediga la estructura tridimensional que esta adopta al plegarse.

<!--en:f002efdf-->
Hasta los mejores programadores tendrían dificultades para escribir desde cero reglas explícitas para cualquiera de estas tareas. A veces, el patrón subyacente cambia con el tiempo, por lo que el sistema debe adaptarse continuamente para seguir funcionando bien. Con mayor frecuencia, la relación entre entradas y salidas depende de millones de interacciones sutiles, ya sea al pasar de los píxeles en bruto a los contornos de los objetos o de las secuencias de aminoácidos a las estructuras plegadas. No sabemos enunciar las reglas de esas interacciones ni siquiera cuando la vista o el oído nos bastan para resolver la tarea sin esfuerzo.

<!--en:6691fdac-->
El *aprendizaje automático* estudia los algoritmos que mejoran en una tarea gracias a la experiencia, por lo general en forma de datos de observación o de interacción con un entorno. Mientras nadie reescriba el código, una tienda que funciona con reglas atenderá al cliente número un millón exactamente igual que al primero. En cambio, un sistema de aprendizaje automático perfecciona su comportamiento a partir de los datos. Este libro enseña los fundamentos y la práctica del *aprendizaje profundo* (en inglés, deep learning), la familia de métodos de aprendizaje con múltiples capas que impulsa los avances actuales en lenguaje, visión, habla, ciencia y toma de decisiones.

<!--en:c49056db-->
## Un ejemplo para empezar

<!--en:b6eafc55-->
Suponga que sube a un automóvil, dice *«Oye Siri»* y pregunta cómo llegar a la cafetería más cercana. En uno o dos segundos, el teléfono se activa, transcribe la petición, elige una ruta y estima la hora de llegada. En ese breve intercambio ya intervienen varios modelos de aprendizaje automático.

<!--en:212742dd-->
Consideremos solo el primer paso, el de responder a una *palabra de activación* (en inglés, wake word) como *«Alexa»*, *«OK Google»* u *«Oye Siri»* (:numref:`fig_wake_word`). Imagine que se sienta en una habitación silenciosa con solo una computadora y un editor de código para programar desde cero un detector de la palabra de activación. Cada segundo, el micrófono de un teléfono registra unos $16{,}000$ valores (o $44{,}100$ en el audio de un disco compacto). Cada valor mide la amplitud de la variación de la presión del aire en un instante. ¿Qué regla explícita podría tomar un array de $16{,}000$ valores en bruto de un segundo de audio y asignarle de forma fiable una respuesta de $\{\textrm{yes}, \textrm{no}\}$ pese a las diferencias de voz, acento, habitación y ruido de tráfico de fondo? Si no se le ocurre cómo hacerlo, no se preocupe. Nadie sabe escribir esa regla a mano.

<!--en:67d44c1b-->
![Los dos modelos que intervienen en una petición de voz. En el teléfono, un modelo pequeño escucha continuamente y responde sí o no según detecte o no la palabra de activación. Cuando la detecta, un modelo de gran tamaño que funciona como asistente en un centro de datos atiende la petición. Ambos se entrenan con el mismo procedimiento.](../img/wake-word.svg)

<!--en:75046faf-->
El truco está en los ejemplos. Aunque no sepamos formular la regla que asocia las ondas sonoras con las palabras, podemos etiquetar los ejemplos sin esfuerzo. Por tanto, podemos reunir un *conjunto de datos* (en inglés, dataset) con miles de fragmentos de audio y una etiqueta para cada uno que indique si contiene la palabra de activación. En lugar de programar a mano las reglas del reconocedor, escribimos un programa flexible. La relación entre sus entradas y salidas depende de unos *parámetros* numéricos ajustables que funcionan como controles giratorios. Una vez fijados los parámetros, llamamos *modelo* al programa. El conjunto de todas las funciones que podemos obtener al girar los controles es una *familia de modelos*. El metaprograma que ajusta los controles a partir de los datos es un *algoritmo de aprendizaje*.

<!--en:8a6ee67e-->
Una misma familia de modelos, si la elegimos bien, podría reconocer *«Alexa»* con un ajuste de los controles y *«Apricot»* con otro. Por supuesto, con los controles en posiciones aleatorias, el modelo no reconoce ninguna de las dos palabras. El *entrenamiento* (en inglés, training) es el bucle en el que los datos guían el ajuste de los controles hasta alcanzar valores útiles (:numref:`fig_ml_loop`):

<!--en:00ab0fb7-->
1. Inicializamos al azar los parámetros del modelo, de modo que al principio no sabe nada.

<!--en:af8386a3-->
1. Extraemos una muestra de ejemplos del conjunto de datos (fragmentos de audio con sus etiquetas $\{\textrm{yes}, \textrm{no}\}$).

<!--en:3d939e9d-->
1. Ajustamos ligeramente los parámetros para que las predicciones del modelo se acerquen más a las etiquetas de esos ejemplos.

<!--en:89b61ac8-->
1. Repetimos los pasos 2 y 3 hasta que el rendimiento deje de mejorar.

<!--en:3d381678-->
![Un proceso de entrenamiento típico.](../img/ml-loop.svg)

<!--en:cb8cdf62-->
Podemos entender este enfoque como una forma de *programar con datos*. Si volvemos a la :numref:`fig_wake_word`, sorprende que se use exactamente el mismo procedimiento para entrenar los dos modelos que intervienen en una petición por voz. En el teléfono, el diminuto detector de la palabra de activación tiene unos cien mil parámetros y funciona continuamente con un consumo del orden de los milivatios. En el centro de datos, el asistente conversacional tiene cientos de miles de millones de parámetros y puede responder preguntas abiertas, traducir de un idioma a otro o depurar software.

<!--en:a48d4684-->
## Componentes principales

<!--en:d1d8ad46-->
Predecir etiquetas conocidas a partir de las entradas, como en la detección de la palabra de activación, se denomina *aprendizaje supervisado* (en inglés, supervised learning). Tanto en el aprendizaje supervisado como en los demás enfoques de este libro encontramos cuatro componentes principales:

<!--en:d284bd84-->
1. **Datos** a partir de los cuales aprender.

<!--en:afe3a480-->
1. Un **modelo** que especifica cómo se transforman las entradas en salidas.

<!--en:51479f24-->
1. Una **función objetivo** que mide el rendimiento del modelo.

<!--en:12867292-->
1. Un **algoritmo de optimización** que ajusta los parámetros del modelo para mejorar el valor de la función objetivo.

<!--en:3e600d96-->
### Datos

<!--en:3140127f-->
Un conjunto de datos es una colección de *ejemplos* (también llamados *puntos de datos*, *instancias* o *muestras*). Cada ejemplo tiene atributos numéricos llamados *características* (en inglés, features), también conocidos como *entradas* o *covariables*. En los problemas de aprendizaje supervisado, cada ejemplo tiene además un valor que se quiere predecir, llamado *etiqueta* (en inglés, label).

<!--en:29b09686-->
A veces, todos los ejemplos tienen el mismo número de características. Las características de cada ejemplo forman entonces un vector de longitud fija. Esa longitud es la *dimensionalidad* de la entrada. Una fotografía en color de $200 \times 200$ contiene $200 \times 200 \times 3 = 120{,}000$ valores de brillo repartidos entre los canales rojo, verde y azul. La ficha de ingreso de un paciente en un hospital puede reunir en un vector de longitud fija los signos vitales, las mediciones de laboratorio y los diagnósticos para predecir la supervivencia a los 30 días. Los vectores de longitud fija son prácticos, pero muchos datos del mundo real no encajan en ese formato. En la web encontramos fotografías de todo tipo de resoluciones y relaciones de aspecto. Las reseñas de los clientes pueden ir desde dos palabras (*«¡Qué porquería!»*) hasta varias páginas. En la práctica, dividimos el texto en *tokens* discretos (palabras o subpalabras) y representamos cada documento como una secuencia de longitud variable de identificadores de tokens. Una ventaja característica del aprendizaje profundo es la facilidad con que las arquitecturas modernas procesan directamente imágenes de distintos tamaños, grabaciones de distinta duración y textos de distinta longitud.

<!--en:499e4aaa-->
Importan tanto la cantidad como la calidad de los datos. Las redes profundas con gran capacidad expresiva se benefician de la abundancia de datos. Los modelos de lenguaje modernos se entrenan con corpus que contienen del orden de diez billones ($10^{13}$) de tokens. A esa escala, los supuestos simplificadores rígidos pueden dar paso a estructuras complejas que el modelo aprende de los datos. Sin embargo, por muchos datos que reunamos, si están dañados o son poco representativos, la cantidad no compensa esos defectos (*si entra basura, sale basura*). Un clasificador de lesiones cutáneas que se entrena exclusivamente con imágenes de piel clara cometerá errores peligrosos al evaluar imágenes de piel oscura. Si un sistema de selección de currículos se entrena con decisiones de contratación sesgadas del pasado, automatizará los prejuicios de entonces sin que nadie del equipo de ingeniería se lo proponga. Preguntarse qué abarca un conjunto de datos y a quién deja fuera forma parte del diseño del sistema desde el principio.

<!--en:768d2c33-->
### Modelos

<!--en:e6dd3c3e-->
Un *modelo* es una función computacional parametrizada que transforma entradas de un tipo en predicciones de otro. En los modelos de aprendizaje profundo, las transformaciones lineales y no lineales se encadenan en muchas capas parametrizadas, desde la inferior hasta la superior. De ahí el nombre de aprendizaje *profundo*. El tamaño de los modelos va desde los dos números que definen una recta hasta los cientos de miles de millones de *pesos* (en inglés, weights) de un modelo de lenguaje de vanguardia.

<!--en:b87496fa-->
### Funciones objetivo

<!--en:98becc78-->
Para expresar matemáticamente qué significa «mejorar con la experiencia», necesitamos una medida escalar del error llamada *función objetivo*. También la llamamos *función de pérdida* (en inglés, loss function) porque, por convención, los valores más bajos son mejores. Para valores objetivo numéricos continuos, la pérdida más habitual es el *error cuadrático*, el cuadrado de la diferencia entre la predicción y el valor verdadero. En clasificación, lo que suele interesarnos en última instancia es la tasa de error (la fracción de ejemplos mal clasificados). Esta tasa varía de forma discontinua al cambiar los parámetros, por lo que no ofrece una pendiente suave que podamos seguir. En su lugar, minimizamos una pérdida *sustituta* que sea suave. La más habitual es la *entropía cruzada*, que penaliza al modelo cada vez que asigna una probabilidad baja a la clase verdadera (:numref:`chap_mdl-information-theory`).

<!--en:c7585c80-->
Reducir a cero la pérdida en los ejemplos que usamos para ajustar los parámetros no garantiza la exactitud de las predicciones con entradas nuevas. Lo que nos interesa es la *generalización* a ejemplos que el modelo nunca ha visto. Un estudiante puede memorizar el examen de práctica del año pasado y aun así reprobar el examen final si las preguntas son nuevas. Del mismo modo, un modelo de gran capacidad puede memorizar las peculiaridades de los ejemplos de entrenamiento. Este problema se llama *sobreajuste* (en inglés, overfitting). Por eso dividimos los datos en un *conjunto de entrenamiento*, que usamos para ajustar los parámetros, y un *conjunto de prueba*, que reservamos exclusivamente para medir qué tan bien generaliza el modelo entrenado. En la práctica, también reservamos un *conjunto de validación* para la selección de modelos.

<!--en:3167aa86-->
### Algoritmos de optimización

<!--en:12a2d45d-->
Una vez que tenemos los datos, una familia de modelos y una función de pérdida, necesitamos un algoritmo para buscar buenos valores de los parámetros. Entrenamos casi todos los modelos de este libro con variantes del *descenso de gradiente*. En cada paso, calculamos cómo cambiaría la pérdida al modificar ligeramente cada parámetro y avanzamos en la dirección en que la pérdida disminuye. Promediar ese cálculo sobre millones o billones de ejemplos de entrenamiento en cada paso sería demasiado lento. Por eso, en cada actualización estimamos ese promedio a partir de un *minilote* (en inglés, minibatch) de unos pocos ejemplos elegidos al azar. Este algoritmo se llama *descenso de gradiente estocástico* (en inglés, stochastic gradient descent, SGD). Con sus variantes adaptativas modernas (:numref:`chap_optimization`) se entrenan todas las redes profundas que estudiaremos. Una vez terminado el entrenamiento, los pesos se mantienen fijos. Ejecutar una pasada hacia adelante del modelo con entradas nuevas se llama *inferencia*.

<!--en:0670d7f4-->
## Tipos de problemas de aprendizaje automático

<!--en:9ea154fa-->
Con estos cuatro componentes en mente, veamos las principales formas de plantear los problemas que encontraremos a lo largo del libro.

<!--en:5866c371-->
### Aprendizaje supervisado

<!--en:aa1746c8-->
En el aprendizaje supervisado, cada ejemplo del conjunto de datos empareja unas características con una etiqueta. A partir de esos pares, el algoritmo de aprendizaje produce un modelo que predice etiquetas para entradas nuevas (:numref:`fig_supervised_learning`). En la formulación probabilística, el modelo estima la distribución condicional de la etiqueta dadas las características. Así podemos abordar una variedad sorprendente de decisiones prácticas, desde diagnosticar tumores en imágenes de tomografía computarizada hasta pronosticar la demanda de electricidad para la próxima hora.

<!--en:3ff881f1-->
![Aprendizaje supervisado.](../img/supervised-learning.svg)

<!--en:03dbe744-->
#### Regresión

<!--en:be771d9b-->
Cuando el valor objetivo es numérico y continuo y responde a la pregunta *¿cuánto?* o *¿cuántos?*, la tarea es de *regresión*. Consideremos cómo estimar el precio de venta de una vivienda a partir de `[square footage, bedrooms, bathrooms, walk-minutes to downtown]`. Los valores podrían ser `[600, 1, 1, 60]` en Manhattan y `[3000, 4, 3, 10]` en Pittsburgh. El mismo planteamiento sirve para predecir la duración de una estancia hospitalaria o de una operación, o cuánta lluvia caerá en seis horas. Los factores que no medimos siempre introducen variabilidad, por lo que las predicciones rara vez coinciden exactamente con los valores objetivo. Como veremos, minimizar el error cuadrático equivale a modelar esos residuos como ruido gaussiano.

<!--en:d01a300d-->
#### Clasificación

<!--en:09a4e4fd-->
Cuando el valor objetivo responde a la pregunta *¿cuál de estas categorías?* y las categorías forman un conjunto discreto, la tarea es de *clasificación*. La clasificación es *binaria* si hay dos clases (`{cat, dog}` o `{benign, malignant}`) y *multiclase* si hay más (como los dígitos `{0, ..., 9}`). Una etiqueta categórica por sí sola oculta la incertidumbre de la predicción. Los clasificadores devuelven una distribución de probabilidad sobre las clases que expresa el grado de confianza calibrado de cada predicción ($90\%$ de que sea un gato, $10\%$ de que sea un perro). La entropía cruzada proporciona una pérdida suave para entrenar el clasificador.

<!--en:6064a337-->
Sin embargo, las probabilidades por sí solas no determinan qué decisión tomar, porque los costos de los distintos errores pueden ser muy diferentes. Suponga que encuentra una seta en su jardín (:numref:`fig_death_cap`). Un clasificador de imágenes estima en $0.2$ la probabilidad de que sea una oronja verde, una seta mortal (con un $80\%$ de probabilidad, se puede comer sin peligro).

<!--en:5d69aee3-->
![Oronja verde. ¡No la coma!](../img/death-cap.jpg)

<!--en:9eaef2d4-->
Si eligiera la clase más probable, la recomendación sería *«cómasela»*. Sería una insensatez hacerle caso. Una cena deliciosa no justifica un riesgo del $20\%$ de sufrir insuficiencia hepática. La pérdida esperada de comerse la seta ($0.2 \times \infty + 0.8 \times 0 = \infty$) supera con creces el pequeño pesar de desechar una seta comestible ($0.8$). Para tomar una decisión racional, ponderamos las probabilidades predichas por los costos asimétricos de las acciones. En este caso, la cautela le salva la vida, pues la seta de la :numref:`fig_death_cap` es, en efecto, una oronja verde.

<!--en:3987a4fa-->
La clasificación multiclase también se aplica a conjuntos enormes de etiquetas. En esencia, un *modelo de lenguaje* moderno es un clasificador multiclase con un vocabulario de unos $100{,}000$ tokens. Responde una y otra vez a la misma pregunta: *dado el texto escrito hasta ahora, ¿qué token viene a continuación?* (:numref:`fig_next_token`). Extraemos un token al azar según esa distribución y lo añadimos al prompt. Al repetir el proceso, generamos prosa coherente, ecuaciones o código, un token a la vez.

<!--en:5d3e8610-->
![La predicción del siguiente token como tarea de clasificación. A partir del texto escrito hasta el momento, el modelo asigna una probabilidad a cada token del vocabulario. De unas 100 000 clases, se muestran las cinco más probables.](../img/intro-next-token.svg)

<!--en:04d35b6f-->
#### Detección, segmentación y etiquetado

<!--en:453454ed-->
La clasificación de etiqueta única supone que una sola categoría describe toda la entrada. Incluso un clasificador que distingue casi a la perfección entre gatos y perros tiene dificultades con una ilustración de *Los músicos de Bremen* (:numref:`fig_stackedanimals`). En ella, un gallo está posado sobre un gato, el gato está de pie sobre un perro y el perro, sobre un burro.

<!--en:a502972b-->
![Un burro, un perro, un gato y un gallo.](../img/stackedanimals.png)

<!--en:330dde0a-->
¿Qué salida queremos obtener para una escena compleja? Si solo nos interesa saber *qué* categorías aparecen, sin importar dónde, la *clasificación multietiqueta* (o *etiquetado*, en inglés, tagging) predice por separado la probabilidad de que esté presente cada etiqueta candidata (`donkey`, `dog`, `cat`, `rooster`). En visión artificial (:numref:`chap_cv`), sin embargo, suele interesarnos también la estructura espacial. La *detección de objetos* predice un cuadro delimitador (en inglés, bounding box) y una categoría para cada animal. La *segmentación de instancias* traza máscaras con precisión de un píxel incluso donde un animal se superpone a otro. Los modelos multimodales de visión y lenguaje describen directamente en lenguaje natural cómo están dispuestos los animales.

<!--en:ab022012-->
#### Búsqueda, ordenación y recomendación

<!--en:4bdb3de1-->
En las tareas de búsqueda y recuperación (en inglés, retrieval), el objetivo es asignar a cada candidato una puntuación según su relevancia para la consulta y devolver primero los elementos más relevantes. Esto se aplica tanto al ordenar páginas web como al recuperar pasajes de referencia de una colección de documentos para que un modelo de lenguaje pueda fundamentar sus respuestas (:numref:`chap_lm_encoders`). Los *sistemas de recomendación* añaden la *personalización*. Entre millones de películas, canciones o productos, seleccionan los que se ajustan a los gustos de cada persona. Para ello usan tanto la retroalimentación explícita (valoraciones con estrellas) como las señales implícitas (clics, tiempo de visualización, canciones que se omiten).

<!--en:addcbf98-->
Si un sistema de recomendación se limita a predecir las preferencias a partir de las valoraciones observadas, es fácil pasar por alto algunos problemas. La retroalimentación está *censurada* porque la gente valora con mucha más frecuencia las películas que le encantaron o que detestó que las que le parecieron mediocres. Peor aún, una vez en uso, las recomendaciones cambian lo que los usuarios ven a continuación. Así se crean *bucles de retroalimentación* (en inglés, feedback loops). Los elementos populares acumulan clics por el mero hecho de aparecer. Al volver a entrenar el modelo con esos clics, este los recomienda con aún mayor frecuencia.

<!--en:ba4ada25-->
#### Aprendizaje de secuencias

<!--en:13f22608-->
En la regresión y la clasificación de imágenes, tratamos las entradas sucesivas como independientes. Una vez que el modelo evalúa un ejemplo, lo olvida. Sin embargo, el habla, el texto, el video y los registros continuos de signos vitales en cuidados intensivos son *secuencias de longitud variable* cuyo significado depende del orden temporal y de las relaciones entre elementos distantes. En el *aprendizaje de secuencia a secuencia*, el modelo transforma una secuencia de entrada en una secuencia de salida. Sus longitudes pueden diferir mucho, al igual que las posiciones que ocupan los elementos correspondientes en cada secuencia:

<!--en:6ca186f5-->
* **Reconocimiento automático del habla y síntesis de voz.** Una frase hablada (:numref:`fig_speech`) contiene decenas de miles de muestras de audio por segundo, aunque basten unos pocos caracteres para transcribirla. No hay una correspondencia uno a uno entre las muestras y las letras. La síntesis de voz a partir de texto transforma el texto en habla.

<!--en:154c83e4-->
![Una grabación de audio y su transcripción. Del audio se toman 44 100 muestras por segundo, como en un disco compacto. Cada palabra hablada abarca miles de muestras de amplitud, por lo que no hay una correspondencia uno a uno entre la entrada y la salida.](../img/intro-speech.svg)

<!--en:68973f62-->
* **Traducción automática y tareas de lenguaje.** Al traducir de una lengua a otra, las cláusulas pueden aparecer en un orden distinto al del original. También puede cambiar el orden de las palabras dentro de una cláusula. Un ejemplo conocido es el alemán, donde el verbo puede ocupar la posición final:

<!--en:fcf027e4-->
Hace una década, la transcripción del habla, la traducción, la generación de resúmenes y el diálogo exigían un pipeline distinto para cada tarea. Con las arquitecturas modernas para secuencias (del :numref:`chap_rnn` al :numref:`chap_modern_rnn`), un solo modelo preentrenado puede encargarse de todas ellas.

<!--en:ea7fbd91-->
### Aprendizaje no supervisado y autosupervisado

<!--en:2eca5a1a-->
Etiquetar los datos a mano es costoso y las etiquetas son específicas de cada tarea. En cambio, abundan el texto, las imágenes, el audio y las mediciones científicas en bruto. En el *aprendizaje no supervisado* (en inglés, unsupervised learning) nos preguntamos qué estructura podemos extraer únicamente de los datos sin etiquetar:

<!--en:cd243ed4-->
* **Agrupamiento y estimación de subespacios:** El agrupamiento (en inglés, clustering) reúne fotos o comportamientos de clientes en grupos coherentes sin definir categorías de antemano. También podemos buscar coordenadas de baja dimensión que capten los grados de libertad esenciales de observaciones de alta dimensión. Para ello podemos recurrir al *análisis de componentes principales* o buscar una variedad no lineal que describa los datos.

<!--en:42c30caf-->
* **Aprendizaje de representaciones:** Representamos símbolos discretos u objetos multimodales en un espacio euclidiano de modo que las relaciones semánticas se expresen como relaciones geométricas. Un ejemplo clásico son las analogías entre vectores, como `"Rome"` $-$ `"Italy"` $+$ `"France"` $\approx$ `"Paris"`.

<!--en:0a544d15-->
* **Modelado generativo:** Un modelo *discriminativo* asigna una etiqueta a datos de alta dimensión (recibe una foto y devuelve `"cat"`). Un modelo *generativo* aprende la distribución de datos lo bastante bien como para sintetizar nuevas muestras realistas (:numref:`fig_discriminative_generative`). Entre los primeros avances destacan los *autocodificadores variacionales* :cite:`Kingma.Welling.2014,rezende2014stochastic`, las *redes generativas antagónicas* :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` y los *flujos normalizantes* :cite:`dinh2014nice,dinh2017density`. Hoy, los modelos de *difusión* y de flow matching :cite:`sohl2015deep,song2019generative,ho2020denoising,song2021score` aprenden a transformar paso a paso el ruido aleatorio en datos estructurados. Así generan imágenes de alta resolución, audio, video y estructuras moleculares.

<!--en:012ecf64-->
![Un modelo discriminativo obtiene una etiqueta a partir de los datos. Un modelo generativo produce datos a partir de una descripción.](../img/intro-generative.svg)

<!--en:33fede0b-->
De todos estos enfoques, el de mayor repercusión ha sido el *aprendizaje autosupervisado* (en inglés, self-supervised learning), que construye los valores que el modelo debe predecir a partir de los propios datos sin etiquetar. La tarea puede consistir en predecir el siguiente token en textos de la web, completar palabras enmascaradas :cite:`Devlin.Chang.Lee.ea.2018` o reconstruir parches de imagen enmascarados :cite:`he2022masked`. Predecir en cada posición el siguiente token a lo largo de billones de palabras obliga a una sola red a interiorizar la sintaxis, el conocimiento del mundo, la estructura del código y los patrones de razonamiento sin una sola etiqueta manual. Llamamos *preentrenamiento* (en inglés, pretraining) al entrenamiento inicial que recibe una sola vez un *modelo base* de propósito general. Después, mediante el *ajuste fino* supervisado (en inglés, fine-tuning), la alineación con las preferencias humanas y el acceso a herramientas, podemos adaptar ese mismo modelo preentrenado para convertirlo en un clasificador, un asistente o un agente autónomo de programación (:numref:`fig_pretrain_adapt`).

<!--en:ed1bdfea-->
![Un solo preentrenamiento, muchas adaptaciones. Se preentrena un único modelo con textos de la web mediante la predicción del siguiente token, sin etiquetas. El ajuste fino con ejemplos etiquetados, el aprendizaje a partir de las preferencias humanas y el acceso a herramientas convierten el modelo base resultante en un clasificador, un asistente o un agente.](../img/intro-pretrain-adapt.svg)

<!--en:000d2863-->
### Interacción con un entorno

<!--en:d74bea3c-->
Tanto el preentrenamiento supervisado como el autosupervisado se realizan *sin interacción con el entorno* (en inglés, offline). Recopilamos datos del mundo una sola vez y, a partir de ahí, el aprendizaje transcurre a puerta cerrada (:numref:`fig_data_collection`).

<!--en:93f15e40-->
![Recopilación de datos de un entorno para el aprendizaje supervisado.](../img/data-collection.svg)

<!--en:7f91dc0a-->
Sin embargo, cuando desplegamos un modelo en el mundo real, esa separación deja de existir. Los entornos cambian de forma natural con el tiempo y tanto los adversarios como los usuarios reaccionan al propio modelo. Quienes envían correo no deseado redactan sus mensajes expresamente para eludir la versión anterior del filtro. Así se produce un *cambio de distribución* (en inglés, distribution shift) entre los datos de entrenamiento y los de despliegue.

<!--en:9debc782-->
### Aprendizaje por refuerzo y agentes

<!--en:7f5906fd-->
Cuando un sistema debe elegir *acciones* cuyas consecuencias modifican los estados futuros del mundo, entramos en el ámbito del *aprendizaje por refuerzo* (en inglés, reinforcement learning) (:numref:`fig_rl-environment`). En cada paso, un *agente* recibe una *observación*, elige una *acción* según su *política* (en inglés, policy) y recibe una *recompensa* escalar mientras el entorno pasa a un nuevo estado.

<!--en:0ead0ea0-->
![Interacción de un agente con su entorno en el aprendizaje por refuerzo.](../img/rl-environment.svg)

<!--en:a6f0d5a1-->
El aprendizaje profundo por refuerzo captó por primera vez la atención del público cuando sus sistemas aprendieron a dominar los videojuegos de Atari a partir de los píxeles de la pantalla :cite:`mnih2015human` y derrotaron al campeón europeo de go :cite:`Silver.Huang.Maddison.ea.2016`. Hoy también es fundamental para el postentrenamiento de los modelos de lenguaje. Las respuestas candidatas reciben una puntuación de modelos entrenados para predecir las preferencias humanas :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training` o de verificadores automáticos que ejecutan pruebas unitarias o comprueban demostraciones matemáticas :cite:`DeepSeekAI.2025`. Cuando un modelo de lenguaje usa *herramientas* externas en un bucle de observaciones y acciones que abarca varios turnos, se convierte en un *agente* autónomo (:numref:`chap_lm_agents`). Con esas herramientas puede ejecutar comandos del intérprete de comandos, leer archivos o consultar motores de búsqueda.

<!--en:00bf9ce3-->
El aprendizaje por refuerzo plantea tres dificultades que no aparecen en el aprendizaje supervisado convencional. La primera es la *asignación de crédito* (en inglés, credit assignment). Si una partida de ajedrez termina en victoria o derrota después de 60 jugadas, ¿a qué jugada anterior cabe atribuir el mérito o la culpa? La segunda es la *observabilidad parcial*, pues las observaciones pueden ocultar parte del verdadero estado del mundo. La tercera es la tensión entre la *explotación* (obtener recompensas con la mejor estrategia conocida) y la *exploración* (probar acciones desconocidas que podrían dar mejores resultados). Hay casos particulares útiles cuando se observa el estado completo (*procesos de decisión de Markov*), cuando las acciones no modifican los estados futuros (*bandidos contextuales*, en inglés, contextual bandits) o cuando no hay estado alguno (*bandidos multibrazo*, en inglés, multi-armed bandits).

<!--en:44c050db-->
## El camino hacia el aprendizaje profundo

<!--en:ddfa0db6-->
Aunque las arquitecturas modernas son recientes, la idea de aprender de datos ruidosos tiene una larga historia en las matemáticas y la ciencia. Entre sus antecedentes figuran el cálculo de probabilidades de Bernoulli, el método de mínimos cuadrados de Legendre y Gauss :cite:`Legendre.1805`, la teoría de la información de Shannon, la formulación de la inteligencia de las máquinas que propuso Turing en 1950 :cite:`Turing.1950` y la hipótesis de Hebb sobre el refuerzo sináptico :cite:`Hebb.1949`. Las primeras *redes neuronales* tomaron como inspiración general los circuitos biológicos :cite:`McCulloch.Pitts.1943` y sentaron dos bases que perduran. La primera consiste en apilar *capas* en las que se alternan transformaciones lineales con funciones no lineales que se aplican elemento a elemento. La segunda consiste en diferenciar el conjunto de capas de extremo a extremo mediante la regla de la cadena, procedimiento que conocemos como *retropropagación* (en inglés, backpropagation) :cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:cf1c96dc-->
Sin embargo, entre 1995 y 2005, aproximadamente, las redes neuronales perdieron terreno frente a los métodos de núcleo (en inglés, kernel methods), los árboles de decisión y los modelos gráficos. Estos métodos ofrecían garantías más sólidas y se entrenaban de forma fiable con conjuntos de datos pequeños. Las 150 flores del conjunto Iris de Fisher, de 1936, todavía aparecían con frecuencia en los artículos científicos, y los 60 000 dígitos de MNIST se consideraban un conjunto «grande». Dos cambios invirtieron esa tendencia. Durante varias décadas creció enormemente el volumen de datos digitales procedentes de la web y de sensores de bajo costo. A ello se sumó el cómputo paralelo en GPU diseñadas en un principio para videojuegos (:numref:`tab_intro_decade`). La capacidad de cómputo creció mucho más rápido que el ancho de banda de memoria o la capacidad de la memoria. Por eso, las redes neuronales con muchos parámetros aprovechaban especialmente bien el hardware cuando se entrenaban con SGD por minilotes en muchas pasadas por los datos. Así cobraron nueva vida, a una escala mucho mayor, ideas fundamentales de las redes convolucionales :cite:`LeCun.Bottou.Bengio.ea.1998`, las recurrencias con compuertas :cite:`Hochreiter.Schmidhuber.1997` y Q-learning :cite:`Watkins.Dayan.1992`.

<!--en:f067db93-->
:Conjuntos de datos, modelos de mayor tamaño entrenados con ellos y cómputo empleado en una ejecución de entrenamiento, por orden de magnitud. El tamaño de cada conjunto de datos se expresa en ejemplos (flores, dígitos, imágenes) o en tokens.

<!--en:fcb90698-->
|Año|Conjunto de datos|Modelo entrenado de mayor tamaño (parámetros)|Cómputo por ejecución de entrenamiento (operaciones de punto flotante)|

<!--en:08c499e6-->
|1970|Iris, $10^2$ flores|$10^1$|$10^5$|

<!--en:5c703224-->
|1998|MNIST, $10^5$ dígitos manuscritos|$10^5$|$10^{13}$|

<!--en:f280313d-->
|2012|ImageNet, $10^6$ imágenes etiquetadas|$10^8$|$10^{18}$|

<!--en:f9bbba85-->
|2020|Textos de la web, $10^{11}$ tokens|$10^{11}$|$10^{23}$|

<!--en:6470e9b6-->
|2025|Textos de la web, $10^{13}$ tokens|$10^{12}$|$10^{26}$|

<!--en:e62ce758-->
El aumento de escala por sí solo no bastó. Varios avances en algoritmos y sistemas hicieron posible el aprendizaje profundo moderno:

<!--en:b8f6c47f-->
* **Jerarquías visuales de extremo a extremo.** En 2012, AlexNet, una red convolucional de ocho capas entrenada con dos GPU para videojuegos, redujo la tasa de error top-5 en ImageNet de aproximadamente el $26\%$ al $15\%$ :cite:`Krizhevsky.Sutskever.Hinton.2012`. Poco después, esa tasa cayó por debajo del $3\%$ :cite:`Hu.Shen.Sun.2018`. Los filtros que se aprendían directamente de los píxeles superaron a los pipelines de visión diseñados a mano durante décadas gracias, en parte, a técnicas de regularización como el *dropout* :cite:`Bishop.1995,Srivastava.Hinton.Krizhevsky.ea.2014`.

<!--en:35007a73-->
* **La atención y el Transformer.** Con los *mecanismos de atención* :cite:`Bahdanau.Cho.Bengio.2014`, los modelos de secuencias ya no tenían que comprimir entradas de longitud arbitraria en un único vector de tamaño fijo. En su lugar, podían aprender a consultar la entrada según su contenido. El *Transformer* :cite:`Vaswani.Shazeer.Parmar.ea.2017`, una arquitectura basada enteramente en la atención, unificó el modelado en ámbitos como el lenguaje :cite:`Devlin.Chang.Lee.ea.2018,brown2020language`, la visión :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021,liu2021swin`, el habla :cite:`gulati2020conformer` y la toma de decisiones :cite:`chen2021decision`.

<!--en:883d4d1b-->
* **Modelos fundacionales, alineación y razonamiento.** Primero se preentrenan los modelos de lenguaje para predecir el siguiente token en corpus a escala de la web :cite:`brown2020language,hoffmann2022training`. Después se aplican la alineación con las preferencias humanas :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training` y el aprendizaje por refuerzo con verificadores de código y de resultados matemáticos :cite:`DeepSeekAI.2025`. Esta combinación convirtió los modelos de lenguaje en asistentes de propósito general y en agentes capaces de razonar en varios pasos.

<!--en:bad8b7bc-->
* **Síntesis con modelos generativos profundos.** El entrenamiento adversarial :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` y la eliminación iterativa de ruido mediante *modelos de difusión* :cite:`sohl2015deep,ho2020denoising,song2021score` hicieron habitual la síntesis de imágenes y videos fotorrealistas y de audio realista a partir de descripciones textuales :cite:`Rombach.Blattmann.Lorenz.ea.2022,ramesh2022hierarchical,saharia2022photorealistic`.

<!--en:d90bc2f3-->
* **Sistemas distribuidos y frameworks abiertos.** Los algoritmos de entrenamiento distribuido coordinan hoy miles de aceleradores en una sola ejecución de entrenamiento. A su vez, los frameworks imperativos al estilo de NumPy que ofrecen diferenciación automática y compilación (PyTorch, JAX y TensorFlow) redujeron a media docena de líneas legibles de Python lo que en 2014 era una tarea de una semana para estudiantes de doctorado en Carnegie Mellon.

<!--en:1aadffc1-->
## La esencia del aprendizaje profundo

<!--en:c71bd424-->
Lo que distingue al aprendizaje profundo de los pipelines clásicos es el *aprendizaje de representaciones de extremo a extremo*. Antes de 2012, aplicar el aprendizaje automático a la visión o al habla exigía dedicar años a diseñar a mano extractores de características específicos de cada campo, como los detectores de bordes de Canny :cite:`Canny.1987` o los descriptores SIFT :cite:`Lowe.2004`. Sus salidas servían de entrada a un clasificador poco profundo y permanecían fijas durante el entrenamiento del clasificador. El aprendizaje profundo sustituye todo el pipeline por capas diferenciables que se ajustan en conjunto para alcanzar el objetivo final. Al prescindir de la ingeniería de características específica de cada campo, el aprendizaje profundo también eliminó barreras entre disciplinas. Hoy, variantes de las mismas arquitecturas traducen el habla :cite:`Xiong.Wu.Alleva.ea.2018`, generan en segundos pronósticos meteorológicos mundiales para los próximos diez días y predicen las estructuras tridimensionales de más de doscientos millones de proteínas catalogadas. Este último avance mereció la mitad del Premio Nobel de Química de 2024.

<!--en:95e8fd9f-->
Igual de llamativo es el *escalado predecible* (:numref:`fig_scaling_schematic`). A medida que aumentan a la par el tamaño del modelo, el tamaño del conjunto de datos y el cómputo de entrenamiento, la pérdida de entropía cruzada sigue una frontera suave que obedece a una ley de potencias y se representa en ejes logarítmicos :cite:`kaplan2020scaling,hoffmann2022training`. Trabajar a mayor escala dejó de ser una apuesta a ciegas y se convirtió en una disciplina cuantitativa de la ingeniería. Esto ilustra lo que Rich Sutton (2019) llamó la *lección amarga* (en inglés, bitter lesson). Los métodos generales de aprendizaje y búsqueda que aprovechan una mayor capacidad de cómputo acaban superando una y otra vez a los enfoques basados en heurísticas humanas programadas a mano. Por supuesto, trabajar a gran escala también exige decisiones de diseño. Las partes Temas avanzados y Modelos de lenguaje de este libro nacen de dos retos de diseño: crear arquitecturas que aprovechen bien la memoria y el cómputo, y definir objetivos que den lugar a un comportamiento fiable.

<!--en:93f9240c-->
![Esquema de una ley de escalado. En ejes logarítmicos se representa la pérdida en función del cómputo de entrenamiento para modelos de tamaño creciente. La pérdida de cada modelo acaba por estabilizarse. La envolvente de esta familia de curvas es una recta e indica la pérdida del mejor modelo para cada presupuesto de cómputo. Los ejes solo muestran potencias de diez porque la figura es esquemática. Las curvas obtenidas a partir de mediciones se muestran en la :numref:`sec_scaling-laws`.](../img/intro-scaling.svg)

<!--en:b1396687-->
Sin embargo, desplegar estos sistemas en el mundo real exige humildad. Aunque los vehículos autónomos ya prestan servicios comerciales en varias ciudades, lograr que conduzcan con plena autonomía en todas partes sigue siendo difícil por la *cola larga* (en inglés, long tail). En la vía pública se dan situaciones tan raras que ocurren en uno de cada millón de casos y para las que no hay precedentes similares en los registros de entrenamiento. En términos más generales, los sistemas de IA no tienen nada de mágico ni poseen una conciencia incipiente. Son modelos estadísticos que optimizan objetivos elegidos por personas a partir de conjuntos finitos de datos que también recopilan personas. Cuando los modelos evalúan solicitudes de préstamo, ayudan al personal médico o automatizan tareas cognitivas rutinarias, importan preguntas concretas. *¿Quién eligió el objetivo? ¿Qué abarcaban los datos de entrenamiento? ¿Cómo se comporta el sistema ante una entrada ajena a su experiencia?*

<!--en:00317141-->
Desde el principio, la costumbre de compartir el trabajo abiertamente ha acelerado los avances en aprendizaje profundo. Se publican arquitecturas, se ponen a disposición de todos bibliotecas de código abierto y pesos de modelos, y se comparte código reproducible entre el mundo académico y la industria. Con ese mismo espíritu, cada capítulo de este libro combina los fundamentos matemáticos con cuadernos ejecutables. Comencemos.

<!--en:30ac03ff-->
## Resumen

<!--en:0fb64fe8-->
Con el aprendizaje automático creamos programas que mejoran su comportamiento a partir de los datos y la interacción, sin tener que escribir a mano las reglas que rigen ese comportamiento. Todas las formulaciones combinan cuatro componentes principales: los datos, un modelo parametrizado, una función objetivo (o función de pérdida) y un algoritmo de optimización, casi siempre una variante del descenso de gradiente estocástico por minilotes. Evaluamos el modelo con datos reservados para comprobar su capacidad de generalización. El aprendizaje profundo se distingue por aprender representaciones en múltiples capas *de extremo a extremo* a partir de las entradas en bruto. Esto se aplica al aprendizaje supervisado (regresión, clasificación, percepción espacial estructurada, ordenación y transducción de secuencias), al preentrenamiento no supervisado y autosupervisado, al modelado generativo y al aprendizaje por refuerzo. Los conjuntos de datos a escala de la web, el cómputo paralelo con GPU, las leyes de escalado predecibles y los frameworks de código abierto con diferenciación automática han hecho posible que un mismo conjunto de arquitecturas sustente hoy la IA en ámbitos tan diversos como el lenguaje, la visión, la ciencia y los agentes autónomos.

<!--en:2294243a-->
## Ejercicios

<!--en:f0b0f7cd-->
1. **Reglas frente a aprendizaje.** ¿Qué partes del código que escribe actualmente podrían «aprenderse», es decir, mejorarse si un algoritmo aprendiera a tomar automáticamente ciertas decisiones de diseño? ¿Incluye su código decisiones de diseño basadas en heurísticas, como un umbral ajustado a mano o una regla de prioridad?
    1. Exprese una de esas decisiones como una función que asigne una salida a cada entrada y describa una entrada para la que falle la heurística.
    1. ¿Qué datos y etiquetas podría recopilar para que el modelo aprendiera el comportamiento deseado? ¿Qué función objetivo minimizaría durante el entrenamiento? ¿Cómo compararía el rendimiento del modelo entrenado con el de la heurística?

<!--en:65eafc15-->
1. **Formulaciones de problemas.** Asigne cada una de las siguientes tareas a una de las formulaciones de este capítulo (*regresión*, *clasificación*, *clasificación multietiqueta*, *detección de objetos*, *aprendizaje de secuencia a secuencia*, *agrupamiento* o *aprendizaje por refuerzo*). Indique en cada caso si el modelo aprende a partir de una etiqueta, de una recompensa o de ninguna de las dos.
    1. Estimar el precio de reventa de un automóvil usado a partir de su antigüedad, kilometraje y modelo.
    1. Trazar un cuadro delimitador alrededor de cada señal de tránsito que aparezca en un fotograma de una cámara de tablero y asignarle la etiqueta de su categoría.
    1. Seleccionar de una lista fija todas las áreas del producto a las que se refiere cada correo que recibe el servicio de asistencia y asignarlas a ese correo.
    1. Resumir un artículo periodístico en un párrafo.
    1. Agrupar genes según los patrones de expresión que presentan en numerosos experimentos, sin que los grupos estén definidos de antemano.
    1. Ajustar la calefacción de un edificio cada diez minutos para reducir el consumo de energía y mantener las habitaciones a una temperatura agradable. El sistema aprende solo de las mediciones de consumo y de las quejas por la temperatura que se registran después de cada ajuste.

<!--en:b8824945-->
1. **Umbral de decisión.** Un clasificador devuelve la probabilidad $p$ de que una seta sea una oronja verde. Comer una oronja verde supone una pérdida de $L > 0$ y desechar una seta comestible supone una pérdida de $1$. Comer una seta comestible y desechar una oronja verde no ocasionan pérdida alguna.
    1. Deduzca, en función de $L$, el umbral de $p$ por encima del cual la pérdida esperada al desechar la seta es menor que la pérdida esperada al comerla.
    1. Calcule el umbral para $L = 1$ y para $L = 1000$. Compare cada umbral con el que se obtiene al elegir siempre la clase más probable.

<!--en:2ae58ead-->
1. **Algoritmos, datos y cómputo.** Utilice la :numref:`tab_intro_decade`. En ella, $n$ es el tamaño del conjunto de datos (en ejemplos o tokens), $p$ es el número de parámetros del modelo de mayor tamaño y $c$ es el cómputo de una ejecución de entrenamiento, medido en operaciones de punto flotante.
    1. Para cada fila, calcule el número de parámetros por dato $p/n$ y el cómputo por parámetro $c/p$. Describa cómo evolucionaron estos cocientes de 1970 a 2025.
    1. Un Transformer denso que procesa cada token una sola vez efectúa unas $6p$ operaciones por token ($2p$ en la pasada hacia adelante y $4p$ en la pasada hacia atrás), lo que equivale a unas $6pn$ operaciones por pasada por los datos. Contraste esta estimación con las cifras de las filas de 2020 y 2025. Explique por qué subestima en varios órdenes de magnitud el cómputo de la fila de ImageNet de 2012, que corresponde a una red convolucional cuyo entrenamiento requirió unas 90 pasadas por las imágenes.
    1. Un método que compara todos los pares de ejemplos de entrenamiento, como hacen los métodos de núcleo exactos, almacena una matriz de $n \times n$ y requiere del orden de $n^2$ operaciones. Para cada fila, calcule la memoria necesaria para almacenar una matriz de $n \times n$ a razón de 4 bytes por elemento. Identifique la primera fila en la que la matriz ya no cabe en un terabyte ($10^{12}$ bytes) y explique por qué estas tendencias favorecieron a las redes neuronales profundas.

<!--en:e37e9ae4-->
1. **Entrenamiento de extremo a extremo.** Considere un sistema de asistencia a la conducción con tres etapas. La primera es una red de percepción entrenada para etiquetar cada píxel de la imagen de la cámara como vehículo, peatón o fondo. La red se evalúa mediante la proporción de píxeles mal etiquetados. Las dos etapas siguientes son un planificador de movimiento y un controlador, ambos ajustados a mano.
    1. Describa un error de etiquetado que pueda cometer la red de percepción y que apenas altere la proporción total de píxeles mal etiquetados, pero lleve al planificador a elegir una trayectoria peligrosa.
    1. Si el planificador y el controlador también fueran redes neuronales, ¿qué datos y qué función objetivo común harían falta para entrenar las tres redes en conjunto de extremo a extremo? ¿Por qué podría el equipo de ingeniería preferir aun así mantener las etapas como módulos separados?

<!--en:5d56df07-->
1. **Predicción del siguiente token y preentrenamiento.** Considere un modelo de lenguaje con un vocabulario de $100{,}000$ tokens. Para el preentrenamiento se utilizaron textos de la web.
    1. Use la terminología de este capítulo para formular el problema e indicar la entrada, la salida y la función de pérdida. Explique por qué no hizo falta etiquetar los datos a mano.
    1. Dé un ejemplo de una tarea para la que baste el preentrenamiento y otro de una tarea que requiera después un ajuste fino o una alineación con las preferencias humanas.

<!--en:7a69672a-->
1. **Bucles de retroalimentación en los sistemas de recomendación.** Suponga que se entrena un sistema de recomendación con los clics del año pasado, se despliega durante un año y después se vuelve a entrenar con los clics recopilados durante el despliegue.
    1. Explique en qué se diferencian los nuevos datos de entrenamiento de una muestra insesgada de las preferencias de los usuarios. Dé un ejemplo de un elemento para el que los datos sobrestimarán el interés de los usuarios y otro para el que lo subestimarán.
    1. Proponga un experimento en línea que se pueda realizar durante el año de despliegue para detectar y medir este bucle de retroalimentación.

<!--en:50fa08d5-->
[Discusiones](https://d2l.discourse.group/t/22)
