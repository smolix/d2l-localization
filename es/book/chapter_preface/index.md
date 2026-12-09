<!--en:3c0e38c7-->
# Prefacio

<!--en:468f88d3-->
## Prefacio a la segunda edición

<!--en:4cd42ef5-->
Al mirar atrás, parece que escribimos la primera edición en otro mundo. Escribíamos el texto y el código a mano, dibujábamos las imágenes y, entre los coautores, velábamos celosamente por el cumplimiento de las normas de estilo. Incorporar un nuevo framework requería la destreza de especialistas como Anirudh Dagar (PyTorch y JAX) y Yuan Tang (TensorFlow). Cuando el libro superó las 1000 páginas y empezaron a contarse por cientos las incidencias y solicitudes de incorporación de cambios en GitHub y los comentarios en Discourse, mantenerlo al día se convirtió en un trabajo de tiempo completo. Por eso, cuando cada autor siguió su camino, el libro quedó tal cual durante media década. Muchas de las ideas que lo inspiraron, como escribir código accesible, enseñar con ejemplos y organizar el material en cuadernos de Jupyter, siguen tan vigentes como en 2020. Cerca de la mitad del contenido ha envejecido bien. En otras partes, los problemas, las técnicas y las aplicaciones han dado paso a otros mucho más interesantes. Del código, aparte del formato de la biblioteca D2L, poco ha resistido bien el paso del tiempo, dado el enorme avance del hardware y de las herramientas de software que lo acompañan.

<!--en:5da87d86-->
Dos cosas me impulsaron en 2026 a retomar el proyecto para ver si era posible «renovar» D2L. En primer lugar, una editorial griega me preguntó si autorizaba que se tradujera e imprimiera el libro en griego. Así supe que, incluso cinco años después de nuestra última revisión, el libro seguía teniendo suficiente valor para que alguien quisiera imprimir una versión enteramente nueva. En segundo lugar, como hemos podido comprobar con el rápido avance de los agentes de inteligencia artificial, las herramientas de Anthropic, OpenAI y Google han facilitado enormemente actualizaciones y correcciones de gran alcance que antes habrían sido demasiado costosas. Con estas herramientas pude adaptar el código a los frameworks actuales, atender las incidencias y las solicitudes de incorporación de cambios pendientes en GitHub, revisar los informes de errores y los comentarios en los hilos de Discourse, y detectar y corregir incoherencias en el código, la redacción, los experimentos y las matemáticas. También modernicé las herramientas de publicación. El libro ahora usa [Quarto](https://quarto.org) y [uv](https://docs.astral.sh/uv/), y los foros de debate se alojan en los propios servidores de [Discourse](https://d2l.discourse.group). Con la ayuda de los agentes también pude asegurarme de que todos los frameworks rindieran de forma similar ante los mismos problemas. Así se acabaron las caídas de rendimiento por un uso inadecuado de la compilación JIT, por diferencias en la inicialización o en la programación de la optimización, o por el uso de semillas aleatorias «mágicas». Antes no podíamos permitirnos ese lujo, pero creo que mejora mucho la calidad de la enseñanza, porque a lo largo de todo el libro se ilustran las buenas prácticas de cada framework.

<!--en:5e8f780f-->
Además de estas mejoras en la infraestructura, el contenido ha cambiado mucho. Con más de 3000 páginas en PDF, el libro ya no cabe en un solo volumen y ahora se organiza en partes modulares. [Fundamentos](../chapter_basics/index.qmd) expone las bases del aprendizaje profundo (deep learning) y está pensado como texto de apoyo autónomo para un curso introductorio. [Temas avanzados](../chapter_advanced/index.qmd) acerca al lector a los últimos avances en muchas áreas, como la [optimización](../chapter_optimization/index.qmd), los [modelos de espacio de estados](../chapter_recurrent-modern/index.qmd), los [Transformers](../chapter_transformers/index.qmd), el [aprendizaje por refuerzo](../chapter_reinforcement-learning/index.qmd) (reinforcement learning), las [GAN](../chapter_generative-adversarial-networks/index.qmd) y los [modelos de difusión](../chapter_diffusion-models/index.qmd), sin profundizar demasiado en ninguna de ellas. Sería imposible hacerlo, dado el crecimiento explosivo de la información en cada uno de estos campos. [Matemáticas para el aprendizaje profundo](../chapter_mathematics-for-deep-learning/index.qmd) se ha ampliado considerablemente para tratar con más detalle la [difusión y los flujos](../chapter_mdl-dynamics/index.qmd), la [teoría de la información](../chapter_mdl-information-theory/index.qmd) y la [optimización](../chapter_mdl-optimization/index.qmd). Bien podría servir de libro de texto para un curso introductorio de matemáticas en este campo. Además, proporciona los conocimientos que a menudo se dan por supuestos al leer artículos de investigación (o algunos capítulos de este libro). Agradezco a Rasool Fakoor su contribución con los capítulos de aprendizaje por refuerzo y difusión.

<!--en:2921bcf7-->
Todavía queda mucho trabajo por hacer. La parte [Modelos de lenguaje](../chapter_language-models/index.qmd) está por escribir. El libro aún no cubre los métodos modernos de visión artificial (la parte Modelos de imágenes procede de la primera edición), los gráficos por computadora, el audio, el habla ni el aprendizaje semisupervisado. Tampoco trata en detalle los agentes. Con algo de tiempo, abundantes tokens y una buena dosis de selección y revisión, los últimos en aparecer (los agentes) me ayudarán a completar lo que mencioné primero (el libro). También debería resultar más fácil mantener el libro al día a medida que se produzcan nuevos descubrimientos científicos y se inventen nuevas técnicas.

<!--en:12544c61-->
*Alex Smola, noviembre de 2026*

<!--en:f8105d57-->
## Prefacio a la primera edición

<!--en:d55e23c5-->
Hace apenas unos años, ni las grandes empresas ni las empresas emergentes contaban con legiones de investigadores en aprendizaje profundo dedicados a desarrollar productos y servicios inteligentes. Cuando empezamos a trabajar en este campo, el aprendizaje automático (machine learning) no acaparaba titulares en la prensa diaria. Nuestros padres no tenían idea de qué era el aprendizaje automático, y menos aún de por qué íbamos a preferirlo a una carrera en medicina o derecho. En el ámbito académico, la investigación en aprendizaje automático no buscaba aplicaciones inmediatas. Su relevancia para la industria se limitaba a unas pocas aplicaciones prácticas, entre ellas el reconocimiento del habla y la visión artificial. Además, muchas exigían tal conocimiento del dominio que solían considerarse campos aparte en los que el aprendizaje automático era solo un componente menor. En aquel entonces, la opinión general era que las redes neuronales, precursoras de los métodos de aprendizaje profundo que nos ocupan en este libro, habían pasado de moda.

<!--en:477fd141-->
Sin embargo, en apenas unos años el aprendizaje profundo ha sorprendido al mundo al impulsar rápidos avances en campos tan diversos como la visión artificial, el procesamiento del lenguaje natural, el reconocimiento automático del habla, el aprendizaje por refuerzo y la informática biomédica. Su éxito en tantas tareas de interés práctico ha estimulado incluso avances en la teoría del aprendizaje automático y en la estadística. Gracias a ello, hoy podemos construir automóviles que se conducen solos con más autonomía que nunca (aunque con menos de la que algunas empresas quieren hacernos creer), sistemas de diálogo que depuran código mediante preguntas aclaratorias y agentes de software que vencen a los mejores jugadores del mundo en juegos de mesa como el go, una hazaña para la que se creía que aún faltaban décadas. Estas herramientas ejercen ya una influencia cada vez mayor en la industria y la sociedad. Están cambiando la manera de hacer películas y diagnosticar enfermedades, y cobran cada vez más importancia en las ciencias básicas, desde la astrofísica hasta la biomedicina, pasando por la modelización del clima y la predicción meteorológica.

<!--en:7fd586dc-->
*Aston Zhang, Zach Lipton, Mu Li y Alex Smola, 2021*

<!--en:c9dfe567-->
## Acerca de este libro

<!--en:6e4bdc5c-->
Con este libro queremos poner el aprendizaje profundo al alcance del lector y, para ello, reunimos en un solo lugar los *conceptos*, el *contexto* y el *código*.

<!--en:bc1c9331-->
### Código, matemáticas y HTML en un solo medio

<!--en:67f95cfd-->
Para aprovechar plenamente una tecnología informática, hay que comprenderla bien y disponer de buena documentación y de herramientas maduras que se mantengan al día. Conviene exponer con claridad lo esencial para que quienes se inician en la práctica puedan ponerse al día en el menor tiempo posible. Las bibliotecas maduras deben automatizar las tareas habituales, y los ejemplos de código deben facilitar la modificación, la aplicación y la ampliación de los modelos estándar según las necesidades de cada cual.

<!--en:d078b25b-->
Las aplicaciones web dinámicas ofrecen un claro paralelo. En la década de 1990, empresas como Amazon ya habían desarrollado con éxito aplicaciones web que utilizaban bases de datos. Sin embargo, los emprendedores con ideas creativas solo pudieron aprovechar todo el potencial de esa tecnología cuando, en la década siguiente, aparecieron frameworks web potentes y bien documentados.

<!--en:765e3149-->
Aprovechar el potencial del aprendizaje profundo plantea dificultades particulares porque cada aplicación reúne varias disciplinas. Para aplicar el aprendizaje profundo, es preciso comprender a la vez (i) las razones para formular un problema de una manera determinada, (ii) la forma matemática de un modelo dado, (iii) los algoritmos de optimización que ajustan el modelo a los datos, (iv) los principios estadísticos que indican cuándo cabe esperar que los modelos generalicen a datos nunca vistos, así como los métodos prácticos para verificar que, en efecto, lo han hecho, y (v) las técnicas de ingeniería necesarias para entrenar los modelos de manera eficiente, evitar los problemas del cálculo numérico y aprovechar al máximo el hardware disponible. Enseñar en un solo lugar a razonar críticamente para formular problemas, a emplear las matemáticas para resolverlos y a usar las herramientas de software para implementar las soluciones es un reto considerable. Con este libro queremos reunir en una sola obra lo necesario para que quienes se inician en la práctica puedan ponerse al día.

<!--en:d3a46cea-->
Cuando empezamos a escribir este libro, no había ningún recurso que, al mismo tiempo, (i) se mantuviera al día, (ii) abarcara la diversidad del aprendizaje automático moderno con suficiente profundidad técnica y (iii) combinara la exposición rigurosa propia de un libro de texto con el código claro y ejecutable que cabe esperar de un tutorial práctico. Encontramos, dispersos en blogs y repositorios de GitHub, numerosos ejemplos de código sobre el uso de un framework concreto de aprendizaje profundo (por ejemplo, cálculos básicos con matrices en TensorFlow) o sobre la implementación de arquitecturas específicas (como LeNet, AlexNet o ResNet). Por lo general, estos ejemplos mostraban *cómo* implementar un método, pero omitían *por qué* se habían tomado determinadas decisiones al diseñar el algoritmo. Los artículos interactivos que aparecían en publicaciones como [Distill](http://distill.pub) o en blogs personales exploraban ciertos temas de forma visual, pero solo cubrían aspectos aislados de la disciplina y a menudo carecían de código. Por su parte, los libros de texto sobre aprendizaje profundo que se habían publicado, como el de :citet:`Goodfellow.Bengio.Courville.2016`, que ofrece un panorama completo de los fundamentos del aprendizaje profundo, no vinculaban sus descripciones matemáticas con implementaciones que funcionaran. Así, a menudo los lectores no sabían cómo pasar de la teoría al código. Además, demasiados materiales didácticos solo eran accesibles para quienes pagaban por los cursos de las empresas que los ofrecían.

<!--en:77f09e2d-->
Nos propusimos crear un recurso que (i) fuera de acceso gratuito para todos, (ii) ofreciera suficiente profundidad técnica para servir de punto de partida a quienes quisieran dedicarse a la investigación en aprendizaje automático aplicado, (iii) incluyera código ejecutable que mostrara *cómo* resolver problemas en la práctica, (iv) permitiera que tanto los autores como la comunidad lo actualizaran con rapidez y (v) contara con un [foro de debate](https://d2l.discourse.group/c/5) donde intercambiar ideas sobre detalles técnicos y cuestiones abiertas.

<!--en:2fdf61b3-->
Estos objetivos a menudo entraban en conflicto. LaTeX es el medio más adecuado para escribir y componer ecuaciones, teoremas y citas. Para expresar el código, Python resulta lo más natural. Y los lenguajes propios de las páginas web son HTML y JavaScript. Además, queríamos que fuera igual de fácil acceder al contenido en forma de cuadernos de Jupyter ejecutables, libro impreso, PDF descargable y sitio web interactivo. Como ningún proceso de publicación satisfacía todas esas exigencias, creamos el nuestro (véase la :numref:`sec_how_to_contribute`). Elegimos GitHub para alojar los archivos fuente y coordinar las contribuciones de la comunidad. Adoptamos Markdown como único formato fuente para combinar prosa, ecuaciones y código, y a partir de él generamos automáticamente los cuadernos de Jupyter. Elegimos Quarto para generar los documentos finales y Discourse como plataforma de debate. Aunque ningún sistema es perfecto, estas decisiones nos han permitido conciliar exigencias contrapuestas. Creemos que *Dive into Deep Learning* fue el primer libro publicado mediante un proceso de publicación que integrara todos estos elementos.

<!--en:27b0d331-->
### Aprendizaje mediante la práctica

<!--en:cdf06e42-->
Muchos libros de texto presentan los conceptos en estricto orden y agotan cada tema antes de pasar al siguiente. Por ejemplo, el clásico libro de :citet:`Bishop.2006` trata cada tema con tal detenimiento que tan solo llegar al capítulo sobre regresión lineal exige un esfuerzo considerable. Los especialistas lo aprecian precisamente por esa minuciosidad, pero su estructura lo hace menos accesible como texto introductorio para principiantes.

<!--en:6dc8f980-->
En este libro presentamos la mayoría de los conceptos *justo a tiempo*. Es decir, las ideas nuevas aparecen en el momento en que hacen falta para alcanzar un objetivo práctico concreto. Dedicamos un breve capítulo inicial a los conocimientos previos indispensables, como el álgebra lineal y la probabilidad, e incluimos un apéndice matemático completo para quien desee profundizar. Así y todo, queremos que experimente la satisfacción de entrenar su primer modelo y verlo funcionar antes de preocuparse por cuestiones teóricas más abstractas.

<!--en:2c6f7130-->
Después de unos cuantos cuadernos de Jupyter preliminares que ofrecen un repaso intensivo de las bases matemáticas, cada capítulo introduce un número manejable de conceptos nuevos con ejemplos autónomos que funcionan con conjuntos de datos reales. Este enfoque planteó un problema de organización. Tendría sentido agrupar algunos modelos en un mismo cuaderno, mientras que otras ideas se entienden mejor al ejecutar varios modelos uno tras otro. Aun así, la regla de *un ejemplo funcional por cuaderno* tiene una gran ventaja práctica. Facilita al máximo que el lector emprenda sus propios proyectos de investigación o ingeniería a partir de nuestro código. Basta con copiar un cuaderno y empezar a modificarlo.

<!--en:9e130586-->
A lo largo del libro intercalamos código ejecutable con los fundamentos teóricos a medida que hacen falta. Por lo general, preferimos poner en manos del lector una herramienta antes de explicar hasta el último detalle de cómo funciona y profundizar en sus fundamentos una vez que la haya visto en acción. Por ejemplo, usamos el *descenso de gradiente estocástico* (stochastic gradient descent, SGD) para entrenar los primeros modelos mucho antes de analizar por qué resulta tan eficaz. Así, quienes aplican estos métodos disponen de las herramientas necesarias para resolver problemas con rapidez. El costo es modesto, pues solo pedimos al lector que, en algunos momentos, confíe en nuestras decisiones pedagógicas.

<!--en:9087e740-->
También enseñamos desde cero los conceptos fundamentales del aprendizaje profundo. A menudo examinamos detalles internos de los modelos que los frameworks modernos de aprendizaje profundo suelen ocultar. Lo hacemos sobre todo en los primeros capítulos, donde queremos que el lector entienda todo lo que ocurre dentro de una capa, una función de pérdida (loss function) o un optimizador. En esos casos, solemos presentar en paralelo dos implementaciones. La primera se construye desde cero solo con operaciones básicas con tensores y diferenciación automática. La segunda es más concisa y usa las API de alto nivel de un framework de aprendizaje profundo. Una vez que hemos explicado desde sus fundamentos cómo funciona un componente, en los capítulos siguientes recurrimos a la implementación de alto nivel del framework.

<!--en:02bb71cd-->
### Contenido y estructura

<!--en:c15a8c5a-->
El libro comienza con tres capítulos introductorios breves. El primero explica paso a paso cómo configurar un entorno para ejecutar el código (:numref:`chap_installation`), el segundo resume nuestras convenciones matemáticas (:numref:`chap_notation`) y el tercero ofrece un panorama del aprendizaje profundo (:numref:`chap_introduction`). El resto del libro se organiza en siete partes. La :numref:`fig_book_org` muestra la estructura de las dos partes centrales, Fundamentos y Temas avanzados.

<!--en:eb0b5fab-->
![Estructura del libro. Una flecha de un capítulo a otro indica que el segundo se apoya en el primero. La flecha de Fundamentos a Temas avanzados indica que todos los capítulos de Temas avanzados se apoyan en Fundamentos. No se muestran las partes Modelos de lenguaje, Modelos de imágenes y Archivo.](../img/front-book-org.svg)

<!--en:579bc886-->
![Estructura del libro. Una flecha de un capítulo a otro indica que el segundo se apoya en el primero. La flecha de Fundamentos a Temas avanzados indica que todos los capítulos de Temas avanzados se apoyan en Fundamentos. No se muestran las partes Modelos de lenguaje, Modelos de imágenes y Archivo.](../img/front-book-org-staging.svg)

<!--en:8d86b3f8-->
* **Fundamentos**.
En el :numref:`chap_preliminaries` repasamos en poco tiempo los conocimientos prácticos previos para trabajar con el aprendizaje profundo. Aprendemos a almacenar y manipular datos en forma de tensores, calcular derivadas automáticamente y razonar sobre la probabilidad y la incertidumbre. A continuación, en el :numref:`chap_regression` y el :numref:`chap_classification` ajustamos modelos lineales a los datos y presentamos los tres componentes básicos de casi todos los métodos del libro. El primero es un modelo parametrizado, el segundo es una función de pérdida que mide sus errores y el tercero es un algoritmo de optimización que reduce esa pérdida. En el :numref:`chap_perceptrons` añadimos capas ocultas para construir redes profundas y nos preguntamos por qué modelos con tantos parámetros aún pueden generalizar a datos nuevos. En el :numref:`chap_computation` pasamos al funcionamiento del software de aprendizaje profundo. Vemos cómo construir modelos a partir de módulos reutilizables, inicializarlos, guardarlos y acelerar su ejecución en las GPU. En los últimos tres capítulos de esta parte incorporamos la estructura del dominio directamente en la arquitectura. Las redes neuronales convolucionales (CNN) del :numref:`chap_cnn` y del :numref:`chap_modern_cnn` aprovechan las simetrías espaciales de las imágenes, mientras que los modelos recurrentes de secuencias del :numref:`chap_rnn` captan el orden secuencial del texto y de las series temporales. Conviene leer los cinco primeros capítulos en orden. A partir de allí, los capítulos sobre imágenes y secuencias pueden leerse de forma independiente.

<!--en:bd4cacde-->
* **Temas avanzados**.
A partir de lo aprendido en Fundamentos, estos capítulos desarrollan las arquitecturas y los métodos de entrenamiento que hoy se usan en la investigación de vanguardia. Pueden leerse en distintos órdenes. Las flechas de la :numref:`fig_book_org` indican qué capítulos se apoyan en otros. En Fundamentos presentamos los optimizadores, la programación de la tasa de aprendizaje y el tamaño del lote (batch size) sobre todo como recetas prácticas. En el :numref:`chap_optimization` examinamos por qué funcionan y cómo deben adaptarse al aumentar el tamaño de los modelos. En el :numref:`chap_attention` introducimos los mecanismos de *atención*, con los que cada posición de una secuencia puede recuperar información directamente de cualquier otra. En el :numref:`chap_transformers` apilamos estas capas para construir las arquitecturas Transformer en las que se basan los modelos de lenguaje de gran tamaño actuales. En el :numref:`chap_modern_rnn` retomamos la recurrencia mediante los modelos de espacio de estados, que mantienen un estado de tamaño fijo y aun así permiten entrenar en paralelo en todas las posiciones de una secuencia. En el :numref:`chap_performance` investigamos, con un Transformer como ejemplo a lo largo del capítulo, qué limita la velocidad de un paso de entrenamiento tanto en una sola GPU como en varias. En el :numref:`chap_reinforcement_learning` y el :numref:`chap_deep_rl` pasamos del aprendizaje supervisado a los agentes que aprenden a partir de las recompensas que reciben al interactuar con un entorno. Empezamos por problemas tabulares lo bastante pequeños como para resolverlos de forma exacta y luego abordamos problemas mayores con redes neuronales. Por último, el :numref:`chap_gans` y el :numref:`chap_diffusion` abordan el modelado generativo. Veremos cómo sintetizar datos nuevos mediante un juego minimax entre un generador y un discriminador, o bien aprendiendo a invertir paso a paso un proceso de degradación.

<!--en:75dc5fa1-->
* **Modelos de lenguaje y Modelos de imágenes**.
[La parte Modelos de lenguaje, aún en preparación, ampliará los métodos de Temas avanzados a los modelos de lenguaje de gran tamaño actuales. Hasta que sus capítulos estén listos, contiene los dos capítulos de procesamiento del lenguaje natural de la primera edición: el preentrenamiento de embeddings de palabras y de BERT (:numref:`chap_nlp_pretrain`) y su aplicación al análisis de sentimientos y a la inferencia en lenguaje natural (:numref:`chap_nlp_app`).]{.content-hidden when-profile="staging"}[La parte Modelos de lenguaje, aún en preparación, amplía los métodos de Temas avanzados para aplicarlos a los modelos de lenguaje de gran tamaño actuales. Trata los codificadores, los embeddings y la recuperación (:numref:`chap_lm_encoders`), el preentrenamiento (:numref:`chap_lm_pretraining`), el ajuste fino (fine-tuning) (:numref:`chap_lm_finetuning`), la alineación mediante preferencias y recompensas verificables (:numref:`chap_lm_rl`), los agentes (:numref:`chap_lm_agents`) y la atención eficiente de solicitudes de inferencia (:numref:`chap_lm_serving`).]{.content-visible when-profile="staging"} La parte Modelos de imágenes (:numref:`chap_cv`) aborda la detección de objetos, la segmentación semántica y la transferencia de estilo con redes neuronales. Esta parte procede de la primera edición y está previsto reescribirla próximamente.

<!--en:2f126fdd-->
* **Matemáticas para el aprendizaje profundo**.
Este apéndice desarrolla los fundamentos matemáticos del texto principal. En los capítulos principales presentamos cada resultado matemático junto con la idea intuitiva que lo explica y remitimos al apéndice para las demostraciones completas, las deducciones y un estudio más profundo. El :numref:`chap_mdl-linear-algebra` trata las proyecciones geométricas, las descomposiciones en valores propios y la descomposición en valores singulares. El :numref:`chap_mdl-calculus` desarrolla las derivadas de funciones de varias variables, los gradientes y el funcionamiento de la diferenciación automática. El :numref:`chap_mdl-optimization` presenta las garantías teóricas que explican los comportamientos observados de forma empírica en el :numref:`chap_optimization`, por ejemplo, por qué la curvatura impone una cota superior a la tasa de aprendizaje. El :numref:`chap_mdl-probability-statistics` aborda la estimación estadística, la inferencia bayesiana y las cotas de generalización. El :numref:`chap_mdl-information-theory` explica qué mide la entropía cruzada y cómo comparar distribuciones de probabilidad mediante divergencias y transporte óptimo. El :numref:`chap_mdl-dynamics` desarrolla las ecuaciones diferenciales y los procesos estocásticos en los que se basan los modelos generativos de difusión y de flujos. Quien ya domine un tema puede omitir el capítulo correspondiente o usarlo como referencia. Para los demás, el apéndice está pensado como un libro de texto introductorio que puede estudiarse por sí solo.

<!--en:344d1818-->
* **Herramientas para el aprendizaje profundo**.
El :numref:`chap_appendix_tools` aborda tareas prácticas de ingeniería, desde ejecutar los cuadernos de Jupyter del libro en un entorno local o en la nube y elegir y aprovisionar equipos con GPU hasta ampliar la escala del entrenamiento distribuido, atender solicitudes con modelos en producción y contribuir a este libro. Incluye además la documentación de referencia de la API de la biblioteca `d2l` (véase la :numref:`sec_d2l`).

<!--en:3c985ab8-->
* **Archivo**.
La última parte conserva capítulos de la primera edición que ya no se amplían de forma activa en esta edición. Abarcan los procesos gaussianos, la optimización de hiperparámetros y los sistemas de recomendación (del :numref:`chap_gp` al :numref:`chap_recsys`).

<!--en:96104f9f-->
### Código

<!--en:b3a3b264-->
La mayoría de las secciones del libro incluyen código ejecutable. Creemos que la experimentación práctica es la mejor forma de adquirir muchas de las intuiciones fundamentales del aprendizaje profundo. Basta con modificar ligeramente el código y observar cómo cambian los resultados. Lo ideal sería disponer de una teoría matemática general que nos indicara de antemano el efecto de cada cambio en la arquitectura o en los hiperparámetros. Sin embargo, en la práctica, quienes trabajan en aprendizaje profundo a menudo deben adelantarse a la teoría formal. A pesar de los rápidos avances, todavía carecemos de una explicación teórica completa de la eficacia de muchas técnicas. Caracterizar matemáticamente las redes con marcadas no linealidades es difícil, la generalización suele depender de propiedades estructurales de los datos reales que no se dejan formalizar fácilmente y el estudio teórico sistemático de las arquitecturas modernas aún va a la zaga de los descubrimientos empíricos. A medida que madure la teoría del aprendizaje profundo, esperamos incorporar resultados formales más profundos en futuras ediciones del libro.

<!--en:c86f10a2-->
Ofrecemos el código para un máximo de cuatro frameworks de aprendizaje profundo, cada uno en su propia pestaña interactiva. La parte Fundamentos y el apéndice Matemáticas para el aprendizaje profundo disponen de implementaciones en PyTorch, JAX, TensorFlow y MXNet. La parte Temas avanzados dispone de implementaciones en PyTorch y JAX. El capítulo sobre instalación ayuda a elegir un framework y a configurar un entorno de trabajo (:numref:`chap_installation`). Cada cuaderno de Jupyter empieza con una celda estándar de importaciones comunes que explicamos en la :numref:`sec_preamble`. Para centrar la atención en el tema de cada sección, mostramos esa celda de preámbulo una sola vez, allí donde se explica. Así, las secciones siguientes pueden empezar directamente con el código pertinente.

<!--en:bb3d4b26-->
Para evitar la repetición del mismo código en distintos capítulos, reunimos las funciones y clases reutilizables en la biblioteca ligera `d2l`. En el libro definimos y explicamos una sola vez los bloques de código marcados con `#@save`, como las funciones auxiliares, las clases base o las importaciones estándar. Al mismo tiempo, esos bloques se guardan en el paquete `d2l` para que podamos usarlos directamente a través de `d2l` en capítulos posteriores. La lista completa de estas funciones y clases aparece en la :numref:`sec_d2l`. El núcleo de la biblioteca `d2l` es independiente del framework y solo requiere las siguientes importaciones estándar de Python:

<!--en:4b9cff6b-->
Esta es la edición del libro para MXNet. La parte Fundamentos y el apéndice Matemáticas para el aprendizaje profundo cuentan con implementaciones en MXNet. La parte Temas avanzados, que comienza en el :numref:`chap_optimization`, está implementada en PyTorch y JAX. Para leer los capítulos avanzados, puede pasar a cualquiera de esas dos pestañas. Ejecutamos el código con la compilación de MXNet 2.0 fijada en la configuración del entorno (:numref:`chap_installation`). Si encuentra incompatibilidades entre versiones, use ese entorno. La versión de la biblioteca `d2l` para MXNet añade las siguientes importaciones:

<!--en:d3fadea1-->
Esta es la edición del libro para PyTorch, que ofrece implementaciones en todos los capítulos. Ejecutamos el código con la versión de PyTorch fijada en la configuración del entorno (:numref:`chap_installation`). Dado que los frameworks de aprendizaje profundo evolucionan con rapidez, recomendamos usar ese entorno si encuentra incompatibilidades con una versión más reciente. La versión de la biblioteca `d2l` para PyTorch añade las siguientes importaciones:

<!--en:6a407cc8-->
Esta es la edición del libro para TensorFlow. La parte Fundamentos y el apéndice Matemáticas para el aprendizaje profundo cuentan con implementaciones en TensorFlow. La parte Temas avanzados, que comienza en el :numref:`chap_optimization`, está implementada en PyTorch y JAX. Para leer los capítulos avanzados, puede pasar a cualquiera de esas dos pestañas. Ejecutamos el código con la versión de TensorFlow fijada en la configuración del entorno (:numref:`chap_installation`). Dado que los frameworks de aprendizaje profundo evolucionan con rapidez, recomendamos usar ese entorno si encuentra incompatibilidades con una versión más reciente. La versión de la biblioteca `d2l` para TensorFlow añade las siguientes importaciones:

<!--en:25e699d6-->
Esta es la edición del libro para JAX, que ofrece implementaciones en Fundamentos, en Temas avanzados y en el apéndice Matemáticas para el aprendizaje profundo. JAX transforma funciones numéricas puras de Python mediante diferenciación, compilación y vectorización automáticas. A lo largo del libro definimos modelos de redes neuronales con el módulo `nnx` de Flax y los entrenamos con los optimizadores de Optax. Ejecutamos el código con las versiones de las bibliotecas del ecosistema JAX fijadas en la configuración del entorno (:numref:`chap_installation`). Dado que estas bibliotecas evolucionan con rapidez, recomendamos usar ese entorno si encuentra incompatibilidades con una versión más reciente. La versión de la biblioteca `d2l` para JAX añade las siguientes importaciones:

<!--en:3b7e757c-->
### A quién va dirigido el libro

<!--en:3d43c720-->
Escribimos este libro para quienes, desde los estudios universitarios de grado o posgrado, la ingeniería de software o la investigación, buscan un conocimiento sólido y práctico del aprendizaje profundo moderno. Como desarrollamos todos los conceptos desde sus fundamentos, no se requieren conocimientos previos de aprendizaje profundo ni de aprendizaje automático. Explicar a fondo los métodos del aprendizaje profundo exige tanto matemáticas como programación, aunque solo damos por supuesta una base modesta de álgebra lineal, cálculo, probabilidad y Python. Si necesita repasar algún requisito matemático o desea profundizar en la teoría, el apéndice [Matemáticas para el aprendizaje profundo](../chapter_mathematics-for-deep-learning/index.qmd) cubre casi todas las matemáticas que se usan en el libro. En los capítulos principales damos prioridad a las explicaciones intuitivas y a las ideas fundamentales frente a la generalidad matemática formal.

<!--en:ab2899ee-->
Para quien desee profundizar aún más en los fundamentos matemáticos, recomendamos vivamente varios textos clásicos. *Linear Analysis*, de :citet:`Bollobas.1999`, aborda en profundidad el álgebra lineal y el análisis funcional. *All of Statistics* :cite:`Wasserman.2013` ofrece una introducción breve y clara a la inferencia estadística. El [libro de texto](https://www.amazon.com/Introduction-Probability-Chapman-Statistical-Science/dp/1138369918) y el [curso](https://projects.iq.harvard.edu/stat110/home) de Joe Blitzstein sobre probabilidad son joyas de la enseñanza. Por último, si esta es su primera experiencia con Python, recomendamos completar un [tutorial interactivo de Python](http://learnpython.org/) antes de adentrarse en el código.

<!--en:334b5836-->
### Cuadernos de Jupyter, sitio web, GitHub y foro

<!--en:1cb5fffd-->
Todos los cuadernos de Jupyter ejecutables del libro pueden descargarse desde el [sitio web de D2L.ai](https://d2l.ai) y desde nuestro [repositorio de GitHub](https://github.com/smolix/d2l-neu). La comunidad cuenta también con un foro de debate activo en [d2l.discourse.group](https://d2l.discourse.group/c/5). Si tiene preguntas sobre alguna sección del libro, encontrará al pie del cuaderno un enlace directo al hilo correspondiente.

<!--en:37aeb2c1-->
## Agradecimientos

<!--en:2ea4ef65-->
Estamos en deuda con los cientos de colaboradores que participaron en las ediciones en inglés y en chino. Contribuyeron a mejorar el contenido y nos hicieron llegar valiosos comentarios. Al principio usamos MXNet como framework principal para implementar el código del libro. Agradecemos a Anirudh Dagar y a Yuan Tang que adaptaran la mayor parte del código original de MXNet a PyTorch y TensorFlow, respectivamente. Desde julio de 2021 hemos rediseñado el libro y vuelto a implementar su código en PyTorch, MXNet y TensorFlow, con PyTorch como framework principal. Agradecemos a Anirudh Dagar que adaptara a JAX la mayor parte del código más reciente de PyTorch. También agradecemos a Gaosheng Wu, Liujun Hu, Ge Zhang y Jiehang Xie, de Baidu, que adaptaran a PaddlePaddle la mayor parte del código más reciente de PyTorch para la edición en chino. Agradecemos a Shuai Zhang que integrara el estilo LaTeX de la editorial en el proceso de generación del PDF.

<!--en:5a5a5764-->
Agradecemos a cada persona que colaboró a través de GitHub en la primera edición y contribuyó a mejorarla para todos. Estos son sus identificadores de GitHub o sus nombres, sin ningún orden en particular: alxnorden, avinashingit, bowen0701, brettkoonce, Chaitanya Prakash Bapat,
cryptonaut, Davide Fiocco, edgarroman, gkutiel, John Mitro, Liang Pu,
Rahul Agarwal, Mohamed Ali Jamaoui, Michael (Stu) Stewart, Mike Müller,
NRauschmayr, Prakhar Srivastav, sad-, sfermigier, Sheng Zha, sundeepteki,
topecongiro, tpdi, vermicelli, Vishaal Kapoor, Vishwesh Ravi Shrimali, YaYaB, Yuhong Chen,
Evgeniy Smirnov, lgov, Simon Corston-Oliver, Igor Dzreyev, Ha Nguyen, pmuens,
Andrei Lukovenko, senorcinco, vfdev-5, dsweet, Mohammad Mahdi Rahimi, Abhishek Gupta,
uwsd, DomKM, Lisa Oakley, Bowen Li, Aarush Ahuja, Prasanth Buddareddygari, brianhendee,
mani2106, mtn, lkevinzc, caojilin, Lakshya, Fiete Lüer, Surbhi Vijayvargeeya,
Muhyun Kim, dennismalmgren, adursun, Anirudh Dagar, liqingnz, Pedro Larroy,
lgov, ati-ozgur, Jun Wu, Matthias Blume, Lin Yuan, geogunow, Josh Gardner,
Maximilian Böther, Rakib Islam, Leonard Lausen, Abhinav Upadhyay, rongruosong,
Steve Sedlmeyer, Ruslan Baratov, Rafael Schlatter, liusy182, Giannis Pappas,
ati-ozgur, qbaza, dchoi77, Adam Gerson, Phuc Le, Mark Atwood, christabella, vn09,
Haibin Lin, jjangga0214, RichyChen, noelo, hansent, Giel Dops, dvincent1337, WhiteD3vil,
Peter Kulits, codypenta, joseppinilla, ahmaurya, karolszk, heytitle, Peter Goetz, rigtorp,
Tiep Vu, sfilip, mlxd, Kale-ab Tessera, Sanjar Adilov, MatteoFerrara, hsneto,
Katarzyna Biesialska, Gregory Bruss, Duy–Thanh Doan, paulaurel, graytowne, Duc Pham,
sl7423, Jaedong Hwang, Yida Wang, cys4, clhm, Jean Kaddour, austinmw, trebeljahr, tbaums,
Cuong V. Nguyen, pavelkomarov, vzlamal, NotAnotherSystem, J-Arun-Mani, jancio, eldarkurtic,
the-great-shazbot, doctorcolossus, gducharme, cclauss, Daniel-Mietchen, hoonose, biagiom,
abhinavsp0730, jonathanhrandall, ysraell, Nodar Okroshiashvili, UgurKap, Jiyang Kang,
StevenJokes, Tomer Kaftan, liweiwp, netyster, ypandya, NishantTharani, heiligerl, SportsTHU,
Hoa Nguyen, manuel-arno-korfmann-webentwicklung, aterzis-personal, nxby, Xiaoting He, Josiah Yoder,
mathresearch, mzz2017, jroberayalas, iluu, ghejc, BSharmi, vkramdev, simonwardjones, LakshKD,
TalNeoran, djliden, Nikhil95, Oren Barkan, guoweis, haozhu233, pratikhack, Yue Ying, tayfununal,
steinsag, charleybeller, Andrew Lumsdaine, Jiekui Zhang, Deepak Pathak, Florian Donhauser, Tim Gates,
Adriaan Tijsseling, Ron Medina, Gaurav Saha, Murat Semerci, Lei Mao, Levi McClenny, Joshua Broyde,
jake221, jonbally, zyhazwraith, Brian Pulfer, Nick Tomasino, Lefan Zhang, Hongshen Yang, Vinney Cavallo,
yuntai, Yuanxiang Zhu, amarazov, pasricha, Ben Greenawald, Shivam Upadhyay, Quanshangze Du, Biswajit Sahoo,
Parthe Pandit, Ishan Kumar, HomunculusK, Lane Schwartz, varadgunjal, Jason Wiener, Armin Gholampoor,
Shreshtha13, eigen-arnav, Hyeonggyu Kim, EmilyOng, Bálint Mucsányi, Chase DuBois, Juntian Tao,
Wenxiang Xu, Lifu Huang, filevich, quake2005, nils-werner, Yiming Li, Marsel Khisamutdinov,
Francesco "Fuma" Fumagalli, Peilin Sun, Vincent Gurgul, qingfengtommy, Janmey Shukla, Mo Shan,
Kaan Sancak, regob, AlexSauer, Gopalakrishna Ramachandra, Tobias Uelwer, Chao Wang, Tian Cao,
Nicolas Corthorn, akash5474, kxxt, zxydi1992, Jacob Britton, Shuangchi He, zhmou, krahets, Jie-Han Chen,
Atishay Garg, Marcel Flygare, adtygan, Nik Vaessen, bolded, Louis Schlessinger, Balaji Varatharajan,
atgctg, Kaixin Li, Victor Barbaros, Riccardo Musto, Elizabeth Ho, azimjonn, Guilherme Miotto, Alessandro Finamore,
Joji Joseph, Anthony Biel, Zeming Zhao, shjustinbaek, gab-chen, nantekoto, Yutaro Nishiyama, Oren Amsalem,
Tian-MaoMao, Amin Allahyar, Gijs van Tulder, Mikhail Berkov, iamorphen, Matthew Caseres, Andrew Walsh,
pggPL, RohanKarthikeyan, Ryan Choi y Likun Lei.

<!--en:0bec82b4-->
Agradecemos a Amazon Web Services, y en especial a Wen-Ming Ye, George Karypis, Swami Sivasubramanian, Peter DeSantis, Adam Selipsky y Andrew Jassy, su generoso apoyo durante la redacción del libro. Sin el tiempo y los recursos de que dispusimos, las conversaciones con nuestros colegas y el aliento constante que recibimos, este libro no habría sido posible. Durante la preparación del libro para su publicación, Cambridge University Press nos brindó un apoyo excelente. Agradecemos a David Tranah, el editor que encargó la obra, su ayuda y su profesionalismo.

<!--en:dc84a00f-->
### Colaboradores de la segunda edición

<!--en:3945e89f-->
Agradecemos también a las muchas personas de la comunidad que, durante los últimos cuatro años, han señalado erratas, propuesto aclaraciones matemáticas y mejoras didácticas, corregido enlaces rotos y errores de código o enviado solicitudes de incorporación de cambios a través de GitHub y del foro de debate. Entre ellas se encuentran Abhishek Gupta (\@abhishek-gupta2707), Akshaya Bali (\@akshayabali), Alankrit (\@alankrit02), Alexhead (\@Alexhead), Amirhossein (\@amirhosein-mesbah), Andrey (\@v4lproik), Andrii Oriekhov (\@andriyor), Ankit Kumar Singh (\@ankitkumarsingh19091995), Ashwinpathak20 (\@ashwinpathak20), Avinash (\@avinashscs), Baptiste (\@baptiste-pasquier), Basti564 (\@Basti564), Berke (\@berkeoral), Bhavesh Laddagiri (\@bhaveshladdagiri), Bjoernenz (\@bjoernenz), Brian Bartoldson (\@bartoldson), Catalin (\@catalin-sipos), Chaitanya (\@chaitanyab2001), Cuong V. Nguyen (\@ncv), Daniel (\@dakenf), Daniel (\@dani2442), Danishjeet Singh (\@danishjeet), dark_master (\@Dark_Master), Dd3607 (\@Dd3607), Denis Kazakov (\@Denis-Kazakov), Dilip (\@DilipSCU), doc_karl (\@Doc_Karl), DomonkosNagy (\@DomonkosNagy), Dongryeol Lee (\@dongryeol-lee), Dr.rer.nat (\@Dr.rer.nat), Duc (\@nguyenduc1102), Ebad Sayed (\@ebadsayed), Elvis (\@elvisesp), Emmett (\@emmett9001), EnesBerkSak (\@EnesBerkSak), Eurus (\@Eurus-Holmes), Evan (\@evanmiller), Evgenii (\@kaiser179), Fardin (\@fardinabbasi), Fenilgandhi (\@fenilgandhi), Fredrick (\@FriskyFred), Fzyzcjy (\@fzyzcjy), Georgy (\@goshik92), Glenn (\@glennmatlin), GoodMan (\@GoodMan666), Hannes (\@hannesdornbusch), Haocong Wang (\@HaocongWang), HappyB1rd (\@HappyB1rd), Harsh (\@Harsh8604), HenryJia (\@HenryJia), Himanshu (\@himanshurawlani), HyeongjinKim (\@HyeongjinKim), Inaki (\@InakiLPP), James (\@james-Howard), Jayanth (\@jayanthjayanth), Jcbl1 (\@jcbl1), Jiawei He (\@h-jiawei), Jinyang (\@jinyangyuan), Joe (\@joekakone), Jon (\@jontonsoup4), Jonathan (\@JonathanRayner), Juanlu (\@Juanlu001), Juha (\@kamiju), kishan_kc (\@Kishan_KC), L. Jia (\@L.Jia), Legin (\@Legin2022), Lieven (\@lievengovaerts), Lin (\@Lin13579), Lockon (\@Lockon007), Lorenzoh (\@lorenzoh), Luohao (\@luohao-brian), Mahmood (\@mahmood-taghavi), Manimaran (\@Manimaran-T), Marc (\@MarcBresson), Mark (\@Mark1001), Martin (\@mjirik), Matthieu (\@matthieubulte), Mhamed (\@mhamedbenhadj), Michael (\@michael-fonder), Mieszko (\@Mieszko4), Minato (\@Minato-namikaze), Moises (\@moises-b2), MrDiver (\@MrDiver), Noam (\@noamgot), Notplus (\@notplus), OvO (\@OvO), Pan (\@pan-x-c), Phumtawan (\@Phumtawan), Piotrek (\@piotrek-k), prajwal_pitlehra (\@Prajwal_Pitlehra), Qaq (\@qaq), Ranis (\@ranisalt), Robert (\@robert-abc), Saketh (\@sakethram), Sam (\@SamFancher), Satvik (\@Satvik-Garg), Sepehr (\@sepehr-gh), Sepehr (\@sepehrnoey), Shichao (\@shichaoy), Shiva (\@shiva-sankaran), Smsxgz (\@smsxgz), Sravan (\@sravan-s), Stest2012 (\@stest2012), Tirth (\@Tirth27), Tushar (\@tusharmaurya), Verify (\@verify-code), Victor (\@victor-iyi), Wj (\@wj-Mcat), Xinyu (\@xinyu-dev) y Yibo (\@yibotongxue).

<!--en:dcd4d01d-->
Agradecemos también a los siguientes lectores su participación activa, sus comentarios y sus aportaciones a los debates técnicos en el foro y en el repositorio:

<!--en:51702d68-->
Amritansh (\@Amritansh), Angad (\@Angad_Sandhu), anh_tuan_bui (\@Anh_Tuan_Bui), arijit_das (\@Arijit_Das), Artyom (\@artyompal), carlos_arriaga (\@Carlos_Arriaga), Daniel, David (\@d_c), Fan (\@Fan_Gu), Hanker (\@Hanker), Igor (\@igormorgado), Jeet (\@Jeet), Jonathan (\@jonathan-code-r), mahmoud_taha (\@Mahmoud_Taha), Marios (\@marios_g), Mark (\@Mark_Hall), max_ah (\@Max_Ah), Maxe (\@Maxe), Mugen (\@Mugen), Nishant (\@Nishant_Thakur), Porter (\@Porter), Raj (\@Raj), Rling (\@Rling) y Sansui (\@Sansui).

<!--en:dda32b61-->
[Discusiones](https://d2l.discourse.group/t/18)

<!--en:db81ad28-->
[Discusiones](https://d2l.discourse.group/t/20)

<!--en:dedd2dcd-->
[Discusiones](https://d2l.discourse.group/t/186)

<!--en:ef35fe23-->
[Discusiones](https://d2l.discourse.group/t/17963)

<!--en:473ac740-->
::: {.slide title="El código común de D2L"}

<!--en:e6227312-->
Los cuadernos de Jupyter de D2L usan importaciones y funciones auxiliares comunes del paquete `d2l`. Los bloques marcados con `#@save` se exportan a ese paquete. Así, los cuadernos posteriores pueden centrarse en los modelos sin repetir el código de configuración. El encabezado de la biblioteca solo contiene importaciones y asigna al módulo el nombre `d2l`:

<!--en:2cd285c2-->
::: {.slide title="Importaciones de cada framework"}

<!--en:c01956d1-->
En la pestaña de cada framework se importan la biblioteca de tensores, las capas de redes neuronales, las transformaciones de datos y las utilidades que se usan en el libro. El espacio de nombres público de `d2l` permanece estable aunque la implementación cambie de una pestaña a otra.

<!--en:6a7286e9-->
::: {.slide title="Lectura de los cuadernos posteriores"}

<!--en:7b48f6d3-->
- `#@save` indica que el código pasa a formar parte de la biblioteca reutilizable `d2l`.

<!--en:761e50f3-->
- `#@tab` marca el código específico de MXNet, PyTorch, TensorFlow o JAX.

<!--en:1af7d3e0-->
- La mayoría de los capítulos enseñan algoritmos. El prefacio explica el origen de los nombres y las importaciones comunes.
