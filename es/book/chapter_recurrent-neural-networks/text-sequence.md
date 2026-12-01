<!--en:42004d3c-->
# Del texto a los tokens

<!--en:e4bd986c-->
La mayoría de las secuencias que modelamos en este capítulo son textos. Esto plantea una dificultad que no presentaba la serie numérica sintética de la :numref:`sec_sequence`. Las redes neuronales operan con vectores de números, pero el texto llega como una cadena de caracteres sin procesar. Antes de entrenar un modelo de lenguaje, debemos decidir cómo dividir la cadena en *tokens* (las unidades básicas que tratamos como observaciones $x_t$) y cómo asignar un índice numérico a cada token. Esta decisión de preprocesamiento parece trivial, pero determina el tamaño de las capas de embedding y de salida, la longitud de la secuencia de cada documento que lee el modelo e incluso la dificultad de tareas como la aritmética. Si dividimos *The Time Machine* en caracteres individuales, el modelo debe recorrer unos 170 000 pasos temporales. Si dividimos el texto en palabras enteras, el modelo necesita una clase de salida para cada una de las cerca de 4600 palabras distintas y sigue sin poder representar las palabras que no aparecieron durante el entrenamiento. Por eso, cada modelo de lenguaje moderno incluye un tokenizador propio y conviene considerarlo parte integral del modelo.

<!--en:0cf745c7-->
Empezamos por comparar la tokenización por caracteres y la tokenización por palabras, que representan los dos extremos del compromiso entre el tamaño del vocabulario y la longitud de la secuencia. Después, tomamos los bytes del texto como alfabeto base universal. A partir de los datos, aprendemos un vocabulario de subpalabras (en inglés, subwords) mediante la *codificación por pares de bytes* (en inglés, byte pair encoding, BPE), el método en el que se basa la familia de modelos GPT :cite:`Sennrich.Haddow.Birch.2015,Radford.Wu.Child.ea.2019`. La implementación desde cero ocupa apenas unas decenas de líneas de Python y reproduce token por token el tokenizador de producción de GPT-2.

<!--en:ffe055fe-->
## Lectura del conjunto de datos

<!--en:90bc618b-->
El corpus que usaremos a lo largo del capítulo es [The Time Machine](http://www.gutenberg.org/ebooks/35), una novela corta de H. G. Wells de poco más de 30 000 palabras. En la práctica, los corpus de preentrenamiento llegan a contener billones de tokens. Este conjunto de datos basta para mostrar las propiedades estadísticas del lenguaje natural y se puede tokenizar en segundos. El método `_download` que aparece a continuación descarga el libro y carga el texto sin procesar en una sola cadena.

<!--en:66eff95e-->
Los pipelines clásicos de procesamiento del lenguaje natural (en inglés, natural language processing, NLP) aplicaban una normalización drástica al texto sin procesar. Eliminaban los signos de puntuación, convertían todas las letras a minúsculas y solo entonces dividían en tokens la cadena resultante. Conservamos un paso sencillo de normalización para las comparaciones entre caracteres y palabras que siguen y para las secciones posteriores que aún usan esos pipelines. Aun así, este preprocesamiento es claramente rudimentario. Descarta información útil (la mayúscula distingue «Bill» de «bill») e incorpora supuestos poco fiables sobre qué caracteres importan. En cambio, el tokenizador por bytes que construiremos más adelante en esta sección no requiere normalización alguna.

<!--en:01d7b970-->
## Caracteres, palabras y bytes

<!--en:34f9ac63-->
### Caracteres y palabras

<!--en:a1fe1c54-->
Como un modelo de secuencias procesa un token por paso temporal, las dos opciones más naturales son tomar como token un carácter individual o una palabra entera. Examinemos ambas, empezando por los caracteres.

<!--en:a951d158-->
Si separamos el texto por espacios en blanco, obtenemos tokens de palabra. Para cada método, contamos los tipos de token *distintos*, que determinan el tamaño del vocabulario, y el total de tokens del corpus, que determina la longitud de la secuencia.

<!--en:0726a1b2-->
La tokenización por caracteres del texto normalizado solo requiere 27 símbolos y nunca encuentra una letra desconocida. Sin embargo, la novela ocupa más de 170 000 pasos temporales. Así, las dependencias de largo alcance, como la concordancia entre el sujeto y el verbo, abarcan decenas de pasos. Al tokenizar el mismo texto por palabras, el número de tokens se reduce a una quinta parte aproximadamente y cada token aporta mucho más contenido semántico. Aun en esta novela corta, la división en palabras ya produce miles de tipos distintos. El vocabulario crece con el corpus. Cada nombre propio, error tipográfico o forma flexiva («traveller», «travellers», «travelled») ocupa su propia entrada del vocabulario. La mayoría de esas formas aparece solo una o dos veces en el corpus (véase la :numref:`sec_language-model`). Peor aún, cualquier palabra ausente del conjunto de entrenamiento queda *fuera del vocabulario* (en inglés, out of vocabulary, OOV) durante la prueba. La :numref:`fig_granularity_spectrum` ilustra este compromiso fundamental. Ampliar el vocabulario acorta las secuencias resultantes. Al diseñar un tokenizador, la decisión central es qué punto elegir entre los dos extremos. Los tokenizadores de subpalabras permiten elegir ese punto con flexibilidad. Dedicaremos la mayor parte del resto de la sección a construir uno.

<!--en:1e311f6c-->
![La curva muestra el compromiso entre el tamaño del vocabulario y la longitud de la secuencia según la granularidad de la tokenización. Un vocabulario mayor codifica el mismo texto con menos tokens. Ningún byte queda fuera del vocabulario. Con una lista fija, quedan fuera las palabras ausentes de la lista. La codificación por pares de bytes permite elegir puntos intermedios entre los dos extremos.](../img/mdl-rnn-granularity-spectrum.svg)

<!--en:8f882c15-->
### De los tokens a los índices

<!--en:b40f45a7-->
Antes de pasar a las subpalabras, completemos el pipeline clásico, que seguiremos usando en varias secciones del libro. Como las redes neuronales operan con índices enteros, los pipelines por caracteres y por palabras convierten las cadenas en índices mediante un objeto de *vocabulario*. Este objeto ordena los tokens distintos de mayor a menor frecuencia y asigna un índice a cada uno. A los tokens que no aparecieron al construir el vocabulario les asigna el índice de la entrada reservada `<unk>`. Para limitar el tamaño del vocabulario, también podemos excluir los tokens que aparecen menos de `min_freq` veces y representarlos con `<unk>`.

<!--en:98b95586-->
Para probar `Vocab`, construimos un vocabulario a partir de los caracteres de `tokens`, guardamos los índices enteros de los diez primeros caracteres en `indices` y recuperamos los caracteres con `vocab.to_tokens`.

<!--en:30f6b85e-->
El método auxiliar `build` reúne todo el pipeline clásico (preprocesamiento, tokenización e indexación) en una sola llamada que devuelve el corpus de índices enteros junto con su vocabulario.

<!--en:84fad0b7-->
### El texto como secuencia de bytes

<!--en:bfad48b9-->
Para pasar gradualmente de los caracteres a las palabras, primero necesitamos un alfabeto de base que permita representar cualquier cadena. Aunque sorprenda, los caracteres se prestan poco a esta función. Unicode define unos 150 000 caracteres entre los distintos sistemas de escritura, los signos diacríticos, los símbolos matemáticos y los emojis. Por eso, un vocabulario de caracteres deja de ser pequeño en cuanto vamos más allá de los caracteres habituales del inglés. Los tokenizadores modernos trabajan un nivel más abajo. Toda cadena que se almacena en una computadora se representa en última instancia como una secuencia de *bytes* mediante una codificación de caracteres, casi siempre UTF-8. Como un byte solo puede tomar $2^8 = 256$ valores, el vocabulario de base contiene apenas 256 símbolos. Con este vocabulario *nunca* hay entradas fuera del vocabulario, pues cualquier cadena de cualquier idioma se puede descomponer en bytes, incluso si contiene signos de puntuación, código o errores tipográficos.

<!--en:0550ea91-->
UTF-8 logra esta universalidad con una codificación de longitud variable. Usa un byte para los caracteres ASCII estándar y hasta cuatro para caracteres de sistemas de escritura menos comunes y ciertos símbolos.

<!--en:50447afd-->
El costo de este alfabeto universal se refleja en la longitud de las secuencias. La novela corta ocupa casi 180 000 bytes (más de cinco tokens por palabra). Las letras acentuadas como «é» requieren dos bytes, muchos caracteres chinos requieren tres y muchos emojis de un solo punto de código requieren cuatro. Por eso, representar directamente el texto en bytes puede alargar aún más las secuencias en otros idiomas. En el resto de la sección conservaremos la universalidad de los bytes y comprimiremos las secuencias a longitudes manejables.

<!--en:0740b647-->
## Codificación por pares de bytes

<!--en:f151afb2-->
### La regla de fusión

<!--en:bc4f8f56-->
La codificación por pares de bytes (BPE) surgió como método de compresión. Consiste en sustituir el par de bytes adyacentes más frecuente por un símbolo nuevo y repetir la operación :cite:`Gage.1994`. :citet:`Sennrich.Haddow.Birch.2015` aplicaron la misma regla a los caracteres de cada palabra para obtener subpalabras destinadas a la traducción automática. GPT-2 volvió a aplicarla directamente a los bytes :cite:`Radford.Wu.Child.ea.2019`. Aquí implementamos esta variante. Parte de los 256 símbolos de un byte y amplía el vocabulario con una regla voraz (en inglés, greedy). En cada iteración, cuenta las apariciones de cada *par* de tokens adyacentes en el corpus de entrenamiento y fusiona el par más frecuente en un único token nuevo. Repite el proceso hasta que el vocabulario alcanza el tamaño deseado. Cada fusión (en inglés, merge) acorta el corpus en tantos tokens como apariciones del par se sustituyen. Por eso, la BPE actúa como un algoritmo de compresión voraz y el vocabulario que aprende forma un diccionario de los fragmentos que más se repiten en el corpus.

<!--en:3b03658c-->
Al seguir el algoritmo a mano, vemos cómo funciona. Consideremos un corpus de ejemplo con cinco palabras distintas y ocho apariciones en total:

<!--en:cd91f443-->
El corpus original ocupa 32 bytes. El par de bytes adyacentes más frecuente es (`u`, `g`). Aparece seis veces en total, en «hug», «pug» y «hugs», por lo que la primera fusión introduce el token `ug`. Una vez que sustituimos todas las apariciones del par por `ug`, el par adyacente más frecuente pasa a ser (`h`, `ug`) y el proceso continúa:

<!--en:4f534139-->
| paso | par más frecuente | recuento | token nuevo | longitud del corpus |

<!--en:1065ebcb-->
| 0    | (bytes iniciales) |       |           | 32            |

<!--en:b22df729-->
| 2    | `h`, `ug`          | 4 (empate) | `hug`   | 22            |

<!--en:100f36fb-->
| 3    | `hug`, `' '`       | 3 (empate) | `'hug '` | 19           |

<!--en:3617e964-->
En los pasos 2 y 3 hay empates. El par (`ug`, `' '`) también aparece cuatro veces en el paso 2, y los pares (`' '`, `p`) y (`' '`, `hug`) también aparecen tres veces cada uno en el paso

<!--en:a5f32a6e-->
3. Para resolver los empates, seguimos la convención habitual y elegimos el par que aparece primero en el corpus.

<!--en:3b721bca-->
Al seguir estos pasos se aprecian dos propiedades importantes. En primer lugar, las fusiones se combinan de forma jerárquica. Como `hug` se forma a partir de `h` y `ug`, el vocabulario aprendido define un *árbol de fusiones* sobre el alfabeto de bytes (véase la :numref:`fig_merge_tree`). Para segmentar cualquier texto nuevo, basta con volver a aplicar las fusiones aprendidas. Por ejemplo, «hugs» se divide en `hug` y `s`, mientras que «bun», una palabra poco frecuente, conserva sus tres bytes originales. Toda subcadena a la que no se aplica ninguna fusión aprendida se representa mediante sus bytes individuales. En segundo lugar, en el paso 3 se fusionó una palabra con su *espacio final*. Ese espacio por sí solo no plantea ningún problema, pero una fusión posterior puede incorporar también el comienzo de la palabra siguiente. En un corpus real, la BPE sin restricciones crea con facilidad tokens que abarcan varias palabras. Volveremos sobre este problema al introducir la pretokenización.

<!--en:45609f10-->
![Las tres primeras fusiones que se aprenden con el corpus de ejemplo forman un árbol sobre el alfabeto de bytes. El mismo árbol sirve para segmentar texto nuevo. Así, «hugs» se divide en dos tokens y los fragmentos desconocidos se representan mediante sus bytes individuales.](../img/mdl-rnn-merge-tree.svg)

<!--en:869d223f-->
### Implementación

<!--en:a3e669f7-->
Implementamos el algoritmo BPE en tres partes breves. En primer lugar, la clase `BPETokenizer` guarda el estado del tokenizador. Los identificadores de token del 0 al 255 representan los bytes originales, y cada fusión aprendida recibe el siguiente identificador entero disponible. Así, los identificadores sirven también como *rangos* de fusión (un identificador menor indica una fusión anterior). El diccionario `merges` asocia cada par de identificadores que se fusiona con el nuevo identificador, y `vocab` asocia cada identificador con la cadena de bytes correspondiente. Por ahora podemos dejar de lado los argumentos `pattern` y `specials`, así como `byte_ids`. Los usaremos más adelante en esta sección. También importamos el paquete `regex`, una extensión del módulo estándar `re` de Python. Esta extensión admite las clases de caracteres Unicode que necesitamos para la pretokenización, como `\p{L}`, que representa cualquier letra.

<!--en:13755e1e-->
Tanto el entrenamiento como la codificación dependen de una sola operación: sustituir cada aparición de un par determinado de identificadores adyacentes por el identificador del token que resulta de fusionarlos. El método auxiliar `_merge` recorre la secuencia de izquierda a derecha. Escribe `new_id` y avanza dos posiciones cada vez que encuentra el par `pair`. En los demás casos, copia un solo identificador y avanza una posición. Por tanto, en la cadena `aaa` solo se sustituye la primera aparición del par (`a`, `a`), sin solapar sustituciones.

<!--en:83cbadc7-->
El entrenamiento repite el bucle que seguimos a mano. Contamos las apariciones de cada par de tokens adyacentes, fusionamos el par más frecuente en todo el corpus y registramos la regla resultante. Como en el ejemplo manual, en caso de empate elegimos el par que apareció primero. Así se comporta la función `max` de Python. Una optimización práctica consiste en almacenar una sola copia de cada fragmento de texto y ponderar los recuentos de sus pares por la frecuencia del fragmento en el corpus. Antes de la pretokenización, el corpus completo forma un único fragmento con peso 1. Cuando la pretokenización divide el texto en palabras, basta con procesar una palabra frecuente una vez por iteración, aunque aparezca miles de veces. Los entrenadores de BPE que se usan en producción van más allá y actualizan de forma incremental los recuentos de los pares afectados por cada fusión. Aquí volvemos a contar todos los pares después de cada paso, lo que facilita la lectura del código a costa de la velocidad.

<!--en:99666d17-->
Entrenamos `BPETokenizer` con el corpus de ejemplo para que aprenda tres fusiones (`vocab_size=256 + 3`). Al examinar `toy_tok.merges`, encontramos las mismas tres fusiones que obtuvimos a mano, en el mismo orden:

<!--en:1e377853-->
### Codificación y decodificación

<!--en:42f1fc34-->
El entrenamiento produce una tabla de fusiones. Para *codificar* un texto nuevo, partimos de sus bytes UTF-8 originales. En cada paso fusionamos el par adyacente con el menor rango de fusión y repetimos el proceso hasta que ningún par adyacente figure en la tabla. Para decidir qué pares fusionar, la codificación solo consulta los rangos de fusión y nunca los recuentos del corpus. En ese sentido, **los rangos de fusión definen por completo el tokenizador**. Aplicar primero la fusión de menor rango reproduce fielmente el entrenamiento, porque cada fusión se aprendió a partir de un texto en el que ya se habían aplicado todas las fusiones anteriores. En los ejercicios formalizamos esta propiedad. La decodificación es aún más sencilla. A cada identificador de token le corresponde una secuencia de bytes. Concatenamos esas secuencias y decodificamos el resultado como UTF-8. Si un modelo generativo emite una secuencia de bytes incompleta o mal formada, con `errors='replace'` el decodificador usa el carácter de sustitución sin lanzar una excepción.

<!--en:042232d7-->
Con el tokenizador del ejemplo, la codificación coincide con la que obtuvimos a mano y la decodificación recupera la cadena original.

<!--en:c8647434-->
### Entrenamiento con The Time Machine

<!--en:7bc2c991-->
Para ver qué aprende la BPE de la prosa real, la entrenamos con *The Time Machine*. Las listas de tokens y los pasajes generados suelen exceder la anchura de una página impresa. Por eso, primero definimos una pequeña función auxiliar que, al imprimir, divide las líneas largas para que quepan en la página. La usaremos aquí y en el resto del libro.

<!--en:ad3d29b1-->
Ahora aprendemos un vocabulario de 1024 tokens directamente a partir del texto original de la novela corta, sin normalizarlo. Las primeras fusiones unen pares de letras frecuentes y las últimas forman palabras completas de la prosa de Wells. Sin embargo, la muestra codificada que sigue contiene un token que abarca dos palabras y conserva tanto el espacio entre ellas como el espacio final, `"Time Traveller "`. A continuación examinamos este efecto.

<!--en:892969d4-->
¿Cuánto se acorta una secuencia al ampliar el vocabulario? Como las fusiones se numeran en el orden exacto en que se aprenden, todo vocabulario BPE más pequeño es un *prefijo* de otro mayor aprendido con el mismo corpus. Si conservamos solo las fusiones con identificador estrictamente menor que $|\mathcal{V}|$, obtenemos el mismo tokenizador que si hubiéramos detenido el entrenamiento al alcanzar el tamaño $|\mathcal{V}|$. Así, una sola ejecución de entrenamiento basta para hacer un barrido de valores del tamaño del vocabulario entre 256 y 4096. A continuación medimos la compresión en bytes por token en los primeros 10 000 caracteres de la novela corta. El ejercicio :exref:`ex_text-sequence-pretok-ablation` mide la compresión en texto reservado para la evaluación.

<!--en:6b224def-->
Cada vez que duplicamos el tamaño del vocabulario, la mejora en la compresión es casi la misma. Por tanto, el número de bytes por token crece de forma aproximadamente logarítmica con el tamaño del vocabulario. Este comportamiento se deriva directamente de la regla de fusión voraz. Las primeras fusiones, como `"e "`, `"th"` y `"d "`, sustituyen miles de apariciones cada una, mientras que la fusión con identificador 4000 apenas sustituye unas pocas. Sin embargo, conviene evitar la extrapolación directa de esta curva a vocabularios de producción de entre 50 000 y 200 000 tokens. La gráfica sobreestima la compresión para los vocabularios más grandes porque evaluamos el tokenizador en el mismo texto que usamos para entrenarlo. Con 4096 tokens, el vocabulario ya ha memorizado palabras y expresiones propias de *The Time Machine*. Como comprobaremos más adelante, en textos en prosa de carácter general en inglés, los vocabularios de producción suelen alcanzar de cuatro a cinco bytes por token, aproximadamente un token por palabra. Dedican su capacidad adicional a palabras menos frecuentes, al código fuente y, en el caso de vocabularios multilingües como `o200k_base`, a otros idiomas.

<!--en:9a635a30-->
### Pretokenización

<!--en:dfebb894-->
El token compuesto `"Time Traveller "` dista de ser un caso aislado. Además de fragmentos de una misma palabra, el tokenizador sin restricciones acumula decenas de tokens que cruzan los límites entre palabras:

<!--en:d2f34409-->
Aunque fusionar varias palabras en un token como `"of the "` ayuda a comprimir el texto de entrenamiento, los tokens resultantes son poco robustos. Ocupan entradas del vocabulario con expresiones fijas y dispersan la información estadística sobre las palabras que las componen, pues las apariciones de `"of"` se reparten ahora entre muchos tokens distintos. Por eso, todos los tokenizadores BPE de producción incorporan una etapa de *pretokenización* antes de las fusiones. Primero, una expresión regular divide la cadena de entrada en fragmentos. Tanto en el entrenamiento como en la codificación, la BPE opera exclusivamente *dentro* de cada fragmento, de modo que las fusiones nunca cruzan sus límites. El patrón de GPT-2 :cite:`Radford.Wu.Child.ea.2019` se almacena en `BPETokenizer.GPT2_PATTERN` y consta de cinco ramas:

<!--en:9c18fa5f-->
Este patrón recoge tres convenciones elegidas de forma deliberada. Primero, cada palabra conserva su *espacio inicial* (`" the"` en lugar de `"the "`), de modo que el espacio acompaña a la palabra. Segundo, las letras, los dígitos y los signos de puntuación se separan en fragmentos distintos para que los números y los símbolos nunca se fusionen con las palabras. Tercero, las terminaciones de las contracciones frecuentes del inglés se separan como fragmentos independientes.

<!--en:d9fa855a-->
Para activar la pretokenización basta con pasar `pattern` a `BPETokenizer`. La :numref:`fig_pretok_pipeline` ilustra el pipeline completo, desde el texto original hasta los identificadores de token. Con la pretokenización desaparecen todos los tokens compuestos que cruzaban los límites entre palabras en el entrenamiento sin restricciones. Esas entradas del vocabulario quedan disponibles para palabras completas con su espacio inicial. Ahora las primeras fusiones unen letras frecuentes al espacio inicial (`" t"`, `" a"`) o combinan pares de letras frecuentes (`"he"`, `"in"`).

<!--en:024dd1ef-->
![Pretokenización de una oración real. La expresión regular divide primero el texto en fragmentos que corresponden a palabras con su espacio inicial, secuencias de dígitos o signos de puntuación. Después se aplican las fusiones BPE dentro de cada fragmento, sin que puedan cruzar sus límites.](../img/mdl-rnn-pretokenization-pipeline.svg)

<!--en:0d1dd5e3-->
## Tokens especiales

<!--en:613a6f50-->
Los pipelines de entrenamiento y de atención de solicitudes de inferencia necesitan además un pequeño conjunto de tokens de control cuyo significado corresponde a la *infraestructura* y es ajeno al contenido del texto. El token `<pad>` rellena las secuencias más cortas para que todas las de un lote (en inglés, batch) tengan la misma longitud. El token `<bos>` marca el inicio de una secuencia y `<eos>` permite al modelo indicar que ha terminado de generar texto (los decodificadores de la :numref:`sec_decoding` lo detectan como señal de parada). En `BPETokenizer` situamos estos identificadores especiales *por encima* del intervalo de identificadores de la BPE. Este invariante de seguridad garantiza por diseño que la codificación de texto ordinario nunca produzca por accidente un token especial. De lo contrario, cualquier documento o mensaje de usuario que contuviera los caracteres literales `"<eos>"` podría introducir una señal de control directamente en el flujo de entrada del modelo. Esta es una vía clásica de *inyección de prompts* (en inglés, prompt injection), en la que se interpreta texto no fiable del usuario como una instrucción del sistema. Por eso, el método `encode` trata las cadenas que representan tokens especiales como bytes ordinarios, salvo que quien lo invoque pase explícitamente `allow_special=True`. Esta protección tiene su equivalente en `tiktoken`, donde la comprobación `allowed_special` genera un error por defecto si aparece una de esas cadenas.

<!--en:3e924bc0-->
## Tokenizadores en la práctica

<!--en:13fb945d-->
### Tabla de rangos de un tokenizador de producción

<!--en:e91f65e7-->
La mayoría de los modelos de lenguaje de uso generalizado, entre ellos la familia GPT y Llama a partir de la versión 3, emplean tokenizadores BPE que operan sobre bytes. Se construyen exactamente como el que acabamos de ver, aunque se entrenan con corpus mucho mayores. El tokenizador de GPT-2 :cite:`Radford.Wu.Child.ea.2019` se almacena de forma compacta en una tabla de consulta que asocia la secuencia de bytes de cada token con su rango de fusión. La acompañan la expresión regular de pretokenización y el registro de tokens especiales. El tokenizador no contiene ninguna red neuronal. (Otras familias de tokenizadores de subpalabras, como WordPiece o Unigram, guardan además reglas de normalización del texto o probabilidades de los tokens para elegir entre distintas segmentaciones posibles.) La biblioteca `tiktoken` de OpenAI incluye la tabla de rangos de GPT-2. A continuación examinamos las entradas justo a ambos lados del límite entre los bytes individuales y las fusiones aprendidas. El guion bajo inicial de `_mergeable_ranks` indica que se trata de un atributo interno cuyo nombre puede cambiar de una versión de la biblioteca a otra.

<!--en:0c9ba6a8-->
Los rangos de 0 a 255 corresponden a los bytes individuales en un orden permutado (GPT-2 enumera primero los caracteres ASCII imprimibles). A partir del rango 256 aparecen las fusiones en el orden en que se aprendieron, exactamente igual que en `BPETokenizer`. Llama la atención que las primeras cuatro fusiones que GPT-2 aprendió con 40 gigabytes de texto de la web (`" t"`, `" a"`, `"he"` e `"in"`) sean idénticas a las primeras cuatro que `bpe` aprendió con una sola novela corta del siglo XIX. Esta coincidencia refleja la estabilidad de los patrones de caracteres más frecuentes del inglés.

<!--en:587543e0-->
### Verificación de nuestra implementación

<!--en:74a96cb3-->
La tabla de rangos determina las fusiones de un tokenizador BPE y su orden. Podemos cargar los rangos publicados de GPT-2 directamente en nuestro codificador `BPETokenizer`. Cada rango pasa a ser un identificador de token y las 256 entradas de un solo byte definen la permutación de los bytes. La tabla publicada solo registra la secuencia final de bytes de cada token, sin indicar qué par se fusionó para formarlo. Para reconstruir ese par, volvemos a aplicar a los bytes del token las fusiones aplicables de rango inferior al suyo hasta que quedan exactamente dos fragmentos. Basta con leer por encima los detalles de la reconstrucción. Lo esencial está en la celda de verificación que sigue.

<!--en:0b549eb7-->
En un párrafo de prueba que combina prosa, números, caracteres acentuados, símbolos monetarios y un emoji, nuestro codificador coincide token por token con `tiktoken`. Una aserción comprueba esta coincidencia automáticamente cada vez que se genera el libro.

<!--en:46a264d8-->
¿Hasta qué punto comprimen *The Time Machine* los grandes vocabularios de producción? Comparamos nuestro tokenizador de 1024 tokens con el vocabulario de 50 257 tokens de GPT-2 y con `o200k_base`, el vocabulario de unos 200 000 tokens que utiliza GPT-4o.

<!--en:8fb08157-->
Los otros vocabularios tienen entre 50 y 200 veces el tamaño del nuestro. Aun así, el nuestro alcanza aproximadamente dos tercios de su relación de compresión porque entrenamos el tokenizador específicamente con esta novela corta. Como cualquier modelo estadístico, un tokenizador obtiene mejores resultados con datos similares a los de entrenamiento. En este caso, comprime mejor los textos parecidos a los del corpus con el que se entrenó.

<!--en:08b3018d-->
### Fertilidad, dígitos y tokens anómalos

<!--en:d678a6cb-->
Llamamos *fertilidad* de un tokenizador en un idioma al número medio de tokens que utiliza por palabra. Como el tokenizador de GPT-2 se entrenó principalmente con textos de la web en inglés, el recuento de tokens varía mucho entre las versiones de una misma oración en tres idiomas:

<!--en:643966f8-->
Con el tokenizador de GPT-2, una palabra griega requiere unos siete tokens, frente a un token por palabra en inglés, aproximadamente. Cada letra griega del ejemplo ocupa dos bytes en UTF-8 y el tokenizador aprendió muy pocas fusiones en griego. Por tanto, en una ventana de contexto de 1024 tokens caben unas 900 palabras en inglés, pero solo unas 140 en griego. Esto hace que la inferencia sea más lenta y costosa para quienes utilizan idiomas distintos del inglés. En cambio, con el vocabulario multilingüe `o200k_base` la fertilidad en griego baja a unos dos tokens por palabra.

<!--en:acbdc9fa-->
Los números muestran cómo un detalle de la tokenización puede cambiar lo que debe aprender el modelo. En GPT-2, la división de una secuencia de dígitos depende de los fragmentos frecuentes que la BPE haya descubierto durante el entrenamiento. Para que la segmentación sea más uniforme, los tokenizadores más recientes limitan cada fragmento de dígitos a un máximo de tres caracteres durante la pretokenización:

<!--en:9877d26f-->
Aun así, ninguna de las dos segmentaciones se ajusta a las columnas de la aritmética posicional, que asigna a los dígitos, de derecha a izquierda, los valores de unidades, decenas, centenas y así sucesivamente. Con un máximo de tres dígitos por fragmento de izquierda a derecha, `"12345678"` se divide en `"123"`, `"456"` y `"78"`. Esto obliga al modelo de lenguaje a propagar los acarreos entre fragmentos cuyos límites no coinciden con las agrupaciones por valor posicional. Se sabe que este desajuste contribuye a los errores aritméticos de los modelos de lenguaje. También ayuda a explicar por qué los separadores de miles habituales (`"12,345,678"`) pueden facilitar las tareas numéricas.

<!--en:f40d0a75-->
Por último, la fiabilidad de una entrada del vocabulario depende de la frecuencia con que el modelo la encuentra durante el entrenamiento. Los primeros vocabularios de GPT-2 y GPT-3 incluían tokens como `" SolidGoldMagikarp"`, un nombre de usuario de Reddit. Aparecía con suficiente frecuencia en el corpus de entrenamiento del *tokenizador* como para que este aprendiera una fusión específica, pero apenas figuraba en los datos de preentrenamiento del *modelo de lenguaje*. Al codificar un prompt, puede aparecer un *token anómalo* (en inglés, glitch token) de este tipo aunque su vector de embedding apenas haya recibido actualizaciones del gradiente. Cuando se les pedía que repitieran el token, los primeros modelos solían responder con evasivas o con palabras sin relación con él.

<!--en:30ac03ff-->
## Resumen

<!--en:59f62e29-->
Un tokenizador convierte el texto sin procesar en las secuencias de enteros que reciben las redes neuronales. El tamaño del vocabulario determina un compromiso fundamental entre la longitud de secuencia y el tamaño de la capa de salida. Además, los vocabularios fijos de palabras no pueden representar palabras desconocidas. La BPE por bytes parte de los 256 símbolos de un byte, con lo que elimina por completo las entradas fuera del vocabulario. En cada paso, la regla voraz elige el par de tokens adyacentes más frecuente. Las fusiones continúan hasta alcanzar el tamaño de vocabulario deseado. Al codificar, se vuelven a aplicar las fusiones que correspondan según el orden estricto de sus rangos. Una vez fijadas las demás convenciones de codificación, la tabla de fusiones basta para determinar cómo se fusionan los bytes. En la práctica, una expresión regular de pretokenización impide que las fusiones crucen los límites entre palabras. Los tokens especiales de control reciben identificadores por encima del intervalo de la BPE, fuera del alcance de las fusiones que se aplican al texto ordinario. El tokenizador de producción de GPT-2 sigue este mismo procedimiento a mayor escala. Nuestra implementación lo reproduce token por token. Las diferencias de fertilidad entre idiomas, la forma peculiar de agrupar los dígitos y los tokens anómalos son consecuencias directas de los datos de entrenamiento y de las reglas de fusión. En la sección siguiente veremos cómo los modelos de lenguaje asignan probabilidades a las secuencias que produce un tokenizador.

<!--en:2294243a-->
## Ejercicios

<!--en:055c6be0-->
1. **Codificación según el rango de fusión.** Suponga que un `BPETokenizer` con `vocab_size=258` ha aprendido exactamente dos fusiones. La primera combina el par (`b`, `c`) y recibe el identificador 256. La segunda combina el par (`a`, `b`) y recibe el identificador 257. La *regla del menor rango* de `_encode_chunk` siempre aplica la fusión de menor rango entre las aplicables. La *regla del par situado más a la izquierda* recorre la secuencia de izquierda a derecha y fusiona el primer par adyacente que figura en la tabla de fusiones.
    1. Segmente la cadena «abc» con cada una de las dos reglas.
    1. Indique cómo quedó segmentada cada aparición de «abc» en el corpus de entrenamiento al finalizar el entrenamiento. Indique también qué regla coincide con esa segmentación.

<!--en:01946aa2-->
1. [code] **Ciclo de codificación y decodificación con tokens especiales.** En la :numref:`subsec_special-tokens` se asignan a los tokens especiales identificadores por encima del intervalo de identificadores de la BPE. Así, la codificación del texto ordinario nunca genera esos tokens. Construya un `BPETokenizer` que incluya en `specials` un separador de documentos `<sep>` además de los tres tokens predeterminados. Entrénelo con `raw_text`. Sea `x` el texto que forman dos documentos breves unidos por `<sep>`.
    1. Codifique `x` dos veces, una con `allow_special=True` y otra sin esa opción. Compruebe que al decodificar cada secuencia de identificadores se recupera `x`.
    1. Vuelva a codificar el texto decodificado una vez con `allow_special=True` y otra sin esa opción. ¿Cuál de las dos secuencias de identificadores del apartado anterior se reproduce en cada caso? Explique qué implica esto para un pipeline que decodifica la salida de un modelo y más tarde vuelve a introducir el texto como entrada.
    1. `tiktoken` genera un error si aparece una cadena especial en un texto para el que no se ha autorizado su uso. `encode` trata esa cadena como una secuencia de bytes ordinarios. Dé un ejemplo de una situación en la que sea preferible cada comportamiento.

    *Adaptado de Andrej Karpathy,
    [minbpe](https://github.com/karpathy/minbpe/blob/master/exercise.md),
    paso 4.*

<!--en:201710d9-->
1. [code] **Agrupación de dígitos.** Tokenice los prompts de suma «1234+5678=», «1234+567=» y «567+678=» y sus respectivos resultados «6912», «1801» y «1245» con las codificaciones `gpt2` y `o200k_base` de `tiktoken`. Marque los límites de los tokens de cada número.
    1. Con el límite de tres dígitos de `o200k_base`, etiquete cada token de dígitos con los valores posicionales que abarca (unidades, decenas, centenas, unidades de millar). Para cada prompt, indique si los tokens que ocupan posiciones correspondientes en los dos sumandos y en el resultado abarcan los mismos valores posicionales. Explique por qué esa falta de correspondencia dificulta la suma token por token.
    1. Proponga una regla de pretokenización que alinee los tokens según el valor posicional e indique una desventaja de esa regla.

<!--en:3f0c9434-->
1. **Tokens anómalos.** En la :numref:`subsec_fertility-digits-glitch` vimos cómo surge un token anómalo cuando una cadena aparece con frecuencia en el corpus de entrenamiento del tokenizador y rara vez en el del modelo de lenguaje.
    1. ¿Por qué la regla de fusión de `BPETokenizer.train` convierte una cadena así en un único token en lugar de dejar varios fragmentos? ¿Cómo interviene la pretokenización al delimitar el token?
    1. Proponga una prueba que detecte tokens anómalos a partir de la tabla de embeddings aprendida durante el entrenamiento y del corpus de entrenamiento del modelo. Indique qué aporta cada una de las dos entradas.

<!--en:8a0696c5-->
1. [code] **Ablación de la pretokenización.** ● Divida `raw_text` en dos partes, el 90 % inicial y el 10 % final. Con la primera parte, entrene dos tokenizadores de 4096 tokens que difieran solo en el patrón. Entrene uno sin patrón, como se entrenó `big`, y el otro con `BPETokenizer.GPT2_PATTERN`.
    1. Enumere los 20 tokens más largos que aprendió cada tokenizador y marque los que abarcan más de una palabra.
    1. Determine mediante una medición cuál de los dos comprime mejor la primera parte. Explique el resultado a partir de la regla de fusión.
    1. Mida cuántos bytes por token obtiene cada tokenizador en el 10 % final. En este texto reservado para la evaluación, ¿cuál pierde una mayor proporción de la compresión que lograba en la primera parte? ¿Cuál comprime mejor este texto? Relacione ambas respuestas con los tokens que enumeró.
   :exlabel:`ex_text-sequence-pretok-ablation`

<!--en:a79a5e6c-->
[Discusiones](https://d2l.discourse.group/t/115)

<!--en:72fc827f-->
[Discusiones](https://d2l.discourse.group/t/3857)

<!--en:2e3bf10e-->
[Discusiones](https://d2l.discourse.group/t/3858)

<!--en:68c9fff8-->
[Discusiones](https://d2l.discourse.group/t/18011)

<!--en:b880710c-->
Del texto a los tokens<br>**caracteres frente a palabras · bytes UTF-8 · codificación por pares de bytes (BPE) · árboles de fusiones · pretokenización con expresiones regulares · tokens especiales · tokenizadores en producción**

<!--en:c5df1d38-->
::: {.slide title="Por qué la tokenización forma parte integral del modelo"}

<!--en:687ed302-->
[Motivación y modelo conceptual básico]{.kicker}

<!--en:6c0bcf33-->
- **Parámetros de las capas de embedding y de salida:** A cada token de $\mathcal{V}$ le corresponden una fila de $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ y una columna de $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$. Estas matrices reúnen el $89\%$ de los parámetros de la RNN de §{sec_rnn}.

<!--en:765544b8-->
- **Horizonte efectivo de contexto ($T$):** Dividir *The Time Machine* en caracteres produce $173{,}428$ pasos temporales. Así, la dependencia entre sujeto y verbo que exige la concordancia abarca decenas de actualizaciones recurrentes.

<!--en:4625272f-->
- **Robustez con un vocabulario abierto:** Dividir el texto en $32{,}775$ palabras enteras ($4{,}579$ tipos) deja *fuera del vocabulario* (OOV) cualquier palabra de prueba que no haya aparecido durante el entrenamiento. La BPE ofrece una granularidad intermedia sin tokens fuera del vocabulario.

<!--en:43257b51-->
::: {.slide title="Carga y normalización de The Time Machine"}

<!--en:ddf983e8-->
[Procesamiento del corpus]{.kicker}

<!--en:f0ecf98e-->
El corpus del capítulo es *The Time Machine*, de H. G. Wells (unas 30 000 palabras, 178 979 bytes en UTF-8). Los pipelines clásicos por caracteres o por palabras normalizan el texto de forma drástica, mientras que el tokenizador BPE por bytes procesa `raw_text` sin pérdida:

<!--en:87e5f770-->
::: {.slide title="Carga y normalización de The Time Machine (cont.)"}

<!--en:ddf983e8-2-->
[Procesamiento del corpus]{.kicker}

<!--en:25194be8-->
**Por qué la normalización drástica es poco robusta:** Al sustituir por un espacio cada grupo de caracteres que no sean letras ASCII y convertir el texto a minúsculas (`re.sub('[^A-Za-z]+', ' ', text).lower()`), se pierden la puntuación, los números, la sintaxis del código y distinciones entre nombres propios y palabras comunes (*«Bill»* frente a *«bill»*).

<!--en:be62a7e9-->
::: {.slide title="Caracteres frente a palabras: el compromiso entre vocabulario y longitud de secuencia"}

<!--en:b4667169-->
[Los dos extremos del espectro]{.kicker}

<!--en:07ad7c79-->
La tokenización por caracteres y la tokenización por palabras ocupan extremos opuestos de la curva de compromiso entre el tamaño del vocabulario $|\mathcal{V}|$ y la longitud de la secuencia del corpus $T$:

<!--en:4a151020-->
- **Caracteres ($|\mathcal{V}| = 27$, $T = 173{,}428$):** La capa de salida es muy pequeña y no hay letras ASCII desconocidas, pero las secuencias son $5.3\times$ más largas y cada token por sí solo apenas aporta significado.

<!--en:2ee31384-->
- **Palabras ($|\mathcal{V}| = 4{,}579$, $T = 32{,}775$):** Las secuencias son compactas y los tokens aportan mucho significado. Las formas flexivas (*«traveller»*, *«travellers»*, *«travelled»*) se cuentan por separado y las palabras de prueba que no aparecieron en el entrenamiento quedan fuera del vocabulario (OOV).

<!--en:9435dd87-->
::: {.slide title="Indexación clásica: Vocab y recurso a `<unk>`"}

<!--en:dd7219fe-->
[Vocabularios clásicos de palabras y caracteres]{.kicker}

<!--en:3bf46470-->
- **Un único token `<unk>`:** Asignar cada palabra poco frecuente (`< min_freq`) o desconocida al índice `0 (<unk>)` borra la información sobre su raíz morfológica y conlleva una penalización explícita por deletreo durante la evaluación (§{sec_language-model}).

<!--en:004dc7d1-->
::: {.slide title="Bytes UTF-8: un alfabeto base universal de 256 símbolos"}

<!--en:9629dbf7-->
[El texto como secuencia de bytes]{.kicker}

<!--en:60b487f9-->
- **Garantía de que ninguna entrada queda fuera del vocabulario:** Como un byte puede tomar $2^8 = 256$ valores, cualquier cadena se descompone sin pérdida en una secuencia de identificadores `0..255`. Esto vale para cualquier sistema de escritura, así como para cadenas con código o emojis.

<!--en:6bfa9556-->
- **Longitud variable en bytes:** En UTF-8, cada carácter ASCII ocupa 1 byte. Son habituales 2 bytes para letras latinas con diacríticos o letras griegas, 3 para caracteres chinos, japoneses y coreanos (CJK) y 4 para emojis de un solo punto de código ($178{,}979$ bytes en toda la novela corta).

<!--en:49380f49-->
::: {.slide title="Codificación por pares de bytes (BPE): fusión voraz de pares"}

<!--en:8c1c33a5-->
[El algoritmo BPE]{.kicker}

<!--en:015fa25a-->
- **Compresión voraz iterativa (Sennrich et al., 2016):** Partir de los 256 tokens de un byte (`0..255`). En cada paso, contar las apariciones de cada par de tokens adyacentes, fusionar el par más frecuente en un token con un nuevo identificador (`256, 257, ...`) y repetir hasta que el vocabulario alcance el tamaño $|\mathcal{V}|$.

<!--en:bb1a1b0b-->
- **Reducción de la longitud del corpus:** Si un par aparece $c$ veces, fusionarlo en todas las posiciones posibles acorta la secuencia de entrenamiento en $c$ tokens. De esa reducción se resta una unidad por cada aparición que se omite debido a un solapamiento, como en `'aaa'`.

<!--en:6c684c8a-->
- **Identificadores de tokens como rangos de fusión:** Como los identificadores se asignan de forma consecutiva (`256, 257, ...`), el identificador de cada token nuevo indica la posición exacta de su fusión en el orden de aprendizaje.

<!--en:9ec3102d-->
::: {.slide title="Árboles jerárquicos de fusiones y recurso a los bytes individuales"}

<!--en:82d8ec4e-->
[Generalización con subpalabras]{.kicker}

<!--en:29e155ff-->
Las fusiones posteriores pueden combinar tokens creados por fusiones anteriores (`'h'` + `'ug'` $\to$ `'hug'`). Así, un vocabulario BPE entrenado define un conjunto de **árboles de fusiones** binarios cuyas hojas corresponden a los 256 bytes de base:

<!--en:0682a310-->
- **Composición morfológica:** Para segmentar una forma nueva o flexionada como `"hugs"`, se aplican de nuevo la fusión 1 (`u`+`g` $\to$ `ug`) y la fusión 2 (`h`+`ug` $\to$ `hug`). El resultado separa la raíz morfológica del sufijo (`[b'hug', b's']`).

<!--en:121714ff-->
- **Recurso a los bytes individuales:** Ninguna fusión aprendida se aplica a la palabra poco frecuente `"bun"`, que conserva sus tres tokens de un byte `[b'b', b'u', b'n']` sin convertirse en `<unk>`.

<!--en:0ad0d1d2-->
::: {.slide title="Implementación de la fusión de pares de izquierda a derecha"}

<!--en:c8bf2621-->
[Implementación desde cero]{.kicker}

<!--en:c737813e-->
El entrenamiento y la codificación en BPE comparten una operación básica, `_merge(ids, pair, new_id)`:

<!--en:42fa0a88-->
- **De izquierda a derecha y sin solapamientos:** Cuando se cumple `(ids[i], ids[i + 1]) == pair`, se añade `new_id` a la salida y se avanza con `i += 2`. Así, en `[a, a, a]`, la fusión de `(a, a)` da `[aa, a]` sin solapar pares.

<!--en:1b4a0f4f-->
- **Organización del estado en `BPETokenizer`:** `self.vocab` asocia cada identificador del intervalo `0..vocab_size-1` con su secuencia de bytes de tipo `bytes` (`vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]`). Por su parte, `self.merges` guarda la correspondencia `(id_a, id_b) -> new_id`.

<!--en:b840324c-->
::: {.slide title="Entrenamiento de BPE con recuentos ponderados por frecuencia"}

<!--en:c8bf2621-2-->
[Implementación desde cero]{.kicker}

<!--en:fb8b38f2-->
Para aprender `vocab_size - 256` fusiones, se cuentan una sola vez con `collections.Counter` las apariciones de cada fragmento distinto tras la pretokenización. Después se pondera el recuento de cada par adyacente por la frecuencia `w` del fragmento en el corpus:

<!--en:f9185cbd-->
**¿Por qué agrupar los fragmentos idénticos?** Cuando la pretokenización con expresiones regulares divide el corpus en palabras, una palabra frecuente como `" the"` aparece miles de veces. Al ponderar los recuentos de pares por la frecuencia `w` del fragmento, basta con procesar `" the"` una vez por iteración en lugar de miles de veces.

<!--en:be5e8c60-->
::: {.slide title="Codificación de texto nuevo por orden de rango de fusión"}

<!--en:c7da86fb-->
[Funcionamiento de la codificación y la decodificación]{.kicker}

<!--en:6921f43a-->
::: {.slide title="Codificación de texto nuevo por orden de rango de fusión (cont.)"}

<!--en:c7da86fb-2-->
[Funcionamiento de la codificación y la decodificación]{.kicker}

<!--en:fa0e51df-->
Para codificar cualquier fragmento de bytes, `_encode_chunk` fusiona en cada paso el par adyacente con el **menor rango de fusión** (el menor `new_id`) hasta que ningún par adyacente figure en `self.merges`:

<!--en:c7394c96-->
- **La tabla de fusiones define la codificación BPE:** Para decidir qué pares fusionar dentro de cada fragmento, solo se consultan los rangos de fusión.

<!--en:28a64250-->
- **Por qué se debe respetar el orden de los rangos:** Durante el entrenamiento, la fusión $r$ se aprendió en secuencias en las que *ya* se habían aplicado todas las fusiones de rango $< r$ hasta agotar sus apariciones. Aplicar primero la fusión de menor rango reproduce fielmente el entrenamiento.

<!--en:a658ca52-->
::: {.slide title="Qué aprende la BPE sin restricciones en la novela corta de Wells"}

<!--en:27c2d927-->
[Resultados empíricos en prosa]{.kicker}

<!--en:e3ed9e4d-->
Al aprender un vocabulario BPE de 1024 tokens ($1024 - 256 = 768$ fusiones) directamente a partir del texto original de *The Time Machine*, se observa una progresión desde los bigramas frecuentes hasta las palabras propias del dominio:

<!--en:215f957a-->
- **Primeras fusiones (`256..263`):** Pares de letras frecuentes en inglés y terminaciones con un espacio final (`b'e '`, `b'th'`, `b't '`, `b'in'`, `b'd '`, `b'er'`)

<!--en:03b4d7c7-->
- **Últimas fusiones (`1016..1023`):** Raíces morfológicas y palabras completas, algunas con su espacio final (`b'ering '`, `b'door'`, `b'after '`)

<!--en:8fb6d105-->
- **Problema de esta fusión:** El token `[b'Time Traveller ']` reúne dos palabras distintas y un espacio final en una sola entrada del vocabulario.

<!--en:eebc07b5-->
::: {.slide title="Crecimiento logarítmico de los bytes por token con el tamaño del vocabulario"}

<!--en:9401b14d-->
[Compresión frente a capacidad del vocabulario]{.kicker}

<!--en:e577d933-->
La BPE asigna identificadores consecutivos en el orden de aprendizaje. Si, tras entrenar un tokenizador con un vocabulario de 4096 tokens, se conservan solo las fusiones con identificador $< |\mathcal{V}|$, se obtiene el mismo tokenizador que si se hubiera detenido el entrenamiento al alcanzar un vocabulario de tamaño $|\mathcal{V}|$:

<!--en:b73e8d96-->
- **Ganancia por duplicación del vocabulario:** Al representar los bytes UTF-8 por token en función de $\log |\mathcal{V}|$ en el intervalo $256 \to 4{,}096$, se obtiene una recta aproximada. Cada vez que se duplica $|\mathcal{V}|$, la ganancia es de unos $0.7$-$1$ bytes por token.

<!--en:afddaa28-->
- **Menos apariciones en las fusiones tardías:** La fusión con identificador 256 sustituye miles de apariciones de `b'e '`, mientras que la fusión con identificador 4095 solo sustituye unas pocas.

<!--en:136b7699-->
- **Sobreajuste en el mismo dominio:** Evaluar la compresión en el texto de entrenamiento favorece los valores altos de $|\mathcal{V}|$ porque el vocabulario de 4096 tokens memoriza expresiones propias de la novela.

<!--en:15b5ac8f-->
::: {.slide title="Por qué las fusiones de la BPE sin restricciones cruzan los límites entre palabras"}

<!--en:46fc583e-->
[Por qué se necesita la pretokenización]{.kicker}

<!--en:17deb797-->
Sin restricciones en los límites entre palabras, 78 de las 768 fusiones aprendidas al construir el vocabulario de 1024 tokens producen tokens que abarcan varias palabras o partes de ellas, con un espacio interno:

<!--en:d8434300-->
- **Por qué los tokens que abarcan varias palabras perjudican la generalización:** Cada entrada que se dedica a `'of the '`, `'in the '` o `'to the '` resta espacio para representar palabras con contenido léxico. Según lo que siga a `"of"`, sus apariciones se reparten entre decenas de identificadores de token incompatibles entre sí.

<!--en:b76b3b77-->
::: {.slide title="Por qué las fusiones de la BPE sin restricciones cruzan los límites entre palabras (cont.)"}

<!--en:46fc583e-2-->
[Por qué se necesita la pretokenización]{.kicker}

<!--en:ab94b41d-->
- **Expresión regular de GPT-2 con 5 ramas (`GPT2_PATTERN`):** Separa las terminaciones de las contracciones (`'s`, `'ve`, `'ll`), une cada **espacio inicial** a la secuencia de letras (` ?\p{L}+`) o de dígitos (` ?\p{N}+`) que le sigue y aísla los signos de puntuación (` ?[^\s\p{L}\p{N}]+`). Las fusiones de la BPE solo se aplican *dentro* de cada fragmento.

<!--en:d86510d0-->
::: {.slide title="Pipeline de pretokenización con expresiones regulares en tokenizadores BPE de producción"}

<!--en:ad007263-->
[Resultados de la BPE con pretokenización]{.kicker}

<!--en:6abd8e1e-->
Al pasar `pattern=BPETokenizer.GPT2_PATTERN`, desaparecen todos los tokens compuestos que cruzan los límites entre palabras. Sus entradas en el vocabulario pasan a representar palabras completas con su espacio inicial:

<!--en:d6fbb701-->
- **Ningún token cruza los límites entre palabras:** El recuento `len(crossers)` cae a cero ($78 \to 0$). En lugar de esos tokens aparecen tokens de palabras completas como `' Traveller'`, `' Machine'` y `' Morlocks'`.

<!--en:333fda5b-->
- **Convención del espacio inicial:** Las primeras fusiones producen `b' t'`, `b' a'`, `b'he'` y `b'in'`. El espacio inicial queda registrado en el token, de modo que la decodificación lo recupera sin recurrir a reglas heurísticas.

<!--en:75138c95-->
::: {.slide title="Tokens especiales de control y protección frente a la inyección de prompts"}

<!--en:9df4157a-->
[Infraestructura e invariantes de seguridad]{.kicker}

<!--en:8d2eebaa-->
- **Identificadores por encima del intervalo de la BPE:** Los tokens especiales (`<pad>`, `<bos>`, `<eos>`) reciben los identificadores `1024..1026`, fuera del alcance de las fusiones ordinarias de bytes.

<!--en:43015c2e-->
- **Protección explícita con `allow_special`:** De forma predeterminada (`allow_special=False`), `"<bos>"` se procesa como texto ordinario a partir de sus 5 bytes ASCII literales `[60, 98, 111, 115, 62]`. Así se impide que el prompt introduzca un token de control con esa cadena.

<!--en:8f43cf9f-->
::: {.slide title="Estructura de la tabla de rangos de GPT-2 en producción (tiktoken)"}

<!--en:d90a67d3-->
[Verificación con el tokenizador de producción]{.kicker}

<!--en:498776e8-->
Los tokenizadores BPE por bytes que se usan en producción (GPT-2/3/4, Llama 3) no almacenan pesos de una red neuronal. Solo guardan un diccionario que asocia cada cadena de bytes con su rango (cadena de bytes $\to$ rango), la expresión regular de pretokenización y la correspondencia entre tokens especiales e identificadores:

<!--en:f9b081ab-->
- **Regularidades estadísticas universales del inglés:** Las primeras cuatro fusiones que el tokenizador de GPT-2 aprendió con 40 GB de WebText (`b' t'`, `b' a'`, `b'he'`, `b'in'`, con rangos `256..259`) son **idénticas** a las primeras cuatro que el tokenizador del ejemplo aprendió con una sola novela corta de 1895.

<!--en:c10788fa-->
- **Coincidencia exacta:** Al cargar los 50 256 rangos de GPT-2 con `BPETokenizer.from_tiktoken('gpt2')`, la codificación coincide token por token con la de `tiktoken` en texto con prosa, números decimales, signos diacríticos, símbolos monetarios y emojis.

<!--en:4de4ee11-->
::: {.slide title="Relaciones de compresión con vocabularios del dominio y de producción de uso general"}

<!--en:1cd90361-->
[Fertilidad por tokenizador e idioma]{.kicker}

<!--en:5769150b-->
El tokenizador de 1024 tokens entrenado con la novela se compara con dos vocabularios de OpenAI: `gpt2` (unos 50 000 tokens) y `o200k_base` (unos 200 000 tokens, GPT-4o). La comparación muestra la compresión en el dominio y la **fertilidad** por idioma (tokens por palabra):

<!--en:c1a4e08a-->
- **Adaptación al dominio:** El tokenizador BPE entrenado con la novela usa un vocabulario de unos 1000 tokens y alcanza $2.72$ bytes por token. Esto equivale aproximadamente a dos tercios de lo que alcanzan los vocabularios $50\times$ y $200\times$ mayores ($4.06$ y $4.20$ bytes por token).

<!--en:69eb5960-->
- **Costo de una fertilidad alta en otros idiomas:** Con `gpt2`, orientado al inglés, el griego requiere **$7.33$ tokens por palabra**, frente a $1.14$ en inglés. La cantidad de texto que cabe en una ventana de contexto fija se reduce en un factor de $6.4\times$. Para procesar la misma cantidad de texto, el costo de inferencia es $6.4\times$ mayor si es proporcional al número de tokens. El vocabulario multilingüe `o200k_base` reduce la fertilidad en griego a $1.89$ tokens por palabra.

<!--en:f030f707-->
::: {.slide title="Problemas de tokenización: desajuste con el valor posicional y tokens anómalos"}

<!--en:d4bc3e62-->
[Problemas prácticos en los sistemas]{.kicker}

<!--en:474a4782-->
Las decisiones sobre la tokenización de subpalabras explican directamente dos comportamientos peculiares bien conocidos de los modelos de lenguaje de gran tamaño actuales:

<!--en:dfb80c58-->
- **Aritmética y agrupación de dígitos de izquierda a derecha:** `o200k_base` agrupa los dígitos de izquierda a derecha en bloques de hasta 3 caracteres. Así, `"12345678"` se divide en `['123', '456', '78']`. Los límites de estos tokens quedan desplazados respecto a los de la agrupación por valor posicional de derecha a izquierda (`12,345,678`). El modelo debe propagar los acarreos a través de esos límites desplazados.

<!--en:373db615-->
- **Tokens anómalos (`' SolidGoldMagikarp'`):** Una cadena, como un nombre de usuario frecuente en Reddit, puede aparecer a menudo en los datos web que se usan para entrenar el *tokenizador* y quedar fuera del corpus de preentrenamiento del *modelo de lenguaje* tras el filtrado. La cadena recibe un identificador de token propio (`43453`). La fila $\mathbf{E}_{43453}$ de la matriz de embeddings puede llegar a la fase de prueba con un ajuste insuficiente.

<!--en:8e30207a-->
::: {.slide title="Repaso de conceptos: orden de los rangos de fusión en BPE, expresiones regulares y fertilidad"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:1d1aa995-->
Comprobar la comprensión de la codificación BPE y de la pretokenización en producción:

<!--en:1b186310-->
1. **Orden de los rangos frente al par situado más a la izquierda:** Supongamos que un tokenizador BPE aprende dos fusiones en este orden: `('b', 'c') -> 256` (rango 256) y luego `('a', 'b') -> 257` (rango 257). ¿Cómo se segmenta la cadena `"abc"` con (a) la regla del menor rango y con (b) la regla ingenua del par situado más a la izquierda? ¿Qué segmentación coincide con el resultado del entrenamiento?

<!--en:707f2b15-->
2. **Traza de ejecución de la pretokenización de GPT-2:** ¿En qué fragmentos exactos divide `BPETokenizer.GPT2_PATTERN` la oración `"I've got 1234 cats!"` antes de que se apliquen las fusiones BPE?

<!--en:f1ba4425-->
3. **Capacidad de la ventana de contexto:** Un LLM tiene una ventana de contexto de 1024 tokens y usa el tokenizador `gpt2`, con una fertilidad de $1.14$ tokens por palabra en inglés y de $7.33$ tokens por palabra en griego. ¿Cuántas palabras caben aproximadamente en una ventana de contexto en cada idioma?

<!--en:557b98b6-->
**Respuestas:**

<!--en:a9d9cabd-->
1. **(a) Regla del menor rango:** Se fusiona primero el par `('b', 'c')` (rango 256 < 257) y se obtiene `['a', 'bc']` (`[97, 256]`). El resultado coincide con el del entrenamiento, pues todas las apariciones de `'bc'` ya se habían fusionado antes del primer recuento de `('a', 'b')` como candidato a la segunda fusión. **(b) Regla del par situado más a la izquierda:** Se fusiona por error primero el par `('a', 'b')` y se obtiene `['ab', 'c']`.

<!--en:0ae1eea9-->
2. **Seis fragmentos:** `['I', "'ve", ' got', ' 1234', ' cats', '!']` (se separa la terminación de la contracción, el espacio inicial acompaña a la palabra o secuencia de dígitos que le sigue y el signo de puntuación final queda aparte).

<!--en:92e74664-->
3. **Unas 898 palabras en inglés frente a unas 140 en griego:** Caben $1024 / 1.14 \approx 898$ palabras en inglés, frente a $1024 / 7.33 \approx 140$ en griego. La longitud efectiva del contexto en palabras se reduce en un factor de $6.4\times$.

<!--en:af43e260-->
::: {.slide title="Resumen: comparación de los esquemas de tokenización"}

<!--en:408fcbdb-->
[Puntos clave de la sección]{.kicker}

<!--en:6eb2bee8-->
| Esquema de tokenización | Alfabeto de base | Tamaño del vocabulario $|\mathcal{V}|$ (*Time Machine*) | Longitud de secuencia $T$ | Tratamiento de las entradas fuera del vocabulario (OOV) | Principal compromiso arquitectónico |

<!--en:01233e9d-->
| **Por caracteres** | Caracteres ASCII normalizados o caracteres Unicode | De $27$ (tras la normalización) a $\sim 150\textrm{k}$ (Unicode) | $173{,}428$ | Ninguna entrada OOV en ASCII. Falla con sistemas de escritura Unicode que el vocabulario no cubre | Capa softmax diminuta, pero secuencias $5\times$ más largas con poca información semántica por token |

<!--en:cc6d03f5-->
| **Por palabras** | Palabras distintas tras separar el texto por espacios en blanco | $4{,}579 + \texttt{<unk>}$ (sin límite a medida que crece el corpus) | $32{,}775$ | Todas las palabras ausentes del entrenamiento se representan con `<unk>` | Secuencias cortas, pero una capa softmax enorme, palabras fuera del vocabulario y gran dispersidad de los recuentos entre formas flexionadas |

<!--en:791b42e3-->
| **Bytes UTF-8 sin procesar** | Bytes individuales `0..255` | $256$ (fijo y universal) | $178{,}979$ | **Cero entradas OOV** para cualquier cadena en cualquier idioma | Cobertura universal, pero secuencias $5.5\times$ más largas (un factor adicional de $2\text{--}4\times$ para caracteres no ASCII) |

<!--en:4b1d8442-->
::: {.slide title="Resumen: comparación de los esquemas de tokenización (cont.)"}

<!--en:408fcbdb-2-->
[Puntos clave de la sección]{.kicker}

<!--en:6eb2bee8-2-->
| Esquema de tokenización | Alfabeto de base | Tamaño del vocabulario $|\mathcal{V}|$ (*Time Machine*) | Longitud de secuencia $T$ | Tratamiento de las entradas fuera del vocabulario (OOV) | Principal compromiso arquitectónico |

<!--en:fcd4993c-->
| **BPE sin restricciones** | Bytes UTF-8 + fusión voraz de pares | Se elige como hiperparámetro (p. ej., $1{,}024$) | $\sim 62{,}000$ | **Cero entradas OOV** (recurso a los bytes individuales para raíces morfológicas nuevas) | El exceso de fusiones que cruzan espacios (`'of the '`) dispersa los recuentos de cada palabra entre varios tokens |

<!--en:913d123b-->
| **BPE con pretokenización (GPT-2 / Llama 3)** | Fragmentos delimitados por una expresión regular + BPE por bytes + tokens especiales con identificadores por encima del intervalo de la BPE | $1{,}024 + 3$ (en este ejemplo) o $50\textrm{k}\text{--}200\textrm{k}$ (en producción) | $65{,}741$ ($2.72$ B/tok) | **Cero entradas OOV** + protección frente a la inyección de tokens especiales mediante prompts | Estándar de la industria que equilibra la compresión de las secuencias, el costo de la capa softmax y la cobertura de un vocabulario abierto |
