# Notes on chapter_recurrent-neural-networks/language-model.md#u03 (codex gpt-6.2-astra (low))

- 004ac7b6: Si el glosario señala «stream» u «offset», aquí designan una secuencia de identificadores y una posición inicial en el corpus, respectivamente. Las acepciones de flujo de GPU y desplazamiento entre índices espaciales no se aplican.
- ba53549f: Si se señala «gathers», «reúne» es la traducción adecuada. El verbo describe cómo se forma el minilote y no alude a una operación de extracción mediante índices.
- 1025ad20: El original atribuye a ambos modos el acceso al tokenizador y al vocabulario. En el constructor mostrado, la rama de caracteres solo asigna `self.vocab`. La traducción limita el acceso mediante `data.tokenizer` al modo BPE y conserva la consulta común de `len(data.vocab)`.
- c72f1753: Descartar las ventanas del límite evita que el entrenamiento y la validación compartan posiciones del corpus. El constructor entrena el tokenizador con todo `raw_text`, incluido el texto de validación. La traducción limita la afirmación a la fuga por superposición.
- cdd0d6f8: Si se señala «sample», «fila de ejemplo» corresponde a una fila que se inspecciona. El original no afirma que se muestree esa fila por separado.
- 30a1fcba: «Cobertura» designa la fracción de 5-gramas posibles que contiene la tabla. «Consulta» designa una búsqueda en esa tabla. Si se señalan estos términos, las acepciones de intervalo de confianza y atención no se aplican. «Un billón» conserva la cantidad del original, 10^12.
- fcd0f1f2: Si se señala «Rank», «Ordene» expresa la acción de ordenar los modelos por perplejidad. La acepción de rango matricial no se aplica.
- 1e5fc863, 79f73761: Si el control numérico señala «3rd», «tercera edición» conserva el ordinal y sigue la convención de escribirlo con letras.
- ab398937: «66 000» y «10 000» conservan las cantidades del original con la agrupación española. Si el glosario señala «build», «construye» describe la formación de una fila. La acepción de versión compilada no se aplica.
- 8242db42: Si se señala «Split», «Divida» traduce la instrucción de agrupar las posiciones. «Partición» corresponde al sustantivo que designa un subconjunto de datos.
- e5e99b0c: Para obtener `Y` se desplaza cada fila de `X` y se añade el identificador siguiente del corpus en la última columna. El original solo menciona el desplazamiento.
- b5401de3: El original anuncia una pregunta sobre la partición en ventanas. La tercera pregunta trata de los recuentos de continuación, que son el tema indicado en la traducción.
- 507a57ec: En la última pregunta cae la probabilidad estimada. El parámetro de suavizado permanece fijo en $\alpha = 1.0$.
- b4347abb: «`"ate ___"`» representa el contexto de una palabra con el hueco para completar el bigrama. El bigrama completo es el que se considera no observado.
154381af y b845d8e2. Los títulos ingleses anuncian la fuga de datos. Ambos títulos españoles nombran los recuentos de continuación, que son el tema de la tercera pregunta y su respuesta.
12388241 y 2924c471. Los bits por byte ofrecen una unidad común para comparar tokenizaciones. El valor medido puede variar con el tokenizador y el modelo.
004ac7b6, ba53549f y 2e8c089b. La superposición se mide por posiciones del corpus. Un mismo identificador de token puede aparecer en posiciones distintas de ambas particiones.
