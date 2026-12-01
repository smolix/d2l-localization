# Notes on chapter_recurrent-modern/seq2seq.md#u01 (codex gpt-6.2-astra (low))

- 2f5fea8f, 5eab12a7, 1e283721, 428a8be0, a152926a y 8a96e8a4. Una alerta sobre «decoder» dentro de «encoder--decoder» se resolvería con la entrada del compuesto, «codificador-decodificador».
- 555b3daa, 5e5aaf70 y 9188f53d. «Stem» se refiere a la raíz morfológica. La entrada «etapa inicial» corresponde a la arquitectura de una red.
- 71b3c80a. La inserción de la «s» afecta tanto a los n-gramas candidatos que la contienen como a los n-gramas de referencia que cruzaban el punto de inserción. «Afectados por la s sobrante» abarca ambos efectos.
- 80e94f5f y 614c9d24. «Drawn» y «draws» describen la extracción de letras y la generación de cadenas. La entrada «realización aleatoria» corresponde al sustantivo «draw».
- 8dca99f6 y a4ba1544. Las formas 2048 y 1000 aplican la ortotipografía española para cifras de cuatro dígitos. Las cifras dentro de la matemática de las diapositivas conservan el formato del original.
- 0cca73db. El resultado de 300 pasos corresponde a la tarea sintética de inversión. El original lo enlaza con la introducción histórica de la atención cruzada sin atribuirlo expresamente a un experimento distinto.
- 45b4a084. El experimento mide la exactitud de recuperación del modelo entrenado. La exactitud permite obtener una cota inferior de la información transmitida, como plantea el ejercicio, y el original anuncia una capacidad exacta en bits.
- d5d63c30. El teacher forcing permite preparar los prefijos de referencia de antemano. En el decodificador GRU de esta sección, cada estado sigue dependiendo del anterior. El original debe precisar qué parte del entrenamiento se ejecuta en paralelo.
- ed030305. «Entry» designa una celda de la tabla de resultados, por lo que «dos semillas por celda» es adecuado. La entrada «elemento» corresponde a matrices y tensores.
- 55e06ecb, ab86072d y f9a6bfdb. Los cocientes de bits por número de punto flotante del experimento expresan la carga de información de la entrada. Las exactitudes observadas a esas cargas no establecen por sí solas una cota superior de un bit efectivo por número.
- eaae61c9 y a282c88f. Se conservan el ejemplo inglés y la forma «visits» porque las preguntas dependen del error flexivo y de su posición en la oración.
- 9bd260f2. «Build» funciona como verbo y describe la construcción de estados recurrentes. La entrada «versión compilada» corresponde al sustantivo que designa un producto de compilación.
- 614c9d24. La explicación del desplazamiento reordena `V` respecto de `X` y `d2l.train_steps`.
- 1069d597. La redacción presenta la diferencia de longitud y el reordenamiento no monótono como posibilidades. En la traducción, el reconocimiento del habla y la generación de resúmenes también puede haber ejemplos de igual longitud o con alineación monótona.
- 09099778. «Information bottleneck» designa aquí la limitación del vector que comunica el codificador con el decodificador. La entrada propuesta «cuello de botella de información» corresponde al método que equilibra la compresión con la conservación de información sobre un objetivo.
