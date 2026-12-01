# Notes on chapter_linear-classification/softmax-regression.md#u03 (codex gpt-6.2-astra (medium))

- 3462b89d: La fórmula expresa la pérdida en nats. La cota superior del error cero-uno corresponde a la pérdida en bits. En el límite de temperatura cero, la elección es determinista si el logit máximo es único. El ejercicio d05ef142 contempla también el empate.
- 737c4e99: Se precisa «en general» porque en el caso binario las probabilidades del modelo probit se pueden expresar mediante la función de distribución normal estándar.
- 690f32bf: La actualización de la plantilla de la clase verdadera es paralela al vector del ejemplo. La fórmula indica la dirección del desplazamiento, pero no garantiza que disminuya la distancia euclidiana entre la plantilla y el ejemplo.
- 48caf8af: La fórmula solo penaliza los pesos. Si falta una clase en los datos de entrenamiento, su sesgo puede tender a menos infinito y la pérdida puede carecer de minimizador finito. El ejercicio 16f1b8ea penaliza tanto los pesos como los sesgos.
- 2ab1d826: Falso positivo de «flattens». Aquí la distribución se aproxima a la uniforme al aumentar la temperatura. «Aplanar» en el glosario designa un cambio de forma de un array.
- f8c9cf28: Se mantiene «invariancia ante desplazamientos», la decisión más reciente de la página para esta propiedad.
- bd9181db: Falso positivo de «cross-entropy loss». En «pérdida media de entropía cruzada», «media» modifica a «pérdida» e interrumpe la coincidencia literal con el glosario.
- 19bc6c25: La fórmula protegida del original requiere corrección editorial. El cociente 6000 / 0.693 es aproximadamente 8658.01. Con el logaritmo natural de 2 sin redondear se obtiene aproximadamente 8656.17, cuya parte entera es 8656.
- 7550af2d: La fórmula compara dos clases cualesquiera. La entrada «logaritmo de las posibilidades (log-odds)» corresponde al caso en que el denominador es la probabilidad del suceso complementario. «Caso» traduce «limit» porque la equivalencia es exacta para dos clases.
- 65d6bb54: La cota superior del error cero-uno requiere expresar la pérdida en bits. La fórmula con logaritmos naturales y la cota inferior de la pérdida por error están en nats.
- 299a326f: El gradiente respecto a los logits no tiende a cero ante errores de alta confianza, pero su magnitud puede variar. El gradiente respecto a los pesos depende también de la entrada.
- 76b48bf1: Falso positivo de «predictions». «Sin cambiar la clase predicha» conserva el sentido de «without changing class predictions». El plural en «las clases con logit máximo» incluye los empates del ejercicio d05ef142.
- e01156b6: En la clasificación multiclase, el hiperplano de igualdad entre dos logits solo forma parte de la frontera donde ambos alcanzan la puntuación máxima. Esta precisión concuerda con las regiones poliédricas descritas en 3462b89d.
- 6dd172eb: La alerta por las cifras 0 y 1 es un falso positivo. «Error cero-uno» es el término fijado para «0–1 error» en todo el capítulo.
