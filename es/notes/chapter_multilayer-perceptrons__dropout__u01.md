# Notes on chapter_multilayer-perceptrons/dropout.md#u01 (codex gpt-6.2-astra (medium))

- c01ee068, feb83ec5: La propiedad demostrada es que la esperanza de la activación tras aplicar dropout coincide con el valor original de la activación.
- 0d43bfcb: La ecuación del original expresa la pérdida esperada completa. La penalización ridge adaptativa corresponde al último sumando.
- ede111f2: La figura contiene cuatro curvas, dos por condición. Las dos trayectorias que se comparan en el texto corresponden al entrenamiento con dropout y sin él.
- 51962aae: El factor indicado multiplica exactamente el segundo momento. También multiplica la varianza cuando la entrada tiene media cero. Para entradas de media no nula, como pueden ser las salidas de ReLU, la varianza cambia, pero el factor puede ser distinto.
- d367b0d1: Falso positivo de terminología. «Errores aislados de entrenamiento» conserva «error de entrenamiento» en plural con el adjetivo «aislados» intercalado.
- a4dc89de: La equivalencia con una penalización ridge requiere que las componentes del ruido tengan covarianzas cruzadas nulas y la misma varianza. La diapositiva recupera la hipótesis de independencia que figura en 45a6bf3d.
- 3a4d2ed7, f5039e95: El desajuste se da entre la varianza estimada por BatchNorm durante el entrenamiento con dropout y la varianza de sus entradas durante la inferencia.
- e6075348: La expresión del original representa el cuadrado del peso. La traducción lo hace explícito.
- 86fe8cc3, 9cfc761a: Según el código, el umbral se aplica a los números aleatorios para decidir qué elementos de la entrada se conservan.
- 0bb787ad: «2-layer MLP» se refiere a las 2 capas ocultas de 256 unidades cada una. La capa de salida no interviene en el recuento de máscaras.
- 69ef322e: El original usa la misma letra para la probabilidad de dropout y para el número de parámetros en el cociente. Se conserva la notación y se aclara en palabras qué mide el cociente.
- 31170022: El rótulo inglés habla de coadaptación por pares, pero la pregunta y la respuesta calculan la probabilidad de conservar tres unidades a la vez. «Probabilidad de activación conjunta» refleja ese cálculo.
- de046b62: El original presenta 20 pasadas de Monte Carlo como umbral. Es el valor usado en el ejercicio. Promediar las predicciones reduce su variabilidad, pero ese número de pasadas no garantiza recuperar la exactitud de la red completa.
- 3a4d2ed7: La prima identifica la activación después del dropout. Su segundo momento ya incluye el factor de cambio de escala.
- b7ce1573, 31170022: La probabilidad solicitada depende solo de la máscara. Una unidad que la máscara conserva puede tener una activación ReLU igual a cero.
