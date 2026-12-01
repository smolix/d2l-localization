# Notes on chapter_transformers/vision-transformer.md#u01 (codex gpt-6.2-astra (low))

- c6fa6769: El borrador ya traducía «Transformer encoder» con el término del glosario, separado por modificadores. La revisión deja contigua la expresión «codificador del Transformer».
- 47ddf104: El borrador intercalaba «entrenable» en «tabla de embeddings». La revisión conserva el sentido y deja contigua la expresión del glosario.
- 6073c5ae: El original afirma que solo se permutan las filas de la matriz de atención y que la fila cero permanece intacta. También se permutan las columnas de los parches. El vector de salida de `<cls>` permanece intacto porque sus pesos de atención y los valores que ponderan se reordenan juntos. Se conserva la corrección del borrador.
- ce0809f3: El aviso de que falta «6» es un falso positivo. «6.5M» se expresa como «6.5 millones», con el mismo valor.
- 724be03b: El aviso de que falta «1» es un falso positivo. «1 learnable vector» se expresa como «un vector entrenable» en español.
- 9df0869b: El intervalo del original incluye el índice cero, reservado al token de clase. La traducción aclara que el orden por filas se aplica a los parches que le siguen.
- 7086b512: El aviso de que falta «6» es un falso positivo. «6.5M» se expresa como «6.5 millones», con el mismo valor.
- 0c453e25: Se conserva «Presupuesto comparable» porque las cifras del original difieren tanto en el número de parámetros como en las operaciones por imagen.
- 5a68eccd: La igualdad del presupuesto de parámetros se entiende a la precisión de $6.5\textrm{M}$. La diapositiva 0c453e25 presenta los recuentos con más cifras y muestra una pequeña diferencia.
- afeed5a0: La cuadruplicación de las operaciones es aproximada. Se cuadruplican los tokens de parche, se mantiene un token de clase y el cálculo de las puntuaciones de atención crece de forma cuadrática con la longitud de la secuencia. Se conservan las cifras del original.
- 135cbdc3: Los recuentos de puntuaciones corresponden a los pares de tokens de parche, según el $m^2$ de la pregunta. Si se incluye el token de clase, la matriz completa del ViT tiene $(m + 1)^2$ puntuaciones por cabeza.
- dcd36d6f: La caída de exactitud se midió con embeddings posicionales aprendidos. Se conserva esa condición explícita para identificar el modelo evaluado.
- 04007229: El original escribe $5\%$. Las exactitudes comparadas son aproximadamente 94 % y 89 %, por lo que la diferencia absoluta se expresa en puntos porcentuales. Se conserva la fórmula.
- 03bd98aa, ce0809f3, 5a68eccd, 8981109a, d367ee5d y 04007229. La comparación usa un número similar de parámetros. Los dos recuentos se redondean a 6.5 millones y la diapositiva 0c453e25 da los valores de 6.46 y 6.45 millones. El cómputo por imagen también es aproximado. El protocolo de entrenamiento es común.
- 47ddf104. La revisión recupera el orden de las dos formas protegidas y precisa que `LayerNorm` se aplica a la secuencia antes de extraer el vector de clasificación.
- fd210403. Para obtener un vector por parche, el eje de canales debe pasar al final antes de aplanar los ejes espaciales. La afirmación del original sobre el kernel fusionado queda pendiente de verificar en la implementación.
- afeed5a0. Al reducir el tamaño del parche, la proyección convolucional pierde parámetros y la tabla de embeddings posicionales gana una fila por cada posición adicional. La reducción indicada corresponde al efecto neto.
- `c6a60229`: El aviso del glosario es un falso positivo. «Decaimiento selectivo de pesos» es la traducción fijada para «selective weight decay». El adjetivo «selectivo» interrumpe la coincidencia literal con «decaimiento de pesos».
