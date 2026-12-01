# Notes on chapter_convolutional-modern/efficient-convnets.md#u02 (codex gpt-6.2-astra (medium))

a63a231f y 76e6755d: El original llama lineales a las ramas durante la inferencia. Con estadísticas fijas, la normalización por lotes puede introducir un término constante. Por eso se describen como aplicaciones afines.
2359a2f7 y eefd35e9: El original divide «standard deviation 2)» entre dos bloques y clasifica el segundo como elemento de lista. Se conserva la alineación. La continuación «de 2)» completa la desviación estándar y evita que Markdown convierta el 2 en un número de lista.
eefd35e9 y b18025f2: El código compara la salida del bloque con la de `F.relu(fused(X))`. La convolución fusionada reproduce la suma anterior a ReLU, por lo que la comparación de salidas conserva ReLU.
24eda2a4: La identidad algebraica es exacta. La comprobación en `float32` admite el error de redondeo que se cuantifica en b18025f2.
db01073f: El código suma por separado los núcleos y los sesgos de las tres ramas. La traducción explicita ambas sumas.
c3c0d55f: El original llama «running variance» a la suma de la varianza y el término de estabilidad. El valor 0.25 corresponde a esa suma, tal como se usa en 730748a7.
- bed3fb4c y 968327b3: El 0.028 % compara las MAC de las dos capas del MLP con las de la convolución densa. El recuento de la puerta omite el global average pooling y la multiplicación final por canal.
- 2359a2f7 y eefd35e9: La preposición «de» queda al final del primer bloque. La oración reconstruida dice «desviación estándar de 2)» y conserva el comienzo del segundo bloque.
