# Notes on chapter_convolutional-neural-networks/channels.md#u01 (codex gpt-6.2-astra (medium))

- 117785bc, 4acec263: Para un núcleo de tamaño fijo, el número de pesos es proporcional al producto de los números de canales de entrada y salida. El número de MAC también lo es si se mantiene el área de salida. Al duplicar ambos números de canales, los pesos se cuadruplican y los sesgos solo se duplican. La memoria de activaciones por ejemplo depende del área de salida y del número de canales de salida.
- acfd3e45, d23a6827: «Scalar products» cuenta las multiplicaciones de un valor de entrada por un peso. «Productos de escalares» distingue cada multiplicación del producto escalar completo.
- 2c0b4ddd, 560c5457, cdce3af1: El identificador de la rebanada, del núcleo o de la matriz precede a sus dimensiones según la convención española de nombre y tamaño.
- 18b53dd9: «Kernel matrix» designa los pesos de la convolución organizados en una matriz. La entrada «matriz de núcleo» del glosario corresponde a evaluaciones de una función núcleo entre pares de entradas.
- 3bc0704b: «Return to» retoma el ejemplo anterior y se traduce por «Volvamos a». Las acepciones técnicas de «return» corresponden a otros contextos.
- 83ff5562, 7ff32900: Las decisiones de la página daban dos traducciones para la misma operación. Se unificaron como «convolución separable por canales». «Convolución por canal» designa la etapa de filtrado espacial.
- 83bd0b3f: El desplazamiento píxel por píxel presupone stride 1, con las salvedades habituales en los bordes. El número de canales no determina esta propiedad.
- cafb904b: La forma de tres ejes corresponde a la entrada completa. La redacción inglesa parece atribuírsela a cada canal.
- 0e97af97: Los valores exactos +1 y −1 corresponden al rojo y al verde puros de intensidad unitaria. En general, la salida es la diferencia entre los dos canales.
- eca5f817, 93b55dbe: Se añadió el delimitador matemático de cierre que falta en el original antes de cerrar la negrita. Los recuentos de memoria incluyen los sesgos, de ahí «parámetros».
- f6ba3d9c: Sin ReLU, las tres capas equivalen a una convolución de 3×3. Para cada desplazamiento espacial, la matriz entre canales tiene rango como máximo 64. El original atribuye rango exactamente 64 a una sola matriz.
- 020b07fd, 2bc32333: Se explicitó en la pregunta la condición que usa la respuesta. El factor cuatro exige que se dupliquen las dos dimensiones de salida, algo que depende del núcleo, el relleno y el stride.
- fab47780: La fórmula representa la transformación lineal por píxel. El texto principal añade una activación para obtener el MLP no lineal. El ahorro de 8.5× corresponde al cuello de botella del ejemplo.
- eca5f817: En el original falta el signo `$` de cierre después de `\textrm{ MB/image}`. Se conserva el marcado original. Conviene corregir el delimitador en ambas versiones.
- 93b55dbe: En el original falta el signo `$` de cierre después de `\textrm{ MB}`. Se conserva el marcado original. Conviene corregir el delimitador en ambas versiones.
- df7b8e0b: El nombre `corr2d` precede a la referencia a la sección donde se definió la función.
- aba6d6f4: La igualdad de luminancia oculta el borde en escala de grises. Un filtro espacial aplicado a un canal de color sí puede detectarlo.
- eca5f817, 93b55dbe: Tanto el inglés como el español suministrados carecen del `$` de cierre en la cantidad de memoria en negrita. La nota existente que da por corregidos los delimitadores contradice el texto. La corrección sigue pendiente en ambas versiones.
