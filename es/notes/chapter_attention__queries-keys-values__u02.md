# Notes on chapter_attention/queries-keys-values.md#u02 (codex gpt-6.2-astra (low))

- 940d33e8, c68ac9ce: Las decisiones de la página registran «regresión por núcleo» y «regresión por núcleos» para el mismo método. Se conserva la forma plural de la entrada posterior en ambos bloques.
- 940d33e8: Con las puntuaciones de referencia de esta página, la temperatura de softmax es σ². El ancho de banda σ determina esa temperatura.
- f2c95b23: El núcleo gaussiano asigna peso positivo a todas las claves en aritmética exacta. La banda indica que el peso se concentra en dos o tres claves cercanas.
- 703af4ae: El subdesbordamiento se produce al calcular la exponencial. El exponente se puede representar.
- 79b7426d: La condición sobre el espacio nulo anula la contribución directa del valor tras la proyección. El token aún puede influir en los pesos de atención a través de su clave.
- 55652c32: La fórmula expresa el cuadrado de la distancia euclidiana. La traducción nombra la magnitud que se calcula.
- 6324fae3: La función softmax se satura y su matriz jacobiana tiende a cero. El original atribuye la saturación a la matriz.
- 269b9cdf, 60f4a429: Una coincidencia del verificador con la acepción de «return» como «retorno» sería espuria. «Returns» describe el resultado de una consulta o una función y se traduce como «devuelve».
- d3a79b80, 97515ffb: Una coincidencia con «edge» como «borde» de una imagen o «arista» de un grafo sería espuria. Aquí se habla de los extremos del intervalo.
- f2c95b23: Una coincidencia con «ridge» como nombre de un método de regresión sería espuria. Aquí describe una banda estrecha de pesos en el mapa de calor.
- 60f4a429. La comparación del último apartado presupone ruido de desviación estándar unitaria si se espera igualdad numérica. Con la varianza general del primer apartado, la desviación estándar del estimador lleva además un factor igual a la desviación estándar del ruido.
- 9657b2e1. La tercera pregunta supone que una única clave concentra el peso en el límite. Es un caso distinto del de la segunda pregunta, en la que dos claves empatan y cada una conserva la mitad del peso.
