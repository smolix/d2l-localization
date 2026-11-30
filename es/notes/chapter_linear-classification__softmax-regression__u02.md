# Notes on chapter_linear-classification/softmax-regression.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:28 UTC)

- 57d1ba10, 416e2b45, e0363296, 9da05788: «Gallina» coincide con la etiqueta que presenta la clase 2 en el texto y en la diapositiva de codificación one-hot. Conviene unificar las apariciones de «pollo» en la unidad anterior.
- 416e2b45: El original deriva respecto al parámetro natural. La condición de enlace canónico corresponde a la derivada respecto al predictor lineal. La matriz de covarianza se refiere al vector one-hot de la clase extraída, como indica el ejercicio citado.
- 4897186e: El aviso sobre «prediction» es un falso positivo. «El clasificador […] acierta» expresa «makes […] a correct prediction».
- 10acf908: El aviso sobre «classification» es un falso positivo. «El clasificador ya acierta» expresa que la decisión de clasificación ya es correcta.
- 26c6de6a: El límite one-hot presupone un máximo único. Si varios logits comparten el máximo, la masa se reparte por igual entre esas clases, como indica el ejercicio sobre la temperatura. El aviso sobre «flattens» es un falso positivo. Aquí describe la aproximación a una distribución uniforme. La acepción del glosario corresponde al cambio de forma de un tensor.
- 40a5e5f4: La instrucción de dividir cada fila se refiere a sus valores después de calcular las exponenciales, como muestra la definición de la función softmax.
- e0363296: El aviso sobre «trace» es un falso positivo. «Concrete trace» introduce un cálculo numérico paso a paso. «Traza» designa la suma de los elementos de la diagonal de una matriz.
- 430d20bf: La fórmula usa el índice genérico k y el límite se refiere a la clase verdadera y. Las derivadas que tienden a cero son las de la probabilidad de esa clase respecto a los logits.
- 7c84373d: La derivada respecto a un solo logit da una componente del vector de residuos. El gradiente completo reúne todas las componentes.
- 9da05788: El aumento del logit de la clase verdadera ocurre al dar un paso en la dirección opuesta al gradiente.
