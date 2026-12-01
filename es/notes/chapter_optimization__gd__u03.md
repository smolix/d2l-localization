# Notes on chapter_optimization/gd.md#u03 (codex gpt-6.2-astra (low))

- ec32a070: La desigualdad estricta del original caracteriza la convergencia desde cualquier punto inicial para una tasa positiva. En el umbral, la componente de mayor curvatura puede oscilar con magnitud constante. La tolerancia de optimización se expresa como «error relativo», igual que en 74069387.
- c83dc797: Para obtener un recuento de mínimos distintos al combinar permutaciones y cambios de signo hacen falta hipótesis adicionales. Dos vectores de pesos de entrada distintos pueden ser opuestos y dar lugar a coincidencias.
- 6a1d80b4: La simetría y la independencia bastan para la igualdad de probabilidades del primer apartado. Aplicar la ley del semicírculo requiere además hipótesis sobre las varianzas y las colas de las distribuciones.
- aa3677ed: La cota se refiere al mínimo del cuadrado de la norma del gradiente durante los primeros $T$ pasos. En general, la fórmula por sí sola no acota ese valor en el último punto de la trayectoria.
- bf70c3dc: El costo $O(d)$ corresponde a la aproximación diagonal de esta diapositiva. El número de condición efectivo es el de la hessiana transformada y la reducción se mide respecto al número de condición de la hessiana original.
- e48c33c7, babefb6b: El valor 0.2 es el límite superior de las tasas que garantizan la convergencia. En el umbral, la componente de mayor curvatura puede oscilar sin disminuir.
- ace98ed6: Lo que alterna de signo es la componente de la trayectoria en la dirección propia de mayor curvatura. En el umbral conserva su magnitud y solo diverge por encima de él.
- 74069387: Falso positivo del glosario para «accuracy → exactitud». Aquí $\epsilon$ es el umbral del error relativo respecto al error inicial. La entrada «exactitud» corresponde a la proporción de predicciones correctas.
- 7fa69be4: El descenso es estricto en puntos no críticos, como precisa el texto principal. En un punto con gradiente nulo, el paso no cambia la función objetivo.
- cecab97c, 8248b32e: Los 47 pasos corresponden al descenso de gradiente sin precondicionamiento con su tamaño de paso constante óptimo. La tasa 0.5 corresponde a la comparación con precondicionamiento diagonal.
- 8fdf881b: La flecha de la fórmula indica convergencia al umbral. El resumen en prosa y la respuesta del repaso describen una agudeza que se mantiene cerca del umbral. Conviene alinear la fórmula inglesa con la afirmación que se quiere hacer.
