# Notes on chapter_reinforcement-learning/exploration.md#u01 (codex gpt-6.2-astra (low))

- e0386834: Los valores $2000\,\Delta_a$ aproximan el arrepentimiento. Las tiradas aleatorias anteriores al primer éxito también contribuyen y pueden alterar el resultado de una ejecución.
- 5f9e3b6d: La resta da 0.413. El original escribe una igualdad con el valor redondeado a 0.41. Se conserva la fórmula protegida.
- bd4bcfd1: «Casi treinta veces» se refiere al umbral del coeficiente cuando $c$ se aproxima a 5. El factor aumenta para valores mayores de $c$. La pauta sigue asignando probabilidad positiva a explorar, por lo que el texto describe el descenso de esa probabilidad.
- 7543c642: La equiprobabilidad corresponde al componente de exploración uniforme. La regla completa asigna una probabilidad adicional a las acciones de mayor valor estimado.
- 4b88bd16: El ejemplo de la diapositiva se introduce con valores estimados de acción $\hat{Q}$, pero este punto usa la notación de medias empíricas del bandido. Se conserva la fórmula del original.
- 9d8e4c4f: El 18.5 % corresponde al brazo que da la primera recompensa positiva. La primera tirada elige cada brazo con probabilidad 1/10.
- 82da6b08: El original dice «logarithmic decay». La tasa de exploración decrece como $1/t$ y su costo acumulado crece de forma logarítmica. El rótulo compara el crecimiento acumulado en ambos casos.
- 2293d588: El aviso del borrador correspondía al desplazamiento de $2{,}000$ al inicio de la frase. La edición conserva los tres fragmentos matemáticos en el orden del original.
- aeb130de: El ajuste en función de la brecha mínima corresponde a la garantía general. El valor de 20 se eligió para este ejemplo y queda fuera de esa garantía.
- 332329d4: La cota de Hoeffding se aplica directamente para un recuento fijo, como aclara el cuerpo de la página. El recuento adaptativo de UCB requiere el argumento adicional del ejercicio.
- 5a3f919e y f157df7e: Los brazos subóptimos se eligen con menor frecuencia. Cuando dejan de elegirse, la bonificación vuelve a crecer y pueden volver a probarse, como indica el panel (a).
- a4b29c7a, 2293d588 y aeb130de. La pauta con $20/t$ en la prosa y la pauta con $20/(t+1)$ en la diapositiva coinciden si la primera numera las rondas desde uno y la segunda desde cero. En aeb130de, la expresión sin mínimo describe el tramo decreciente. Conviene confirmar la indexación del código y explicitar el tramo en el original.
