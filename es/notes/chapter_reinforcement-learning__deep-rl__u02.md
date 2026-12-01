# Notes on chapter_reinforcement-learning/deep-rl.md#u02 (codex gpt-6.2-astra (low))

- 676b92e7, 87ab5d6d, 640c5393, 8eedb550, 25522586, 2fec61b0 y f8c4990f: Las decisiones de página daban «par de fuerzas» y «par de torsión» para la misma entrada de control. Se unifica el término como «par de torsión» en el texto y las diapositivas.
- 4e34fe16: El signo de la pérdida se determina por la correlación entre los pesos y los logaritmos de las probabilidades del lote. La frase inglesa sobre las acciones de peso positivo es una interpretación informal de esa relación.
- 9b1bb91c: Omitir el factor de descuento temporal iguala el factor temporal explícito, aunque las ventajas de los pasos sigan dando pesos distintos.
- 431f790d y 80f5616d: El gradiente de la pérdida lleva el signo opuesto al estimador que sigue el paso de política. El descenso sobre esa pérdida da la dirección de actualización descrita en 71085d95. La media cero y la varianza unitaria de los pesos no bastan para deducir que la pérdida se mantenga cerca de −0.05. Se conserva el resultado observado.
- a6314f54 y 84a7ab02: El código comprueba el logaritmo de la densidad gaussiana. Se conserva esa precisión en ambos bloques.
- c867eb8e: «1,600», «5,000» y «11,000» aparecen como «1600», «5000» y «11 000» según la agrupación española. Una alerta de cifras por esas formas sería un falso positivo.
- 87ab5d6d y 640c5393: Una alerta que exigiera «retorno» para el verbo inglés «return» sería un falso positivo. En estos pasajes significa «volver» y «devolver», respectivamente.
- 69cecd9b, 640c5393, a6314f54 y 84a7ab02: Una alerta que exigiera «puntuación» para el score sería un falso positivo. En estos pasajes designa la derivada de una logprobabilidad o logdensidad. En «scores the unclipped sample», el verbo designa la evaluación de la logdensidad.
- 6f749ca1: Una alerta que exigiera «término constante» del modelo afín o «desplazamiento» espacial para «offset» sería un falso positivo. Aquí es la constante que se suma a la función.
- 9093c6c4: El producto de derivadas se obtiene por la regla de la cadena. La formulación inglesa dice literalmente que se deriva el propio producto.
f8c4990f. La inicialización con media cero reduce el riesgo de saturación sistemática en un mismo extremo. Una muestra gaussiana individual todavía puede exceder los límites.
En los títulos de contexto de mdp.md siguen pendientes «Comprobación de la normalización del núcleo de transición y de la dispersión de las recompensas» y «Tarea del verificador: puntuación de la política de referencia frente al máximo».
En los títulos de contexto de baselines.md queda pendiente «Resumen: reducción de varianza en la estimación del gradiente de política». Los recuentos de cinco y seis coinciden con sus respectivos títulos ingleses. Las tablas y los protocolos necesarios para comprobarlos quedan fuera del material suministrado.
