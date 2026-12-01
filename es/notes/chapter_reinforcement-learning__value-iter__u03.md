# Notes on chapter_reinforcement-learning/value-iter.md#u03 (codex gpt-6.2-astra (low))

- 3de83b04, 9f69dd47: La proposición y la demostración dan por supuesto el régimen con descuento de la sección. La convergencia al punto fijo único se justifica por la contracción cuando $\gamma < 1$.
- 67311b3f: «A policy depends only on which action value is largest» se refiere a la política voraz. Se explicita ese alcance. «10 496» conserva el valor de «10,496» con la agrupación española. Una alerta por esa diferencia de formato sería un falso positivo.
- 9f69dd47. Se explicita el paso implícito en la demostración inglesa. Si el primer término y el límite de la sucesión no decreciente coinciden, todos sus términos son iguales. Así se justifica la igualdad en la primera actualización y se completa la conclusión de optimalidad para ambas políticas.
