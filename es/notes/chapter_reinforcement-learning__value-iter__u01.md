# Notes on chapter_reinforcement-learning/value-iter.md#u01 (codex gpt-6.2-astra (low), 2026-12-01 04:49 UTC)

- b6e924d6: El original atribuye a un deslizamiento la permanencia en la casilla 14. En el ejemplo anterior, el agente permanece allí al seguir la orden «abajo» y chocar con la pared inferior. Los dos deslizamientos lo llevan a otras casillas.
- 8af570d1: El original atribuye toda la actualización al producto matricial. Como muestra el código, el producto calcula la esperanza del valor del estado siguiente. La actualización completa aplica el descuento y suma la recompensa inmediata.
- 2ce38032: El original identifica la expresión completa entre corchetes con un producto matriz-vector. El producto da el valor esperado del estado siguiente para cada par. La traducción explicita el descuento y la suma de la recompensa inmediata.
- d1e1c032: El original agrupa las dos funciones al describir la media sobre las acciones de la política. En el valor de acción, esa media solo abarca las acciones posteriores a la primera, que se fija.
