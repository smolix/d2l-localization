# Notes on chapter_reinforcement-learning/qlearning.md#u04 (codex gpt-6.2-astra (low))

- 82cde62d: «Eight observed returns» cuenta un retorno desde el inicio de cada episodio. Si se cuenta un retorno desde cada visita a un estado no terminal, hay nueve, porque el primer episodio visita tanto $x$ como $y$. Se conserva el recuento del original.
- 82cde62d: «Replays the batch» significa que TD(0) vuelve a procesar el lote. Una coincidencia con la acepción de reejecución de trabajo capturado en GPU sería un falso positivo.
- 61ee3bbd: «Build» pide construir un MDP. Una coincidencia con cualquiera de las acepciones de «compilación» sería un falso positivo.
- ab077ea7: «Shape of the curves» alude al perfil de las curvas del gráfico. Una comprobación de la acepción de `shape` para arrays o tensores sería un falso positivo.
- 631dde7a: La recompensa inmediata de *izquierda* es cero. La media negativa corresponde a la recompensa de cada acción en el estado sucesor, como explicita la traducción. «Heads» se refiere a la cara de la moneda. Una coincidencia con «cabezal» sería un falso positivo.
- 1eaf2b87: Los valores negativos son recompensas por paso. La caída da $-100$ en ese paso y sustituye la recompensa habitual de $-1$. «Bottom edge» designa el borde inferior de la cuadrícula. Una coincidencia con «arista» en el sentido de teoría de grafos sería un falso positivo. La última pregunta del apartado (b) explicita que las dos respuestas comparan la longitud del camino y la recompensa acumulada durante el entrenamiento.
- ab077ea7, apartado (c). «Varía como» conserva la dependencia asintótica. Para $c > 1$, el exponente es negativo y el peso decrece con $k$.
- 0467eb2c. «Ground truth» se traduce como «referencia exacta» porque `Q_star` contiene los valores óptimos calculados que sirven para medir el error.
- 1eaf2b87, apartado (c). Para el editor, la pauta con que $\epsilon$ tiende a cero afecta a la exploración. Una afirmación general sobre los valores límite requiere precisar las condiciones de visita y de actualización.
