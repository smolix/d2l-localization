# Notes on chapter_reinforcement-learning/imitation.md#u03 (codex gpt-6.2-astra (low))

- 96c9c87f, 90efa0ec: «Every cell it reaches» y «every reachable state» se refieren a los estados en los que el aprendiz elige una acción. La ejecución de DAgger termina al llegar a un estado terminal y no solicita una etiqueta para ese estado.
- 96c9c87f: El original atribuye a Adam una invariancia exacta al multiplicar el gradiente por el recuento de etiquetas. Conviene comprobar la afirmación, porque el término de estabilización del denominador de Adam puede romper esa invariancia. Además, la salida muestra la tasa de éxito redondeada a tres decimales.
- 2def91f0: La diapositiva presenta $0.735$ como resultado de cuatro rondas. El texto principal indica que la mediana después de cuatro rondas oscila entre 0.70 y 0.735 según las diez semillas elegidas. Se conserva la afirmación de la diapositiva para revisión.
- 2ca377af: El aviso de reordenación de fórmulas se debe a que la pregunta en español presenta primero la tasa de éxito $0.660$ y después la ampliación de $3$ a $1{,}000$ episodios. Se conservan las tres fórmulas y sus referentes.
- 4a68f0ae: La pérdida de todas las recompensas restantes es el peor caso. Para obtener el orden cuadrático indicado, el error debe poder ocurrir cuando aún quedan del orden de $T$ pasos y su costo debe ser de ese mismo orden.
- 325b514d: Elegir la acción más probable cambia el error durante el despliegue sin modificar el ajuste del clasificador. La traducción distingue ese efecto del de entrenar durante más pasos.
- ce713421: El original llama «logits» a $\pi^*(\cdot \mid x, y_{<t})$. La fórmula representa la distribución del siguiente token que se obtiene de los logits del maestro.
- 96c9c87f, 8ef07467 y d985e8e8. En el experimento de FrozenLake, «loss» designa la caída de la tasa de éxito atribuible a los desvíos del camino. La prosa general conserva «pérdida» cuando el original habla de la pérdida del método en general.
- 6235286f. La respuesta inglesa dice «adding $1{,}000$ episodes». Se tradujo como ampliación a $1{,}000$ episodios para ajustarla al total que plantea la pregunta.
