# Notes on chapter_reinforcement-learning/mdp.md#u04 (codex gpt-6.2-astra (low))

- 225d68f2: Una coincidencia de «returns to» con la entrada de «return» sería espuria. El verbo indica que se retoma la descripción token a token. «View» designa aquí una descripción del problema.
- d96a5d55: «Instance» designa un caso concreto del problema de decisión. La entrada «instance (dataset example)» no se aplica.
- cf6f3336: Se conserva la fórmula del original para el número aproximado de barridos. En el caso $\gamma' = 0$, incluido en el experimento, el logaritmo no está definido y basta un barrido para obtener los valores óptimos. «Schedule» se refiere aquí al número de barridos previsto para cada descuento. Las entradas para Optax y dilataciones no se aplican.
- 9473de5a: Se conserva la fórmula protegida. La igualdad escrita entre $1/16$ y $0.062$ no es exacta. El valor $0.062$ es la puntuación de referencia que imprime el código con tres decimales.
- 2b48a34a: Las diferencias finitas estiman la velocidad. La afirmación de que dos fotogramas restablecen la propiedad de Markov corresponde al modelo simplificado de Pong que presupone la diapositiva.
- c5a222f8: «Key Takeaways» es el rótulo que el léxico fija como «Ideas clave». La entrada «key» de atención no se aplica.
- 80707c61: La conservación de la política óptima se deduce de la cancelación telescópica en el retorno descontado completo, con el potencial terminal fijado en cero. La mención de los ciclos en el original abrevia ese argumento.
- 322cd6d2 y 225d68f2. La ausencia de estados repetidos se refiere a cada trayectoria. Dos respuestas distintas pueden compartir prefijos.
- 598dc235. Se repite $s_t$ al explicar la probabilidad de observación para mantener el orden de las expresiones protegidas.
- El título «Verifying Kernel Normalization and Sparse Rewards» aparece entre los títulos del capítulo sin un ancla en esta unidad. La forma editorial correspondiente es «Comprobación de la normalización del núcleo de transición y de la dispersión de las recompensas».
