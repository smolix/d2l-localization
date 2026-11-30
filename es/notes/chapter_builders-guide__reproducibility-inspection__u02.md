# Notes on chapter_builders-guide/reproducibility-inspection.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- 2686433e: El aviso numérico es un falso positivo. «40 000» conserva el valor de «40,000» con la agrupación de miles de la edición española.
- f37062da: El aviso por la cifra «8» es un falso positivo. «8000 millones» conserva la cantidad expresada por «8 billion».
- 41b09298: «Puede ocurrir» precisa el alcance de la desigualdad. Para que falle la asociatividad basta con que las dos agrupaciones difieran para algunos operandos.
- 45516778: El original invierte la relación entre `__call__` y los puntos de extensión. Es `__call__` quien invoca las funciones registradas.
- 8f638193: La predicción de 3.5 cae dentro del intervalo de mediciones. «Concordancia» recoge el resultado experimental sin atribuirle la coincidencia exacta que afirma el rótulo inglés.
- 5e0d0375: Se explicita que se suman las matrices jacobianas de la rama residual y de la conexión de salto.
- b49f938b: La pregunta bcceb214 dice «supere» y la fórmula usa una desigualdad no estricta. Se conserva la fórmula del original. Ambas condiciones dan el mismo mínimo entero de 23 bloques.
- ac6ecb24: En PyTorch, guardar una salida sin desvincularla conserva el tensor y las referencias al grafo mientras la lista los retenga. La pasada hacia atrás ordinaria puede liberar los tensores intermedios guardados para calcular derivadas, por lo que el original exagera al afirmar que todas las activaciones intermedias se conservan para siempre.
