# Notes on chapter_reinforcement-learning/baselines.md#u02 (codex gpt-6.2-astra (low))

- 4cbf63b6: El texto indica dieciséis episodios por actualización. La llamada mostrada pasa `3` como cuarto argumento posicional. Conviene comprobar cómo se interpreta ese argumento en `d2l.train_reinforce_tabular`.
- 81cb41df: Falso positivo del comprobador para «Variance → varianza». El título inglés dice «Variance Scaling», pero la fórmula divide por la desviación estándar. El título español nombra el divisor efectivo.
- cdc80d56: La cota del doble supone que se desprecia la constante que evita la división por cero. Con la constante incluida y la desviación estándar en su máximo, el factor queda ligeramente por debajo de dos.
- 6c517835: La afirmación sobre cualquier tamaño del lote presupone al menos dos trayectorias, ya que con una sola no existe la media de las demás.
- 617dbd61: El resultado corresponde a los valores probados. El texto menciona diez semillas, pero el fragmento de código mostrado ejecuta una sola. Se conserva el recuento del original.
- 8c5d4127: El factor $(n-1)/n$ corresponde al centrado de retornos por trayectoria. La traducción explicita ese alcance porque la fórmula anterior usa pesos por paso.
- 722de56f: La cota de la desviación estándar solo garantiza un factor de al menos dos al dividir por ella. El factor cercano a tres es el observado en el experimento.
- ad635d2f: El original agrupa la media y la dispersión bajo «baseline». En la fórmula de GRPO, se resta la media como nivel de referencia y se divide por la desviación estándar para ajustar la escala.
- d1035abb: El máximo de $0.500$ corresponde a la tarea del verificador. Los pesos favorecen las respuestas correctas y penalizan las incorrectas cuando el grupo contiene respuestas de ambos tipos.
- fe4b6958. El original llama «tercera opción» a la división por el total de pasos, aunque el párrafo anterior la presenta en segundo lugar. La traducción identifica los divisores por su nombre.
- cdc80d56. La correlación del factor de escala con el lote puede cambiar la dirección de la actualización esperada. Para afirmar un cambio de dirección en todos los casos harían falta condiciones adicionales.
