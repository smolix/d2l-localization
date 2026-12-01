# Notes on chapter_optimization/lr-scheduler.md#u02 (codex gpt-6.2-astra (low))

- 8b0d4a42, d22546de, a21ee9d1, 96185357 y 5d43ef22: Se conserva «calentamiento, meseta y decaimiento», la elección más reciente de la página, frente a la variante «calentamiento, fase estable y decaimiento» de la introducción.
- 96185357 y cc099a97: Se conserva «presupuesto de recorrido», la elección más reciente de la página. En secciones anteriores también figura «presupuesto de desplazamiento».
- 925a34f3: «Target» en «target horizon» califica el horizonte previsto. Una alerta que exija «valor objetivo» sería un falso positivo del sentido de aprendizaje supervisado. El identificador `schedule` se conserva literalmente y no designa una función de Optax.
- ae937b7c y 848cff4a: El total de 2250 pasos supone dejar de entrenar la meseta en el paso 1500 y sumar tres ramas de 250 pasos. El código prolonga la meseta hasta el paso 2000 para comparar las pérdidas y ejecuta además el entrenamiento independiente.
- e4d528b8: «Integrate» se interpreta como aproximar la suma mediante una integral, de acuerdo con la derivación asintótica.
- e52cc944: Al sumar desde el paso 0 hasta T−1, ambos presupuestos discretos coinciden y valen η₀(T+1)/2. La expresión del original, que se conserva, corresponde al área continua.
- 94c739e9 y c4cfe229: Los 300 pasos de enfriamiento de cada rama WSD están incluidos en el horizonte correspondiente. El cálculo de los entrenamientos cosenoidales usa esos mismos horizontes y no añade un tramo lineal al final.
- c4cfe229: «Cost» funciona como verbo y expresa cuántos pasos requiere cada opción. Una alerta por la ausencia de «costo» sería un falso positivo.
- 5d43ef22: «Supports» expresa que se pueden iniciar ramas en cualquier punto de la meseta. Una alerta que exija «soporte» sería un falso positivo del sentido matemático.
- 925a34f3, 3a6abe98 y 5d43ef22. La diapositiva de implementación incluye el contador de pasos en el estado que se clona. El párrafo y la tabla del original enumeran los pesos y los momentos. Conviene explicitar el contador en ambos idiomas si esas enumeraciones han de servir como instrucciones de implementación.
