# Notes on chapter_multilayer-perceptrons/generalization-deep.md#u02 (codex gpt-6.2-astra (medium))

- fcf4a76f, e81d015c: El código reasigna etiquetas al azar y evalúa el grupo mal etiquetado con `labels != y_train`. Una etiqueta reasignada puede coincidir con la original. La traducción distingue las etiquetas reasignadas de las que realmente son erróneas.
- e316326b: Falso positivo del glosario. «La red generaliza» expresa «generalization» e identifica qué indica el salto en la exactitud de validación.
- 6c2fa552: En la definición de la regla de parada, el español antepone las $k$ épocas consecutivas a la comparación con $\theta$ para precisar qué activa la parada.
- f73ebc79: El original pide un mínimo. Si en alguna unidad solo uno de los dos pesos, el vector de entrada o el escalar de salida, es cero, ningún cambio de escala positivo finito alcanza el ínfimo. Por eso se pregunta por el ínfimo y por su consecución.
- 17eab2c6: Falso positivo del glosario. «El tiempo que tarda la red en generalizar» expresa «the delay before generalization».
- 5316a23b: El rótulo inglés menciona solo la inicialización no nula, pero la pregunta compara dos puntos iniciales, uno de ellos en el origen.
- 7244ade2, 343e5323: El 82 % es la exactitud esperada. El número de etiquetas reasignadas que coinciden con la clase verdadera varía al azar.
- 0a9321f8, 6ef97a64: El término matricial procede de la penalización cuadrática. La regresión ridge limita la amplificación del ruido en las direcciones asociadas a valores singulares pequeños.
- bfa7a552: La relación aproximada entre la paciencia de entrenamiento y la regularización ridge que sugiere el resumen corresponde, más precisamente, al número de pasos antes de detener el descenso de gradiente en mínimos cuadrados lineales, como se establece en 12d0dddf.
aecaebc9: La época que activa la parada puede ser posterior a la que obtuvo el mejor resultado de validación. La diapositiva distingue ambas, como el ejercicio 6c2fa552.
