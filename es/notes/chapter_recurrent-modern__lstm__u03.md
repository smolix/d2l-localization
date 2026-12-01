# Notes on chapter_recurrent-modern/lstm.md#u03 (codex gpt-6.2-astra (low))

- 293efa7e: El aviso sobre «output gates» en el borrador era un falso positivo. En «las puertas de entrada, olvido y salida», el sustantivo «puertas» se sobreentiende en los últimos dos miembros. La versión corregida escribe «puerta de salida» de forma explícita.
- 293efa7e: En «100% recall», el experimento mide la fracción de símbolos iniciales recuperados correctamente. «Recuperar el símbolo en el $100\%$ de los casos» expresa esa exactitud y evita confundirla con la métrica de exhaustividad.
- 36eb5965: La primera desigualdad estricta se aplica a los pasos posteriores al inicial. En el paso inicial, tanto el valor absoluto de cada elemento como el índice valen cero. La segunda cota conserva el alcance indicado en el original.
- f4fc336c: El original pide literalmente comparar una norma con un gradiente. La pregunta sobre las dos curvas indica que, para la misma secuencia de prueba, se comparan las normas de ambos gradientes para cada valor de k.
- 36eb5965: El orden de los dos primeros fragmentos matemáticos cambia al nombrar primero la función y luego el valor que acota.
