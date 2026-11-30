# Notes on chapter_builders-guide/reproducibility-inspection.md#u03 (codex gpt-6.2-astra (medium))

- 36926a5c: El aviso sobre «traces» es un falso positivo. La expresión verbal «traces back to» indica el origen de la aleatoriedad y se traduce aquí por «dependen de».
- 36926a5c: Las decisiones previas recogen «flujo» y «secuencia aleatoria» para «stream» en la generación de números seudoaleatorios. Se conserva «secuencia aleatoria», en consonancia con el resto de la página.
- 8dcf6dd6: El aviso sobre «kernel» es un falso positivo. En una capa `Dense` de TensorFlow, el término designa la matriz de pesos. La entrada «núcleo» corresponde al sentido convolucional.
- 3864c825: El aviso sobre «kernel» es un falso positivo. En la capa lineal de este ejercicio de JAX, el término designa la matriz de pesos. La entrada «núcleo» corresponde al sentido convolucional.
- 3bf3b774: Conviene comprobar qué generador inicializa `seed_worker` en el código de la sección. Para reproducir el ruido descrito en el ejercicio, cada proceso de carga debe inicializar con su propia semilla el generador privado que usa el conjunto de datos. Una llamada a `np.random.seed` solo afecta al generador global de NumPy.
