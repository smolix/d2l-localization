# Notes on chapter_multilayer-perceptrons/mlp.md#u02 (codex gpt-6.2-astra (medium))

- 5bdd0f99: Las bisagras de la fórmula se anulan a la izquierda del primer nudo. Para representar una línea poligonal con pendiente inicial arbitraria hace falta sumar un término afín. La constante del original solo permite un primer tramo horizontal.
- 95678bcc: Falso positivo del glosario. «Uniform accuracy» describe el error de aproximación en todo el compacto. «Exactitud» designa la proporción de predicciones correctas en clasificación.
- 76aa9b96: La iteración consta de $m$ copias de la función tienda. Contar las copias evita la ambigüedad del original sobre el número de operaciones de composición.
- 1a5fba5c: Ambas funciones presentan un mínimo negativo. GELU lo alcanza cerca de $z \approx -0.75$ y SiLU cerca de −1.28.
- 841d5af1: El producto de las derivadas de las sigmoides conserva como máximo una fracción $4^{-K}$ del gradiente. La traducción expresa la cota sobre la fracción que se conserva.
- 901c964b: Con sesgos, la composición de transformaciones afines da una aplicación afín. La pendiente de GELU se aproxima a la unidad en la cola positiva y vale 1/2 en el origen. La traducción precisa ambos puntos.
76aa9b96: El pie usa «tramos lineales», como el párrafo anterior y el ejercicio 14d854db. Se adelanta $m$ a $g$ para identificar las copias que se componen.
