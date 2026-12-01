# Notes on chapter_reinforcement-learning/optimal-control.md#u02 (codex gpt-6.2-astra (low))

5ba48bcf, e0b29754, 8da34ba4: «Underactuated» y «underactuation» se refieren aquí al límite del par. El péndulo tiene un actuador para su único grado de libertad. La traducción describe la limitación que establece la desigualdad.
4ad09bd2: Se conserva el intervalo angular del original. La función `wrap` del ejemplo devuelve un intervalo cerrado en el extremo inferior y abierto en el superior.
6ff9e26c, 8e266f8d: El factor de crecimiento por paso corresponde a la componente en la dirección propia inestable. Durante el transitorio, el ángulo total puede crecer a otra tasa.
bf42e44a, 94fe11da: El umbral de sujeción estática corresponde al primer cruce al alejarse de la vertical superior. Cerca de la posición inferior, la magnitud del par gravitatorio vuelve a quedar por debajo del máximo del motor.
0c650c16, ce823331: El umbral estático distingue los casos de captura directa desde el reposo que muestra el ejemplo. A $0.60\text{ rad}$ todavía puede haber captura tras varias oscilaciones.
ce823331: En la posición inferior el par gravitatorio es cero. Se distingue la imposibilidad de detener la caída desde $\vartheta_0 = 0.50\text{ rad}$ de la imposibilidad de elevar la varilla desde $\vartheta_0 = \pi$ de un solo empuje. Si el verificador señala un cambio de orden de los tokens protegidos, se debe a que $u = -2$ queda en la primera afirmación.
d6d8b592: La trayectoria pasa por $\vartheta > \pi$ antes de emprender el ascenso final, pero eso ocurre después de un balanceo inicial hacia el lado contrario, como muestra eae7aee9.
dc509d95: Se conserva $u_{80} = 0.000$. El código imprime un cero auxiliar en el paso 80, cuando ya ha terminado la secuencia de controles.
7e6e2474: El código acepta una trayectoria nueva únicamente cuando disminuye el costo. Una iteración sin un tamaño de paso aceptable puede conservar la trayectoria anterior.
- 87d91525. Las derivadas del original corresponden a la región donde el recorte de la velocidad angular está inactivo. La traducción explicita esa condición.
