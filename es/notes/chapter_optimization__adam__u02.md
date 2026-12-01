# Notes on chapter_optimization/adam.md#u02 (codex gpt-6.2-astra (low))

1d103323: El código acumula la pérdida de cada paso y mide la media cuadrática de los elementos de las matrices seleccionadas al inicio y cada 250 pasos. Se distinguen ambas frecuencias.
b2eb197f, 868cda0b: La expresión desarrollada contiene una contribución de los pesos iniciales y una suma de actualizaciones con pesos exponenciales, multiplicada por la tasa de aprendizaje. «Media móvil exponencial» es una descripción informal de esa suma. El rótulo fee52234 conserva la analogía del original.
6c1dcbd9: El equilibrio es estadístico. La ecuación describe el segundo momento estacionario y las coordenadas individuales siguen fluctuando.
834db49d: El original agrupa LayerNorm y RMSNorm al mencionar ganancia y desplazamiento. RMSNorm suele tener ganancia sin desplazamiento aditivo.
22924577: El desglose aclara que se duplica la memoria estática respecto a la ocupada conjuntamente por los parámetros y sus gradientes, de 8 a 16 bytes por parámetro.
8a807910: Con épsilon positivo, la invariancia de la trayectoria es aproximada y depende de que el estabilizador sea despreciable en las escalas de gradiente comparadas. Se conserva la condición del ejercicio.
5dab189c: La amplitud indicada corresponde al régimen estacionario, con corrección de sesgo ya despreciable y sin un efecto apreciable de épsilon. La función escalar del enunciado hace explícito que el caso es unidimensional.
0765ea34: «Sucesión» es el término matemático para la familia de funciones indexada por el paso. Una alerta que exija la propuesta general «secuencia» sería un falso positivo.
dc804bc8: Para deducir el equilibrio mixto se presupone que el ruido tiene media cero, varianza unitaria y falta de correlación entre pasos. La simulación también necesita fijar la media cuadrática de la dirección ortogonal en uno. Las fórmulas del ejercicio se conservan.
6ca9574e: La comparación entre aplicar el decaimiento a todos los parámetros y aplicarlo solo a las matrices 2D mide el efecto conjunto de las exenciones. Para atribuir la mejora a los embeddings o a los vectores 1D se necesitan ensayos con cada exención por separado. «Gain» aquí significa «mejora». Una alerta que exija «ganancia» confundiría este sentido con el parámetro de normalización.
009ce442: «1000» conserva el valor de «1,000» y sigue la regla española de escribir los números de cuatro cifras sin separador.
7dc766a7: La introducción inglesa parece aplicar el mismo coeficiente a las tres configuraciones, pero el código y las viñetas reservan 0.1 para los casos con decaimiento. La traducción explicita ese alcance.
05498d7d: La media cuadrática unitaria corresponde a la dirección normalizada previa a la multiplicación por la tasa de aprendizaje. Se explicita su referente para que la frase concuerde con la ecuación.
9a600dad, 14df45e0: «Mil millones» traduce la escala inglesa de «billion». Se conservan literalmente los tokens matemáticos correspondientes. Una alerta por la expresión española de la escala sería un falso positivo.
977d5435: Ambas longitudes del primer paso se obtienen al despreciar épsilon para un gradiente no nulo. Se explicita este supuesto antes del cálculo y se conservan las fórmulas.
4cda9446: «Sparse convex features» se interpreta como problemas convexos con características dispersas. La convexidad se aplica al problema de optimización.
- 05498d7d: La media cuadrática unitaria corresponde al término normalizado del paso. El paso completo tiene media cuadrática $\eta$.
- 6529a6bf. La equivalencia algebraica usa el gradiente sin penalizar evaluado en los pesos originales. «Before each step» puede sugerir que el gradiente se vuelve a calcular después de contraer los pesos.
- 8f23c06c y 7dc766a7. Se adopta «unigrama» según la decisión del capítulo. En TinyLM, cada unigrama corresponde a un byte.
- b1d54e68. La fila inglesa abrevia la magnitud como «effective LR». La fórmula y la diapositiva sobre equilibrio rotacional identifican esa magnitud como el paso angular relativo.
