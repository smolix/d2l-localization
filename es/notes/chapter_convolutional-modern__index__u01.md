# Notes on chapter_convolutional-modern/index.md#u01 (codex gpt-6.2-astra (medium))

- fcbebf97: «Trace a decade» significa «recorrer una década». El verbo tiene aquí sentido histórico y queda fuera de las acepciones técnicas de «traza» y «registrar».
- b5e7c447: La sección sobre AlexNet introduce la programación cosenoidal con calentamiento que se usa en el capítulo. Atribuir esa receta a la AlexNet de 2012 sería un anacronismo.
- e931cb7c: Se interpreta «cosine warmup» según «Cosine Schedules with Warmup», el título de la subsección correspondiente.
- 8e2134cc: «Drift» alude aquí a la atenuación de la señal y al deterioro del entrenamiento. La cota $\le 1/4^L$ corresponde al producto de las derivadas de las sigmoides. El gradiente completo también depende de los pesos.
- 42c9fb0c: El encabezado inglés redondea al 92 %, mientras que el cuerpo especifica más del 92 %. Se conserva la desigualdad en ambos.
- c5d48b77: «Norms & Residuals» abrevia los temas de las dos secciones, la normalización y las redes residuales. «Norma» y «residuo» designan otros conceptos matemáticos.
- 136cab62: Conviene verificar «population error CDFs». El texto de e931cb7c describe distribuciones del error empírico en poblaciones de arquitecturas. «Error poblacional» designa otra magnitud en el léxico. Se conserva la distinción del original a la espera de comprobar qué error representa la figura.
- c98fd784: «Span» es el verbo que expresa la extensión del campo receptivo. La acepción algebraica «espacio generado» no corresponde aquí.
- b524125d: La igualdad de BatchNorm presupone un factor de escala positivo y omite el efecto de la constante de estabilidad numérica. Se conserva la fórmula del original.
- 7d7f0815: La fracción de MAC corresponde a toda la convolución separable. La comparación por lectura de memoria se refiere a su etapa por canal frente a una convolución convencional.
- 684beff0: El factor de reducción de 21 corresponde a RegNetX32. La referencia es ResNet-18, con 11.2 millones de parámetros, frente a los 0.52 millones de RegNetX32.
- 136cab62: El título «Comparing Design Spaces via Empirical Error CDFs» aclara que cada función se estima a partir de los errores observados en una población de arquitecturas. Se conserva la sigla CDF del original.
- 9616121d: El factor de aproximadamente 300 compara los extremos del intervalo de tasas utilizables con BatchNorm, como indica el título de la diapositiva correspondiente de normalización.
