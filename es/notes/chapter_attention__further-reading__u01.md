# Notes on chapter_attention/further-reading.md#u01 (codex gpt-6.2-astra (low))

- 20df9920: El original abrevia el cálculo al decir que se añade la puntuación al denominador. La contribución que se suma es la exponencial del logit de la clave virtual.
- b7c78f35: «Learned buckets» se refiere a los sesgos que T5 aprende para cada intervalo de distancias. En RoPE, el desplazamiento relativo determina exclusivamente la dependencia posicional. La puntuación también depende del contenido.
- ac7d606f: «Base frequency» designa aquí la base con la que se calculan las frecuencias de RoPE. Se conserva «base de las frecuencias». La cifra «2 millones» equivale a «2M».
- dac281b1: Falso positivo del glosario para «matrix multiplications». «Multiplicaciones asíncronas de matrices» conserva el término «multiplicación de matrices» en plural, con el adjetivo entre el sustantivo y su complemento.
- aa39988b: Si el glosario detecta «recall» como métrica, es un falso positivo. «Associative recall» designa la recuperación asociativa de un valor mediante su clave.
- 8871cfcf: Si se marca «kernel» como núcleo convolucional, es un falso positivo. Performer aproxima una función núcleo exponencial.
- 7ca3a29b y 98988fa9. La decisión editorial del capítulo fija «autoatención multicabeza» para *multi-head self-attention* y sustituye la variante del registro de Lecturas complementarias.
- 7ac2ec98. La decisión editorial del capítulo fija «regresión por núcleos» para *kernel regression* y sustituye «regresión con funciones núcleo» en este sentido.
- ac7d606f. *Post-training* sitúa la ampliación del contexto después del entrenamiento. «De un modelo ya entrenado» conserva esa referencia temporal.
